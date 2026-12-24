"""记录机械臂工作姿态，并在使用前检查和恢复实际关节角度。"""

import argparse
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

from lite3.sdk import Deg, ManagedClient, PROTOCOL_VERSION


URL = "http://127.0.0.1:18080"
POSE_FILE = Path(__file__).with_name("arm_work_pose.json")
LIMITS = {"base": 180, "shoulder": 90, "elbow": 90, "wrist": 90, "hand": 45}
TOLERANCE = 5.0


def valid_angle(value):
    return type(value) in (int, float) and math.isfinite(value)


def validate_pose(angles):
    if not isinstance(angles, dict) or set(angles) != set(LIMITS):
        raise ValueError("姿态文件必须包含五个关节角度。")
    for joint, limit in LIMITS.items():
        if not valid_angle(angles[joint]) or abs(angles[joint]) > limit:
            raise ValueError(f"{joint} 的目标角度超出允许范围 ±{limit}°。")
    return angles


def require_idle(robot):
    status = robot.status() if PROTOCOL_VERSION == "15" else robot.get_status()
    if status.lease_active or status.estop or status.deployment_reserved:
        raise RuntimeError("设备正在被控制、急停或部署中，请先确认设备空闲。")
    return status


def read_angles(robot):
    state = robot.arm.sample() if PROTOCOL_VERSION == "15" else robot.get_arm_state()
    if not state.observed or state.position_deg is None:
        raise RuntimeError(f"机械臂没有有效角度反馈：{state.reason}")
    if state.moving:
        raise RuntimeError("机械臂尚在运动，请待其停稳。")
    angles = {joint: getattr(state.position_deg, joint) for joint in LIMITS}
    if not all(valid_angle(value) for value in angles.values()):
        raise RuntimeError("机械臂角度反馈无效。")
    return angles


def record_pose(url=URL, path=POSE_FILE):
    with ManagedClient(url, owner="arm-pose-guard", startup_hook=None) as robot:
        require_idle(robot)
        target = validate_pose(read_angles(robot))
    temporary = NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
    try:
        with temporary:
            json.dump(target, temporary, indent=2, allow_nan=False)
            temporary.write("\n")
        Path(temporary.name).replace(path)
    finally:
        Path(temporary.name).unlink(missing_ok=True)
    print(f"已记录工作姿态（度）：{target}\n姿态文件：{path}")


def differences(current, target):
    return {joint: current[joint] - target[joint] for joint in LIMITS}


def move_arm(robot, target):
    angles = {joint: Deg(value) for joint, value in target.items()}
    settings = dict(speed=Deg(10), acceleration=Deg(10), tolerance=Deg(TOLERANCE))
    if PROTOCOL_VERSION == "15":
        result = robot.arm.move_to(**angles, **settings, timeout=75.0)
    else:
        from lite3.sdk import ArmAction, ArmTargets

        targets = ArmTargets(**angles)
        if PROTOCOL_VERSION == "14":
            result = robot.run(ArmAction(targets, **settings, timeout=75.0))
        else:
            result = robot.run(ArmAction(targets, **settings), timeout=75.0)
    if (result.phase != "completed" or getattr(result, "reason_code", None)
            or getattr(result, "cleanup_error", None)):
        raise RuntimeError(f"机械臂回位异常：{result.phase}，{result.reason}")


def ensure_pose(url=URL, path=POSE_FILE):
    try:
        target = validate_pose(json.loads(path.read_text(encoding="utf-8")))
    except FileNotFoundError:
        raise RuntimeError("尚未记录工作姿态，请在合适姿态下先运行 arm_pose_guard.py --record。") from None

    with ManagedClient(url, owner="arm-pose-guard", startup_hook=None) as robot:
        require_idle(robot)
        errors = differences(read_angles(robot), target)
        print(f"机械臂当前角度偏差（度）：{errors}")
        if all(abs(error) <= TOLERANCE for error in errors.values()):
            print("机械臂姿态正常，无需移动。")
            return
        if require_idle(robot).mode != "hardware":
            raise RuntimeError("机械臂回位需要 hardware 模式。")
        print("姿态超出容差，恢复已记录的工作角度。")
        move_arm(robot, target)
        errors = differences(read_angles(robot), target)
        if any(abs(error) > TOLERANCE for error in errors.values()):
            raise RuntimeError(f"回位后仍有偏差，请检查机械臂：{errors}")
        print(f"机械臂回位并复检通过（度）：{errors}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true", help="记录当前五轴工作姿态")
    parser.add_argument("--url", default=URL)
    args = parser.parse_args()
    try:
        if args.record:
            record_pose(args.url)
        else:
            ensure_pose(args.url)
        return 0
    except (RuntimeError, ValueError, OSError) as error:
        print(f"机械臂自检结束：{error}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
