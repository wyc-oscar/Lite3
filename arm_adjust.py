"""机械臂高位标定、复位与单关节微调。"""
from math import radians
import time

from lite3.sdk import Deg, DevClientError, PROTOCOL_VERSION, Rad

if PROTOCOL_VERSION == "14":
    from lite3.sdk import ArmAction, ArmJog, ArmTargets

JOINTS = {"b": "base", "s": "shoulder", "e": "elbow", "w": "wrist", "h": "hand"}
LIMITS = {"base": 180, "hand": 45}
TOLERANCE_DEG = 8
HOME_TOLERANCE_DEG = 5
HELP = f"先选 b 底座 / s 肩 / e 肘 / w 腕 / h 手，再按 + 或 - 微调 2°。每步需重选。验收容差 ±{TOLERANCE_DEG}°，请目视确认实际位移。"


def validate_pose(angles):
    if not isinstance(angles, dict) or set(angles) != set(JOINTS.values()):
        raise ValueError("机械臂基准必须包含五个关节")
    for joint, angle in angles.items():
        limit = LIMITS.get(joint, 90)
        if type(angle) not in (float, int) or not -limit <= angle <= limit:
            raise ValueError(f"{joint} 角度无效或超限")
    return angles


class ArmUnavailable(RuntimeError):
    """空闲采样未能确认机械臂可用。"""


def read_idle(client, home=None):
    # 仅在控制权空闲时请求新采样，不能用站立时的缓存做标定。
    for attempt in range(3):
        state = client.get_arm_state() if PROTOCOL_VERSION == "14" else client.arm.sample()
        if state.observed and not state.moving:
            break
        if attempt < 2:
            time.sleep(0.2)
    if not state.observed:
        raise ArmUnavailable(f"未读到机械臂角度，{state.reason or '无反馈'}")
    angles = validate_pose(vars(state.position_deg))
    if home is not None:
        check_offset(angles, home)
    if state.moving:
        raise ArmUnavailable("机械臂正在运动（连续采样后 moving=True）")
    if not state.motion_enabled:
        raise ArmUnavailable(f"机械臂运动未启用，{state.reason or 'motion_enabled=False'}")
    return angles


def check_offset(angles, home):
    for joint, angle in angles.items():
        if abs(angle - home[joint]) > TOLERANCE_DEG:
            raise RuntimeError(f"{joint} 偏离基准超过 {TOLERANCE_DEG}°，请检查机械臂和离地间隙")


def measured(result, home=None):
    op = result.operation
    if (result.phase != "completed" or op is None or op.observed_moving is None
            or op.observed_position_deg is None):
        raise RuntimeError(f"机械臂到位反馈未确认，{result.reason or result.phase}")
    actual = validate_pose(vars(op.observed_position_deg))
    if home is not None and any(abs(actual[j] - home[j]) > HOME_TOLERANCE_DEG for j in home):
        raise RuntimeError("机械臂反馈超出高位复位容差")
    if op.observed_moving:
        print("机械臂角度达标，但截止时仍报告运动，尚未确认静止。", actual)
        return None
    return actual


def restore(client, control, home):
    # 标定文件使用度。统一换算为弧度，避免 SDK 将接近零的角度误判为单位混用。
    targets = {name: Rad(radians(angle)) for name, angle in home.items()}
    options = dict(speed=Rad(radians(5)), interpolation="quintic",
                   tolerance=Rad(radians(HOME_TOLERANCE_DEG)))
    if control is None:
        result = client.run(ArmAction(ArmTargets(**targets), **options))
    else:
        result = control.arm.move_to(**targets, **options)
    actual = measured(result, home)
    if actual is not None:
        print(f"高位复位核验通过（±{HOME_TOLERANCE_DEG}°）", actual)
    return actual


def arm_status(client, control):
    try:
        # 主动采样只允许在控制权空闲时执行。站立保持期间只读状态快照。
        return client.get_arm_status() if control is None else control.arm.status()
    except (DevClientError, OSError) as error:
        print(f"读取机械臂反馈失败。{error}")
        return


def show_angles(client, control):
    status = arm_status(client, control)
    if status is None:
        return
    state = status.cached_feedback
    if state is None or not state.observed:
        print("暂无关节角度缓存。站立保持时不单独采样。")
        return
    label = "最近反馈" if state.fresh else "缓存已过期，非当前角度"
    print(f"{label}（{state.age_s:.2f} 秒前，采样时 moving={state.moving}）", "  ".join(
        f"{joint} {getattr(state.position_deg, joint):.2f}°" for joint in JOINTS.values()))


def jog(client, control, joint, delta, status, actual, home):
    if not status.motion_enabled:
        print(f"机械臂运动未启用，取消微调。{status.reason or ''}")
        return
    # 复位失败后不假设已到达基准，优先使用新的静止反馈。
    state = status.cached_feedback
    if state is not None and state.fresh:
        if not state.observed or state.moving:
            print("机械臂反馈无效或正在运动，取消微调。")
            return
        angle = getattr(state.position_deg, joint)
    elif actual is not None:
        angle = actual[joint]
    else:
        print("没有可用的关节角度，取消本步微调。确认静止和路径畅通后可按 f 重试复位。")
        return
    limit = LIMITS.get(joint, 90)
    if not (-limit <= angle <= limit and -limit <= angle + delta <= limit):
        print("当前角度或目标角度超限，取消微调。")
        return
    if abs(angle + delta - home[joint]) > TOLERANCE_DEG:
        print("预计超出高位调整范围，按 f 恢复高位。")
        return
    print(f"{joint} 请求 {delta:+}°")
    if control is None:
        return client.run(ArmJog(joint, Deg(delta), speed=Deg(5), tolerance=Deg(TOLERANCE_DEG)))
    return control.arm.jog(**{joint: Deg(delta)}, speed=Deg(5), tolerance=Deg(TOLERANCE_DEG))


if __name__ == "__main__":
    from hold_gauge import run
    run()
