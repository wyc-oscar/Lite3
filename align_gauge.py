"""视觉对准仪表。复用项目的目标识别和相机读取代码。"""

import argparse
from contextlib import contextmanager, ExitStack
import os
from pathlib import Path
import sys
import time

import cv2

from gauge_detector import annotate, detect_gauge, read_image


OWNER = "gauge-align"
CENTER_TOLERANCE = 0.05  # 允许偏离画面中心的距离，以画面宽度为单位。
TURN_SPEED = 0.15  # 初始测试值，弧度/秒。
TURN_DURATION = 0.35  # 每次仅短时原地转向，再根据新画面决定下一步。
MAX_TURNS = 12
MAX_AGE = 0.75


def check_sdk():
    from lite3.sdk import CAMERA_PROTOCOL_VERSION, PROTOCOL_VERSION
    if (PROTOCOL_VERSION, CAMERA_PROTOCOL_VERSION) not in (("14", "2"), ("15", "3")):
        raise RuntimeError("请按 README 安装协议 14/2 或 15/3 对应的 SDK。")


def open_window(title):
    # Linux 的 Qt 后端在无图形会话时可能直接终止进程，须在取得控制权前检查。
    if sys.platform.startswith("linux") and not (os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY")):
        raise RuntimeError("预览需要图形桌面，请在桌面终端运行。")
    cv2.namedWindow(title)


def frame_expiry(frame, started):
    # 旧协议只提供 JPEG，至少限制本地请求和处理耗时。
    return started + min(MAX_AGE, getattr(frame, "max_age_s", MAX_AGE)) - getattr(frame, "age_s", 0)


def decide(result, width):
    """识别结果转成独立于运动 SDK 的方向决策。"""
    x = result["x"]
    if result["status"] == "no_gauge" or x is None or not 0 <= x < width:
        return "lost", None

    offset = (x - width / 2) / width
    if abs(offset) <= CENTER_TOLERANCE:
        return "aligned", offset
    return ("turn_left" if offset < 0 else "turn_right"), offset


def display(image, result, direction, offset):
    marked = annotate(image, result)
    height, width = marked.shape[:2]
    for fraction in (0.5 - CENTER_TOLERANCE, 0.5 + CENTER_TOLERANCE):
        x = round(width * fraction)
        cv2.line(marked, (x, 42), (x, height - 1), (0, 255, 255), 1)
    cv2.line(marked, (width // 2, 42), (width // 2, height - 1), (255, 255, 255), 1)
    message = direction.upper() if offset is None else f"{direction.upper()}  offset={offset:+.1%}"
    cv2.putText(marked, message, (14, height - 18), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 2)
    cv2.imshow("Lite3 visual alignment | q: quit", marked)
    return (cv2.waitKey(1) & 0xff) in (ord('q'), 27)


def robot_status(robot):
    from lite3.sdk import PROTOCOL_VERSION
    return robot.status() if PROTOCOL_VERSION == "15" else robot.get_status()


def check_status(robot, holding):
    status = robot_status(robot)
    feedback = status.dog.feedback
    if status.mode != "hardware" or status.estop or status.deployment_reserved or status.dog.error:
        raise RuntimeError(f"模式 {status.mode}，急停 {status.estop}，部署占用 {status.deployment_reserved}，故障 {status.dog.error}")
    if not feedback.observed or not feedback.fresh or feedback.balanced is not True or feedback.balance_lost:
        raise RuntimeError(f"姿态反馈缺失、过期或失衡：{feedback.reason}")
    if holding:
        if (not status.lease_active or getattr(status, "owner", OWNER) != OWNER
                or status.dog.phase != "ready" or not feedback.standing or feedback.posture != "standing"):
            raise RuntimeError("站立或控制租约已失效，停止对准。")
    elif status.lease_active:
        raise RuntimeError("其他程序正在控制机器狗，请先结束该程序。")
    elif feedback.posture not in ("standing", "lying"):
        raise RuntimeError("初始姿态未知，请在现场检查并确认姿态。")


def check_result(result):
    if result.phase != "completed" or getattr(result, 'reason_code', None) or getattr(result, 'cleanup_error', None):
        raise RuntimeError(f"运动执行异常：{result.phase}，{result.reason}")


def move_once(robot, control, direction, speed, duration, deadline, expiry):
    from lite3.sdk import PROTOCOL_VERSION

    if direction not in ("turn_left", "turn_right", "move_forward"):
        raise ValueError(f"无效的动作：{direction}")
    check_status(robot, holding=True)
    now = time.monotonic()
    if now >= expiry or deadline - now <= duration:
        return False
    params = dict(speed=speed, duration=duration, timeout=min(8.0, deadline - now))
    if PROTOCOL_VERSION == "15":
        if not control.active:
            raise RuntimeError("控制会话已失效。")
        result = getattr(control.dog, direction)(**params)
    else:
        from lite3.sdk import DogAction
        result = robot.run(DogAction(direction, **params))
    check_result(result)
    check_status(robot, holding=True)
    return True


def follow(args, camera, robot=None, control=None, previous=None):
    from live_gauge import decode, read_frame, updated

    deadline = time.monotonic() + args.seconds
    next_status_check = 0.0
    previous_direction = None
    previous_expiry = 0.0
    consistent = 0
    turns = 0
    while time.monotonic() < deadline:
        if args.show and (cv2.waitKey(1) & 0xff) in (ord('q'), 27):
            print("用户退出对准。")
            return False
        started = time.monotonic()
        frame = read_frame(camera, args.camera, min(3.0, max(.01, deadline - started)))
        expiry = frame_expiry(frame, started)
        # 等待目标时也要检查站立和控制权，包括相机连续返回重复帧的情况。
        if args.execute and time.monotonic() >= next_status_check:
            check_status(robot, holding=True)
            next_status_check = time.monotonic() + 0.5
        if previous is not None and not updated(previous, frame):
            time.sleep(.1)
            continue
        previous = frame
        image = decode(frame)
        result = detect_gauge(image)
        direction, offset = decide(result, image.shape[1])

        if direction != previous_direction or time.monotonic() >= previous_expiry:
            consistent = 1
            if args.execute and direction == "lost":
                print("仪表丢失，保持站立，等待目标重新出现。", flush=True)
            else:
                print(direction, "目标丢失" if offset is None else f"水平偏差 {offset:+.1%}", flush=True)
        else:
            consistent += 1
        previous_direction, previous_expiry = direction, expiry

        if args.show and display(image, result, direction, offset):
            return False
        # 丢失时保留站立会话，恢复后仍需连续两帧得到同一方向。
        if not args.execute or direction == "lost" or consistent < 2 or time.monotonic() >= expiry:
            continue
        if direction == "aligned":
            check_status(robot, holding=True)
            print("连续两帧确认已对准。")
            return True
        if turns >= MAX_TURNS or deadline - time.monotonic() <= TURN_DURATION:
            break

        if not move_once(robot, control, direction, TURN_SPEED, TURN_DURATION, deadline, expiry):
            previous_direction = None
            continue
        print(f"第 {turns + 1} 次原地转向：{direction}", flush=True)
        turns += 1
        consistent = 0
        previous_direction = None
        # 丢弃动作结束时的缓存帧，下一轮必须重新观察到更新的画面。
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        baseline = read_frame(camera, args.camera, min(3.0, remaining))
        updated(previous, baseline)  # 同时检查来源是否改变或序号是否回退。
        previous = baseline

    print("达到观察时间或转向次数上限，结束对准。")
    return not args.execute


@contextmanager
def standing_session(url):
    """整个任务共用一次站立控制，退出时由 SDK 释放。"""
    from lite3.sdk import ManagedClient, PROTOCOL_VERSION

    with ExitStack() as stack:
        robot = stack.enter_context(ManagedClient(url, owner=OWNER, startup_hook=None))
        check_status(robot, holding=False)
        if PROTOCOL_VERSION == "15":
            control = stack.enter_context(robot.control())
            # 协议 15 进入会话只取得控制权。stand_up 对应条件式 standUpIfNot。
            check_result(control.dog.stand_up())
        else:
            from lite3.sdk import SetHolding
            check_result(robot.run(SetHolding(True)))
            control = None
        check_status(robot, holding=True)
        yield robot, control


def run_live(args):
    check_sdk()
    from live_gauge import CameraClient, decode, read_frame, updated

    camera = CameraClient(args.url)
    if not args.execute:
        return follow(args, camera)

    if args.camera == "arm":
        from arm_pose_guard import ensure_pose

        ensure_pose(args.url)

    initial = read_frame(camera, args.camera, 5)
    image = decode(initial)
    if decide(detect_gauge(image), image.shape[1])[0] == "lost":
        raise RuntimeError("启动时画面中需要有仪表。")

    with standing_session(args.url) as (robot, control):
        baseline = read_frame(camera, args.camera, 5)
        updated(initial, baseline)
        return follow(args, camera, robot, control, baseline)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, help="离线测试一张仪表图片")
    parser.add_argument("--url", default="http://127.0.0.1:18080")
    parser.add_argument("--camera", choices=("wide_angle", "arm"), default="wide_angle")
    parser.add_argument("--seconds", type=int, default=30, help="观察总时限，含丢失后的等待时间（默认 30 秒）")
    parser.add_argument("--show", action="store_true", help="显示对准线和识别结果")
    parser.add_argument("--execute", action="store_true", help="启用实机站立保持和原地转向")
    args = parser.parse_args()
    if args.seconds <= 0 or (args.image and args.execute):
        parser.error("观察时间须为正数，离线图片不能用于实机动作。")

    window_open = False
    try:
        if args.show:
            open_window("Lite3 visual alignment | q: quit")
            window_open = True
        if args.image is not None:
            image = read_image(args.image)
            if image is None:
                raise ValueError(f"无法读取图片：{args.image}")
            result = detect_gauge(image)
            direction, offset = decide(result, image.shape[1])
            print(direction, "目标丢失" if offset is None else f"水平偏差 {offset:+.1%}")
            if args.show and not display(image, result, direction, offset):
                cv2.waitKey(0)
            return 0
        return 0 if run_live(args) else 1
    except (RuntimeError, ValueError, OSError, cv2.error) as error:
        print(f"对准结束：{error}")
        return 1
    except KeyboardInterrupt:
        print("用户中断对准。")
        return 1
    finally:
        if window_open:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    raise SystemExit(main())
