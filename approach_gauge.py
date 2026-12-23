"""单表巡检入口。默认只预览，--execute 才会站立、搜索、对准并短步接近。"""

import argparse
from contextlib import nullcontext
import time

import cv2
from lite3.sdk import CameraClientError, PROTOCOL_VERSION

from align_gauge import (MAX_TURNS, TURN_DURATION, TURN_SPEED, check_sdk, check_status,
                         decide, frame_expiry, move_once, open_window, standing_session)
from depth_guard import inspect_depth
from gauge_detector import annotate, detect_gauge
from live_gauge import CameraClient, decode, read_frame, updated
from search_gauge import GaugeSearch


# dataset54 的同款样表在 1280 像素宽的广角画面中，标注 1 m 时半径约 36–37 px。
STOP_RADIUS = 35.5
STEP_SPEED = 0.10  # m/s
STEP_DURATION = 0.30  # s
MAX_STEPS = 15


def read_pair(camera, timeout):
    start = time.monotonic()
    wide = read_frame(camera, "wide_angle", timeout)
    depth_start = time.monotonic()
    depth = read_frame(camera, "depth", timeout)
    expiry = min(frame_expiry(wide, start), frame_expiry(depth, depth_start))
    return wide, depth, expiry


def fresh_pair(previous, wide, depth):
    wide_new = updated(previous[0], wide)
    depth_new = updated(previous[1], depth)
    if PROTOCOL_VERSION == "14":
        depth_new = depth_new and previous[1].depth.data != depth.depth.data
    return wide_new and depth_new


def proposal(search, result, width):
    direction, _ = decide(result, width)
    action = search.observe(direction)
    if action == "aligned":
        radius = result["radius"]
        if radius is None or not 0 < radius < width / 2:
            raise ValueError("仪表半径无效。")
        return "arrived" if radius >= STOP_RADIUS * width / 1280 else "forward"
    return action


def preview(image, result, clearance, action, execute):
    marked = annotate(image, result)
    h = marked.shape[0]
    distance = "--" if clearance.distance_m is None else f"{clearance.distance_m:.2f} m"
    mode = "LIVE" if execute else "PREVIEW"
    lines = [f"{mode}  {action}   q: quit   r: resume",
             f"Path: {clearance.state}   Depth: {distance}   Valid: {clearance.coverage:.0%}"]
    for i, line in enumerate(lines):
        cv2.putText(marked, line, (12, h - 46 + i * 28), cv2.FONT_HERSHEY_SIMPLEX,
                    .65, (0, 255, 255), 2)
    cv2.imshow("Lite3 approach", marked)
    return cv2.waitKey(1) & 0xff


def approach(camera, robot, control, seconds):
    execute = robot is not None
    deadline = time.monotonic() + seconds
    search = GaugeSearch()
    steps = turns = 0
    previous = read_pair(camera, 3)[:2]
    pending = None
    blocked = inspect_depth(previous[1].depth).state != "clear"
    last_action = None

    while time.monotonic() < deadline:
        wide, depth, expiry = read_pair(camera, 2)
        clearance = inspect_depth(depth.depth)
        fresh = fresh_pair(previous, wide, depth)
        if fresh:
            previous = wide, depth
        if execute:
            check_status(robot, holding=True)
        image = decode(wide)
        result = detect_gauge(image)
        if clearance.state != "clear":
            blocked = True
        if not fresh or time.monotonic() >= expiry:
            action = "waiting_for_frames"
        elif blocked:
            action = "blocked" if clearance.state != "clear" else "clear_press_r"
        else:
            action = proposal(search, result, image.shape[1])

        if action != last_action:
            distance = "未知" if clearance.distance_m is None else f"{clearance.distance_m:.2f} m"
            print(f"{action}  通道：{clearance.state}  深度：{distance}", flush=True)
            last_action = action
        key = preview(image, result, clearance, action, execute)
        if key in (ord("q"), 27):
            return False
        if key == ord("r") and action == "clear_press_r":
            blocked = False
            pending = None
            continue
        if not execute or blocked or action == "wait":
            pending = None
            time.sleep(.05)
            continue
        if action == "waiting_for_frames":
            # 一路更新、另一路停滞时，已消失的目标不能沿用上次的前进判断。
            if time.monotonic() >= expiry or (search.found and result["status"] == "no_gauge"):
                pending = None
            time.sleep(.05)
            continue
        if action == "exhausted":
            print("已完成有限范围搜索，未找到仪表。")
            return False
        if pending is None or action != pending[0] or time.monotonic() >= pending[1]:
            pending = (action, expiry)
            continue
        expiry = min(pending[1], expiry)
        pending = None
        if action == "arrived":
            print("仪表已居中并达到目标画面大小，结束接近。")
            return True

        if action == "forward":
            if steps >= MAX_STEPS:
                print("达到前进步数上限，结束接近。")
                return False
            if not move_once(robot, control, "move_forward", STEP_SPEED, STEP_DURATION, deadline, expiry):
                continue
            steps += 1
        else:
            if search.found and turns >= MAX_TURNS:
                print("达到对准转向上限。")
                return False
            direction = action.replace("search_", "turn_")
            if not move_once(robot, control, direction, TURN_SPEED, TURN_DURATION, deadline, expiry):
                continue
            if search.found:
                turns += 1
            else:
                search.steps += 1
        # 丢弃动作结束时的缓存，之后必须重新获得两组更新的观测。
        baseline = read_pair(camera, 2)[:2]
        fresh_pair(previous, *baseline)
        if inspect_depth(baseline[1].depth).state != "clear":
            blocked = True
        previous = baseline
    print("观察时间已到。")
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:18080")
    parser.add_argument("--seconds", type=int, default=60)
    parser.add_argument("--execute", action="store_true", help="允许实机动作")
    args = parser.parse_args()
    if args.seconds <= 0:
        parser.error("运行时长须为正数。")
    window_open = False
    try:
        check_sdk()
        open_window("Lite3 approach")
        window_open = True
        camera = CameraClient(args.url)
        if args.execute:
            wide, depth, _ = read_pair(camera, 5)
            decode(wide)
            inspect_depth(depth.depth)
        session = standing_session(args.url) if args.execute else nullcontext((None, None))
        with session as (robot, control):
            reached = approach(camera, robot, control, args.seconds)
            return 0 if reached or not args.execute else 1
    except (RuntimeError, ValueError, CameraClientError, OSError, cv2.error) as error:
        print(f"巡检停止：{error}")
        return 1
    except KeyboardInterrupt:
        return 1
    finally:
        if window_open:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    raise SystemExit(main())
