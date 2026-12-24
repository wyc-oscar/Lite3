"""站立拍照、识别、机械臂微调与手动行走。仅在现场确认后动作，确认离地间隙后按小写 l 趴下。"""
import argparse
import json
import logging
import math
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import contextmanager, redirect_stdout
from datetime import datetime
import os
from pathlib import Path
import select
import sys
import termios
from threading import Event
import time
import tty

import cv2
from lite3.sdk import CameraClientError, ManagedClient, PROTOCOL_VERSION, flush_logging

import arm_adjust
import live_obstacle
from dog_posture import show_status
from gauge_detector import annotate, detect_gauge
from live_gauge import CameraClient, ExpiredFrame, check_cameras, decode, read_frame, updated

LEGACY = PROTOCOL_VERSION == "14"
if LEGACY:
    from lite3.sdk import DogAction, DogPosture, SetHolding

URL = "http://127.0.0.1:18080"
OWNER = "gauge-hold"
HEARTBEAT_INTERVAL = 0.4 if LEGACY else 0.25
VELOCITY_PERIOD = 0.1
VELOCITY_TTL = 0.3
WINDOW = "Lite3 gauge | q / 3 / Esc: stop preview | l: lie down"


DEPTH_MAX_AGE = 0.4  # 秒，含排队和取帧耗时
STANCE_TIMEOUT = 0.4  # 前进按键只在本次姿态复查期间有效
DIRECTIONS = {"up": "move_forward", "down": "move_backward", "left": "turn_left", "right": "turn_right"}
SPEEDS = (0.05, 0.06, 0.08, 0.10, 0.12, 0.14, 0.15, 0.20, 0.25, 0.30)
DURATIONS = (0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0)


patrol_log = logging.Logger("lite3.patrol", logging.INFO)


class SessionOutput:
    """保留终端原有的覆盖刷新，日志中每次刷新单独一行。"""

    def __init__(self, terminal):
        self.terminal = terminal

    def write(self, text):
        written = self.terminal.write(text)
        for line in text.splitlines():
            if line.strip():
                patrol_log.info(line.rstrip())
        return written

    def flush(self):
        self.terminal.flush()


def control_log_record(record):
    if record.name == patrol_log.name:
        return True
    # SDK 的这些 HTTP 事件只含请求方法、路径和响应码，不记录请求体或租约令牌。
    if record.msg == "Control request %s /api/%s":
        route = record.args[1]
    elif record.msg in ("Control request /api/%s completed", "Control request /api/%s rejected with HTTP %s"):
        route = record.args[0]
    else:
        return False
    return route in ("control/acquire", "control/heartbeat", "control/release",
                     "dog/prepare-drive", "dog/velocity", "dog/end-drive")


@contextmanager
def session_log(robot):
    try:
        path = photo_dir() / "session.log"
        handler = logging.FileHandler(path, encoding="utf-8")
    except OSError as error:
        print(f"无法创建巡检日志：{error}")
        yield
        return
    handler.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
    handler.addFilter(control_log_record)
    patrol_log.addHandler(handler)
    http = logging.getLogger("lite3.sdk.http")
    old_level, old_propagate = http.level, http.propagate
    http.propagate = False
    http.addHandler(handler)
    http.setLevel(logging.DEBUG)
    try:
        print("巡检日志", path.resolve(), flush=True)
        patrol_log.info("开始巡检 机器狗=%s SDK协议=%s", robot, PROTOCOL_VERSION)
        patrol_log.info("控制参数 owner=%s 心跳间隔=%.3fs 速度刷新周期=%.3fs 速度TTL=%.3fs",
                        OWNER, HEARTBEAT_INTERVAL, VELOCITY_PERIOD, VELOCITY_TTL)
        with redirect_stdout(SessionOutput(sys.stdout)):
            yield
    except (Exception, KeyboardInterrupt) as error:
        patrol_log.exception("会话中断：%s", error or "Ctrl+C")
        raise
    finally:
        flush_logging()
        http.setLevel(old_level)
        http.removeHandler(handler)
        http.propagate = old_propagate
        patrol_log.info("巡检结束")
        patrol_log.removeHandler(handler)
        handler.close()


@contextmanager
def cleanup_attempt(action):
    # 即使清理也失败，仍向调用方报告最先导致停车的异常。
    original_error = sys.exc_info()[1]
    try:
        yield
    except Exception as error:
        if original_error is None:
            raise
        patrol_log.exception("%s失败，保留初始异常：%s", action, error)
        print(f"{action}未确认：{error}，请现场核实。", flush=True)


def checked_feedback(client, holding=False, driving=False, stationary=False):
    started = time.perf_counter()
    st = client.get_status() if LEGACY else client.status()
    return validate_feedback(st, holding, driving, stationary, time.perf_counter()-started)


def validate_feedback(st, holding, driving, stationary, elapsed):
    fb = st.dog.feedback
    owner = getattr(st, "owner", None)
    reason = getattr(st.dog, "stop_reason_code", None)
    patrol_log.info("控制状态 lease_active=%s owner=%r phase=%s stop_reason_code=%s "
                    "反馈新鲜=%s server_monotonic=%s 请求耗时=%.3fs",
                    st.lease_active, owner, st.dog.phase, reason, fb.fresh,
                    getattr(st, "server_monotonic", None), elapsed)
    if stationary or (holding and not fb.standing):
        patrol_log.info("%s posture=%s standing=%s motion_state=%s motion_ready=%s 速度=%s",
                        "运动反馈" if driving else "姿态复查", fb.posture, fb.standing, getattr(fb, "motion_state", None),
                        getattr(fb, "motion_ready", None), getattr(st.dog, "velocity", None))
    if st.estop or st.mode != "hardware" or st.deployment_reserved or st.dog.error:
        raise RuntimeError(f"设备不可操作，急停={st.estop}，模式={st.mode}，故障={st.dog.error}")
    if st.lease_active != holding or (holding and not LEGACY and st.owner != OWNER):
        raise RuntimeError(f"控制权不符：lease_active={st.lease_active} owner={owner!r} 停止原因={reason}")
    if not fb.observed or not fb.fresh or fb.balanced is not True or fb.balance_lost:
        raise RuntimeError("姿态反馈过期、缺失或失衡")
    # 定时动作归零后，SDK 仍在等待新的站稳反馈，服务端可能已经回到 ready。
    if driving and st.dog.phase in ("preparing", "moving", "stopping", "ready"):
        if fb.posture == "lying" or not (fb.standing or fb.motion_ready):
            raise RuntimeError("运动反馈异常")
        return st
    if holding and (st.dog.phase != "ready" or fb.posture != "standing" or not fb.standing):
        # 控制器 ready 与机身静止反馈并非同时到达。只允许停车复查继续等待。
        if stationary and st.dog.phase == "ready" and fb.posture in ("unknown", "standing"):
            return None
        raise RuntimeError("未确认保持站立")
    return st


def completed(result):
    if result.phase != "completed":
        raise RuntimeError(f"动作未完成，{result.phase} {result.reason}")


def hold(client, wait_for_l):
    def confirm_l(control=None):
        # 只有明确收到 l 且再次核实控制权后，才允许发送趴下请求。
        if wait_for_l(control) != "l":
            raise RuntimeError("未收到趴下指令")
        checked_feedback(client, holding=True)
        if control is not None and not control.active:
            raise RuntimeError("控制会话失效")

    # 两版 SDK 仅允许用完整的首次起立标记发起站立，不能据此认定已站稳。
    fb = checked_feedback(client).dog.feedback
    if fb.posture not in ("lying", "standing"):
        states = (fb.basic_state, fb.gait_state, fb.motion_state)
        if fb.initialization != "awaiting_first_stand" or states != (98, 0, 0):
            raise RuntimeError(f"起始姿态未知，initialization={fb.initialization}，"
                               f"basic/gait/motion={states}，未请求动作，请用菜单 1 复查")
        print("检测到等待首次起立，起立后将重新核实站立反馈。")
    if LEGACY:
        # 0.14 的保持动作包含起立。必须先成功解除保持，才能单独请求趴下。
        try:
            completed(client.run(SetHolding(True)))
            confirm_l()
        finally:
            completed(client.run(SetHolding(False)))
        current = checked_feedback(client).dog.feedback.posture
        if current == "standing":
            completed(client.run(DogPosture("lieDownIfNot")))
        elif current != "lying":
            raise RuntimeError("释放后姿态未知")
    else:
        # 1.0 的 control 负责续租，两次姿态请求必须在同一会话内执行。
        with client.control(strict=True) as control:
            completed(control.dog.stand_up())
            confirm_l(control)
            completed(control.dog.lie_down())
    if checked_feedback(client).dog.feedback.posture != "lying":
        raise RuntimeError("未确认趴下")
    print("已确认趴下，控制权已释放。")


def close_preview(window):
    try:
        cv2.destroyWindow(window)
    except cv2.error as error:
        # Qt 的最后一个窗口已被关闭时，destroyWindow 会报 NULL guiReceiver。
        if error.code != cv2.Error.StsNullPtr:
            raise


def read_key(preview, timeout=0.04):
    # cbreak 模式下无需回车，仍保留 Ctrl+C 中断。
    if select.select([sys.stdin], [], [], timeout)[0]:
        key = os.read(sys.stdin.fileno(), 1)
        if not key:
            raise RuntimeError("终端已断开")
        # 终端方向键为 ESC [ A/B/C/D 或 ESC O A/B/C/D。
        if key == b"\x1b" and select.select([sys.stdin], [], [], 0.02)[0]:
            key = os.read(sys.stdin.fileno(), 1)
            if key in (b"[", b"O") and select.select([sys.stdin], [], [], 0.02)[0]:
                code = os.read(sys.stdin.fileno(), 1)
                return {b"A": "up", b"B": "down", b"C": "right", b"D": "left", b" ": " "}.get(code)
            return " " if key == b" " else "\x1b"
        return key.decode("ascii", errors="ignore")
    if preview:
        key = chr(cv2.waitKey(1) & 0xff)
        if key in ("3", "d", "q", "\x1b", "l", " "):
            return key


def display(frame, last_status, last_saved, out, preview):
    image = decode(frame)
    result = detect_gauge(image)
    marked = annotate(image, result)
    if preview:
        cv2.imshow(WINDOW, marked)
    # 预览逐帧更新。相同状态反复出现时，限制终端输出和写盘频率。
    status = (result["status"], result["needs_review"])
    now = time.monotonic()
    if status != last_status and (status not in last_saved or now - last_saved[status] >= 10):
        last_saved[status] = now
        angle = result.get("angle_deg")
        reading = "" if angle is None else f" {angle:.1f}°"
        print(f"实时识别 {status[0]}{reading}" + ("（待复核）" if status[1] else ""), flush=True)
        name = datetime.now().strftime("%H%M%S_%f") + f"_{status[0]}.jpg"
        if not cv2.imwrite(str(out / name), marked):
            raise OSError("标注图写入失败")
        return status
    return last_status


class Avoidance:
    """一次近障调整。每次停稳后，重新收集两帧一致的建议。"""

    def __init__(self):
        self.turn = None
        self.turns = 0
        self.scanning = False
        self.retrying = False
        self.duration = 1.5
        self.stopped()

    def stopped(self):
        self.after = time.monotonic()
        self.next_report = self.after + 2
        self.valid_until = 0
        self.candidate = self.direction = None
        self.clear_during_turn = False

    def observe(self, direction, origin, valid_until):
        if origin < self.after:
            return
        if direction is None or (self.turn is None and direction == "up" and not self.retrying):
            raise ValueError("无可用转向或前方未确认")
        if direction != "up" and self.turn is not None and direction != self.turn:
            raise ValueError("转向建议反转")
        if self.candidate is not None:
            if direction != self.candidate:
                raise ValueError("连续测距不一致")
            self.direction = direction
        self.candidate = direction
        self.valid_until = valid_until

    def observe_depth(self, direction, distance, blocked_turns, origin, valid_until):
        if origin < self.after:
            return
        if len(blocked_turns) == 2:
            raise ValueError("两侧近障")
        clear = distance is not None and distance > live_obstacle.LIMIT
        if not self.scanning:
            if (self.turns or self.retrying) and clear:
                direction = "up"
            if direction in blocked_turns:
                raise ValueError("转向目标侧近障")
            self.clear_at_start = clear
            if direction is not None or self.turns or distance is None:
                return self.observe(direction, origin, valid_until)
            self.scanning = True
            self.candidate = self.direction = None
            self.first_turn, self.second_turn = (("right", "left") if "left" in blocked_turns
                                                 else ("left", "right"))
            print("无可靠转向建议，先向右探测。" if self.first_turn == "right" else "无可靠转向建议，先向左探测。")

        # 0 起点，1 首侧，2 另一侧，3 回到首侧。每个位置取两帧较小值。
        if self.candidate is None:
            self.candidate = distance or 0
            self.valid_until = valid_until
            return
        z = min(self.candidate, distance or 0)
        self.candidate = distance or 0
        self.valid_until = valid_until
        if self.turns == 0:
            self.direction = self.first_turn
        elif self.turns == 1:
            self.first_distance = z
            self.direction = self.second_turn
        elif self.turns == 2:
            left, right = (self.first_distance, z) if self.first_turn == "left" else (z, self.first_distance)
            print(f"探测结果：左 {left:.2f} m，右 {right:.2f} m（0 表示缺测）。")
            if max(left, right) <= live_obstacle.LIMIT:
                raise ValueError("两侧均未确认畅通")
            self.direction = self.first_turn if self.first_distance > z else "up"
        elif z > live_obstacle.LIMIT:
            self.direction = "up"
        else:
            raise ValueError("回到首侧后未确认畅通")
        if self.direction in blocked_turns:
            if not self.turns or z <= live_obstacle.LIMIT:
                raise ValueError("探测目标侧近障")
            self.direction = "up"

    def begin(self, yaw=None):
        if self.scanning:
            if yaw is None or not math.isfinite(yaw):
                raise ValueError("缺少航向反馈")
            if self.turns == 0:
                self.start_yaw = yaw
                angle = 15
            else:
                offset = (yaw - self.start_yaw + 180) % 360 - 180
                if self.turns == 1:
                    target = math.copysign(15, offset)
                else:
                    target = -self.first_angle if self.turns == 2 else self.first_angle
                if abs(offset - target) > 5:
                    raise ValueError("探测航向未到位")
                if self.turns == 1:
                    self.first_angle = target
                angle = abs(offset + target)
            self.duration = math.radians(angle) / 0.15
        if self.direction != "up":
            if self.turns >= 3:
                raise ValueError("已达到三次转向上限")
            self.turn = self.direction
            self.turns += 1


def drive_velocity(client, control, speed, duration, stop, auto=None, direction="up", polling=None, drive_feedback=None):
    # SDK 的原始角速度左负右正。每次速度输入都带自动失效时间。
    control.prepare_drive()
    deadline = float("inf") if duration is None else time.monotonic() + duration
    if direction in ("left", "right"):
        rate = 0.20 if auto is not None and not auto.scanning else 0.15
        velocity = dict(yaw=-rate if direction == "left" else rate)
    else:
        velocity = dict(vx=-speed if direction == "down" else speed)
    sent = False
    last_send = last_server = None
    try:
        while not stop.is_set() and time.monotonic() < deadline:
            # 主循环卡住时，工作线程不能独自无限续发速度。
            if polling is not None and not polling():
                print("\n按键轮询中断，停止连续运动。", flush=True)
                stop.set()
                break
            if not sent and auto is not None and time.monotonic() >= auto.valid_until:
                patrol_log.info("自动动作启动前测距已失效，未发送速度")
                stop.set()
                break
            sent = True  # 即使发送后应答丢失，也要尝试结束速度输入。
            # 从发出时计时，避免每次网络往返后再额外等待一个完整周期。
            started = time.monotonic()
            gap = started - last_send if last_send is not None else 0
            last_send = started
            try:
                reply = control.dog.velocity(**velocity, ttl=VELOCITY_TTL)
            except Exception:
                patrol_log.exception("速度请求失败 方向=%s 发送间隔=%.3fs 耗时=%.3fs",
                                     direction, gap, time.monotonic()-started)
                raise
            elapsed = time.monotonic() - started
            server = getattr(reply, "server_monotonic", None)
            if isinstance(server, (int, float)):
                validate_feedback(reply, holding=True, driving=True, stationary=False, elapsed=elapsed)
                if drive_feedback is not None:
                    drive_feedback.set()
                server_gap = server - last_server if last_server is not None else 0
                last_server = server
                if max(gap, server_gap) >= VELOCITY_TTL / 2 or elapsed >= VELOCITY_PERIOD:
                    patrol_log.info("速度刷新延迟 方向=%s 发送间隔=%.3fs 服务端间隔=%.3fs 耗时=%.3fs",
                                    direction, gap, server_gap, elapsed)
            wake = min(deadline, started + VELOCITY_PERIOD)
            stop.wait(max(0, wake - time.monotonic()))
    finally:
        if sent and control.active:
            with cleanup_attempt("速度归零"):
                control.dog.end_drive()
                patrol_log.info("已请求归零 方向=%s 原因=%s", direction, "收到停止请求" if stop.is_set() else "分段到时或异常退出")

    # end_drive 返回时服务端可能还在写零速度。等 ready 之后的新站立采样。
    ready_at = None
    timeout = time.monotonic() + 2
    while time.monotonic() < timeout:
        status = checked_feedback(client, holding=True, driving=True)
        dog = status.dog
        if dog.phase == "ready" and not any((dog.velocity.vx, dog.velocity.vy, dog.velocity.yaw)):
            if ready_at is None:
                ready_at = status.server_monotonic
            sample = dog.feedback.sample_monotonic
            if dog.feedback.standing and sample is not None and sample > ready_at:
                return sent
        else:
            ready_at = None
        time.sleep(0.02)
    raise RuntimeError("停止后未确认零速度和新站立反馈")


def move_once(client, control, direction, speed, duration, stop_forward=None):
    if direction == "up" and not LEGACY:
        return drive_velocity(client, control, speed, duration, stop_forward)

    name = DIRECTIONS[direction]
    if direction in ("left", "right"):
        speed = 0.15  # rad/s
    if LEGACY:
        result = client.run(DogAction(name, speed=speed, duration=duration))
    else:
        result = getattr(control.dog, name)(speed=speed, duration=duration)
    completed(result)


def watch(client, control, pool, camera, preview, home):
    stop = Event()
    stop_forward = Event()
    drive_feedback = Event()
    auto_enabled = False
    auto = None
    photo = pending = previous = last_status = None
    last_saved = {}
    live_out = joint = None
    adjusting = False
    next_frame = 0
    depth = depth_pending = None
    next_depth = depth_started = 0
    center_status = None
    valid_until = 0
    depth_warning = False

    def request_depth():
        nonlocal depth_pending, depth_started, next_depth
        depth_started = time.monotonic()
        timeout = 10 if depth.previous is None else 2
        if forward or auto is not None:
            timeout = DEPTH_MAX_AGE
        if auto_enabled:
            depth_pending = pool.submit(live_obstacle.read_guidance, camera, timeout)
        else:
            depth_pending = pool.submit(read_frame, camera, "depth", timeout)
        next_depth = depth_started + 0.1

    def stop_depth():
        nonlocal depth, depth_pending, next_depth, valid_until
        if depth_pending is not None:
            depth_pending.cancel()
        if preview and depth.previous is not None:
            close_preview(live_obstacle.WINDOW)
        depth = depth_pending = None
        next_depth = valid_until = 0

    def check_standing(driving=False, stationary=False):
        if control is not None and not control.active:
            raise RuntimeError("控制会话失效")
        status = checked_feedback(client, holding=True, driving=driving, stationary=stationary)
        if stationary:
            if status is None:
                return None
            velocity = getattr(status.dog, "velocity", None)
            if velocity is None or any((velocity.vx, velocity.vy, velocity.yaw)):
                return None
            return status
        return status.arm

    def reset_arm():
        arm = check_standing()
        if not arm.motion_enabled:
            print("机械臂运动未启用，跳过复位。")
            return None
        state = arm.cached_feedback
        if state and state.fresh and state.observed and not state.moving:
            angles = arm_adjust.validate_pose(vars(state.position_deg))
            if all(abs(angles[j] - home[j]) <= arm_adjust.HOME_TOLERANCE_DEG for j in home):
                print("机械臂已在高位，跳过复位。")
                return angles
        print("正在恢复机械臂高位，等待 SDK 到位反馈…", flush=True)
        try:
            return arm_adjust.restore(client, control, home)
        except (RuntimeError, ValueError, OSError) as error:
            print(f"机械臂复位未确认：{error}")
            return None

    def polling():
        return time.monotonic() - last_poll < 0.5

    def start_move(direction, arm=None, yaw=None):
        if feedback is not None and not feedback.done():
            print("站立反馈尚未返回，未行走。请稍后重新按方向键。")
            return None
        if feedback is not None:
            feedback.result()
        if arm is None:
            arm = check_standing()
        if any(op and op.phase in ("preflight", "moving", "stopping")
               for op in (arm.hardware_operation, arm.elasticity_operation)):
            print("机械臂动作尚未结束，未行走。")
            return None
        state = arm.cached_feedback
        if state and state.fresh and state.observed and state.moving:
            print("机械臂最新反馈为 moving=True，未行走。确认机械臂停稳后再按方向键。")
            return None
        # 缺少微调所需的静止采样不代表仍在运动。历史角度只用于检查已知偏差。
        angles = actual
        if state and state.observed and (state.fresh or angles is None):
            angles = vars(state.position_deg)
        elif angles is None and arm.hardware_operation and arm.hardware_operation.observed_position_deg:
            angles = vars(arm.hardware_operation.observed_position_deg)
        if angles is not None:
            try:
                arm_adjust.check_offset(angles, home)
            except RuntimeError as error:
                print(error, "未行走，请先按 f 复位。")
                return None
        if auto is not None and (angles is None or time.monotonic() >= auto.valid_until):
            print("机械臂高位或测距未确认，不自动运动。")
            return None
        if auto is None and direction == "up" and time.monotonic() >= stance_deadline:
            print("站立复查超时，未前进。")
            return None
        stop_forward.clear()
        drive_feedback.clear()
        if auto_enabled:
            if auto is not None:
                auto.begin(yaw)
            duration = auto.duration if auto is not None and direction != "up" else None
            speed = 0.05 if auto is not None else SPEEDS[speed_index]
            motion = drive_pool.submit(drive_velocity, client, control, speed, duration,
                                       stop_forward, auto, direction, polling, drive_feedback)
        else:
            duration = DURATIONS[duration_index]
            args = (stop_forward,) if direction == "up" else ()
            motion = drive_pool.submit(move_once, client, control, direction, SPEEDS[speed_index], duration, *args)
        length = "持续运动" if duration is None else f"{duration} s"
        print(f"\n已提交 {DIRECTIONS[direction]} {length}，空格停止。")
        return motion

    forward = False
    pending_direction = None
    near_stop = False
    checking_stance = False
    actual = None
    arm_task = None
    arm_action = "复位"
    next_report = 0
    speed_index = duration_index = 0
    motion = None
    last_arrow = float("-inf")
    next_check = time.monotonic() + 0.25
    print("站立巡检（无需回车）\n2 三路拍照识别    3 开关实时识别    d 开关三方向测距与建议    q/Esc 关闭两路预览    "
          "a 开关机械臂调整    f 恢复高位    p 查看关节角度    l 直接趴下（不收臂）")
    print("终端点按 ↑↓ 前进/后退，←→ 原地转向，v 切换速度，t 切换时长。初始 0.05 m/s，0.5 s。"
          "定时运动中空格、Esc 或 l 取消并退出会话。定时前进时仅中央近障触发停车，缺测、过期、断流均不阻止手动运动。")
    if not LEGACY:
        print("g 开关连续运动与近障自动调整（默认关闭）。开启后四方向不限时，空格停车保持站立。")
    # 与相机线程分离，运动期间主循环仍处理停止键和状态检查。
    # 最多一个动作和一个只读状态查询并行。
    drive_pool = ThreadPoolExecutor(max_workers=2)
    feedback = None
    try:
        arm_started = time.perf_counter()
        arm_task = drive_pool.submit(reset_arm)
        while True:
            now = time.monotonic()
            # 定期查询可能阻塞数秒。只保留一个请求，期间继续读键和监控深度。
            if feedback is None and now >= next_check:
                # 速度回包已包含完整控制状态，没有新回包才单独查询。
                if motion is not None and drive_feedback.is_set():
                    drive_feedback.clear()
                elif auto is not None and motion is None:
                    feedback = drive_pool.submit(check_standing, stationary=True)
                else:
                    feedback = drive_pool.submit(check_standing, motion is not None)
                next_check = now + 0.25
            waiting_to_start = (forward or pending_direction or auto is not None) and motion is None and checking_stance
            if feedback is not None and feedback.done() and not waiting_to_start:
                arm = feedback.result()
                feedback = None
                if arm is None and auto is not None and motion is None:
                    auto.candidate = auto.direction = None
                    patrol_log.info("站立或零速度暂未确认，保持停车并继续复查")
                if arm_task is not None and now >= next_report:
                    elapsed = time.perf_counter() - arm_started
                    if elapsed >= 1:
                        op = arm.hardware_operation
                        phase = op.phase if op else "无操作记录"
                        print(f"机械臂{arm_action}等待 SDK 返回 {elapsed:.1f} 秒，最近操作状态 {phase}。", flush=True)
                        next_report = now + 1
            if arm_task is not None:
                wait([arm_task], timeout=0.04)
            showing = preview and (live_out is not None or depth is not None)
            key = read_key(showing, 0.01) if forward or auto is not None or (auto_enabled and motion is not None) else read_key(showing)
            if auto_enabled:
                last_poll = time.monotonic()
            if key in (*DIRECTIONS, " ", "g", "l", "\x1b"):
                patrol_log.info("按键 %r", key)
            # 读键期间复位可能刚好结束，处理当前按键前再核实，不能缓存方向指令。
            if arm_task is not None and arm_task.done():
                result = arm_task.result()
                arm_task = None
                check_standing()
                print(f"机械臂{arm_action}返回，耗时 {time.perf_counter()-arm_started:.2f} 秒。")
                if arm_action == "复位":
                    actual = result
                elif result is not None:
                    actual = arm_adjust.measured(result)
                    if actual is not None:
                        print("微调反馈", actual)
                if actual is not None:
                    try:
                        arm_adjust.check_offset(actual, home)
                    except RuntimeError as error:
                        print(error)
                        actual = None
                if actual is None:
                    adjusting = False
                    print("机械臂缺少可用于微调的角度。行走前请目视确认机械臂已静止且有足够离地间隙。")
            if arm_task is not None and key in (" ", "l", "\x1b"):
                raise RuntimeError("已请求取消机械臂动作，结束巡检，不自动趴下")
            if arm_task is not None and (key in DIRECTIONS or key in ("+", "-", "f")):
                print(f"机械臂{arm_action}仍在进行，本次按键未执行。结束后请重新按键。")
                key = None
            if pending_direction is not None:
                if key in (" ", "l", "\x1b"):
                    pending_direction = None
                    checking_stance = False
                    print("运动检查已取消。")
                elif time.monotonic() >= stance_deadline:
                    pending_direction = None
                    checking_stance = False
                    print("站立复查超时，未行走。")
                elif checking_stance and feedback.done():
                    arm = feedback.result()
                    feedback = None
                    checking_stance = False
                    motion = start_move(pending_direction, arm)
                    pending_direction = None
                elif feedback is None:
                    feedback = drive_pool.submit(check_standing)
                    checking_stance = True
                if key != "l":
                    key = None
            if auto is not None and motion is None and key:
                if key in (" ", "l", "\x1b"):
                    auto = None
                    print("自动调整已取消。")
                if key != "l":
                    key = None
            if forward and motion is None and auto_enabled and key not in (" ", "l", "\x1b"):
                key = None
            if forward and motion is None and key:
                forward = False
                print("前进检查已取消，未行走。")
                if key != "l":
                    key = None
            if motion is not None:
                if auto_enabled and key == " ":
                    # 手动停车优先于近障续走，即使两者在同一轮到达。
                    near_stop = forward = False
                    auto = None
                    stop_forward.set()
                    print("\n收到空格，正在停车并复查站立状态。", flush=True)
                    key = None
                if key in (" ", "l", "\x1b"):
                    raise RuntimeError("已请求取消运动，结束巡检，不自动趴下")
                if key in DIRECTIONS:
                    last_arrow = now
                if motion.done():
                    sent = motion.result()
                    motion = None
                    valid_until = 0
                    retry_forward = auto_enabled and forward and not sent
                    manual_near = near_stop
                    near_stop = False
                    forward = False
                    last_arrow = time.monotonic()
                    # 连续运动的工作线程已确认归零及新站立反馈。
                    if not auto_enabled:
                        check_standing()
                    checking_stance = False
                    if auto is not None:
                        if not sent or (stop_forward.is_set() and not auto.clear_during_turn):
                            auto = Avoidance()
                            auto.retrying = True
                            print("\n转向中止，已站稳，继续复查。")
                        else:
                            auto.stopped()
                            print("\n转向后已站稳，重新测距。")
                    elif retry_forward:
                        auto = Avoidance()
                        auto.retrying = True
                        print("\n前进未启动，保持站立并继续复查。")
                    elif manual_near and auto_enabled:
                        auto = Avoidance()
                        print("\n避障停车，已确认站立，重新测距。")
                    elif manual_near:
                        print("\n近障停车，已确认保持站立。请观察周围，重新按 ← → 转向或 ↓ 后退。")
                    else:
                        print("\n动作完成，已复查站立反馈。")
                # 不排队执行运动期间收到的方向、拍照或机械臂指令。
                key = None
            if key in DIRECTIONS:
                repeat = now - last_arrow < 0.3
                last_arrow = now
                if repeat:
                    continue
                adjusting = False
                joint = None
                if key == "up":
                    if depth is None:
                        depth = live_obstacle.DepthMonitor()
                    forward = True
                    depth_warning = False
                    checking_stance = False
                    stance_deadline = float("inf") if auto_enabled else time.monotonic() + STANCE_TIMEOUT
                    print("\n正在复查站立状态，空格取消，l 取消并请求趴下。")
                elif auto_enabled or (feedback is not None and not feedback.done()):
                    pending_direction = key
                    checking_stance = False
                    stance_deadline = float("inf") if auto_enabled else time.monotonic() + STANCE_TIMEOUT
                    print("正在复查站立状态，空格取消。")
                else:
                    motion = start_move(key)
                key = None
            if key == "g":
                if arm_task is not None:
                    print("机械臂动作中，请在动作完成后再按 g。")
                elif LEGACY:
                    print("旧协议停车会释放控制权，不支持自动调整。")
                else:
                    auto_enabled = not auto_enabled
                    print("已开启连续运动。点按方向键持续行走或转向，松键不停，t 无效。空格停车保持站立。"
                          "↑ 前进时，中央实测 ≤ 0.50 米才停车复查，避障后循环前进，空格结束。测距中断不会停车，请人工观察并确认侧后方畅通。"
                          if auto_enabled else f"已恢复定时运动，时长 {DURATIONS[duration_index]} 秒。")
                continue
            if key in ("v", "t"):
                joint = None
                if key == "v":
                    speed_index = (speed_index + 1) % len(SPEEDS)
                elif not auto_enabled:
                    duration_index = (duration_index + 1) % len(DURATIONS)
                length = "持续运动，t 无效，空格停车" if auto_enabled else f"时长 {DURATIONS[duration_index]} s"
                print(f"\n前后速度 {SPEEDS[speed_index]:.2f} m/s，转速 0.15 rad/s，{length}")
                continue
            if depth is not None and key in ("d", "q", "\x1b"):
                stop_depth()
                joint = None
                print("\n近障测距已关闭，继续保持站立。")
                if key == "d":
                    continue
            if live_out is not None and key in ("3", "q", "\x1b"):
                if pending is not None:
                    pending.cancel()
                live_out = pending = previous = joint = None
                if preview:
                    close_preview(WINDOW)
                print("实时识别已关闭，继续保持站立。按 2 拍照，3 重新开启，l 直接趴下（不收臂）。")
                continue
            if key == "l":
                print("收到 l，复查机器狗状态后请求趴下。", flush=True)
                if feedback is not None:
                    feedback.result()
                return "l"
            if key == "f":
                adjusting = False
                joint = None
                arm_action = "复位"
                arm_started = time.perf_counter()
                arm_task = drive_pool.submit(reset_arm)
                continue
            if key == "p":
                joint = None
                arm_adjust.show_angles(client, control)
            if photo is not None:
                if photo.done():
                    try:
                        print("拍照完成。" if photo.result() else "部分相机检查失败。")
                    except (CameraClientError, OSError, ValueError, cv2.error) as error:
                        print(f"拍照失败，{error}")
                    photo = None
                elif key and key != "p":
                    print("正在拍照，请稍后再试。按 l 可趴下。")
                if not forward:
                    continue

            if key == "a":
                adjusting = not adjusting
                joint = None
                print(arm_adjust.HELP if adjusting else "已退出机械臂调整。")
            elif adjusting and key in arm_adjust.JOINTS:
                joint = arm_adjust.JOINTS[key]
                print(joint, "按 + 或 - 执行一步。")
            elif joint and key in ("+", "-"):
                delta = 2 if key == "+" else -2
                arm_action = "微调"
                arm_started = time.perf_counter()
                status = check_standing()
                arm_task = drive_pool.submit(arm_adjust.jog, client, control, joint, delta, status, actual, home)
                joint = None
            elif key:
                joint = None

            # 单线程串行使用相机。拍照时暂停实时取帧，完成后自动恢复。
            if key == "d":
                depth = live_obstacle.DepthMonitor()
                print(f"三方向预览已开启，前进近障停车阈值 {live_obstacle.LIMIT:.2f} m。按 d 关闭预览。")
            new_depth = False
            if depth is not None and photo is None:
                try:
                    if key == "2":
                        stop_depth()
                        depth = live_obstacle.DepthMonitor()
                        print("\n拍照期间暂停测距，原读数失效。")
                    elif depth_pending is None and time.monotonic() >= next_depth:
                        request_depth()
                    if depth_pending is not None and depth_pending.done():
                        request, depth_pending = depth_pending, None
                        result = request.result()
                        # 请求在切换 g 前后都可能返回，按实际结果处理。
                        frame, prepared = (result[0], result[1:]) if isinstance(result, tuple) else (result, None)
                        budget = DEPTH_MAX_AGE
                        if not LEGACY:
                            budget = min(budget, frame.max_age_s) - frame.age_s
                        # 过期帧不参与去重，避免旧协议把下一帧相同的近障读数丢掉。
                        if time.monotonic() < depth_started + budget:
                            status = depth.display(frame, preview, guidance=True, automatic=auto_enabled, prepared=prepared)
                            if status is not None:
                                valid_until = depth_started + budget
                                center_status = status
                                new_depth = True
                        else:
                            raise ExpiredFrame(f"取帧耗时 {time.monotonic()-depth_started:.3f}s，允许耗时 {budget:.3f}s")
                except ExpiredFrame as error:
                    patrol_log.info("丢弃旧帧：%s", error)
                    # 丢弃旧帧，继续取帧，不中断运动或退出避障复查。
                    valid_until = 0
                except (CameraClientError, OSError, ValueError, cv2.error) as error:
                    valid_until = 0
                    if auto is not None and motion is None:
                        next_depth = time.monotonic() + 0.1
                        patrol_log.info("测距失效，保持站立并重试：%s", error)
                    elif forward or auto is not None:
                        next_depth = time.monotonic() + 0.1
                        print(f"\n测距失效：{error}。继续尝试取帧，当前无近障保护。")
                    else:
                        stop_depth()
                        print(f"\n近障测距中断，距离失效：{error}。按 d 重试，仍在保持站立。")

            # 转向建议只在近障停车后使用，不提前拦截前进。
            if forward:
                current = time.monotonic()
                if current < valid_until and center_status == "NEAR":
                    if motion is not None:
                        if LEGACY:
                            raise RuntimeError("前进中止：发现近障，旧协议需释放控制权停车并结束巡检")
                        if not stop_forward.is_set():
                            near_stop = True
                            stop_forward.set()
                            print("\n前方有障碍，正在停止前进并复查站立状态。", flush=True)
                        continue
                    forward = False
                    if auto_enabled:
                        checking_stance = False
                        auto = Avoidance()
                        print("\n前方有障碍，保持站立并复测转向空间。")
                    else:
                        print("\n发现近障，未前进。")
                    continue
                unavailable = current >= valid_until or center_status == "UNKNOWN"
                if unavailable and not depth_warning:
                    print("\n无有效中央测距，前进不受近障保护，请人工观察。", flush=True)
                depth_warning = unavailable
                if motion is None:
                    if current >= stance_deadline:
                        forward = False
                        print("\n站立复查超时，未前进。请重新按 ↑。")
                    elif checking_stance:
                        if feedback.done():
                            arm = feedback.result()
                            feedback = None
                            motion = start_move("up", arm)
                            forward = motion is not None
                            if auto_enabled and not forward:
                                checking_stance = False
                                auto = Avoidance()
                                auto.retrying = True
                    elif feedback is None:
                        feedback = drive_pool.submit(check_standing)
                        checking_stance = True
            if auto is not None:
                try:
                    if motion is not None:
                        # 运动中仅处理新帧中的明确风险，缺测不撤销已发出的动作。
                        if not new_depth or stop_forward.is_set():
                            continue
                        if auto.direction in depth.blocked_turns or (not auto.scanning and depth.direction not in (None, auto.direction, "up")):
                            raise ValueError("侧方近障或转向建议反转")
                        elif (not auto.scanning and not auto.clear_at_start
                              and depth.center_distance is not None and depth.center_distance > live_obstacle.LIMIT):
                            patrol_log.info("中央实测 %.3fm，提前结束转向并复测", depth.center_distance)
                            auto.clear_during_turn = True
                            stop_forward.set()
                        continue
                    # 停稳后持续复查。旧帧和缺测不能用于凑齐两帧，也不结束避障。
                    now = time.monotonic()
                    if now >= auto.next_report:
                        print(f"\n已请求停车，持续复查中（已等待 {now-auto.after:.1f} 秒），空格取消。", flush=True)
                        auto.next_report = now + 5
                    missing = new_depth and depth.center_distance is None
                    # 连续请求可沿用上一帧的候选方向，过期帧本身不能启动动作。
                    if now >= auto.valid_until:
                        auto.direction = None
                        checking_stance = False
                    continuous = (not auto.scanning and depth_started < auto.valid_until
                                  and (depth_pending is not None or new_depth))
                    if auto.candidate is not None and (missing or not valid_until
                                                       or (now >= auto.valid_until and not continuous)):
                        patrol_log.info("复查读数失效，重新确认方向 上次候选=%s", auto.candidate)
                        auto.candidate = auto.direction = None
                        checking_stance = False
                    if new_depth and not missing and now < valid_until:
                        auto.observe_depth(depth.direction, depth.center_distance, depth.blocked_turns,
                                           depth_started - frame.age_s, valid_until)
                        patrol_log.info("停稳后 %.3fs 第%d段后复查 候选=%s 已确认=%s",
                                        now-auto.after, auto.turns, auto.candidate, auto.direction)
                    if auto.direction is not None:
                        if not checking_stance and feedback is None:
                            feedback = drive_pool.submit(check_standing, stationary=True)
                            checking_stance = True
                        elif checking_stance and feedback.done():
                            status = feedback.result()
                            feedback = None
                            if status is None:
                                checking_stance = False
                                auto.candidate = auto.direction = None
                                patrol_log.info("启动前暂未确认站立或零速度，继续复查")
                                continue
                            orientation = getattr(status.dog.feedback, "orientation_deg", None)
                            motion = start_move(auto.direction, status.arm, orientation.yaw if orientation else None)
                            if motion is None:
                                raise ValueError("自动动作未提交")
                            elif auto.direction == "up":
                                # 续走复用前进监控，下一次近障从停稳复查重新开始。
                                forward = True
                                auto = None
                except ValueError as error:
                    if motion is not None:
                        auto.clear_during_turn = False
                        stop_forward.set()
                    else:
                        auto.stopped()
                        if not auto.scanning:
                            auto.turn = None
                        auto.retrying = True
                        checking_stance = False
                    print(f"\n避障暂停：{error}，停稳后继续复查，空格取消。")
                continue
            try:
                if key == "2":
                    check_standing()
                    photo = pool.submit(check_cameras, camera, photo_dir(), stop)
                    pending = None
                    print("正在三路拍照识别…")
                    continue
                if key == "3":
                    live_out = photo_dir()
                    previous = last_status = None
                    last_saved.clear()
                    next_frame = 0
                    if preview:
                        cv2.namedWindow(WINDOW)
                    print("实时识别已开启，按 3 关闭，q/Esc 关闭两路预览，机器狗继续站立。")
                if live_out is None:
                    continue
                # 前进检查和行走期间，串行相机通道留给深度帧。
                if forward or pending_direction or (auto_enabled and motion is not None):
                    continue
                if pending is None and now >= next_frame:
                    pending = pool.submit(read_frame, camera, "arm", 10 if previous is None else 3)
                    next_frame = now + 0.1
                if pending is not None and pending.done():
                    frame = pending.result()
                    pending = None
                    if previous is None or updated(previous, frame):
                        last_status = display(frame, last_status, last_saved, live_out, preview)
                        previous = frame
            except (CameraClientError, OSError, ValueError, cv2.error) as error:
                print(f"采集中断，{error}。仍在保持站立。")
                if preview and live_out is not None:
                    close_preview(WINDOW)
                live_out = pending = None
    finally:
        stop_forward.set()
        stop.set()
        try:
            task = motion or arm_task
            if task is not None and not task.cancel() and not task.done():
                if LEGACY:
                    # 覆盖工作线程已启动、SDK 尚未登记动作的短暂窗口。
                    while not task.done():
                        client.cancel()
                        time.sleep(0.01)
                else:
                    with cleanup_attempt("停车释放"):
                        control.stop_and_release()
        finally:
            drive_pool.shutdown(wait=True)


def photo_dir():
    out = Path("live_results") / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    print(out, flush=True)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot", required=True)
    parser.add_argument("--save-home", action="store_true")
    args = parser.parse_args()
    if not args.robot or Path(args.robot).name != args.robot:
        parser.error("机器狗编号无效")
    path = Path.home() / ".config/lite3" / f"arm-home-{args.robot}.json"
    if not sys.stdin.isatty():
        raise RuntimeError("请在交互终端运行，以便按 l 趴下")
    camera = CameraClient(URL)
    # 线程池在控制会话外关闭，按 l 时无需等待正在进行的相机请求。
    with ThreadPoolExecutor(max_workers=1) as pool, ManagedClient(
            URL, owner=OWNER, heartbeat_interval=HEARTBEAT_INTERVAL, startup_hook=None) as client:
        # 急停生效时不提示确认、不创建结果目录。确认后 hold 仍会复查。
        if show_status(client).estop:
            sys.exit("急停已生效，未请求起立。请先现场核实原因，按实验室流程复位后用 1 复查。")
        if args.save_home:
            checked_feedback(client)
            angles = arm_adjust.read_idle(client)
            print(args.robot, "当前实测角度", angles)
            if input("确认大臂竖起、小臂向前，起落全程有足够间隙，输入 SAVE 保存或覆盖高位：").strip() == "SAVE":
                checked_feedback(client)
                current = arm_adjust.read_idle(client)
                if any(abs(current[j] - angles[j]) > 1 for j in angles):
                    sys.exit("确认期间角度变化超过 1°，未保存。请检查机械臂是否稳定。")
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(angles) + "\n")
                print("已保存", path)
            return
        if not path.exists():
            sys.exit("未标定机械臂高位。请在目标姿态下用主菜单 m 保存。")
        home = arm_adjust.validate_pose(json.loads(path.read_text()))
        print(args.robot, "高位基准", home)
        print("站稳后核对机械臂高位，必要时尝试复位，按 f 可重试。")
        print("方向键会触发真实运动。手动前进不等待测距，仅检测到中央近障时请求停车。缺测、过期或断流期间可能撞上障碍。静止时按 l 请求趴下，不收臂。请确认地面平整、周围 1 米无人无障碍、手边可急停。")
        if input("仅在目视确认机械臂静止、处于高位且起落和复位路径畅通后，输入 yes 站立：").strip() != "yes":
            print("已取消")
            return
        checked_feedback(client)
        try:
            arm_adjust.read_idle(client, home)
        except (arm_adjust.ArmUnavailable, arm_adjust.DevClientError, OSError) as error:
            print(f"起立前机械臂采样异常：{error}。站稳后仍会尝试复位。")
        preview = bool(os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY"))
        fd = sys.stdin.fileno()
        saved = termios.tcgetattr(fd)
        try:
            tty.setcbreak(fd)
            with session_log(args.robot):
                hold(client, lambda control: watch(client, control, pool, camera, preview, home))
        finally:
            termios.tcsetattr(fd, termios.TCSAFLUSH, saved)
            if preview:
                cv2.destroyAllWindows()
        try:
            after = arm_adjust.read_idle(client)
            print("趴下后角度", after)
            arm_adjust.check_offset(after, home)
        except (RuntimeError, ValueError, OSError) as error:
            print(f"机器狗已趴下，机械臂检查异常：{error}")


def run():
    try:
        main()
    except (Exception, KeyboardInterrupt) as error:
        sys.exit(f"会话中断（{error or 'Ctrl+C'}），请现场核实姿态和控制权，必要时急停。")


if __name__ == "__main__":
    run()
