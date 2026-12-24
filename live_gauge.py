#!/usr/bin/env python3
"""只读 Lite3 相机，测试单个静止仪表。按 q 结束，--show 打开标注预览。"""
import argparse
import csv
from datetime import datetime
import os
from pathlib import Path
import time

import cv2
import numpy as np
from lite3.sdk import CAMERA_PROTOCOL_VERSION, CameraClientError

if CAMERA_PROTOCOL_VERSION == "2":
    from lite3.sdk import CameraClient
else:
    from lite3.sdk._preview import CameraClient

from gauge_detector import annotate, detect_gauge

# OpenCV 导入时可能指定不存在的 Qt 字体目录，仅在此时回退到系统字体。
font_dir = os.environ.get("QT_QPA_FONTDIR")
if font_dir and not Path(font_dir).is_dir() and Path("/usr/share/fonts/truetype/dejavu").is_dir():
    os.environ["QT_QPA_FONTDIR"] = "/usr/share/fonts/truetype/dejavu"


def summarize(rows, elapsed):
    # 检出率的分母只包含新帧。无表盘的帧仍计入分母，以反映目标丢失。
    frames = [row for row in rows if row["status"] != "duplicate"]
    angles = [row["angle_deg"] for row in frames if row["angle_deg"] is not None]
    lines = [f"耗时 {elapsed:.2f} s，读取 {len(rows)} 次，重复帧 {len(rows)-len(frames)} 次",
             f"去重后 {len(frames)} 帧，处理速率 {len(frames)/elapsed:.2f} 帧/s"]
    if frames:
        n = len(frames)
        states = [r["status"] for r in frames]
        detected = n - states.count("no_gauge")
        reviews = sum(bool(r["needs_review"]) for r in frames)
        # 相邻状态变化包含目标丢失和重新发现，适合比较同一静止仪表的连续读数。
        changes = sum(a != b for a, b in zip(states, states[1:]))
        lines += [f"检出表盘 {detected}/{n} ({detected/n:.1%})，读到指针 {len(angles)}/{n} ({len(angles)/n:.1%})，待复核 {reviews}/{n}",
                  f"状态切换 {changes} 次（含丢失），各状态帧数 " +
                  " ".join(f"{s}={states.count(s)}" for s in sorted(set(states)))]
    if len(angles) >= 2:
        # 环形均值处理正右方向 359° / 0° 跨界。
        center = np.angle(np.mean(np.exp(1j * np.deg2rad(angles))), deg=True)
        delta = (np.array(angles) - center + 180) % 360 - 180
        # P95 衡量读数围绕本轮平均方向的抖动，无法反映相对真实角度的固定偏差。
        lines.append(f"相对平均方向的绝对偏差 P95 {np.percentile(abs(delta), 95):.2f}°")
    else:
        lines.append("有效角度不足，无法评估抖动")
    return "\n".join(lines)


class ExpiredFrame(ValueError):
    """相机已返回数据，但读数已失效。"""


def read_frame(camera, kind, timeout):
    frame = camera.get_frame(kind, timeout=timeout)
    # 帧龄由相机服务提供，表示发布后经过的时间，不包含完整的网络和显示延迟。
    if CAMERA_PROTOCOL_VERSION == "3" and frame.age_s >= frame.max_age_s:
        raise ExpiredFrame("相机帧已过期")
    return frame


def updated(previous, frame):
    if frame.source_id != previous.source_id:
        raise ValueError("相机来源改变")
    if CAMERA_PROTOCOL_VERSION == "2":
        # 旧版帧对象没有序号或帧龄，只能比较相邻 JPEG，静止画面可能被合并。
        return frame.image != previous.image
    if frame.sequence < previous.sequence:
        raise ValueError("帧序号回退")
    return frame.sequence != previous.sequence


def decode(frame):
    image = cv2.imdecode(np.frombuffer(frame.image, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("无法解码相机图像")
    return image


def check_cameras(camera, out, stop=None):
    lines = []
    success = True
    for kind in ("arm", "wide_angle", "depth"):
        if stop is not None and stop.is_set():
            return False
        try:
            # 首帧可能需要等待相机启动。间隔取两帧，检查同一来源的画面是否更新。
            first = read_frame(camera, kind, 10)
            if stop is None:
                time.sleep(0.4)
            elif stop.wait(0.4):
                return False
            frame = read_frame(camera, kind, 5)
            if stop is not None and stop.is_set():
                return False
            image = decode(frame)
            if not updated(first, frame):
                raise ValueError("未检测到画面更新")
            (out / f"{kind}.jpg").write_bytes(frame.image)
            info = f"{kind} {image.shape[1]}×{image.shape[0]}"
            if CAMERA_PROTOCOL_VERSION == "2":
                info += " JPEG 内容已变化"
            else:
                info += f" 帧序号 {first.sequence} → {frame.sequence}"
            if kind == "depth":
                depth = frame.depth
                # 深度为小端 16 位无符号整数。零表示无测量值，有效值乘 depth.scale 得到米。
                values = np.frombuffer(depth.data, dtype="<u2").reshape(depth.height, depth.width)
                if not cv2.imwrite(str(out / "depth_raw.png"), values):
                    raise OSError("深度图保存失败")
                info += f" 非零深度占比 {np.mean(values > 0):.1%}，比例 {depth.scale} m/单位"
                if not values.any():
                    raise ValueError("深度全为零")
            else:
                result = detect_gauge(image)
                info += " 识别结果 " + result["status"]
                if result["needs_review"]:
                    info += " 待复核"
        except (CameraClientError, ValueError, cv2.error) as error:
            info = f"{kind} 检查失败：{error}"
            success = False
        print(info, flush=True)
        lines.append(info)
    (out / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return success


def run(camera, kind, seconds, out, show):
    previous = None
    last_status = None
    rows = []
    start = time.monotonic()
    issue = ""
    with (out / "frames.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, ["time_s", "sequence", "age_s", "status", "needs_review", "zone",
                                    "angle_deg", "x", "y", "radius"])
        writer.writeheader()
        try:
            while time.monotonic() - start < seconds:
                tick = time.monotonic()
                frame = read_frame(camera, kind, 3 if rows else 10)
                row = dict(time_s=round(time.monotonic() - start, 3), status="duplicate")
                if CAMERA_PROTOCOL_VERSION == "3":
                    row.update(sequence=frame.sequence, age_s=frame.age_s)
                if previous is None or updated(previous, frame):
                    image = decode(frame)
                    result = detect_gauge(image)
                    row.update(result)
                    previous = frame
                    marked = annotate(image, result)
                    # 首帧和状态改变时保存标注图，每次读取的记录都写入 CSV。
                    if result["status"] != last_status:
                        print(row, flush=True)
                        if not cv2.imwrite(str(out / f"{len(rows):05}_{row['status']}.jpg"), marked):
                            raise OSError("标注图写入失败")
                        last_status = result["status"]
                    if show:
                        cv2.imshow("Lite3 gauge | q: quit", marked)
                rows.append(row)
                writer.writerow(row)
                if show and (cv2.waitKey(1) & 0xff) in (ord('q'), 27):
                    issue = "用户提前结束"
                    break
                # 每轮目标间隔为 0.1 秒，扣除取帧和识别耗时后再休眠。
                time.sleep(max(0, tick + 0.1 - time.monotonic()))
        except (CameraClientError, ValueError, cv2.error) as error:
            issue = f"采集中断：{error}"
        except KeyboardInterrupt:
            issue = "用户中断"
        finally:
            if show:
                cv2.destroyAllWindows()
    # 即使采集提前结束，也保留已有统计和中断原因。
    report = f"{camera.url}  {kind}\n" + summarize(rows, time.monotonic() - start)
    if CAMERA_PROTOCOL_VERSION == "2":
        report += "\n旧版 SDK 按 JPEG 内容去重，无法核实帧龄，帧序号与帧龄列留空。"
    if not issue and not any(row["status"] != "duplicate" for row in rows[1:]):
        issue = "未收到连续更新的帧"
    if issue:
        report += "\n" + issue
    print(report)
    (out / "summary.txt").write_text(report + "\n", encoding="utf-8")
    return not issue


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:18080")
    parser.add_argument("--camera", choices=["arm", "wide_angle"], default="arm")
    parser.add_argument("--seconds", type=int, default=60)
    parser.add_argument("--check", action="store_true", help="检查三路相机并保存快照")
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()
    if args.seconds <= 0:
        parser.error("时长须为正数")
    folder = Path("live_results") / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True)
    print(folder, flush=True)
    camera = CameraClient(args.url)
    ok = check_cameras(camera, folder) if args.check else run(camera, args.camera, args.seconds, folder, args.show)
    if not ok:
        raise SystemExit(1)
