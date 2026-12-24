#!/usr/bin/env python3
"""只读 D435i 深度流，预览左、中、右距离和避障建议。"""
import argparse
import time

import cv2
import numpy as np
from lite3.sdk import CAMERA_PROTOCOL_VERSION, CameraClientError

from live_gauge import CameraClient, read_frame, updated


LIMIT = 0.5  # 米，站立巡检的前进联动也使用此阈值
LOOKAHEAD = 1.0  # 米，仅用于方向建议
WINDOW = "Lite3 D435i | q: quit"
LABELS = {"NEAR": "发现近障", "CLEAR": "未检出近障", "UNKNOWN": "深度不足"}


def detect(meters):
    w = meters.shape[1]
    return detect_region(meters, w//4, 3*w//4, 20)[0]


def detect_region(meters, start, end, cols):
    h = meters.shape[0]
    roi = meters[h//10:9*h//10, start:end]
    valid = (roi > 0).astype(np.float32)
    coverage = cv2.resize(valid, (cols, 24), interpolation=cv2.INTER_AREA)
    means = cv2.resize(roi, (cols, 24), interpolation=cv2.INTER_AREA) / np.maximum(coverage, 1e-6)

    # 地面通常越往下越近。要求连续 4 行、2 列深度相近，过滤地面和孤立噪点。
    patches = np.lib.stride_tricks.sliding_window_view(means, (4, 2))
    good = np.lib.stride_tricks.sliding_window_view(coverage >= 0.7, (4, 2))
    candidates = good.all(axis=(2, 3)) & (patches.max(axis=(2, 3)) <= 1.09 * patches.min(axis=(2, 3)))
    candidates &= patches[:, :, -1].mean(axis=2) >= 0.96 * patches[:, :, 0].mean(axis=2)
    # 上方 18 行评估有效率。中区局部缺测仅影响方向建议，侧区仍保留缺测判定。
    gaps = (~good[:-6]).all(axis=(2, 3))
    has_gap = gaps.any()
    unknown = coverage[:-6].mean() < 0.8 or (cols != 20 and has_gap)
    if cols == 20 and has_gap:
        # 保留缺测块内真实近距点的保护，不能把稀疏的近障读数当作空地。
        gap_cells = np.zeros_like(coverage)
        for row, col in np.argwhere(gaps):
            gap_cells[row:row+4, col:col+2] = 1
        mask = cv2.resize(gap_cells, roi.shape[::-1], interpolation=cv2.INTER_AREA)
        near = (mask > 0) & (roi > 0) & (roi <= LIMIT)
        if near.any():
            y, x = np.unravel_index(np.where(near, roi, np.inf).argmin(), roi.shape)
            point = (int(start + x), int(h//10 + y))
            return ("NEAR", float(roi[y, x]), point), has_gap
    if not candidates.any():
        return (("UNKNOWN" if unknown else "CLEAR"), None, None), has_gap
    depths = np.where(candidates, patches.mean(axis=(2, 3)), np.inf)
    y, x = np.unravel_index(depths.argmin(), depths.shape)
    distance = float(depths[y, x])
    point = (int(start + (x+1)*roi.shape[1]/cols), int(h//10 + (y+2)*roi.shape[0]/24))
    if distance <= LIMIT:
        return ("NEAR", distance, point), has_gap
    return (("UNKNOWN", None, None) if unknown else ("CLEAR", distance, point)), has_gap


def depth_colors(meters):
    # 直接在深度坐标系内绘制。黑色表示无测量，暖色近、冷色远。
    image = cv2.applyColorMap(255 - np.clip(meters * 100, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    image[meters == 0] = 0
    return image


def preview(meters, status, distance, point):
    h, w = meters.shape
    image = depth_colors(meters)
    color = {"NEAR": (30, 40, 255), "CLEAR": (70, 240, 90), "UNKNOWN": (0, 220, 255)}[status]
    cv2.rectangle(image, (w//4, 7*h//10), (3*w//4-1, 9*h//10-1), (150, 150, 150), 2)
    cv2.rectangle(image, (w//4, h//10), (3*w//4-1, 7*h//10-1), (255, 255, 255), 2)
    if point is not None:
        cv2.drawMarker(image, point, (0, 0, 0), markerSize=24, thickness=5)
        cv2.drawMarker(image, point, (255, 255, 255), markerSize=24, thickness=2)
    label = "--" if distance is None else f"{distance:.2f} m"
    cv2.rectangle(image, (0, 0), (w-1, 38), (24, 24, 24), -1)
    cv2.putText(image, f"{status}   Z: {label}   Limit: {LIMIT:.2f} m", (10, 27),
                cv2.FONT_HERSHEY_SIMPLEX, 0.68, color, 2, cv2.LINE_AA)
    return image


def thin_objects(meters):
    # 细腿两侧能看到更远的背景。直接在原始像素上找，避免网格均值抹掉细杆。
    h, w = meters.shape
    roi = meters[h//10:9*h//10]
    radius = w // 20
    kernel = np.ones((1, radius + 1), np.uint8)
    left = cv2.dilate(roi, kernel, anchor=(radius, 0))
    right = cv2.dilate(roi, kernel, anchor=(0, 0))
    mask = ((roi > 0) & (np.minimum(left, right) - roi >= 0.12)).astype(np.uint8)
    # 补短缺口，允许倾斜的椅腿。距离只取原始有效像素。
    joined = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 3), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(joined)
    for index, (x, y, width, height, area) in enumerate(stats[1:], 1):
        if height < h // 10 or height < 2 * width or area < 2 * height:
            continue
        box = np.s_[y:y+height, x:x+width]
        rows, cols = np.nonzero((labels[box] == index) & (mask[box] > 0))
        z = roi[y+rows, x+cols]
        distance = float(np.median(z))
        if np.percentile(abs(z - distance), 75) > 0.08:
            continue
        mid = len(rows) // 2
        yield distance, (int(x + cols[mid]), int(h//10 + y + rows[mid]))


def scan(meters):
    """返回三区测距和方向建议，巡检只使用中区状态判定近障。"""
    regions, action, _ = scan_with_edges(meters)
    return regions, action


def scan_with_edges(meters):
    h, w = meters.shape
    edges = (0, w//4, 3*w//4, w)
    results = [detect_region(meters, a, b, cols)
               for a, b, cols in zip(edges, edges[1:], (10, 20, 10))]
    regions = [region for region, _ in results]
    _, center_gap = results[1]
    thin = list(thin_objects(meters))
    for distance, point in thin:
        i = 0 if point[0] < edges[1] else 2 if point[0] >= edges[2] else 1
        status, old, _ = regions[i]
        if old is not None and old <= distance:
            continue
        if distance <= LIMIT or status != "UNKNOWN":
            regions[i] = ("NEAR" if distance <= LIMIT else "CLEAR", distance, point)

    status, center, _ = regions[1]
    if status == "UNKNOWN":
        return regions, "STOP", None
    if not center_gap and (center is None or center > LOOKAHEAD):
        return regions, "FORWARD", None

    # 空旷侧可能没有竖直表面。用上方视带的低分位深度估计视距，零值也计入。
    for i in (0, 2):
        if regions[i] == ("CLEAR", None, None):
            band = meters[h//10:h//5, edges[i]:edges[i+1]]
            sight = float(np.percentile(band, 20))
            if sight > LOOKAHEAD:
                regions[i] = ("CLEAR", sight, None)
    left, right = regions[0][1] or 0, regions[2][1] or 0
    outer = None
    if center is not None and center <= LOOKAHEAD and max(left, right) <= LOOKAHEAD:
        # 保留实测点，避免把上方视带估算值用于自动转向。
        def outer_sight(a, b, cols):
            (state, distance, point), _ = detect_region(meters, a, b, cols)
            if state == "UNKNOWN":
                return 0, None
            if distance is not None:
                return distance, point
            return float(np.percentile(meters[h//10:h//5, a:b], 20)), None

        # 不能通过缩小窗口绕过已检出的细杆。
        pole_left = min(((z, p) for z, p in thin if p[0] < edges[1] and z <= LOOKAHEAD), default=None)
        pole_right = min(((z, p) for z, p in thin if p[0] >= edges[2] and z <= LOOKAHEAD), default=None)
        for parts in (3, 2, 1):
            width = parts*w//16
            outer = (pole_left or outer_sight(0, width, parts*3),
                     pole_right or outer_sight(w-width, w, parts*3))
            left, right = outer[0][0], outer[1][0]
            if max(left, right) > LOOKAHEAD:
                break
    if max(left, right) <= LOOKAHEAD:
        return regions, "STOP", outer
    return regions, "TURN LEFT" if left >= right else "TURN RIGHT", outer


def auto_direction(regions, action, outer=None):
    """外侧实测点可补充目标侧缺测，目标侧近障禁止向该侧转动。"""
    left, center, right = regions
    if center[0] == "UNKNOWN":
        return None
    if action == "FORWARD":
        if (left[0] == right[0] == "CLEAR" and center[0] == "CLEAR"
                and center[1] is not None and center[1] > LOOKAHEAD):
            return "up"
    elif action in ("TURN LEFT", "TURN RIGHT") and center[1] is not None and center[1] <= LOOKAHEAD:
        direction, side, other = ("left", left, right) if action == "TURN LEFT" else ("right", right, left)
        if side[0] == "NEAR" or other[0] == "UNKNOWN":
            return None
        if outer is not None:
            distance, point = outer[0 if direction == "left" else 1]
        else:
            _, distance, point = side
        if point is not None and distance > LOOKAHEAD:
            return direction
    return None


def guidance_preview(meters, regions, action, automatic=False, outer=None):
    h, w = meters.shape
    image = depth_colors(meters)
    scale = max(1, 640 / w)
    if scale > 1:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
        h, w = image.shape[:2]
    edges = (0, w//4, 3*w//4, w)
    ink = (29, 23, 19)
    white = (245, 245, 245)
    mint = (169, 237, 104)
    amber = (50, 198, 255)
    red = (94, 100, 255)
    canvas = cv2.copyMakeBorder(image, 76, 66, 0, 0, cv2.BORDER_CONSTANT, value=ink)

    def title(text, x, y, scale, color, weight=1):
        size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, weight)[0]
        cv2.putText(canvas, text, (int(x - size[0]/2), y), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, color, weight, cv2.LINE_AA)

    for i, (status, distance, point) in enumerate(regions):
        a, b = edges[i:i+2]
        mid = (a+b)//2
        color = mint
        if status == "NEAR":
            color = red
        elif status == "UNKNOWN" or (distance is not None and distance <= LOOKAHEAD):
            color = amber
        title(("LEFT", "CENTER", "RIGHT")[i], mid, 23, .48, white)
        label = "UNKNOWN" if status == "UNKNOWN" else "--" if distance is None else f"{distance:.2f} m"
        if point is None and distance is not None:
            label = f"~{distance:.2f} m"
        title(label, mid, 57, .72, color, 2)
        cv2.line(canvas, (a+3, 72), (b-4, 72), color, 3)
        if i:
            cv2.line(canvas, (a, 76), (a, h+75), white, 1)
        if point is not None:
            pos = (round(point[0]*scale), round(point[1]*scale)+76)
            for c, thickness in ((ink, 5), (white, 2)):
                cv2.circle(canvas, pos, 11, c, thickness, cv2.LINE_AA)
                cv2.drawMarker(canvas, pos, c, markerSize=9, thickness=thickness)

    y = h + 109
    color = red if action == "STOP" else mint if action == "FORWARD" else amber
    if action == "STOP":
        cv2.rectangle(canvas, (21, y-11), (43, y+11), color, -1)
    else:
        dx, dy = {"TURN LEFT": (-15, 0), "TURN RIGHT": (15, 0), "FORWARD": (0, -15)}[action]
        cv2.arrowedLine(canvas, (32-dx, y-dy), (32+dx, y+dy), color, 3, cv2.LINE_AA, tipLength=.4)
    cv2.putText(canvas, action, (64, y+9), cv2.FONT_HERSHEY_SIMPLEX, .82, color, 2, cv2.LINE_AA)
    if outer is not None:
        left, right = (("--" if not z else ("~" if point is None else "") + f"{z:.2f}m")
                       for z, point in outer)
        title(f"EDGE  L {left}  R {right}", w//2+24, y+5, .48, white)
    if action.startswith("TURN") and auto_direction(regions, action, outer) is None:
        automatic = False
    title("AUTO ON" if automatic else "ADVICE ONLY", w-80, y+5, .5, white)
    return canvas


def center_coverage_label(meters):
    h, w = meters.shape
    coverage = (meters[h//10:7*h//10, w//4:3*w//4] > 0).mean()
    return f"（中央有效 {coverage:.1%}，低于 80%）"


def depth_meters(frame):
    depth = frame.depth
    if depth is None:
        raise ValueError("缺少原始深度数据")
    raw = np.frombuffer(depth.data, "<u2").reshape(depth.height, depth.width)
    return raw.astype(np.float32) * depth.scale


def read_guidance(camera, timeout):
    frame = read_frame(camera, "depth", timeout)
    meters = depth_meters(frame)
    return frame, meters, scan_with_edges(meters)


class DepthMonitor:
    """独立预览和站立巡检共用深度帧校验与显示。"""

    def __init__(self):
        self.previous = None
        self.direction = None
        self.center_distance = None
        self.blocked_turns = set()
        self.last_update = time.monotonic()

    def display(self, frame, show, *, guidance=False, automatic=False, prepared=None):
        depth = frame.depth
        if depth is None:
            raise ValueError("缺少原始深度数据")
        fresh = self.previous is None or updated(self.previous, frame)
        if CAMERA_PROTOCOL_VERSION == "2" and self.previous is not None:
            fresh = depth.data != self.previous.depth.data
        if not fresh:
            if time.monotonic() - self.last_update >= 1:
                raise ValueError("深度帧连续 1 秒未更新")
            return
        self.previous = frame
        self.last_update = time.monotonic()
        meters = depth_meters(frame) if prepared is None else prepared[0]
        if guidance:
            regions, action, outer = scan_with_edges(meters) if prepared is None else prepared[1]
            self.direction = auto_direction(regions, action, outer)
            self.center_distance = regions[1][1]
            self.blocked_turns = {name for name, region in zip(("left", "right"), regions[::2])
                                  if region[0] == "NEAR"}
            labels = [f"{name} " + (LABELS[state] if z is None else ("约" if point is None else "") + f"{z:.2f} m")
                      for name, (state, z, point) in zip("左中右", regions)]
            if regions[1][0] == "UNKNOWN":
                labels[1] += center_coverage_label(meters)
            advice = {"TURN LEFT": "左转", "TURN RIGHT": "右转", "STOP": "停车", "FORWARD": "直行"}
            mode = "近障自动调整已开启" if automatic else "只读"
            if action.startswith("TURN") and self.direction is None:
                mode = "仅供观察，未满足自动转向条件"
            elif automatic and action.startswith("TURN") and outer is not None:
                mode = "外侧实测，仅在近障停车后复查转向"
            print("\r" + " | ".join(labels) + f"  建议{advice[action]}（{mode}）          ", end="", flush=True)
            if show:
                cv2.imshow(WINDOW, guidance_preview(meters, regions, action, automatic, outer))
            return regions[1][0]
        status, distance, point = detect(meters)
        label = "无读数" if distance is None else f"{distance:.2f} m"
        if status == "UNKNOWN":
            label += center_coverage_label(meters)
        print(f"\r{LABELS[status]}  前方表面深度 {label}      ", end="", flush=True)
        if show:
            cv2.imshow(WINDOW, preview(meters, status, distance, point))
        return status


def run(camera, show):
    monitor = DepthMonitor()
    try:
        while True:
            tick = time.monotonic()
            frame = read_frame(camera, "depth", 10 if monitor.previous is None else 2)
            monitor.display(frame, show, guidance=True)
            if show and (cv2.waitKey(1) & 0xff) in (ord("q"), 27):
                break
            time.sleep(max(0, tick + 0.1 - time.monotonic()))
    except KeyboardInterrupt:
        pass
    except (CameraClientError, ValueError, cv2.error) as error:
        print(f"\n检测中断，距离失效：{error}")
        return False
    finally:
        print()
        if show:
            cv2.destroyAllWindows()
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:18080")
    parser.add_argument("--show", action="store_true", help="显示深度图和检测区域")
    args = parser.parse_args()
    print(f"三方向预览，不控制运动。近障 {LIMIT:.2f} m，方向建议 {LOOKAHEAD:.2f} m。预览按 q / Esc，终端按 Ctrl+C 退出。")
    if not run(CameraClient(args.url), args.show):
        raise SystemExit(1)
