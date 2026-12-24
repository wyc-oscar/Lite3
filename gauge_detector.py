#!/usr/bin/env python3
"""识别正放的黄、绿、红三色指针表。角度从图像正右方起顺时针计。
用法：python3 gauge_detector.py dataset54 --out gauge_results
"""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np


STATUS = {"green": "normal", "yellow": "low", "red": "high"}
COLORS = {"normal": (65, 190, 30), "low": (0, 190, 245),
          "high": (58, 55, 235), "unknown": (0, 170, 255),
          "no_gauge": (190, 190, 190)}


def sample_rays(image, circle, distances, offsets=0):
    """沿 360 个方向采样，距离和垂直偏移量均以半径为单位。"""
    x, y, r = circle
    # 图像坐标的纵轴向下，因此从正右方起，角度随顺时针旋转而增大。
    angle = np.deg2rad(np.arange(360))[:, None, None]
    cos, sin = np.cos(angle), np.sin(angle)
    # 沿射线前进 distances，再沿垂直方向平移 offsets，同时计算多条平行采样线。
    u = x + r * (distances * cos - offsets * sin)
    v = y + r * (distances * sin + offsets * cos)
    # OpenCV remap 接收二维坐标图，将方向和偏移合并。
    shape = (-1, len(distances))
    return cv2.remap(image, u.reshape(shape).astype('f'), v.reshape(shape).astype('f'),
                     cv2.INTER_LINEAR)


def refine_circle(gray, circle):
    """沿候选圆寻找深色表框到浅色纸面的跃变，剔除离群点后重拟合。"""
    x, y, r = circle
    distances = np.arange(0.72, 1.32, 0.01)
    rays = sample_rays(gray, circle, distances).astype(float)
    # 比较相隔 5 个采样点的灰度，在每条射线上取由暗到亮最明显的位置。
    edges = rays[:, 5:] - rays[:, :-5]
    radius = r * distances[edges.argmax(axis=1) + 3]
    angle = np.deg2rad(np.arange(360))
    u, v = radius * np.cos(angle), radius * np.sin(angle)
    # 展开圆方程得到 2u·dx + 2v·dy + c = u² + v²，其中 dx、dy 是圆心修正量。
    matrix = np.column_stack((2*u, 2*v, np.ones(360)))
    # 至少 240 个方向要有足够强的边缘，避免只凭一小段圆弧认定表框。
    valid = edges.max(axis=1) > 30
    if valid.sum() < 240:
        return None
    for _ in range(3):
        dx, dy, c = np.linalg.lstsq(matrix[valid], radius[valid]**2, rcond=None)[0]
        fitted = np.sqrt(c + dx**2 + dy**2)
        # 每轮去掉距拟合圆周超过原半径 8% 的点，减小文字和杂边的影响。
        valid &= abs(np.hypot(u-dx, v-dy) - fitted) < 0.08 * r
        if valid.sum() < 240:
            return None
    return float(x+dx), float(y+dy), float(fitted)


def find_pointer(gray, circle):
    # 允许指针轴心略偏离表框中心。短尾和长针一起采样，区分正反方向。
    offsets = np.linspace(-0.1, 0.1, 15)[:, None]
    rays = sample_rays(gray, circle, np.linspace(-0.1, 0.71, 32), offsets)
    # 数组三个维度依次为方向、横向偏移、沿线采样点。黑色指针越明显，得分越高。
    contrast = np.median(rays) - rays.reshape(360, len(offsets), -1)
    score = contrast.mean(axis=2)
    angle, index = np.unravel_index(score.argmax(), score.shape)
    # 用最短角距离排除最佳方向附近的采样线，再与其他方向的最高分比较。
    other = abs((np.arange(360) - angle + 180) % 360 - 180) > 20
    # 拒绝短刻度、弱线条和方向不唯一的候选。
    if (np.mean(contrast[angle, index] > 20) < 0.75 or
            score[angle, index] - score[other].max() < 15):
        return None
    return int(angle)


def read_gauge(image, gray, circle):
    # 用表内底色抵消相机偏色。色带很淡，直接用 HSV 色相不稳定。
    base = sample_rays(image, circle, np.linspace(0.20, 0.54, 12)).mean(axis=(0, 1))
    band = sample_rays(image, circle, np.linspace(0.70, 0.85, 12)).mean(axis=1)

    def chroma(angle, width):
        b, g, r = band[(angle + np.arange(-width, width + 1)) % 360].mean(axis=0) - base
        return g - b, r - g

    # 在三段色带中部取宽弧。偏黄的浅绿色和黄色都可能 G>B，
    # 但黄色的 G-B 应明显更大，绿色仍须比红色通道亮。
    left_gb, left_rg = chroma(180, 22)
    top_gb, top_rg = chroma(270, 22)
    _, right_rg = chroma(0, 22)
    if not (left_gb > max(10, top_gb + 5, -2 * left_rg) and left_rg < 5
            and top_gb > 3 and top_rg < 0 and right_rg > 5):
        return None

    def zone_at(angle):
        # 指针附近仍取窄弧，保留边界分辨率。正放表盘的左右色区不能互换。
        gb, rg = chroma(angle, 7)
        angle %= 360
        if (angle >= 300 or angle <= 45) and rg > 3:
            return "red"
        if 135 <= angle <= 240 and gb > 10 and gb > -2 * rg:
            return "yellow"
        if 210 <= angle <= 330 and rg < 0 and gb > 0:
            return "green"
        return None

    angle = find_pointer(gray, circle)
    zone = zone_at(angle) if angle is not None else None
    # 正放样表下方约 45°–135° 无刻度。留 6° 余量，并检查相邻色区。
    needs_review = (zone is None or 39 <= angle <= 141 or
                    zone_at(angle - 6) != zone or zone_at(angle + 6) != zone)
    x, y, radius = circle
    return dict(status=STATUS.get(zone, "unknown"), needs_review=needs_review,
                zone=zone, angle_deg=angle, x=round(x, 1),
                y=round(y, 1), radius=round(radius, 1))


def detect_gauge(image):
    """输入 BGR 图像。只对当前正放的单表场景给出判断。"""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    # 半径搜索范围为 20–60 像素。改变相机分辨率或拍摄距离后需重新验证。
    circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, 1, 60, param1=80,
                               param2=30, minRadius=20, maxRadius=60)
    if circles is not None:
        for circle in circles[0]:
            fitted = refine_circle(gray, circle)
            if fitted is not None:
                result = read_gauge(image, gray, fitted)
                if result:
                    return result
    # no_gauge 表示没有找到匹配表盘，unknown 表示找到了表盘但无法判读。
    return dict(status="no_gauge", needs_review=None, zone=None, angle_deg=None,
                x=None, y=None, radius=None)


def annotate(image, result):
    # 在副本上画状态色圈和指针方向，保留原图供人工核对。
    out = image.copy()
    color = COLORS[result["status"]]
    label = result["status"].upper()
    if result["radius"] is not None:
        center = np.array([result["x"], result["y"]])
        origin = tuple(center.round().astype(int))
        r = result["radius"]
        cv2.circle(out, origin, round(r+2), color, 2, cv2.LINE_AA)
        if result["angle_deg"] is not None:
            angle = np.deg2rad(result["angle_deg"])
            tip = center + 0.85 * r * np.array([np.cos(angle), np.sin(angle)])
            cv2.line(out, origin, tuple(tip.round().astype(int)),
                     (255, 230, 0), 1, cv2.LINE_AA)
            label += f"   {result['zone'] or '?'}   {result['angle_deg']} deg"
    if result["needs_review"]:
        label += "   REVIEW"
    cv2.rectangle(out, (0, 0), (image.shape[1], 42), (35, 28, 20), -1)
    cv2.putText(out, label, (14, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.72, color, 2, cv2.LINE_AA)
    return out


def read_image(path, flags=cv2.IMREAD_COLOR):
    # 让 pathlib 处理文件名，避免 Windows 上 OpenCV 无法打开含中文的路径。
    return cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), flags)


def write_image(path, image):
    ok, data = cv2.imencode(path.suffix, image)
    if not ok:
        raise OSError(f"无法编码 {path}")
    path.write_bytes(data.tobytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=Path("dataset54"))
    parser.add_argument("--out", type=Path, default=Path("gauge_results"))
    args = parser.parse_args()
    files = sorted(args.folder.glob("*.jpg"))
    if not files:
        parser.error("输入目录中没有 JPG 图像")
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "results.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, ["file", "status", "needs_review", "zone",
                                    "angle_deg", "x", "y", "radius"])
        writer.writeheader()
        for path in files:
            image = read_image(path)
            if image is None:
                raise ValueError(f"无法读取 {path}")
            result = detect_gauge(image)
            output = args.out / (path.stem + "_annotated.png")
            write_image(output, annotate(image, result))
            writer.writerow(dict(file=path.name, **result))
            print(path.name, result["status"], result["zone"], result["angle_deg"],
                  "REVIEW" if result["needs_review"] else "")


if __name__ == "__main__":
    main()
