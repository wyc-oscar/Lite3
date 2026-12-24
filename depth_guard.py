"""读取 D435i 的 Z16 深度。只检查机身前方通道，不推算广角图中的仪表距离。"""

from dataclasses import dataclass
import math

import cv2
import numpy as np


@dataclass(frozen=True)
class Clearance:
    state: str
    distance_m: float | None
    coverage: float


def inspect_depth(depth):
    """返回通道状态、前方上部可见物的偏近深度和有效像素比例。"""
    if depth is None or not math.isfinite(depth.scale) or depth.scale <= 0:
        raise ValueError("缺少有效的深度数据或米制比例。")
    h, w = depth.height, depth.width
    if h < 60 or w < 80 or len(depth.data) != 2 * h * w:
        raise ValueError("深度图尺寸异常。")
    raw = np.frombuffer(depth.data, dtype="<u2").reshape(h, w)
    top, bottom = int(h * .03), int(h * .65)
    meters = raw[top:bottom, w // 5:4 * w // 5].astype(np.float32) * depth.scale
    valid = (meters > 0) & (meters < 10)
    coverage = float(valid.mean())
    # 按区域检查缺测，避免通道中间的大块空洞被周边有效数据掩盖。
    tiles = cv2.resize(valid.astype(np.float32), (6, 6), interpolation=cv2.INTER_AREA)
    if coverage < .8 or tiles.min() < .55:
        return Clearance("unknown", None, coverage)

    # 相机下倾，越靠下的地面越近。以下为本项目固定机位的初始阈值，需现场校核。
    rows = np.arange(top, bottom) / h
    limits = np.interp(rows, [.25, .35, .45, .55, .65], [.65, .46, .34, .27, .22])
    near = valid & (meters <= limits[:, None])
    # 连续近点才算障碍，过滤零散的深度噪声。
    _, labels, stats, _ = cv2.connectedComponentsWithStats(near.astype(np.uint8))
    obstacles = np.flatnonzero(stats[1:, cv2.CC_STAT_AREA] >= max(9, meters.size * .0003)) + 1
    if obstacles.size:
        distance = float(np.percentile(meters[np.isin(labels, obstacles)], 5))
        return Clearance("blocked", distance, coverage)
    front = meters[valid & (rows[:, None] <= .25)]
    return Clearance("clear", float(np.percentile(front, 5)), coverage)
