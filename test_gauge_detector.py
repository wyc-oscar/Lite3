"""离线运行 python3 -B -m unittest -v test_gauge_detector"""
import unittest
from pathlib import Path

import cv2
import numpy as np

from gauge_detector import detect_gauge, read_image


def synthetic_gauge(angle):
    image = np.full((200, 200, 3), 235, np.uint8)
    center = (100, 100)
    cv2.circle(image, center, 40, (25, 25, 25), 2, cv2.LINE_AA)
    # 模拟图的色带边界已知，可独立检查角度、色区及边界复核逻辑。
    for start, end, color in [(135, 225, (70, 220, 220)), (225, 315, (90, 180, 90)),
                              (315, 360, (80, 80, 210)), (0, 45, (80, 80, 210))]:
        cv2.ellipse(image, center, (32, 32), 0, start, end, color, 5, cv2.LINE_AA)
    if angle is not None:
        a = np.deg2rad(angle)
        tip = (round(100 + 29*np.cos(a)), round(100 + 29*np.sin(a)))
        cv2.line(image, center, tip, (30, 30, 30), 2, cv2.LINE_AA)
    return image


class GaugeTests(unittest.TestCase):
    def test_known_angles(self):
        # 选取三个色区内的方向，并用 353° 检查接近 0° 时的角度误差。
        for angle, status in [(180, "low"), (255, "normal"), (0, "high"), (353, "high")]:
            with self.subTest(angle=angle):
                result = detect_gauge(synthetic_gauge(angle))
                self.assertEqual(result["status"], status)
                self.assertFalse(result["needs_review"])
                self.assertLessEqual(abs((result["angle_deg"] - angle + 180) % 360 - 180), 4)

    def test_missing_pointer_and_boundary(self):
        # 没有指针时应拒绝给出角度；指向边界时应保留复核提示。
        result = detect_gauge(synthetic_gauge(None))
        self.assertEqual(result["status"], "unknown")
        self.assertIsNone(result["angle_deg"])
        self.assertTrue(result["needs_review"])
        for angle in (45, 135, 225, 315):
            with self.subTest(angle=angle):
                self.assertTrue(detect_gauge(synthetic_gauge(angle))["needs_review"])

    def test_faint_green_and_red(self):
        # 现场机械臂画面中，绿色带偏黄，红区部分角度的红绿通道差很小。
        image = synthetic_gauge(337)
        for start, end, color in [(135, 225, (155, 185, 183)), (225, 315, (175, 185, 183)),
                                  (315, 360, (175, 185, 195)), (0, 45, (175, 185, 195))]:
            cv2.ellipse(image, (100, 100), (32, 32), 0, start, end, color, 5, cv2.LINE_AA)
        cv2.ellipse(image, (100, 100), (32, 32), 0, 325, 350, (170, 185, 189), 5, cv2.LINE_AA)
        self.assertEqual(detect_gauge(image)["status"], "high")
        # 顶部缺失或与左侧同为黄色时，不能仅凭角度给出高读数。
        for color in [(185, 185, 185), (155, 185, 183)]:
            cv2.ellipse(image, (100, 100), (32, 32), 0, 225, 315, color, 5, cv2.LINE_AA)
            self.assertEqual(detect_gauge(image)["status"], "no_gauge")

    def test_plain_circle_is_not_a_gauge(self):
        # 只画圆轮廓，验证表盘识别还会检查色带布局。
        image = np.full((200, 200, 3), 235, np.uint8)
        cv2.circle(image, (100, 100), 40, (25, 25, 25), 2, cv2.LINE_AA)
        self.assertEqual(detect_gauge(image)["status"], "no_gauge")

    @unittest.skipUnless((Path(__file__).parent / "dataset54").is_dir(), "需要本地 dataset54 样本")
    def test_dataset54(self):
        # 手工目视分区与大致方向，仅作同一批图的回归检查。
        expected = [("low", 140), ("low", 140), ("normal", 295),
                    ("high", 5), ("high", 335), ("normal", 240)]
        for i, (status, angle) in enumerate(expected, 1):
            for camera in ("arm", "wide", "d435i"):
                path = Path(__file__).parent / "dataset54" / f"s{i:02}_a000_{camera}.jpg"
                with self.subTest(file=path.name):
                    result = detect_gauge(read_image(path))
                    # 这批 D435i 图片只拍到地面，可作为无仪表的对照样本。
                    if camera == "d435i":
                        self.assertEqual(result["status"], "no_gauge")
                        self.assertIsNone(result["angle_deg"])
                    else:
                        self.assertEqual(result["status"], status)
                        self.assertEqual(result["needs_review"], i in (1, 2))
                        self.assertLessEqual(abs(result["angle_deg"] - angle), 10)
