"""离线验证 D435i 近障检测和只读取帧。"""
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np
from lite3.sdk import CameraFrame, DepthFrame, CAMERA_PROTOCOL_VERSION

from live_obstacle import auto_direction, detect, preview, run, scan, scan_with_edges, guidance_preview


class ObstacleTests(unittest.TestCase):
    def test_thin_legs_and_direction(self):
        scene = np.full((480, 640), 2.1, dtype="f")
        scene[:, 480:] = 0.90
        cv2.line(scene, (300, 150), (335, 375), 0.70, 5)
        scene[236:240, 308:322] = 0
        scene[111, 205] = 0.2
        regions, action = scan(scene)
        self.assertEqual(action, "TURN LEFT")
        np.testing.assert_allclose([r[1] for r in regions], [2.1, 0.7, 0.9], atol=.001)
        self.assertEqual(scan(scene[:, ::-1])[1], "TURN RIGHT")
        self.assertEqual(detect(scene)[0], "CLEAR")
        self.assertEqual(guidance_preview(scene, regions, action).shape[2], 3)

    def test_automatic_direction_requires_measured_clearance(self):
        far = ("CLEAR", 1.8, (20, 80))
        near = ("NEAR", 0.4, (160, 80))
        estimate = ("CLEAR", 2.1, None)
        self.assertEqual(auto_direction([far, near, far], "TURN LEFT"), "left")
        self.assertIsNone(auto_direction([estimate, near, far], "TURN LEFT"))
        self.assertEqual(auto_direction([far, near, near], "TURN LEFT"), "left")
        self.assertEqual(auto_direction([near, near, far], "TURN RIGHT"), "right")
        self.assertIsNone(auto_direction([near, near, far], "TURN LEFT"))
        self.assertIsNone(auto_direction([far, near, near], "TURN RIGHT"))
        self.assertIsNone(auto_direction([far, near, far], "STOP"))
        self.assertIsNone(auto_direction([far, ("CLEAR", None, None), far], "FORWARD"))
        self.assertEqual(auto_direction([far, far, far], "FORWARD"), "up")

    def test_near_bag_overlaps_side_but_outer_view_is_open(self):
        scene = np.full((480, 640), 1.8, dtype="f")
        scene[120:400, 128:] = 0.42
        for frame, turn in ((scene, "TURN LEFT"), (scene[:, ::-1], "TURN RIGHT")):
            regions, action = scan(frame)
            self.assertEqual(action, turn)
            self.assertEqual([r[0] for r in regions], ["NEAR"] * 3)
            self.assertIsNone(auto_direction(regions, action))
        scene[120:400, 55:60] = 0.38
        self.assertEqual(scan(scene)[1], "STOP")
        scene[:, :128] = 0
        self.assertEqual(scan(scene)[1], "STOP")

    def test_partial_side_turn_uses_measured_edge_and_respects_side_near(self):
        # 左区内缘被遮挡，缺测带延伸到原先的外侧复查范围。
        scene = np.full((480, 640), 0.56, dtype="f")
        scene[:, :160] = 1.3
        scene[96:300, 56:104] = 0
        for center in (0.49, 0.51):
            scene[:, 104:480] = center
            for frame, turn in ((scene, "TURN LEFT"), (scene[:, ::-1], "TURN RIGHT")):
                regions, action, outer = scan_with_edges(frame)
                self.assertEqual(action, turn)
                self.assertEqual(regions[1][0], "NEAR" if center < 0.5 else "CLEAR")
                expected = None if center < 0.5 else turn.split()[1].lower()
                self.assertEqual(auto_direction(regions, action, outer), expected)
        regions, action, outer = scan_with_edges(scene)
        self.assertEqual(regions[0][0], "UNKNOWN")
        np.testing.assert_allclose([z for z, _ in outer], [1.30, 0.56], atol=.001)
        with patch("live_obstacle.cv2.putText") as draw:
            guidance_preview(scene, regions, action, True, outer)
        labels = [call.args[1] for call in draw.call_args_list]
        self.assertIn("EDGE  L 1.30m  R 0.56m", labels)
        self.assertIn("AUTO ON", labels)
        self.assertIsNone(auto_direction(regions, action, ((1.3, None), outer[1])))
        scene[:, 480:] = 0.45
        self.assertEqual(auto_direction(*scan_with_edges(scene)), "left")
        scene[:, 480:] = 0.56
        scene[:, :56] = 0.85
        self.assertEqual(scan(scene)[1], "STOP")
        scene[:, :104] = 0
        self.assertEqual(scan(scene)[1], "STOP")

    def test_guidance(self):
        scene = np.full((480, 640), 1.8, dtype="f")
        self.assertEqual(scan(scene)[1], "FORWARD")
        scene[124:344, 314:319] = 0.41
        scene[:, :160] = 0
        regions, action = scan(scene)
        self.assertEqual(action, "TURN RIGHT")
        self.assertEqual(regions[1][0], "NEAR")
        scene[:, 480:] = 0.4
        self.assertEqual(scan(scene)[1], "STOP")
        scene[:, 160:480] = 0
        self.assertEqual(scan(scene)[1], "STOP")

    def test_preview_partial_center_and_open_side(self):
        scene = np.broadcast_to(1 / np.linspace(0.1, 4, 480, dtype="f")[:, None], (480, 640)).copy()
        scene[:, 480:] = 0
        scene[68:195, 250:335] = 0
        regions, action = scan(scene)
        self.assertEqual(regions[1][0], "CLEAR")
        self.assertEqual(detect(scene)[0], "CLEAR")
        self.assertEqual(action, "TURN LEFT")
        self.assertEqual(scan(scene[:, ::-1])[1], "TURN RIGHT")
        scene[:, 160:480] = 0
        self.assertEqual(scan(scene)[1], "STOP")

    def test_low_view_floor_blind_band(self):
        # 低机位下，墙地交界有空洞，画面底部成片缺测。
        scene = np.broadcast_to(1 / np.linspace(0.5, 4.8, 480, dtype="f")[:, None], (480, 640)).copy()
        scene[104:136] = 0
        scene[344:] = 0
        self.assertEqual(detect(scene), ("CLEAR", None, None))
        # 底部有可测的矮障碍时仍须提示，不能把整个区域裁掉。
        scene[344:432, 200:360] = 0.32
        self.assertEqual(detect(scene)[0], "NEAR")
        # 缺测带扩展到主检测区内，遮住完整的 4 行网格。
        scene[272:] = 0
        self.assertEqual(detect(scene)[0], "UNKNOWN")

    def test_floor_box_and_removal(self):
        # 模拟透视下越向下越近的地面，最近处比纸箱更近。
        floor = np.broadcast_to(1 / np.linspace(0.5, 3.5, 480, dtype="f")[:, None], (480, 640))
        self.assertEqual(detect(floor), ("CLEAR", None, None))
        scene = floor.copy()
        scene[100:300, 210:310] = 0.33
        scene[100:300, 330:460] = 0.37
        scene[200, 400] = 0.01
        status, distance, (x, y) = detect(scene)
        self.assertEqual(status, "NEAR")
        self.assertAlmostEqual(distance, 0.33, places=4)
        self.assertTrue(210 <= x < 310 and 100 <= y < 300)
        scene[:] = floor
        self.assertEqual(detect(scene)[0], "CLEAR")

    def test_limit_noise_and_edges(self):
        scene = np.full((480, 640), 0.5, dtype="f")
        self.assertEqual(detect(scene)[0], "NEAR")
        scene[:] = 0.51
        scene[:, :160] = 0.25
        scene[180, 320] = 0.1
        status, distance, _ = detect(scene)
        self.assertEqual(status, "CLEAR")
        self.assertAlmostEqual(distance, 0.51, places=3)

    def test_small_partial_gap_in_center_only(self):
        scene = np.full((480, 640), 1.8, dtype="f")
        # 每格 16×16，连续四行两列每格仍有一半有效像素。
        scene[112:176:2, 304:336] = 0
        scene[112:176:2, 64:96] = 0
        regions, _ = scan(scene)
        self.assertEqual(regions[0][0], "UNKNOWN")
        self.assertEqual(regions[1][0], "CLEAR")
        scene[112:176, 304:336] = 0
        self.assertEqual(scan(scene)[0][1][0], "CLEAR")

    def test_center_gap_does_not_hide_measured_obstacle(self):
        scene = np.full((480, 640), 1.8, dtype="f")
        scene[112:176:2, 304:336] = 0
        scene[113:176:2, 310:314] = 0.4
        self.assertEqual(scan(scene)[0][1][0], "NEAR")
        scene[100:300, 315:320] = 0.4
        self.assertEqual(scan(scene)[0][1][0], "NEAR")

    def test_center_coverage_threshold_with_contiguous_gap(self):
        scene = np.full((480, 640), 2.3, dtype="f")
        # 中区宽 320 像素，连续缺失 39 列时有效率约 87.8%。
        for width, expected in ((39, "CLEAR"), (64, "CLEAR"), (65, "UNKNOWN")):
            scene[48:336, 280:280+width] = 0
            self.assertEqual(scan(scene)[0][1][0], expected)
            self.assertEqual(detect(scene)[0], expected)

    def test_missing_data(self):
        scene = np.zeros((480, 640), dtype="f")
        self.assertEqual(detect(scene), ("UNKNOWN", None, None))
        self.assertEqual(preview(scene, *detect(scene)).shape, (480, 640, 3))
        scene[:] = 1.2
        scene[100:300, 200:300] = 0
        self.assertEqual(detect(scene), ("UNKNOWN", None, None))
        scene[150:300, 330:460] = 0.38
        self.assertEqual(detect(scene)[0], "NEAR")

    @staticmethod
    def frame(value, seq):
        raw = np.full((480, 640), value, dtype="<u2")
        timing = dict(sequence=seq, max_age_s=2) if CAMERA_PROTOCOL_VERSION == "3" else {}
        return CameraFrame(b"same", "depth", "test", DepthFrame(raw.tobytes(), 640, 480, 0.002),
                           **timing)

    @patch("live_obstacle.time.sleep")
    def test_depth_only(self, sleep):
        camera = Mock()
        camera.get_frame.side_effect = [self.frame(600, 1), self.frame(300, 2), KeyboardInterrupt]
        with patch("builtins.print") as output:
            self.assertTrue(run(camera, False))
        self.assertIn("1.20 m", str(output.call_args_list))
        self.assertIn("0.60 m", str(output.call_args_list))
        self.assertEqual([c.args for c in camera.get_frame.call_args_list], [("depth",)] * 3)

    @patch("live_obstacle.time.sleep")
    def test_frozen_stream(self, sleep):
        camera = Mock()
        camera.get_frame.return_value = self.frame(300, 1)
        with patch("live_obstacle.time.monotonic", side_effect=range(10)):
            self.assertFalse(run(camera, False))

    def test_disconnect(self):
        camera = Mock()
        camera.get_frame.side_effect = ValueError("断流")
        self.assertFalse(run(camera, False))
