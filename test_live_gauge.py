"""本机模拟 Lite3 相机协议，验证采集逻辑，不连接机器人。"""
import csv
import json
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

import numpy as np
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from lite3.sdk import CameraFrame, DepthFrame, CAMERA_PROTOCOL_HEADER, CAMERA_PROTOCOL_VERSION

from gauge_detector import read_image
from live_gauge import CameraClient, check_cameras, run, summarize


class LiveTests(unittest.TestCase):
    def test_wraparound(self):
        # 359° 和 1° 都距正右方向 1°，直接对角度做算术平均会得到错误的 180°。
        rows = [dict(status="high", angle_deg=a, needs_review=False) for a in (359, 1)]
        self.assertIn("P95 1.00°", summarize(rows, 1))

    @unittest.skipUnless((Path(__file__).parent / "dataset54").is_dir(), "需要本地 dataset54 样本")
    def test_camera_replay(self):
        paths = Path(__file__).parent / "dataset54"
        images = iter((paths / f"s0{i}_a000_arm.jpg").read_bytes() for i in (3, 3, 4))
        requests = []

        # 本地 HTTP 服务依次返回正常帧、重复帧、偏高帧，最后用 503 模拟断流。
        class Camera(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                requests.append((self.path, body["kind"]))
                jpeg = next(images, b"")
                if not jpeg:
                    self.send_error(503)
                    return
                self.send_response(200)
                self.send_header(CAMERA_PROTOCOL_HEADER, CAMERA_PROTOCOL_VERSION)
                self.send_header("Content-Type", "application/x-lite3-camera-frame")
                self.send_header("X-Camera-Kind", "arm")
                self.send_header("X-Camera-Source-Id", "camera-test")
                self.send_header("X-Camera-Image-Length", str(len(jpeg)))
                if CAMERA_PROTOCOL_VERSION == "3":
                    self.send_header("X-Camera-Sequence", str([1, 1, 2][len(requests)-1]))
                self.send_header("X-Camera-Frame-Age-S", "0.01")
                self.send_header("X-Camera-Frame-Max-Age-S", "2")
                self.send_header("X-Camera-Published-Monotonic", "123")
                self.send_header("Content-Length", str(len(jpeg)))
                self.end_headers()
                self.wfile.write(jpeg)

        with HTTPServer(("127.0.0.1", 0), Camera) as server, tempfile.TemporaryDirectory() as tmp:
            threading.Thread(target=server.serve_forever, daemon=True).start()
            try:
                camera = CameraClient(f"http://127.0.0.1:{server.server_port}")
                self.assertFalse(run(camera, "arm", 5, Path(tmp), False))
            finally:
                server.shutdown()
            self.assertEqual(requests, [("/frame/read", "arm")] * 4)
            with (Path(tmp) / "frames.csv").open() as f:
                rows = list(csv.DictReader(f))
                self.assertEqual(rows[0]["sequence"], "1" if CAMERA_PROTOCOL_VERSION == "3" else "")
                self.assertEqual([r["status"] for r in rows],
                                 ["normal", "duplicate", "high"])
            self.assertIn("采集中断", (Path(tmp) / "summary.txt").read_text(encoding="utf-8"))

    @unittest.skipUnless((Path(__file__).parent / "dataset54").is_dir(), "需要本地 dataset54 样本")
    def test_three_sources(self):
        data = Path(__file__).parent / "dataset54"
        raw = read_image(data / "s01_a000_d435i_depth.png", -1)
        depth = DepthFrame(raw.tobytes(), raw.shape[1], raw.shape[0], 0.001)
        frames = []
        # 用两次实拍模拟画面更新。深度图保存后逐像素比对原始数据。
        for kind, suffix in [("arm", "arm"), ("wide_angle", "wide"), ("depth", "d435i")]:
            for seq in (1, 2):
                image = (data / f"s{seq:02}_a000_{suffix}.jpg").read_bytes()
                timing = dict(sequence=seq, max_age_s=2) if CAMERA_PROTOCOL_VERSION == "3" else {}
                frames.append(CameraFrame(image, kind, kind, depth if kind == "depth" else None,
                                          **timing))
        camera = Mock()
        camera.get_frame.side_effect = frames
        with tempfile.TemporaryDirectory() as tmp, patch("live_gauge.time.sleep"):
            self.assertTrue(check_cameras(camera, Path(tmp)))
            saved = read_image(Path(tmp) / "depth_raw.png", -1)
            np.testing.assert_array_equal(raw, saved)
            self.assertEqual(len(list(Path(tmp).glob("*.jpg"))), 3)

    @unittest.skipUnless(CAMERA_PROTOCOL_VERSION == "3", "协议 2 不提供帧龄")
    def test_stale_frame(self):
        # 帧龄恰好等于有效期也应判为过期，并把原因写进本轮摘要。
        camera = Mock(url="offline")
        camera.get_frame.return_value = CameraFrame(b"", "arm", "arm", sequence=1,
                                                    age_s=2, max_age_s=2)
        with tempfile.TemporaryDirectory() as tmp:
            self.assertFalse(run(camera, "arm", 1, Path(tmp), False))
            self.assertIn("过期", (Path(tmp) / "summary.txt").read_text(encoding="utf-8"))
