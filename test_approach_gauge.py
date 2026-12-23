"""巡检回归测试。仅使用模拟控制器和合成图像，无需机器狗或现场数据。"""
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
from lite3 import sdk

import align_gauge as align
import approach_gauge as app
import arm_pose_guard as arm
from depth_guard import inspect_depth
from live_gauge import summarize
from search_gauge import GaugeSearch, SWEEP
from test_gauge_detector import synthetic_gauge


def depth_frame(pixels):
    height, width = pixels.shape
    return sdk.DepthFrame(pixels.astype("<u2").tobytes(), width, height, .001)


class InspectionTests(unittest.TestCase):
    def setUp(self):
        self.feedback = SimpleNamespace(observed=True, fresh=True, balanced=True, reason=None,
                                        balance_lost=False, standing=False, posture="lying")
        self.state = SimpleNamespace(mode="hardware", estop=False, deployment_reserved=False,
                                     lease_active=False, owner=align.OWNER,
                                     dog=SimpleNamespace(error=None, phase="disarmed", feedback=self.feedback))
        self.client = MagicMock()
        self.client.get_status.return_value = self.client.status.return_value = self.state
        self.control = self.client.control.return_value.__enter__.return_value
        self.control.active = True
        self.control.dog.stand_up.side_effect = self.stand
        self.client.run.side_effect = self.legacy_run
        self.commands = []
        self.done = SimpleNamespace(phase="completed", reason=None)

    def stand(self):
        self.commands.append("stand")
        self.state.dog.phase = "ready"
        self.state.lease_active = self.feedback.standing = True
        self.feedback.posture = "standing"
        return self.done

    def legacy_run(self, action):
        if isinstance(action, sdk.SetHolding):
            if action.enabled:
                return self.stand()
            self.state.lease_active = False
        else:
            self.commands.append(action.name)
        return self.done

    def test_start_lying_and_release(self):
        with patch.object(sdk, "ManagedClient") as client:
            client.return_value.__enter__.return_value = self.client
            with align.standing_session("offline"):
                self.assertEqual(self.commands, ["stand"])
            client.return_value.__exit__.assert_called_once()
            if sdk.PROTOCOL_VERSION == "15":
                self.client.control.return_value.__exit__.assert_called_once()

    def test_cli_with_camera_frames(self):
        # 两套 SDK 使用各自的相机帧格式。模拟真实入口，任何相机或控制连接都替换为本机对象。
        for execute in (False, True):
            frames = []
            for i in range(1, 5):
                image = synthetic_gauge(255)
                # 相机协议 2 按 JPEG 内容去重，给每帧加可见的独立标记。
                image[:8, :8] = 30 * i
                jpeg = cv2.imencode(".jpg", image)[1].tobytes()
                depth = depth_frame(np.full((120, 160), 1200 + i))
                timing = dict(sequence=i, max_age_s=1) if sdk.PROTOCOL_VERSION == "15" else {}
                frames.append(sdk.CameraFrame(jpeg, "wide_angle", "wide", **timing))
                frames.append(sdk.CameraFrame(jpeg, "depth", "depth", depth, **timing))
            args = ["approach_gauge.py"] + (["--execute"] if execute else [])
            with (self.subTest(execute=execute), patch("sys.argv", args),
                  patch.object(app, "open_window"), patch.object(cv2, "imshow"),
                  patch.object(cv2, "destroyAllWindows"), patch.object(cv2, "waitKey", return_value=-1 if execute else ord("q")),
                  patch.object(app, "CameraClient") as camera, patch.object(sdk, "ManagedClient") as client):
                camera.return_value.get_frame.side_effect = frames
                client.return_value.__enter__.return_value = self.client
                self.assertEqual(app.main(), 0)
                self.assertEqual(client.call_count, int(execute))
                self.assertEqual(self.commands, ["stand"] if execute else [])

    def test_invalid_feedback_blocks_motion(self):
        self.stand()
        for field, value in (("standing", False), ("fresh", False), ("balance_lost", True)):
            with self.subTest(field=field), patch.object(self.feedback, field, value):
                with self.assertRaises(RuntimeError):
                    align.check_status(self.client, holding=True)
        self.state.dog.error = "fault"
        with self.assertRaises(RuntimeError):
            align.check_status(self.client, holding=True)

    def test_depth_and_missing_pixels(self):
        pixels = np.full((120, 160), 1200)
        self.assertEqual(inspect_depth(depth_frame(pixels)).state, "clear")
        pixels[10:30, 55:90] = 350
        obstacle = inspect_depth(depth_frame(pixels))
        self.assertEqual(obstacle.state, "blocked")
        self.assertAlmostEqual(obstacle.distance_m, .35)
        pixels[10:30, 55:90] = 0
        self.assertEqual(inspect_depth(depth_frame(pixels)).state, "unknown")

    def test_immediate_camera_failure(self):
        self.assertIn("0.00 帧/s", summarize([], 0.0))

    def test_last_status_check_can_expire_a_step(self):
        self.stand()
        with patch.object(align.time, "monotonic", return_value=10.0):
            self.assertFalse(align.move_once(self.client, self.control, "move_forward", .1, .3, 20, 10))
        self.assertEqual(self.commands, ["stand"])
        self.control.dog.move_forward.assert_not_called()

    def test_search_limit_and_target_loss(self):
        search = GaugeSearch()
        for step in SWEEP:
            self.assertEqual(search.observe("lost"), step)
            search.steps += 1
        self.assertEqual(search.observe("lost"), "exhausted")
        search.observe("aligned")
        self.assertEqual(search.observe("lost"), "wait")

    def replay(self, observations, execute=True):
        self.stand()
        self.commands.clear()
        for name in ("turn_left", "turn_right", "move_forward"):
            def perform(action=name, **params):
                self.commands.append(action)
                return self.done
            getattr(self.control.dog, name).side_effect = perform

        frames = iter(enumerate(observations, 1))
        def read(camera, timeout):
            seq, label = next(frames)
            raw = np.full((120, 160), 1200)
            raw[0, 0] = seq
            if label == "box":
                raw[10:30, 55:90] = 350
            wide = SimpleNamespace(image=seq, sequence=seq, source_id="wide", label=label)
            depth = SimpleNamespace(image=seq, sequence=seq, source_id="depth", depth=depth_frame(raw))
            return wide, depth, 0 if label == "stale" else float("inf")

        def detect(image):
            x = {"lost": None, "left": 100, "right": 550}.get(image.label, 320)
            return dict(status="no_gauge" if x is None else "normal",
                        x=x, radius=35 if image.label == "near" else 12)

        def display(image, *args):
            return {"resume": ord("r"), "quit": ord("q")}.get(image.label, -1)

        with (patch.object(app, "read_pair", read), patch.object(app, "preview", display),
              patch.object(app, "detect_gauge", detect),
              patch.object(app, "decode", lambda frame: SimpleNamespace(shape=(480, 640), label=frame.label))):
            return app.approach(None, self.client if execute else None, self.control, 20)

    def test_search_align_forward_and_arrive(self):
        # 第一帧与每次动作后的缓存帧都不能作为动作依据。
        ok = self.replay(["base", "lost", "lost", "base", "right", "right", "base",
                          "far", "far", "base", "near", "near"])
        self.assertTrue(ok)
        self.assertEqual(self.commands, ["turn_left", "turn_right", "move_forward"])

    def test_blocked_requires_resume_and_two_new_observations(self):
        self.assertFalse(self.replay(["base", "far", "box", "far", "far", "quit"]))
        self.assertEqual(self.commands, [])
        self.assertTrue(self.replay(["base", "box", "resume", "far", "far", "base", "near", "near"]))
        self.assertEqual(self.commands, ["move_forward"])

    def test_preview_loss_and_expired_observations(self):
        self.replay(["base", "far", "far", "quit"], execute=False)
        self.assertEqual(self.commands, [])
        self.replay(["base", "far", "lost", "lost", "far", "stale", "far", "quit"])
        self.assertEqual(self.commands, [])

    def test_arm_target_validation(self):
        angles = dict.fromkeys(arm.LIMITS, 0)
        for value in (46, True, float("nan")):
            with self.assertRaises(ValueError):
                arm.validate_pose(dict(angles, hand=value))
