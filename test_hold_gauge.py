"""离线验证菜单 5/6。所有姿态和相机请求只交给模拟客户端。"""
from concurrent.futures import Future, ThreadPoolExecutor
import os
from pathlib import Path
import tempfile
from threading import Event
import time
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

if os.name != "posix":
    raise unittest.SkipTest("站立菜单依赖 POSIX 终端")

import pty
import tty

from lite3.sdk import CameraFrame

import hold_gauge as h


class HoldTests(unittest.TestCase):
    def setUp(self):
        self.events = []
        self.client = MagicMock()
        self.fb = SimpleNamespace(observed=True, fresh=True, posture="lying", standing=False,
                                  balanced=True, balance_lost=False)
        self.st = SimpleNamespace(mode="hardware", lease_active=False, owner=h.OWNER,
                                  estop=False, deployment_reserved=False,
                                  dog=SimpleNamespace(feedback=self.fb, error=None, phase="ready"))
        self.client.get_status.return_value = self.client.status.return_value = self.st
        self.ctrl = self.client.control.return_value.__enter__.return_value
        self.ctrl.active = True
        self.ctrl.dog.stand_up.side_effect = self.stand
        self.ctrl.dog.lie_down.side_effect = self.lie
        self.client.control.return_value.__exit__.side_effect = self.release
        self.client.run.side_effect = self.legacy_run
        self.ok = SimpleNamespace(phase="completed")
        self.camera = MagicMock()
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.out = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.addCleanup(self.pool.shutdown)

    def stand(self):
        self.events.append("stand")
        self.st.lease_active = self.fb.standing = True
        self.fb.posture = "standing"
        return self.ok

    def lie(self):
        self.events.append("lie")
        self.fb.standing = False
        self.fb.posture = "lying"
        return self.ok

    def release(self, *exc):
        self.events.append("release")
        self.st.lease_active = False

    def legacy_run(self, action):
        if action == h.SetHolding(True):
            return self.stand()
        if action == h.SetHolding(False):
            self.release()
            return self.ok
        self.assertEqual(action, h.DogPosture("lieDownIfNot"))
        self.assertFalse(self.st.lease_active)
        return self.lie()

    def session(self, choice, key):
        with patch.object(h, "lie_key", side_effect=key):
            h.hold(self.client, lambda ctrl: h.watch(
                self.client, ctrl, self.pool, self.camera, choice, self.out, False))

    def test_photo_keeps_holding_until_l(self):
        # 时间跳过多轮 60 秒，拍完也不能自动趴下或重复起立。
        photo = Future()
        photo.set_result(True)

        def capture(*args):
            self.events.append("photo")
            return photo

        def key(preview):
            if clock.monotonic.call_count == 4:
                self.events.append("l")
                return True
            return False

        with patch.object(self.pool, "submit", side_effect=capture) as submit, \
                patch.object(h, "time") as clock:
            clock.monotonic.side_effect = [0, 120, 240, 360]
            self.session("5", key)
        submit.assert_called_once()
        self.assertIs(submit.call_args.args[0], h.check_cameras)
        end = ["release", "lie"] if h.LEGACY else ["lie", "release"]
        self.assertEqual(self.events, ["stand", "photo", "l", *end])

    @unittest.skipUnless((Path(__file__).parent / "dataset54").is_dir(), "需要本地 dataset54 样本")
    def test_live_replay(self):
        # 回放真实样本，确认状态变化后保存两张标注图。
        data = Path(__file__).parent / "dataset54"
        self.camera.get_frame.side_effect = [
            CameraFrame((data / f"s0{i}_a000_arm.jpg").read_bytes(), "arm", "test",
                        **({} if h.LEGACY else dict(sequence=i, max_age_s=2))) for i in (3, 4)]
        deadline = time.monotonic() + 5
        def key(preview):
            self.assertLess(time.monotonic(), deadline)
            time.sleep(0.01)
            return len(list(self.out.glob("*.jpg"))) == 2

        self.session("6", key)
        self.assertEqual(sorted(p.stem.split("_")[-1] for p in self.out.glob("*.jpg")),
                         ["high", "normal"])
        self.assertEqual(self.events.count("lie"), 1)

    def test_l_during_blocked_camera_read(self):
        blocked, resume = Event(), Event()
        def read(*args, **kwargs):
            blocked.set()
            resume.wait(5)
            raise TimeoutError

        self.camera.get_frame.side_effect = read
        try:
            self.session("5", lambda _: blocked.wait(0.01))
            self.assertIn("lie", self.events)
            self.assertFalse(self.st.lease_active)
        finally:
            resume.set()

    def test_refuse_unsafe_start(self):
        for obj, attr, value in [(self.st, "estop", True), (self.st, "lease_active", True),
                                 (self.fb, "fresh", False), (self.fb, "balanced", False)]:
            with patch.object(obj, attr, value), self.assertRaises(RuntimeError):
                self.session("5", [True])
        self.assertFalse(self.events)
        self.client.control.assert_not_called()

    def test_estop_at_l_blocks_lie(self):
        def key(preview):
            self.st.estop = True
            return True

        with self.assertRaisesRegex(RuntimeError, "急停"):
            self.session("6", key)
        self.assertEqual(self.events, ["stand", "release"])

    def test_camera_failure_still_waits_for_l(self):
        failed = Future()
        failed.set_exception(TimeoutError("相机超时"))
        with patch.object(self.pool, "submit", return_value=failed) as submit, \
                patch.object(h, "lie_key", side_effect=[False, False, True]) as key:
            h.hold(self.client, lambda ctrl: h.watch(
                self.client, ctrl, self.pool, self.camera, "6", self.out, False))
        submit.assert_called_once()
        self.assertEqual(key.call_count, 3)
        self.assertEqual(self.events.count("lie"), 1)

    def test_lost_lease_at_l(self):
        def key(preview):
            self.st.lease_active = False
            return True

        with self.assertRaisesRegex(RuntimeError, "控制权"):
            self.session("5", key)
        self.assertEqual(self.events, ["stand", "release"])

    def test_no_l_no_lie(self):
        with self.assertRaisesRegex(RuntimeError, "未收到"):
            h.hold(self.client, lambda control: None)
        self.assertEqual(self.events, ["stand", "release"])

    def test_estop_before_confirmation(self):
        self.st.estop = True
        with patch.object(h, "ManagedClient") as sdk, patch.object(h, "CameraClient"), \
                patch.object(h, "show_status", return_value=self.st), patch("builtins.input") as confirm, \
                patch("sys.stdin.isatty", return_value=True), patch.object(Path, "mkdir") as mkdir:
            sdk.return_value.__enter__.return_value = self.client
            for choice in ("5", "6"):
                with patch("sys.argv", ["hold_gauge.py", choice]), self.assertRaisesRegex(SystemExit, "急停"):
                    h.main()
            confirm.assert_not_called()
            mkdir.assert_not_called()
        self.client.control.assert_not_called()
        self.client.run.assert_not_called()

    def test_cancel_before_stand(self):
        with patch.object(h, "ManagedClient") as sdk, patch.object(h, "CameraClient"), \
                patch.object(h, "show_status", return_value=self.st), patch("sys.argv", ["hold_gauge.py", "5"]), \
                patch("sys.stdin.isatty", return_value=True), patch("builtins.input", return_value="no"):
            sdk.return_value.__enter__.return_value = self.client
            h.main()
        self.client.control.assert_not_called()
        self.client.run.assert_not_called()

    def test_interrupt_only_releases(self):
        with self.assertRaises(KeyboardInterrupt):
            self.session("5", KeyboardInterrupt)
        self.assertEqual(self.events, ["stand", "release"])

    def test_single_key_no_enter(self):
        master, slave = pty.openpty()
        self.addCleanup(os.close, master)
        with os.fdopen(slave, "rb") as terminal, patch("sys.stdin", terminal):
            tty.setcbreak(slave)
            os.write(master, b"ql")
            self.assertFalse(h.lie_key(False))
            self.assertTrue(h.lie_key(False))
            with patch.object(h.cv2, "waitKey", return_value=ord("l")):
                self.assertTrue(h.lie_key(True))
