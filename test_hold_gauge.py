"""离线验证站立会话。所有姿态和相机请求只交给模拟客户端。"""
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import nullcontext
import math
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

from lite3.sdk import ArmStatus, CameraFrame, DepthFrame, DevClientError

import hold_gauge as h


class HoldTests(unittest.TestCase):
    def setUp(self):
        self.events = []
        self.client = MagicMock()
        self.fb = SimpleNamespace(observed=True, fresh=True, posture="lying", standing=False,
                                  balanced=True, balance_lost=False)
        self.st = SimpleNamespace(arm=ArmStatus(motion_enabled=True, reason=None), mode="hardware", lease_active=False, owner=h.OWNER,
                                  estop=False, deployment_reserved=False,
                                  dog=SimpleNamespace(feedback=self.fb, error=None, phase="ready"))
        self.client.get_status.return_value = self.client.status.return_value = self.st
        self.ctrl = self.client.control.return_value.__enter__.return_value
        self.ctrl.active = True
        self.ctrl.dog.stand_up.side_effect = self.stand
        self.ctrl.dog.lie_down.side_effect = self.lie
        self.client.control.return_value.__exit__.side_effect = self.release
        self.client.run.side_effect = self.legacy_run
        self.home = dict(base=0., shoulder=10., elbow=20., wrist=0., hand=0.)
        self.op = SimpleNamespace(observed_moving=False, observed_position_deg=SimpleNamespace(**self.home))
        self.ok = SimpleNamespace(phase="completed", operation=self.op, reason=None)
        self.ctrl.arm.move_to.return_value = self.ok
        self.camera = MagicMock()
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.out = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.addCleanup(self.pool.shutdown)
        self.dirs = self.enterContext(patch.object(h, "photo_dir", return_value=self.out))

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
        if isinstance(action, h.arm_adjust.ArmAction):
            return self.ok
        if action == h.SetHolding(True):
            return self.stand()
        if action == h.SetHolding(False):
            self.release()
            return self.ok
        self.assertEqual(action, h.DogPosture("lieDownIfNot"))
        self.assertFalse(self.st.lease_active)
        return self.lie()

    def session(self, key):
        with patch.object(h, "read_key", side_effect=key):
            h.hold(self.client, lambda ctrl: h.watch(
                self.client, ctrl, self.pool, self.camera, False, self.home))

    def test_restore_only_after_stand_and_on_f(self):
        self.home.update(shoulder=-0.17578127430651508, hand=-0.26367185416399314)
        self.op.observed_position_deg = SimpleNamespace(**self.home)
        self.session(["f", "l"])
        if h.LEGACY:
            moves = [a for (a,), _ in self.client.run.call_args_list if isinstance(a, h.arm_adjust.ArmAction)]
            self.assertEqual(len(moves), 2)
            for action in moves:
                self.assertEqual({k: math.degrees(v.value) for k, v in vars(action.targets).items()}, self.home)
                self.assertEqual(math.degrees(action.tolerance.value), 5)
        else:
            self.assertEqual(self.ctrl.arm.move_to.call_count, 2)
            for _, args in self.ctrl.arm.move_to.call_args_list:
                self.assertEqual({k: math.degrees(args[k].value) for k in self.home}, self.home)
                self.assertEqual(math.degrees(args["tolerance"].value), 5)
        self.assertEqual(self.events.count("lie"), 1)

    def test_l_does_not_request_another_arm_motion(self):
        with patch.object(self.pool, "submit", return_value=Future()), \
                patch.object(h.arm_adjust, "restore", return_value=self.home) as restore:
            self.session(["3", "a", "s", "l"])
        restore.assert_called_once()
        self.assertEqual(self.events.count("lie"), 1)
        self.ctrl.arm.jog.assert_not_called()

    def test_restore_outside_tolerance_keeps_photos_and_lie(self):
        self.op.observed_position_deg.shoulder += 7
        photo = Future()
        photo.set_result(True)
        with patch.object(self.pool, "submit", return_value=photo) as submit:
            self.session(["2", None, "l"])
        submit.assert_called_once()
        self.assertEqual(self.events.count("lie"), 1)

    def test_jog_and_retry_after_restore_exception(self):
        state = SimpleNamespace(observed=True, moving=False, fresh=True,
                                position_deg=SimpleNamespace(**dict(self.home, wrist=7)))
        status = ArmStatus(motion_enabled=True, reason=None, cached_feedback=state)
        self.st.arm = status
        jog = MagicMock(return_value=self.ok)
        self.ctrl.arm.jog = jog
        if h.LEGACY:
            self.client.run.side_effect = lambda a: jog(a) if isinstance(
                a, h.arm_adjust.ArmJog) else self.legacy_run(a)
        with patch.object(h.arm_adjust, "restore", side_effect=[
                DevClientError("复位失败"), TimeoutError("超时"), self.home]) as restore:
            self.session(["a", "s", "+", "f", "f", "l"])
        jog.assert_called_once()
        self.assertEqual(restore.call_count, 3)
        self.assertEqual(self.events.count("stand"), 1)
        self.assertEqual(self.events.count("lie"), 1)

    def test_restore_error_does_not_mask_lost_lease(self):
        def fail(*args):
            self.st.lease_active = False
            raise DevClientError("复位失败")

        with patch.object(h.arm_adjust, "restore", side_effect=fail), self.assertRaisesRegex(RuntimeError, "控制权"):
            self.session(["l"])
        self.assertNotIn("lie", self.events)

    def test_calibration_and_drift_block_before_stand(self):
        sample = self.client.get_arm_state if h.LEGACY else self.client.arm.sample
        sample.return_value = SimpleNamespace(observed=True, moving=False, motion_enabled=True,
                                              position_deg=SimpleNamespace(**self.home))
        args = ["hold_gauge.py", "--robot", "test"]
        with patch.object(h, "ManagedClient") as sdk, patch.object(h, "CameraClient"), \
                patch.object(h, "show_status", return_value=self.st), patch("sys.stdin.isatty", return_value=True), \
                patch.object(Path, "home", return_value=self.out), patch("builtins.input", side_effect=["SAVE", "yes"]):
            sdk.return_value.__enter__.return_value = self.client
            with patch("sys.argv", args), self.assertRaisesRegex(SystemExit, "未标定"):
                h.main()
            with patch("sys.argv", args + ["--save-home"]):
                h.main()
            saved = self.out / ".config/lite3/arm-home-test.json"
            self.assertEqual(h.json.loads(saved.read_text()), self.home)
            sample.return_value.position_deg.shoulder += 9
            with patch("sys.argv", args), self.assertRaisesRegex(RuntimeError, "偏离基准"):
                h.main()
        self.client.control.assert_not_called()
        self.client.run.assert_not_called()

    def test_attempt_restore_even_when_idle_sample_unavailable(self):
        path = self.out / ".config/lite3/arm-home-test.json"
        path.parent.mkdir(parents=True)
        path.write_text(h.json.dumps(self.home))
        sample = self.client.get_arm_state if h.LEGACY else self.client.arm.sample
        photo = Future()
        photo.set_result(True)
        camera_pool = MagicMock()
        for observed, enabled, moving in [(False, False, False), (True, False, False), (True, True, True)]:
            self.events.clear()
            sample.return_value = SimpleNamespace(observed=observed, motion_enabled=enabled, moving=moving,
                                                  reason=None, position_deg=SimpleNamespace(**self.home))
            with self.subTest(observed=observed, enabled=enabled, moving=moving), \
                    patch.object(h, "ManagedClient") as sdk, patch.object(h, "CameraClient"), \
                    patch.object(h, "show_status", return_value=self.st), patch.object(Path, "home", return_value=self.out), \
                    patch("sys.argv", ["hold_gauge.py", "--robot", "test"]), patch("builtins.input", return_value="yes"), \
                    patch("sys.stdin.isatty", return_value=True), patch.object(h, "termios"), patch.object(h, "tty"), \
                    patch.object(h, "read_key", side_effect=["a", "s", "+", "f", "2", None, "l"]), \
                    patch.object(h, "ThreadPoolExecutor", side_effect=[camera_pool, ThreadPoolExecutor(max_workers=1)]), patch.object(h.arm_adjust, "restore") as restore, \
                    patch.object(h.arm_adjust, "jog") as jog:
                sdk.return_value.__enter__.return_value = self.client
                restore.side_effect = [RuntimeError("复位失败"), self.home]
                jog.return_value = None
                submit = camera_pool.__enter__.return_value.submit
                submit.reset_mock()
                submit.return_value = photo
                h.main()
                submit.assert_called_once()
                self.assertIs(submit.call_args.args[0], h.check_cameras)
                self.assertEqual(restore.call_count, 2)
                jog.assert_called_once()
                self.assertEqual(self.events.count("stand"), 1)
                self.assertEqual(self.events.count("lie"), 1)

    def test_invalid_home(self):
        for angle in (float("nan"), 91, True, "45"):
            with self.assertRaises(ValueError):
                h.arm_adjust.validate_pose(dict(self.home, shoulder=angle))

    def test_previous_arm_warning_does_not_block_lie(self):
        status = ArmStatus(motion_enabled=True, reason=None)
        self.st.arm = status
        self.op.observed_moving = True
        photo = Future()
        photo.set_result(True)
        with patch.object(self.pool, "submit", return_value=photo) as submit:
            self.session(["2", None, "a", "s", "+", "l"])
        submit.assert_called_once()
        self.assertIs(submit.call_args.args[0], h.check_cameras)
        self.ctrl.arm.jog.assert_not_called()
        self.assertEqual(self.events.count("lie"), 1)

    def test_missing_position_keeps_inspection(self):
        self.op.observed_position_deg = None
        self.op.observed_moving = True
        self.session(["l"])
        self.assertEqual(self.events.count("lie"), 1)

    def test_jog_limited_to_home_range(self):
        feedback = SimpleNamespace(observed=True, fresh=True, moving=False,
                                   position_deg=SimpleNamespace(**dict(self.home, shoulder=self.home["shoulder"] + 7)))
        status = ArmStatus(motion_enabled=True, reason=None, cached_feedback=feedback)
        self.st.arm = status
        self.session(["a", "s", "+", "l"])
        self.ctrl.arm.jog.assert_not_called()

    def test_no_moving_calibration(self):
        sample = self.client.get_arm_state if h.LEGACY else self.client.arm.sample
        sample.return_value = SimpleNamespace(observed=True, moving=True, motion_enabled=True,
                                              position_deg=SimpleNamespace(**self.home))
        with self.assertRaisesRegex(RuntimeError, "正在运动"):
            h.arm_adjust.read_idle(self.client)

    def test_idle_until_command(self):
        self.session([None, "s", "+", "l"])
        self.dirs.assert_not_called()
        self.ctrl.arm.jog.assert_not_called()
        self.camera.get_frame.assert_not_called()

    def test_switch_modes_in_one_hold(self):
        frame = Future()
        frame.set_result(object())
        photo = Future()
        photo.set_result(True)
        with patch.object(self.pool, "submit", side_effect=[frame, photo, frame]) as submit, \
                patch.object(h, "display") as display:
            self.session(["3", "2", None, "3", "3", "a", "w", "a", "+", "3", "l"])
        self.assertEqual([c.args[0] for c in submit.call_args_list],
                         [h.read_frame, h.check_cameras, h.read_frame])
        self.assertEqual(display.call_count, 2)
        self.assertEqual(self.events.count("stand"), 1)
        self.assertEqual(self.events.count("lie"), 1)
        self.ctrl.arm.jog.assert_not_called()

    def test_show_cached_angles(self):
        angles = SimpleNamespace(base=1, shoulder=74.09, elbow=3, wrist=4, hand=5)
        state = SimpleNamespace(observed=True, fresh=False, moving=True, age_s=9, position_deg=angles)
        status = self.client.get_arm_status if h.LEGACY else self.ctrl.arm.status
        status.side_effect = [ArmStatus(motion_enabled=True, reason=None, cached_feedback=fb)
                              for fb in (None, state)]
        with patch("builtins.print") as output:
            self.session(["p", "p", "l"])
        log = str(output.call_args_list)
        for label in ("暂无", "已过期", "采样时 moving=True", "shoulder 74.09°", "base", "elbow", "wrist", "hand"):
            self.assertIn(label, log)
        self.client.get_arm_state.assert_not_called()
        self.ctrl.arm.sample.assert_not_called()

    def test_photo_keeps_holding_until_l(self):
        # 时间跳过多轮 60 秒，拍完也不能自动趴下或重复起立。
        photo = Future()
        photo.set_result(True)

        def capture(*args):
            self.events.append("photo")
            return photo

        def key(preview):
            if clock.monotonic.call_count == 2:
                return "2"
            if clock.monotonic.call_count == 4:
                self.events.append("l")
                return "l"
            return None

        with patch.object(self.pool, "submit", side_effect=capture) as submit, \
                patch.object(h, "time") as clock:
            clock.perf_counter.return_value = 0
            clock.monotonic.side_effect = [0, 120, 240, 360]
            self.session(key)
        submit.assert_called_once()
        self.assertIs(submit.call_args.args[0], h.check_cameras)
        end = ["release", "lie"] if h.LEGACY else ["lie", "release"]
        self.assertEqual(self.events, ["stand", "photo", "l", *end])

    def test_repeat_photo_while_standing(self):
        self.fb.standing = True
        self.fb.posture = "standing"
        photo = Future()
        photo.set_result(True)
        with patch.object(self.pool, "submit", return_value=photo) as submit, \
                patch.object(h, "photo_dir", side_effect=[self.out, self.out / "second"]):
            self.session(["2", None, "2", None, "l"])
        self.assertEqual([c.args[1:3] for c in submit.call_args_list],
                         [(self.camera, self.out), (self.camera, self.out / "second")])
        self.assertEqual(self.events.count("stand"), 1)
        self.assertEqual(self.events.count("lie"), 1)

    def test_adjust_then_photo(self):
        busy = DevClientError("Control is owned or stop recovery is in progress")
        self.client.get_arm_state.side_effect = self.ctrl.arm.sample.side_effect = busy
        status = ArmStatus(motion_enabled=True, reason=None)
        self.st.arm = status
        jog = MagicMock(return_value=self.ok)
        self.ctrl.arm.jog = jog
        legacy_run = self.client.run.side_effect
        if h.LEGACY:
            self.client.run.side_effect = lambda a: jog(a) if isinstance(
                a, h.arm_adjust.ArmJog) else legacy_run(a)
        photo = Future()
        photo.set_result(True)
        with patch.object(self.pool, "submit", return_value=photo) as submit, \
                patch.object(h, "photo_dir", return_value=self.out):
            self.session(["a", "s", "-", "-", "2", None, "l"])
        deg = h.arm_adjust.Deg
        if h.LEGACY:
            jog.assert_called_once_with(h.arm_adjust.ArmJog("shoulder", deg(-2), speed=deg(5),
                                                            tolerance=deg(8)))
        else:
            jog.assert_called_once_with(shoulder=deg(-2), speed=deg(5), tolerance=deg(8))
        self.client.get_arm_state.assert_not_called()
        self.ctrl.arm.sample.assert_not_called()
        submit.assert_called_once()
        self.assertEqual(self.events.count("stand"), 1)

    def test_wrist_and_hand_with_stale_cache(self):
        cached = SimpleNamespace(fresh=False)
        status = ArmStatus(motion_enabled=True, reason=None, cached_feedback=cached)
        self.st.arm = status
        self.ctrl.arm.jog.return_value = self.ok
        if h.LEGACY:
            self.client.run.side_effect = lambda action: self.ok if isinstance(
                action, h.arm_adjust.ArmJog) else self.legacy_run(action)
        self.session(["a", "w", "+", "h", "-", "l"])
        if h.LEGACY:
            moves = [(a.joint, a.delta.value) for (a,), _ in self.client.run.call_args_list
                     if isinstance(a, h.arm_adjust.ArmJog)]
        else:
            moves = [(joint, args[joint].value) for _, args in self.ctrl.arm.jog.call_args_list
                     for joint in ("wrist", "hand") if joint in args]
        self.assertEqual(moves, [("wrist", 2), ("hand", -2)])
        self.assertEqual(self.events.count("release"), 1)

    def test_refuse_unsafe_jog(self):
        feedback = SimpleNamespace(observed=True, fresh=True, moving=False,
                                   position_deg=SimpleNamespace(**dict(self.home, wrist=89, hand=44)))
        status = SimpleNamespace(motion_enabled=True, reason=None, cached_feedback=feedback)
        self.st.arm = status
        for obj, attr, value in [(feedback, "observed", False), (status, "motion_enabled", False),
                                 (feedback, "moving", True)]:
            with patch.object(obj, attr, value):
                self.session(["a", "w", "-", "l"])
        self.session(["a", "w", "+", "h", "+", "l"])
        self.ctrl.arm.jog.assert_not_called()

    def test_lost_lease_during_arm_status(self):
        def keys():
            yield "a"
            yield "s"
            self.st.lease_active = False
            yield "+"

        with self.assertRaisesRegex(RuntimeError, "控制权"):
            self.session(keys())
        self.ctrl.arm.jog.assert_not_called()
        self.assertEqual(self.events, ["stand", "release"])

    @unittest.skipUnless((Path(__file__).parent / "dataset54").is_dir(), "需要本地 dataset54 样本")
    def test_live_replay(self):
        # 回放真实样本，确认状态变化后保存两张标注图。
        data = Path(__file__).parent / "dataset54"
        self.camera.get_frame.side_effect = [
            CameraFrame((data / f"s0{i}_a000_arm.jpg").read_bytes(), "arm", "test",
                        **({} if h.LEGACY else dict(sequence=i, max_age_s=2))) for i in (3, 4)]
        deadline = time.monotonic() + 5
        def key(preview):
            if not self.dirs.called:
                return "3"
            self.assertLess(time.monotonic(), deadline)
            time.sleep(0.01)
            return "l" if len(list(self.out.glob("*.jpg"))) == 2 else None

        self.session(key)
        self.assertEqual(sorted(p.stem.split("_")[-1] for p in self.out.glob("*.jpg")),
                         ["high", "normal"])
        self.assertEqual(self.events.count("lie"), 1)

    def test_depth_alongside_gauge_and_photo(self):
        raw = DepthFrame(b"\x90\x01" * (640 * 480), 640, 480, 0.001)
        timing = {} if h.LEGACY else dict(sequence=1, max_age_s=2)
        depth = Future()
        depth.set_result(CameraFrame(b"", "depth", "test", raw, **timing))
        arm, photo = Future(), Future()
        arm.set_result(object())
        photo.set_result(True)
        with patch.object(self.pool, "submit", side_effect=[arm, depth, photo, depth]) as submit, \
                patch.object(h, "display") as gauge, patch("builtins.print") as output:
            self.session(["3", "d", "3", "2", None, None, "d", "l"])
        self.assertEqual([c.args[2] if c.args[0] == h.read_frame else "photo"
                          for c in submit.call_args_list], ["arm", "depth", "photo", "depth"])
        gauge.assert_called_once()
        self.assertEqual(str(output.call_args_list).count("中 0.40 m"), 2)
        self.assertEqual(self.events.count("lie"), 1)

    def test_depth_window_already_closed_keeps_session(self):
        frame = Future()
        frame.set_result(self.depth_frame(2180, 1))
        missing = h.cv2.error("NULL guiReceiver")
        missing.code = h.cv2.Error.StsNullPtr
        with patch.object(self.pool, "submit", return_value=frame), \
                patch.object(h.cv2, "imshow"), patch.object(h.cv2, "destroyWindow", side_effect=missing), \
                patch.object(h, "read_key", side_effect=["d", "q", "l"]):
            h.hold(self.client, lambda ctrl: h.watch(
                self.client, ctrl, self.pool, self.camera, True, self.home))
        self.assertEqual(self.events.count("lie"), 1)

    def test_turn_advice_does_not_block_forward(self):
        # 中央 0.80 m 触发绕行建议，但仍在 0.50 m 近障阈值之外。
        raw = DepthFrame((b"\xd0\x07" * 80 + b"\x20\x03" * 240) * 240, 320, 240, 0.001)
        timing = {} if h.LEGACY else dict(sequence=1, max_age_s=2)
        first = Future()
        first.set_result(CameraFrame(b"", "depth", "test", raw, **timing))
        started = Event()

        def keys():
            yield "up"
            for tick in self.ticks(0.3):
                if started.is_set():
                    break
                yield tick
            self.assertTrue(started.is_set())
            yield None
            yield "l"

        with patch.object(self.pool, "submit", side_effect=[first, Future()]), \
                patch.object(h, "move_once", side_effect=lambda *args: started.set()) as move, \
                patch("builtins.print") as output:
            self.session(keys())
        self.assertIn("建议左转", str(output.call_args_list))
        self.assertEqual(move.call_args.args[2], "up")

    def test_depth_failure_and_retry(self):
        failed, pending = Future(), Future()
        failed.set_exception(ConnectionError("相机断流"))
        with patch.object(self.pool, "submit", side_effect=[failed, pending]), patch("builtins.print") as output:
            self.session(["d", "d", "q", "l"])
        self.assertIn("距离失效", str(output.call_args_list))
        self.assertTrue(pending.cancelled())
        self.assertEqual(self.events.count("lie"), 1)

    def test_l_during_depth_read(self):
        pending = Future()
        with patch.object(self.pool, "submit", return_value=pending) as submit:
            self.session(["d", "l"])
        self.assertEqual(submit.call_args.args[2], "depth")
        self.assertEqual(self.events.count("lie"), 1)

    def test_l_cancels_forward_check_and_requests_lie(self):
        with patch.object(self.pool, "submit", return_value=Future()), patch.object(h, "move_once") as move:
            self.session(["up", "l"])
        move.assert_not_called()
        self.assertEqual(self.events.count("lie"), 1)

    def test_l_acknowledged_during_slow_status(self):
        blocked, acknowledged = Event(), Event()
        status = self.client.get_status if h.LEGACY else self.client.status

        def slow_status():
            blocked.set()
            self.assertTrue(acknowledged.wait(1), "状态查询阻塞了按键确认")
            return self.st

        def keys():
            yield None
            status.side_effect = slow_status
            time.sleep(0.27)
            yield None
            self.assertTrue(blocked.wait(1))
            yield "l"

        def report(message, *args, **kwargs):
            if "收到 l" in message:
                acknowledged.set()

        with patch("builtins.print", side_effect=report):
            self.session(keys())
        self.assertEqual(self.events.count("lie"), 1)

    def test_forward_during_periodic_status(self):
        for case in ("ready", "cancel", "timeout"):
            blocked, resume, started = Event(), Event(), Event()
            status = self.client.get_status if h.LEGACY else self.client.status

            def slow_status():
                blocked.set()
                self.assertTrue(resume.wait(2))
                return self.st

            def keys():
                yield None
                status.side_effect = slow_status
                time.sleep(0.27)
                yield None
                self.assertTrue(blocked.wait(1))
                yield "up"
                yield from self.ticks(0.45 if case == "timeout" else 0.04)
                self.assertFalse(started.is_set())
                if case == "cancel":
                    yield " "
                resume.set()
                yield from self.ticks(0.12)
                yield "l"

            seq = iter(range(1, 20))
            def frame(*args):
                n = next(seq)
                result = Future()
                result.set_result(self.depth_frame(1000 + n, n))
                return result

            status.side_effect = None
            with self.subTest(case=case), patch.object(self.pool, "submit", side_effect=frame), \
                    patch.object(h, "move_once", side_effect=lambda *args: started.set()) as move:
                self.session(keys())
                self.assertEqual(move.call_count, int(case == "ready"))

    def test_l_during_final_forward_status(self):
        blocked, acknowledged = Event(), Event()
        status = self.client.get_status if h.LEGACY else self.client.status

        def slow_status():
            blocked.set()
            self.assertTrue(acknowledged.wait(1))
            return self.st

        def keys():
            yield None
            status.side_effect = slow_status
            yield "up"
            for tick in self.ticks(1):
                if blocked.is_set():
                    break
                yield tick
            self.assertTrue(blocked.is_set())
            yield "l"

        def report(message, *args, **kwargs):
            if "收到 l" in message:
                acknowledged.set()

        with patch.object(self.pool, "submit", return_value=Future()), \
                patch("builtins.print", side_effect=report), patch.object(h, "move_once") as move:
            self.session(keys())
        move.assert_not_called()
        self.assertEqual(self.events.count("lie"), 1)

    def test_l_during_blocked_camera_read(self):
        blocked, resume = Event(), Event()
        def read(*args, **kwargs):
            blocked.set()
            resume.wait(5)
            raise TimeoutError

        self.camera.get_frame.side_effect = read
        try:
            self.session(lambda _: "l" if blocked.wait(0.01) else "2")
            self.assertIn("lie", self.events)
            self.assertFalse(self.st.lease_active)
        finally:
            resume.set()

    def test_first_stand_from_startup(self):
        self.fb.posture = "unknown"
        self.fb.initialization = "awaiting_first_stand"
        self.fb.basic_state, self.fb.gait_state, self.fb.motion_state = 98, 0, 0
        self.session(["l"])
        self.assertEqual(self.events.count("stand"), 1)

    def test_unknown_start_requires_complete_startup_marker(self):
        self.fb.posture = "unknown"
        self.fb.initialization = "awaiting_first_stand"
        self.fb.basic_state, self.fb.gait_state, self.fb.motion_state = 98, 0, 0
        for attr, value in [("initialization", "unknown"), ("basic_state", 1),
                            ("gait_state", 1), ("motion_state", 1)]:
            with patch.object(self.fb, attr, value), self.assertRaisesRegex(RuntimeError, "起始姿态未知"):
                self.session(["a", "l"])
        self.assertFalse(self.events)
        self.client.control.assert_not_called()

    def test_refuse_unsafe_start(self):
        for obj, attr, value in [(self.st, "estop", True), (self.st, "lease_active", True),
                                 (self.fb, "fresh", False), (self.fb, "balanced", False)]:
            with patch.object(obj, attr, value), self.assertRaises(RuntimeError):
                self.session(["l"])
        self.assertFalse(self.events)
        self.client.control.assert_not_called()

    def test_estop_at_l_blocks_lie(self):
        def key(preview):
            self.st.estop = True
            return "l"

        with self.assertRaisesRegex(RuntimeError, "急停"):
            self.session(key)
        self.assertEqual(self.events, ["stand", "release"])

    def test_camera_failure_still_waits_for_l(self):
        failed = Future()
        failed.set_exception(TimeoutError("相机超时"))
        with patch.object(self.pool, "submit", return_value=failed) as submit, \
                patch.object(h, "read_key", side_effect=["3", None, "l"]) as key:
            h.hold(self.client, lambda ctrl: h.watch(
                self.client, ctrl, self.pool, self.camera, False, self.home))
        submit.assert_called_once()
        self.assertEqual(key.call_count, 3)
        self.assertEqual(self.events.count("lie"), 1)

    def test_lost_lease_at_l(self):
        def key(preview):
            self.st.lease_active = False
            return "l"

        with self.assertRaisesRegex(RuntimeError, "控制权"):
            self.session(key)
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
            with patch("sys.argv", ["hold_gauge.py", "--robot", "test"]), self.assertRaisesRegex(SystemExit, "急停"):
                h.main()
            confirm.assert_not_called()
            mkdir.assert_not_called()
        self.client.control.assert_not_called()
        self.client.run.assert_not_called()

    def test_transient_movement_clears_before_stand(self):
        sample = self.client.get_arm_state if h.LEGACY else self.client.arm.sample
        sample.side_effect = [SimpleNamespace(observed=True, moving=moving, motion_enabled=True,
                                              position_deg=SimpleNamespace(**self.home))
                              for moving in (True, False)]
        with patch.object(h.arm_adjust.time, "sleep"):
            self.assertEqual(h.arm_adjust.read_idle(self.client, self.home), self.home)
        self.assertEqual(sample.call_count, 2)

    def test_cancel_before_stand(self):
        sample = self.client.get_arm_state if h.LEGACY else self.client.arm.sample
        sample.return_value = SimpleNamespace(observed=True, moving=False, motion_enabled=True,
                                              position_deg=SimpleNamespace(**self.home))
        self.enterContext(patch.object(Path, "home", return_value=self.out))
        path = self.out / ".config/lite3/arm-home-test.json"
        path.parent.mkdir(parents=True)
        path.write_text(h.json.dumps(self.home))
        with patch.object(h, "ManagedClient") as sdk, patch.object(h, "CameraClient"), \
                patch.object(h, "show_status", return_value=self.st), patch("sys.argv", ["hold_gauge.py", "--robot", "test"]), \
                patch("sys.stdin.isatty", return_value=True), patch("builtins.input", return_value="no"):
            sdk.return_value.__enter__.return_value = self.client
            h.main()
        self.client.control.assert_not_called()
        self.client.run.assert_not_called()

    @unittest.skipIf(h.LEGACY, "连续运动需要 end_drive")
    def test_velocity_refresh_includes_time_spent_waiting_for_ack(self):
        self.stand()
        self.st.dog.velocity = SimpleNamespace(vx=0., vy=0., yaw=0.)
        self.st.server_monotonic = 1.
        self.fb.sample_monotonic = 2.
        stop = Event()
        now = 0.
        calls = []
        def velocity(**kwargs):
            nonlocal now
            calls.append(now)
            now += 0.22
            if len(calls) == 3:
                stop.set()
            return self.st
        def wait(delay):
            nonlocal now
            now += delay
        self.ctrl.dog.velocity.side_effect = velocity
        with patch.object(h, "time", monotonic=lambda: now), patch.object(stop, "wait", wait):
            h.drive_velocity(self.client, self.ctrl, 0.05, None, stop)
        self.assertEqual(calls, [0., 0.22, 0.44])
        self.ctrl.dog.end_drive.assert_called_once()

    @unittest.skipIf(h.LEGACY, "旧协议使用不同的控制权接口")
    def test_ownership_loss_survives_release_failure(self):
        started, released = Event(), Event()
        def moving(*args):
            started.set()
            released.wait(2)
        def release():
            released.set()
            raise RuntimeError("A current control lease is required")
        self.ctrl.stop_and_release.side_effect = release
        def keys():
            yield "left"
            self.assertTrue(started.wait(1))
            self.st.lease_active = False
            self.st.owner = None
            self.st.dog.stop_reason_code = "control_unavailable"
            yield from self.ticks(0.6)
        with h.session_log("test"), patch.object(h, "move_once", side_effect=moving):
            with self.assertRaisesRegex(RuntimeError, "控制权不符"):
                self.session(keys())
        log = (self.out / "session.log").read_text()
        for text in ("lease_active=False", "owner=None", "control_unavailable",
                     "A current control lease is required", "控制权不符"):
            self.assertIn(text, log)
        self.ctrl.stop_and_release.assert_called_once()
        self.ctrl.dog.lie_down.assert_not_called()

    def test_heartbeat_log_only_records_control_routes(self):
        http = h.logging.getLogger("lite3.sdk.http")
        settings = http.level, http.propagate
        with h.session_log("test"):
            http.debug("Control request %s /api/%s", "POST", "control/heartbeat")
            http.debug("Control request /api/%s completed", "control/heartbeat")
            http.debug("Control request /api/%s rejected with HTTP %s", "control/release", 409)
            http.debug("unrelated private data")
        log = (self.out / "session.log").read_text()
        self.assertIn("control/heartbeat completed", log)
        self.assertIn("control/release rejected with HTTP 409", log)
        self.assertNotIn("private data", log)
        self.assertEqual(settings, (http.level, http.propagate))

    def test_session_log_keeps_depth_and_stop_reason(self):
        with self.assertRaisesRegex(RuntimeError, "控制权"), h.session_log("test"):
            print("\r左 1.13 m | 中 0.48 m | 右 0.40 m", end="", flush=True)
            print("\r左 1.18 m | 中 0.51 m | 右 0.46 m", end="", flush=True)
            print("\n取消本次自动调整：停稳后未及时确认方向。")
            raise RuntimeError("控制权不符")
        log = (self.out / "session.log").read_text()
        self.assertIn("中 0.48 m", log)
        self.assertIn("中 0.51 m", log)
        self.assertIn("停稳后未及时确认方向", log)
        self.assertIn("控制权不符", log)
        self.assertNotIn("\r", log)
        self.assertFalse(h.patrol_log.handlers)

    @unittest.skipIf(h.LEGACY, "自动调整需要 end_drive")
    def test_space_cancels_pending_recheck_after_long_wait(self):
        first = Future()
        first.set_result(self.depth_frame(490, 1))
        def keys():
            yield "g"
            yield "d"
            yield "up"
            yield from self.ticks(2.2)
            yield " "
            yield from self.ticks(0.2)
            self.assertEqual(self.events, ["stand"])
            self.ctrl.dog.velocity.assert_not_called()
            yield "l"
        with h.session_log("test"), patch.object(self.pool, "submit", side_effect=[first, Future()]):
            self.session(keys())
        log = (self.out / "session.log").read_text()
        self.assertIn("中 0.49 m", log)
        self.assertIn("持续复查", log)
        self.assertIn("自动调整已取消", log)
        self.assertNotIn("复查超时", log)
        self.assertIn("已确认趴下", log)

    def test_interrupt_only_releases(self):
        with self.assertRaises(KeyboardInterrupt):
            self.session(KeyboardInterrupt)
        self.assertEqual(self.events, ["stand", "release"])

    def test_flicker_keeps_preview_but_limits_output(self):
        states = [dict(status=name, needs_review=False) for name in ("high", "no_gauge")]
        with patch.object(h, "decode"), patch.object(h, "annotate"), \
                patch.object(h, "detect_gauge", side_effect=states * 6), \
                patch.object(h.cv2, "imshow") as preview, patch.object(h.cv2, "imwrite") as save, \
                patch.object(h, "time") as clock, patch("builtins.print") as log:
            clock.monotonic.side_effect = [i / 10 for i in range(10)] + [11, 11.1]
            last, saved = None, {}
            for _ in range(12):
                last = h.display(None, last, saved, self.out, True)
        self.assertEqual(preview.call_count, 12)
        self.assertEqual(log.call_count, 4)
        self.assertEqual(save.call_count, 4)

    def test_preview_stop_keys(self):
        for key in ("3", "d", "q", "l", "\x1b"):
            with patch.object(h.select, "select", return_value=([], [], [])), \
                    patch.object(h.cv2, "waitKey", return_value=ord(key)):
                self.assertEqual(h.read_key(True), key)

    def test_stop_discards_pending_frame_without_lying(self):
        for key in ("q", "3", "\x1b"):
            pending = Future()
            with patch.object(self.pool, "submit", return_value=pending), \
                    patch.object(h, "display") as display, self.assertRaises(KeyboardInterrupt):
                self.session(["3", key, None, KeyboardInterrupt])
            self.assertTrue(pending.cancelled())
            display.assert_not_called()
            self.assertNotIn("lie", self.events)

    def test_q_during_photo_prevents_live_resume(self):
        frame, photo = Future(), Future()
        keys = iter(["3", "2", "q", None, None, "l"])
        def key(preview):
            pressed = next(keys)
            if pressed is None and not photo.done():
                photo.set_result(True)
            return pressed

        with patch.object(self.pool, "submit", side_effect=[frame, photo]) as submit, \
                patch.object(h, "time") as clock:
            clock.perf_counter.return_value = 0
            clock.monotonic.side_effect = range(10)
            self.session(key)
        self.assertEqual(submit.call_count, 2)

    @staticmethod
    def depth_frame(mm, seq):
        raw = DepthFrame(mm.to_bytes(2, "little") * (320 * 240), 320, 240, 0.001)
        timing = {} if h.LEGACY else dict(sequence=seq, max_age_s=2)
        return CameraFrame(b"", "depth", "test", raw, **timing)

    def test_forward_uses_current_preview_without_waiting_for_next_frame(self):
        first, pending = Future(), Future()
        first.set_result(self.depth_frame(2180, 1))
        started = Event()

        def keys():
            yield "d"
            time.sleep(0.11)
            yield None
            yield "up"
            for tick in self.ticks(0.15):
                if started.is_set():
                    break
                yield tick
            self.assertTrue(started.is_set())
            self.assertFalse(pending.cancelled())
            yield None
            yield "l"

        with patch.object(self.pool, "submit", side_effect=[first, pending]), \
                patch.object(h, "move_once", side_effect=lambda *args: started.set()) as move:
            self.session(keys())
        move.assert_called_once()

    def test_forward_only_blocked_by_fresh_near(self):
        for case in ("missing", "blocked", "expired", "disconnect", "timeout", "photo", "near"):
            first = Future()
            if case == "disconnect":
                first.set_exception(ConnectionError("断流"))
            elif case == "timeout":
                first.set_exception(h.CameraClientError("Timed out waiting for the camera frame"))
            elif case not in ("blocked", "photo"):
                first.set_result(self.depth_frame(0 if case == "missing" else 450, 1))

            def keys():
                yield "2" if case == "photo" else "d"
                if case == "expired":
                    time.sleep(h.DEPTH_MAX_AGE + 0.02)
                yield "up"
                yield from self.ticks(0.08)
                yield "l"

            with self.subTest(case=case), patch.object(self.pool, "submit", side_effect=[first, Future()]), \
                    patch.object(h, "move_once") as move, patch("builtins.print") as output:
                self.session(keys())
                if case == "near":
                    self.assertIn("发现近障", str(output.call_args_list))
                    move.assert_not_called()
                else:
                    move.assert_called_once()
                    self.assertEqual(move.call_args.args[2], "up")

    def test_newer_near_vetoes_cached_clear_before_launch(self):
        first, pending = Future(), Future()
        first.set_result(self.depth_frame(2180, 1))

        def keys():
            yield "d"
            time.sleep(0.11)
            yield None
            yield "up"
            pending.set_result(self.depth_frame(450, 2))
            yield from self.ticks(0.06)
            yield "l"

        with patch.object(self.pool, "submit", side_effect=[first, pending, Future()]), \
                patch.object(h, "move_once") as move:
            self.session(keys())
            move.assert_not_called()

    @staticmethod
    def ticks(seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            time.sleep(0.02)
            yield None

    def test_space_cancels_forward_check(self):
        self.camera.get_frame.side_effect = [self.depth_frame(1000+i, i) for i in range(1, 6)]
        def keys():
            yield "up"
            yield " "
            yield from self.ticks(0.35)
            yield "l"
        with patch.object(h, "move_once") as move:
            self.session(keys())
        move.assert_not_called()
        self.assertIn("lie", self.events)

    def test_forward_recovers_from_one_late_depth_read(self):
        for delay in ("late", "timeout", "sdk_timeout", "stale"):
            started, finish = Event(), Event()
            first, delayed, fresh = Future(), Future(), Future()
            first.set_result(self.depth_frame(1000, 1))
            fresh.set_result(self.depth_frame(1200, 3))

            def walk(*args):
                started.set()
                finish.wait(1)

            def keys():
                yield "up"
                yield from self.ticks(0.06)
                self.assertTrue(started.is_set())
                clock.monotonic.return_value = 0.12
                yield None
                clock.monotonic.return_value = 0.45
                yield None
                if delay == "timeout":
                    delayed.set_exception(TimeoutError("取帧超时"))
                elif delay == "sdk_timeout":
                    delayed.set_exception(h.CameraClientError("Timed out waiting for the camera frame"))
                else:
                    if delay == "stale":
                        clock.monotonic.return_value = 0.53
                    delayed.set_result(self.depth_frame(1100, 2))
                yield None
                yield None
                clock.monotonic.return_value = 0.65
                yield None
                finish.set()
                yield from self.ticks(0.05)
                yield "l"

            cancel = self.client.cancel if h.LEGACY else self.ctrl.stop_and_release
            cancel.side_effect = finish.set
            with self.subTest(delay=delay), patch.object(h, "time", wraps=time) as clock, \
                    patch.object(self.pool, "submit", side_effect=[first, delayed, fresh, Future()]), \
                    patch.object(h, "move_once", side_effect=walk) as move:
                clock.monotonic.return_value = 0
                self.session(keys())
                move.assert_called_once()
                cancel.assert_not_called()

    def test_forward_continues_without_depth_then_stops_at_near(self):
        for fault in ("unknown", "disconnect", "repeat", "timeout", "expired"):
            started, cancelled = Event(), Event()
            first, delayed, near = Future(), Future(), Future()
            first.set_result(self.depth_frame(1000, 1))
            near.set_result(self.depth_frame(420, 3))

            def walk(*args):
                started.set()
                if h.LEGACY:
                    cancelled.wait(1)
                else:
                    self.assertTrue(args[-1].wait(1))
                    cancelled.set()

            def keys():
                yield "up"
                yield from self.ticks(0.06)
                self.assertTrue(started.is_set())
                clock.monotonic.return_value = 0.12
                yield None
                clock.monotonic.return_value = 0.2 if fault in ("unknown", "repeat") else 0.9
                yield None
                if fault == "disconnect":
                    delayed.set_exception(ConnectionError("断流"))
                elif fault == "timeout":
                    delayed.set_exception(TimeoutError())
                elif fault == "repeat":
                    delayed.set_result(first.result())
                else:
                    delayed.set_result(self.depth_frame(420 if fault == "expired" else 0, 2))
                yield None
                self.assertFalse(cancelled.is_set())
                clock.monotonic.return_value = 1.2
                yield None
                yield None
                self.assertTrue(cancelled.wait(1))
                yield from self.ticks(0.04)
                yield "l"

            cancel = self.client.cancel if h.LEGACY else self.ctrl.stop_and_release
            cancel.side_effect = cancelled.set
            outcome = self.assertRaisesRegex(RuntimeError, "发现近障") if h.LEGACY else nullcontext()
            with self.subTest(fault=fault), patch.object(h, "time", wraps=time) as clock, \
                    patch.object(self.pool, "submit", side_effect=[first, delayed, near]), \
                    patch.object(h, "move_once", side_effect=walk) as move, outcome:
                clock.monotonic.return_value = 0
                self.session(keys())
            move.assert_called_once()
            self.assertTrue(cancelled.is_set())

    @unittest.skipIf(h.LEGACY, "旧协议没有 end_drive")
    def test_near_stops_only_forward_then_turn_and_reverse(self):
        started, ended, turned, reversed_dog = Event(), Event(), Event(), Event()
        self.st.dog.velocity = SimpleNamespace(vx=0., vy=0., yaw=0.)
        self.st.server_monotonic = 1.
        self.fb.sample_monotonic = 2.
        self.ctrl.stop_and_release.side_effect = ended.set
        self.ctrl.dog.velocity.side_effect = lambda **kw: started.set()
        self.ctrl.dog.end_drive.side_effect = lambda: ended.set()
        self.ctrl.dog.turn_left.side_effect = lambda **kw: turned.set() or self.ok
        self.ctrl.dog.move_backward.side_effect = lambda **kw: reversed_dog.set() or self.ok

        def read(kind, timeout):
            seq = self.camera.get_frame.call_count
            if seq == 1:
                return self.depth_frame(1000, seq)
            self.assertTrue(started.wait(1))
            return self.depth_frame(420 + seq, seq)

        def keys():
            yield "up"
            for tick in self.ticks(1):
                if ended.is_set():
                    break
                yield tick
            self.assertTrue(ended.is_set())
            for key, sent in (("left", turned), ("down", reversed_dog)):
                yield from self.ticks(0.40)
                self.assertTrue(self.st.lease_active)
                self.assertNotIn("lie", self.events)
                yield key
                self.assertTrue(sent.wait(1))
            yield from self.ticks(0.08)
            yield "l"

        self.camera.get_frame.side_effect = read
        self.session(keys())
        self.ctrl.dog.end_drive.assert_called_once()
        self.ctrl.stop_and_release.assert_not_called()
        self.assertEqual(self.events, ["stand", "lie", "release"])

    @unittest.skipIf(h.LEGACY, "连续运动需要 end_drive")
    def test_moving_unknown_uses_velocity_feedback_without_status_poll(self):
        self.st.dog.velocity = SimpleNamespace(vx=0., vy=0., yaw=0.)
        self.st.server_monotonic = 1.
        self.fb.sample_monotonic = 2.
        def velocity(**kwargs):
            self.fb.posture, self.fb.standing, self.fb.motion_ready = "unknown", False, True
            self.st.dog.phase = "moving"
            return self.st
        def stop():
            self.fb.posture, self.fb.standing = "standing", True
            self.st.dog.phase = "ready"
        self.ctrl.dog.velocity.side_effect = velocity
        self.ctrl.dog.end_drive.side_effect = stop
        def keys():
            yield "g"
            yield "down"
            yield from self.ticks(0.2)
            count = self.client.status.call_count
            yield from self.ticks(0.6)
            self.assertEqual(self.client.status.call_count, count)
            self.assertGreaterEqual(self.ctrl.dog.velocity.call_count, 6)
            yield " "
            yield from self.ticks(0.2)
            yield "l"
        self.session(keys())

    @unittest.skipIf(h.LEGACY, "连续运动需要 end_drive")
    def test_g_continuous_all_directions_space_keeps_standing(self):
        self.st.dog.velocity = SimpleNamespace(vx=0., vy=0., yaw=0.)
        self.st.server_monotonic = 1.
        self.fb.sample_monotonic = 2.
        self.camera.get_frame.side_effect = lambda *a, **kw: self.depth_frame(1800, self.camera.get_frame.call_count)
        self.ctrl.dog.move_backward.return_value = self.ok

        def keys():
            yield "g"
            yield "t"
            for n, (key, command) in enumerate([("up", dict(vx=0.05)), ("down", dict(vx=-0.05)),
                                                ("left", dict(yaw=-0.15)), ("right", dict(yaw=0.15))]):
                yield key
                yield from self.ticks(0.9)
                self.ctrl.dog.velocity.assert_called_with(**command, ttl=0.3)
                self.assertEqual(self.ctrl.dog.end_drive.call_count, n)
                yield " "
                yield from self.ticks(0.4)
                self.assertEqual(self.ctrl.dog.end_drive.call_count, n+1)
                self.assertTrue(self.st.lease_active)
                self.assertEqual(self.events, ["stand"])
                self.ctrl.stop_and_release.assert_not_called()
            yield "g"
            yield "down"
            yield from self.ticks(0.1)
            self.ctrl.dog.move_backward.assert_called_once_with(speed=0.05, duration=0.5)
            yield "l"

        self.session(keys())
        self.assertEqual(self.events, ["stand", "lie", "release"])

    @unittest.skipIf(h.LEGACY, "自动调整需要 end_drive")
    def test_g_ignores_turn_until_half_meter_then_rechecks_edge(self):
        self.st.dog.velocity = SimpleNamespace(vx=0., vy=0., yaw=0.)
        self.st.server_monotonic = 1.
        self.fb.sample_monotonic = 2.
        # 左侧整区 UNKNOWN，最外侧 1.30 米，中 0.51 米，右 0.56 米。
        def mm(z, n):
            return z.to_bytes(2, "little") * n
        sent = []
        stopped = []
        at_limit = Event()
        def read(kind, timeout):
            # 触及 0.50 米后，停稳时读数回到 0.51 米，仍可复查左转建议。
            center = 500 if at_limit.is_set() and not stopped else 510
            row = mm(1300, 28) + mm(0, 24) + mm(510, 28) + mm(center, 160) + mm(560, 80)
            raw = DepthFrame(row * 240, 320, 240, 0.001)
            return CameraFrame(b"", "depth", "test", raw,
                               sequence=self.camera.get_frame.call_count, max_age_s=2)
        self.camera.get_frame.side_effect = read
        self.ctrl.dog.velocity.side_effect = lambda **kw: sent.append((self.camera.get_frame.call_count, kw))
        self.ctrl.dog.end_drive.side_effect = lambda: stopped.append(self.camera.get_frame.call_count)

        def keys():
            yield "g"
            yield "d"
            yield from self.ticks(0.16)
            self.assertFalse(sent)
            yield "up"
            yield from self.ticks(0.65)
            self.assertGreaterEqual(len(sent), 3)
            self.assertTrue(all(cmd == dict(vx=0.05, ttl=0.3) for _, cmd in sent))
            self.assertFalse(stopped)
            at_limit.set()
            for tick in self.ticks(1.5):
                if "yaw" in sent[-1][1]:
                    break
                yield tick
            self.assertEqual(len(stopped), 1)
            self.assertGreaterEqual(sent[-1][0], stopped[0] + 2)
            self.assertEqual(sent[-1][1], dict(yaw=-0.20, ttl=0.3))
            yield " "
            yield from self.ticks(0.45)
            self.assertEqual(len(stopped), 2)
            self.assertEqual(self.events, ["stand"])
            yield "l"

        self.session(keys())
        self.ctrl.stop_and_release.assert_not_called()

    @unittest.skipIf(h.LEGACY, "自动调整需要 end_drive")
    def test_g_turns_away_from_near_side_after_center_rebounds(self):
        self.st.dog.velocity = SimpleNamespace(vx=0., vy=0., yaw=0.)
        self.st.server_monotonic = 1.
        self.fb.sample_monotonic = 2.
        commands = []
        def drive(**kw):
            commands.append("forward" if kw.get("vx") else "left" if kw["yaw"] < 0 else "right")
        def read(kind, timeout):
            center = 490 if commands and "stop" not in commands else 510
            row = b"".join(z.to_bytes(2, "little") * n for z, n in ((1040, 80), (center, 160), (480, 80)))
            raw = DepthFrame(row * 240, 320, 240, 0.001)
            return CameraFrame(b"", "depth", "test", raw, sequence=self.camera.get_frame.call_count, max_age_s=2)
        self.camera.get_frame.side_effect = read
        self.ctrl.dog.velocity.side_effect = drive
        self.ctrl.dog.end_drive.side_effect = lambda: commands.append("stop")
        def keys():
            yield "g"
            yield "up"
            for tick in self.ticks(3):
                if commands.count("stop") == 2 and commands[-1] == "forward":
                    break
                yield tick
            yield " "
            yield from self.ticks(0.2)
            yield "l"
        self.session(keys())
        self.assertGreaterEqual(commands.count("left"), 5)
        self.assertEqual([cmd for i, cmd in enumerate(commands) if not i or cmd != commands[i-1]],
                         ["forward", "stop", "left", "stop", "forward", "stop"])

    @unittest.skipIf(h.LEGACY, "自动避障需要 end_drive")
    def test_turn_with_consecutive_fresh_frames_that_expire_between_replies(self):
        self.st.dog.velocity = SimpleNamespace(vx=0., vy=0., yaw=0.)
        self.st.server_monotonic = 1.
        self.fb.sample_monotonic = 2.
        row = b"".join(z.to_bytes(2, "little") * n for z, n in ((1190, 80), (460, 160), (410, 80)))
        raw = DepthFrame(row * 240, 320, 240, 0.001)
        def read(kind, timeout):
            time.sleep(0.16)
            return CameraFrame(b"", "depth", "test", raw, age_s=0.14,
                               sequence=self.camera.get_frame.call_count, max_age_s=2)
        self.camera.get_frame.side_effect = read
        def keys():
            yield "g"
            yield "d"
            yield from self.ticks(0.21)
            yield "up"
            yield from self.ticks(0.95)
            self.ctrl.dog.velocity.assert_called_with(yaw=-0.20, ttl=0.3)
            yield " "
            yield from self.ticks(0.2)
            yield "l"
        self.session(keys())

    @unittest.skipIf(h.LEGACY, "自动避障需要 end_drive")
    def test_ready_without_standing_waits_then_turns(self):
        self.st.dog.velocity = SimpleNamespace(vx=0., vy=0., yaw=0.)
        self.st.server_monotonic = 1.
        self.fb.sample_monotonic = 2.
        row = b"".join(z.to_bytes(2, "little") * n for z, n in ((1190, 80), (460, 160), (410, 80)))
        raw = DepthFrame(row * 240, 320, 240, 0.001)
        def read(kind, timeout):
            return CameraFrame(b"", "depth", "test", raw,
                               sequence=self.camera.get_frame.call_count, max_age_s=2)
        self.camera.get_frame.side_effect = read
        def keys():
            yield "g"
            yield "d"
            yield from self.ticks(0.12)
            yield "up"
            self.fb.standing, self.fb.posture = False, "unknown"
            yield from self.ticks(0.7)
            self.ctrl.dog.velocity.assert_not_called()
            self.assertTrue(self.st.lease_active)
            self.fb.standing, self.fb.posture = True, "standing"
            yield from self.ticks(0.55)
            self.ctrl.dog.velocity.assert_called_with(yaw=-0.20, ttl=0.3)
            yield " "
            yield from self.ticks(0.2)
            yield "l"
        self.session(keys())
        self.ctrl.stop_and_release.assert_not_called()

    @unittest.skipIf(h.LEGACY, "自动调整需要 end_drive")
    def test_g_waits_for_blocked_path_to_reopen(self):
        self.st.dog.velocity = SimpleNamespace(vx=0., vy=0., yaw=0.)
        self.st.server_monotonic = 1.
        self.fb.sample_monotonic = 2.
        clear = Event()
        def read(kind, timeout):
            return self.depth_frame(650 if clear.is_set() else 420, self.camera.get_frame.call_count)
        self.camera.get_frame.side_effect = read
        def keys():
            yield "g"
            yield "d"
            yield from self.ticks(0.15)
            yield "up"
            yield from self.ticks(0.5)
            self.ctrl.dog.velocity.assert_not_called()
            yield "g"
            yield "up"
            clear.set()
            yield from self.ticks(0.6)
            self.ctrl.dog.velocity.assert_called_with(vx=0.05, ttl=0.3)
            yield " "
            yield from self.ticks(0.4)
            self.ctrl.dog.end_drive.assert_called_once()
            self.assertEqual(self.events, ["stand"])
            yield "l"
        self.session(keys())

    @unittest.skipIf(h.LEGACY, "连续运动需要 end_drive")
    def test_space_discards_pending_turn_during_slow_status(self):
        busy, release = Event(), Event()
        def slow_status():
            busy.set()
            release.wait(1.5)
            return self.st
        def keys():
            yield "g"
            yield from self.ticks(0.1)
            self.client.status.side_effect = slow_status
            yield "left"
            yield from self.ticks(0.1)
            self.assertTrue(busy.is_set())
            yield " "
            release.set()
            yield from self.ticks(0.35)
            self.ctrl.dog.velocity.assert_not_called()
            yield "l"
        self.session(keys())

    @unittest.skipIf(h.LEGACY, "连续运动需要 end_drive")
    def test_space_stops_while_depth_analysis_is_blocked(self):
        self.st.dog.velocity = SimpleNamespace(vx=0., vy=0., yaw=0.)
        self.st.server_monotonic = 1.
        self.fb.sample_monotonic = 2.
        self.camera.get_frame.side_effect = lambda *a, **kw: self.depth_frame(1800, self.camera.get_frame.call_count)
        busy, release, stopped = Event(), Event(), Event()
        scan = h.live_obstacle.scan_with_edges
        def blocked(meters):
            busy.set()
            release.wait(1.5)
            return scan(meters)
        self.ctrl.dog.end_drive.side_effect = stopped.set
        def keys():
            yield "g"
            yield "up"
            yield from self.ticks(0.2)
            self.assertTrue(busy.is_set())
            self.assertTrue(self.ctrl.dog.velocity.called)
            yield " "
            self.assertTrue(stopped.wait(0.4))
            release.set()
            yield from self.ticks(0.25)
            yield "l"
        with patch.object(h.live_obstacle, "scan_with_edges", side_effect=blocked):
            self.session(keys())

    @unittest.skipIf(h.LEGACY, "自动调整需要 end_drive")
    def test_recheck_resumes_after_long_outage_after_turn(self):
        self.st.dog.velocity = SimpleNamespace(vx=0., vy=0., yaw=0.)
        self.st.server_monotonic = 1.
        self.fb.sample_monotonic = 2.
        stopped = []
        self.ctrl.dog.end_drive.side_effect = lambda: stopped.append(time.monotonic())
        def read(kind, timeout):
            seq = self.camera.get_frame.call_count
            if not stopped:
                row = b"\xd0\x07" * 80 + b"\xea\x01" * 160 + b"\x20\x03" * 80
                return CameraFrame(b"", "depth", "test", DepthFrame(row*240, 320, 240, 0.001),
                                   sequence=seq, max_age_s=2)
            elapsed = time.monotonic() - stopped[0]
            if elapsed < 1:
                raise TimeoutError("取帧超时")
            return self.depth_frame(0 if elapsed < 2 else 510, seq)
        self.camera.get_frame.side_effect = read
        def keys():
            yield "g"
            yield "d"
            yield from self.ticks(0.15)
            yield "up"
            for tick in self.ticks(5):
                call = self.ctrl.dog.velocity.call_args
                if call and "vx" in call.kwargs:
                    break
                yield tick
            self.ctrl.dog.velocity.assert_called_with(vx=0.05, ttl=0.3)
            self.assertGreaterEqual(time.monotonic() - stopped[0], 2)
            yield " "
            yield from self.ticks(0.2)
            yield "l"
        self.session(keys())
        self.assertEqual(len(stopped), 2)

    @unittest.skipIf(h.LEGACY, "自动调整需要 end_drive")
    def test_g_discards_stale_frames_while_walking_and_rechecking(self):
        self.st.dog.velocity = SimpleNamespace(vx=0., vy=0., yaw=0.)
        self.st.server_monotonic = 1.
        self.fb.sample_monotonic = 2.
        stopped = []
        self.ctrl.dog.end_drive.side_effect = lambda: stopped.append(self.camera.get_frame.call_count)
        row = b"\xd0\x07" * 80 + b"\xa4\x01" * 160 + b"\x20\x03" * 80
        raw = DepthFrame(row * 240, 320, 240, 0.001)

        def read(kind, timeout):
            seq = self.camera.get_frame.call_count
            # 服务端已过期、本地超时、有效近障。停车后再模拟一次持续超过 0.4 秒的丢帧。
            age = {1: 2., 2: 0.6}.get(seq, 0.)
            if stopped and 2 <= seq - stopped[0] <= 6:
                age = 2.
            return CameraFrame(b"", "depth", "test", raw, sequence=seq, age_s=age, max_age_s=2)

        self.camera.get_frame.side_effect = read
        def keys():
            yield "g"
            yield "up"
            for tick in self.ticks(2):
                last = self.ctrl.dog.velocity.call_args
                if last and "yaw" in last.kwargs:
                    break
                yield tick
            self.assertEqual(stopped, [3])
            self.assertGreaterEqual(self.camera.get_frame.call_count, 11)
            self.ctrl.dog.velocity.assert_called_with(yaw=-0.20, ttl=0.3)
            yield " "
            yield from self.ticks(0.15)
            yield "l"

        with patch("builtins.print") as output:
            self.session(keys())
        self.assertNotIn("帧已过期", str(output.call_args_list))
        self.assertNotIn("取消自动调整", str(output.call_args_list))

    @unittest.skipIf(h.LEGACY, "自动调整需要 end_drive")
    def test_auto_turn_only_after_stop_and_resume_after_new_clear_frames(self):
        commands = []
        self.st.dog.velocity = SimpleNamespace(vx=0., vy=0., yaw=0.)
        self.st.server_monotonic = 1.
        self.fb.sample_monotonic = 2.
        def drive(**kw):
            direction = "forward" if kw.get("vx") else "left" if kw["yaw"] < 0 else "right"
            if not commands or commands[-1] != direction:
                commands.append(direction)
        self.ctrl.dog.velocity.side_effect = drive
        self.ctrl.dog.end_drive.side_effect = lambda: commands.append("stop")
        def read(kind, timeout):
            seq = self.camera.get_frame.call_count
            if commands.count("forward") == 2:
                if seq % 2:
                    raise ConnectionError("断流")
                return self.depth_frame(0, seq)
            if not commands or commands.count("stop") >= 2:
                return self.depth_frame(2000, seq)
            row = b"\xd0\x07" * 80 + b"\xa4\x01" * 160 + b"\x20\x03" * 80
            raw = DepthFrame(row * 240, 320, 240, 0.001)
            return CameraFrame(b"", "depth", "test", raw, sequence=seq, max_age_s=2)
        self.camera.get_frame.side_effect = read

        def keys():
            yield "g"
            yield "up"
            for tick in self.ticks(4):
                if commands.count("forward") == 2:
                    break
                yield tick
            yield from self.ticks(0.75)
            self.assertEqual(commands.count("stop"), 2)
            yield " "
            yield from self.ticks(0.12)
            yield "l"

        self.session(keys())
        self.assertEqual(commands, ["forward", "stop", "left", "stop", "forward", "stop"])
        self.ctrl.stop_and_release.assert_not_called()

    @unittest.skipIf(h.LEGACY, "扫描需要 end_drive")
    def test_g_scans_both_sides_before_returning_left_and_resuming(self):
        self.st.dog.velocity = SimpleNamespace(vx=0., vy=0., yaw=0.)
        self.st.server_monotonic = 1.
        self.fb.sample_monotonic = 2.
        self.fb.orientation_deg = SimpleNamespace(yaw=0.)
        commands = []
        def drive(**kw):
            direction = "forward" if kw.get("vx") else "right" if kw["yaw"] > 0 else "left"
            if not commands or commands[-1] != direction:
                commands.append(direction)
        def stop():
            commands.append("stop")
            if commands[-2] in ("left", "right"):
                self.assertEqual(abs(self.ctrl.dog.velocity.call_args.kwargs["yaw"]), 0.15)
            self.fb.orientation_deg.yaw = (-15, 15, -15, -15)[commands.count("stop")-1]
        def read(kind, timeout):
            z = (480, 750, 600, 510, 510)[commands.count("stop")]
            row = b"\x20\x03" * 80 + z.to_bytes(2, "little") * 160 + b"\x20\x03" * 80
            return CameraFrame(b"", "depth", "test", DepthFrame(row*240, 320, 240, 0.001),
                               sequence=self.camera.get_frame.call_count, max_age_s=2)
        self.camera.get_frame.side_effect = read
        self.ctrl.dog.velocity.side_effect = drive
        self.ctrl.dog.end_drive.side_effect = stop
        def keys():
            yield "g"
            yield "d"
            yield from self.ticks(0.15)
            yield "up"
            for tick in self.ticks(13):
                if "forward" in commands:
                    break
                yield tick
            yield " "
            yield from self.ticks(0.2)
            yield "l"
        self.session(keys())
        self.assertEqual(commands, ["left", "stop", "right", "stop", "left", "stop", "forward", "stop"])

    def test_scan_both_sides_then_verify_best_heading(self):
        for left, right, choice in ((0.62, 0.51, "left"), (0.51, 0.62, "up"), (0.50, 0.51, "up")):
            auto = h.Avoidance()
            def pair(distance):
                for _ in range(2):
                    auto.observe_depth(None, distance, set(), auto.after, time.monotonic()+0.4)
            pair(0.48)
            self.assertEqual(auto.direction, "left")
            auto.begin(178)
            self.assertAlmostEqual(auto.duration * 0.15, math.radians(15))
            auto.stopped()
            pair(left)
            self.assertEqual(auto.direction, "right")
            auto.begin(-167)
            self.assertAlmostEqual(auto.duration * 0.15, math.radians(30))
            auto.stopped()
            pair(right)
            self.assertEqual(auto.direction, choice)
            auto.begin(163)
            if choice == "left":
                auto.stopped()
                pair(0.51)
                self.assertEqual(auto.direction, "up")
                auto.begin(-167)

    def test_scan_turns_away_from_blocked_side_and_skips_blocked_return(self):
        for blocked, target in (("left", "right"), ("right", "left")):
            auto = h.Avoidance()
            for _ in range(2):
                auto.observe_depth(None, 0.49, {blocked}, auto.after, time.monotonic()+0.4)
            self.assertEqual(auto.direction, target)
            auto.begin(0)
            auto.stopped()
            for _ in range(2):
                auto.observe_depth(None, 0.60, {blocked}, auto.after, time.monotonic()+0.4)
            self.assertEqual(auto.direction, "up")
        with self.assertRaisesRegex(ValueError, "两侧近障"):
            auto.observe_depth(None, 0.49, {"left", "right"}, auto.after, time.monotonic()+0.4)

    def test_scan_rejects_blocked_sides_and_wrong_heading(self):
        auto = h.Avoidance()
        def pair(distance):
            for _ in range(2):
                auto.observe_depth(None, distance, set(), auto.after, time.monotonic()+0.4)
        pair(0.48)
        auto.begin(0)
        auto.stopped()
        pair(0.5)
        with self.assertRaisesRegex(ValueError, "航向"):
            auto.begin(0)
        auto.begin(-15)
        auto.stopped()
        with self.assertRaisesRegex(ValueError, "两侧"):
            pair(0.49)

    def test_auto_requires_consistent_rechecks_and_limits_turns(self):
        auto = h.Avoidance()
        def observe(direction):
            auto.observe(direction, auto.after, time.monotonic() + 0.4)
        for step in range(3):
            auto.observe("up", auto.after - 0.01, time.monotonic() + 0.4)
            observe("right")
            self.assertIsNone(auto.direction)
            observe("right")
            self.assertEqual(auto.direction, "right")
            auto.begin()
            self.assertEqual(auto.duration, 1.5)
            auto.stopped()
        observe("right")
        observe("right")
        with self.assertRaisesRegex(ValueError, "三次"):
            auto.begin()
        auto.stopped()
        with self.assertRaisesRegex(ValueError, "反转"):
            observe("left")
        with self.assertRaisesRegex(ValueError, "无可用"):
            observe(None)

    @unittest.skipIf(h.LEGACY, "自动调整需要 end_drive")
    def test_auto_turn_repeats_on_near_and_stops_on_interruption(self):
        for fault in ("disconnect", "near_again", "space_turn", "cancel", "moving", "frozen"):
            commands = []
            self.st.dog.velocity = SimpleNamespace(vx=0.05 if fault == "moving" else 0., vy=0., yaw=0.)
            self.st.server_monotonic = 1.
            self.fb.sample_monotonic = 2.

            def drive(**kw):
                direction = "forward" if kw.get("vx") else "right" if kw["yaw"] > 0 else "left"
                if not commands or commands[-1] != direction:
                    commands.append(direction)

            def read(kind, timeout):
                seq = self.camera.get_frame.call_count
                if fault == "disconnect" and commands:
                    raise ConnectionError("断流")
                if fault == "frozen":
                    seq = 1
                if fault == "near_again":
                    if commands in (["right"], ["right", "stop"]) or "left" in commands:
                        return self.depth_frame(1800, seq)
                    if "forward" in commands:
                        row = b"\xd0\x07" * 80 + b"\xea\x01" * 160 + b"\x20\x03" * 80
                        raw = DepthFrame(row * 240, 320, 240, 0.001)
                        return CameraFrame(b"", "depth", "test", raw, sequence=seq, max_age_s=2)
                row = b"\x20\x03" * 80 + b"\xa4\x01" * 160 + b"\xd0\x07" * 80
                raw = DepthFrame(row * 240, 320, 240, 0.001)
                return CameraFrame(b"", "depth", "test", raw, sequence=seq, max_age_s=2)

            def keys():
                yield "g"
                yield "d"
                yield from self.ticks(0.07)
                yield "up"
                if fault == "disconnect":
                    for tick in self.ticks(1):
                        if commands:
                            break
                        yield tick
                    yield from self.ticks(0.6)
                    self.assertEqual(commands, ["right"])
                if fault == "near_again":
                    for tick in self.ticks(4):
                        if commands.count("forward") == 2:
                            break
                        yield tick
                    yield " "
                if fault == "space_turn":
                    for tick in self.ticks(1):
                        if commands:
                            break
                        yield tick
                    self.assertEqual(commands, ["right"])
                    yield " "
                if fault == "cancel":
                    yield " "
                yield from self.ticks(1.5)
                yield "l"

            self.ctrl.dog.velocity.side_effect = drive
            self.ctrl.dog.end_drive.side_effect = lambda: commands.append("stop")
            self.camera.get_frame.side_effect = read
            with self.subTest(fault=fault):
                self.session(keys())
                expected = {"disconnect": ["right", "stop"], "space_turn": ["right", "stop"],
                            "cancel": [], "moving": [], "frozen": [],
                            "near_again": ["right", "stop", "forward", "stop", "left", "stop", "forward", "stop"]}
                self.assertEqual(commands, expected[fault])
                self.ctrl.stop_and_release.assert_not_called()

    @unittest.skipUnless(h.LEGACY, "仅旧协议")
    def test_legacy_never_arms_automatic_turn(self):
        with patch("builtins.print") as output:
            self.session(["g", "l"])
        self.assertIn("不支持自动调整", str(output.call_args_list))

    def test_motion_directions(self):
        for key, name, speed in [("up", "move_forward", 0.1), ("down", "move_backward", 0.1),
                                 ("left", "turn_left", 0.15), ("right", "turn_right", 0.15)]:
            if h.LEGACY:
                self.client.run.side_effect = None
                self.client.run.return_value = self.ok
            else:
                getattr(self.ctrl.dog, name).return_value = self.ok
            if not h.LEGACY and key == "up":
                continue  # 新协议的速度输入由近障停车测试覆盖。
            h.move_once(self.client, self.ctrl, key, 0.1, 1.5)
            if h.LEGACY:
                self.client.run.assert_called_with(h.DogAction(name, speed=speed, duration=1.5))
            else:
                getattr(self.ctrl.dog, name).assert_called_once_with(speed=speed, duration=1.5)

    def test_select_speed_duration_and_resume(self):
        done = Event()
        keys = iter(["v", "t", "t", "down", None, None, "l"])
        def key(preview):
            value = next(keys)
            if value is None:
                self.assertTrue(done.wait(1))
                time.sleep(0.01)
            return value

        with patch.object(h, "move_once", side_effect=lambda *args: done.set()) as move:
            self.session(key)
        move.assert_called_once_with(self.client, None if h.LEGACY else self.ctrl, "down", 0.06, 1.0)
        self.assertIn("lie", self.events)

    def test_cycle_walk_settings(self):
        speeds = (0.05, 0.06, 0.08, 0.10, 0.12, 0.14, 0.15, 0.20, 0.25, 0.30)
        durations = (0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0)
        for steps, (speed, duration) in enumerate(zip(speeds + speeds[:1], durations + durations[:1])):
            with self.subTest(steps=steps), patch.object(h, "ThreadPoolExecutor") as executor:
                restore, move = Future(), Future()
                restore.set_result(self.home)
                move.set_result(None)
                submit = executor.return_value.submit
                submit.side_effect = [restore, move]
                self.session(["v", "t"] * steps + ["down", None, "l"])
                self.assertIs(submit.call_args.args[0], h.move_once)
                self.assertEqual(submit.call_args.args[3:], ("down", speed, duration))

    def test_space_cancels_active_motion(self):
        started, cancelled = Event(), Event()
        def move(*args):
            started.set()
            self.assertTrue(cancelled.wait(2))

        keys = iter(["left", "down", "f", " "])
        def key(preview):
            value = next(keys)
            if value != "left":
                self.assertTrue(started.wait(1))
            return value

        cancel = self.client.cancel if h.LEGACY else self.ctrl.stop_and_release
        cancel.side_effect = cancelled.set
        with patch.object(h, "move_once", side_effect=move) as request, self.assertRaisesRegex(RuntimeError, "取消运动"):
            self.session(key)
        request.assert_called_once()
        self.assertTrue(cancel.called)
        self.assertNotIn("lie", self.events)
        self.assertFalse(self.st.lease_active)

    def test_stationary_retry_does_not_ignore_unsafe_feedback(self):
        self.stand()
        self.fb.standing, self.fb.posture = False, "unknown"
        self.assertIsNone(h.checked_feedback(self.client, holding=True, stationary=True))
        for obj, attr, value in [(self.st, "lease_active", False), (self.st, "estop", True),
                                 (self.fb, "posture", "lying"), (self.fb, "balanced", False),
                                 (self.fb, "fresh", False), (self.st.dog, "phase", "error")]:
            with self.subTest(attr=attr), patch.object(obj, attr, value), self.assertRaises(RuntimeError):
                h.checked_feedback(self.client, holding=True, stationary=True)

    def test_motion_feedback(self):
        self.stand()
        self.fb.standing = False
        self.fb.motion_ready = True
        for phase in ("moving", "ready"):
            self.st.dog.phase = phase
            h.checked_feedback(self.client, holding=True, driving=True)
        with self.assertRaises(RuntimeError):
            h.checked_feedback(self.client, holding=True)
        self.fb.fresh = False
        with self.assertRaises(RuntimeError):
            h.checked_feedback(self.client, holding=True, driving=True)

    def test_arrow_exits_adjustment_after_failed_restore(self):
        state = SimpleNamespace(observed=True, moving=False, fresh=True,
                                position_deg=SimpleNamespace(**self.home))
        started = Event()
        def keys():
            yield "a"
            yield "s"
            self.st.arm = ArmStatus(motion_enabled=True, reason=None, cached_feedback=state)
            yield "down"
            self.assertTrue(started.wait(1))
            yield None
            yield "l"

        with patch.object(h.arm_adjust, "restore", return_value=None), \
                patch.object(h, "move_once", side_effect=lambda *args: started.set()) as move:
            self.session(keys())
        move.assert_called_once()

    def test_slow_restore_keeps_preview_and_cancel(self):
        started, cancelled = Event(), Event()
        def restore(*args):
            started.set()
            cancelled.wait(2)

        def keys():
            self.assertTrue(started.wait(1))
            yield "3"
            yield "up"
            yield " "

        cancel = self.client.cancel if h.LEGACY else self.ctrl.stop_and_release
        cancel.side_effect = cancelled.set
        frame = Future()
        frame.set_result(object())
        with patch.object(h.arm_adjust, "restore", side_effect=restore), \
                patch.object(self.pool, "submit", return_value=frame), patch.object(h, "display") as display, \
                patch.object(h, "move_once") as move, self.assertRaisesRegex(RuntimeError, "取消机械臂"):
            self.session(keys())
        self.assertTrue(display.called)
        self.assertTrue(cancel.called)
        move.assert_not_called()
        self.assertNotIn("lie", self.events)

    def test_no_walk_when_arm_moving(self):
        state = SimpleNamespace(fresh=True, observed=True, moving=True)
        self.st.arm = ArmStatus(motion_enabled=True, reason=None, cached_feedback=state)
        with patch.object(h, "move_once") as move:
            self.session(["down", "l"])
        move.assert_not_called()

    def test_forward_without_static_arm_reading(self):
        # 复位结束时的 moving 只描述当时那次采样，不能永久锁住底盘。
        self.op.observed_moving = True
        self.camera.get_frame.return_value = self.depth_frame(1500, 1)
        sent = Event()
        def forward(**kwargs):
            sent.set()
            return self.ok

        if h.LEGACY:
            self.client.run.side_effect = lambda action: (forward() if isinstance(action, h.DogAction)
                                                          else self.legacy_run(action))
        else:
            self.st.dog.velocity = SimpleNamespace(vx=0., vy=0., yaw=0.)
            self.st.server_monotonic = 1.
            self.fb.sample_monotonic = 2.
            self.ctrl.dog.velocity.side_effect = forward

        def keys():
            yield "up"
            for tick in self.ticks(1):
                if sent.is_set():
                    break
                yield tick
            self.assertTrue(sent.is_set())
            yield from self.ticks(0.6)
            yield "l"

        self.session(keys())
        if h.LEGACY:
            self.client.run.assert_any_call(h.DogAction("move_forward", speed=0.05, duration=0.5))
        else:
            self.ctrl.dog.velocity.assert_called_with(vx=0.05, ttl=0.3)
            self.ctrl.dog.end_drive.assert_called_once()
        self.assertIn("lie", self.events)

    def test_walk_when_restore_completes_during_key_read(self):
        restore, move = Future(), Future()
        def keys():
            restore.set_result(None)
            yield "down"
            move.set_result(None)
            yield None
            yield "l"

        with patch.object(h, "ThreadPoolExecutor") as executor:
            submit = executor.return_value.submit
            submit.side_effect = [restore, move]
            self.session(keys())
        self.assertIs(submit.call_args.args[0], h.move_once)
        self.assertEqual(submit.call_args.args[3], "down")

    def test_active_arm_operation_blocks_walk_without_cache(self):
        op = SimpleNamespace(phase="stopping")
        self.st.arm = ArmStatus(motion_enabled=True, reason=None, hardware_operation=op)
        with patch.object(h, "move_once") as move:
            self.session(["down", "l"])
        move.assert_not_called()

    def test_no_walk_when_last_arm_position_outside_range(self):
        state = SimpleNamespace(fresh=False, observed=True, moving=False,
                                position_deg=SimpleNamespace(**dict(self.home, shoulder=24)))
        self.st.arm = ArmStatus(motion_enabled=True, reason=None, cached_feedback=state)
        with patch.object(h.arm_adjust, "restore", return_value=None), patch.object(h, "move_once") as move:
            self.session(["down", "l"])
        move.assert_not_called()

    def test_arm_already_home(self):
        state = SimpleNamespace(observed=True, moving=False, fresh=True,
                                position_deg=SimpleNamespace(**self.home))
        self.st.arm = ArmStatus(motion_enabled=True, reason=None, cached_feedback=state)
        with patch.object(h.arm_adjust, "restore") as restore:
            self.session(["l"])
        restore.assert_not_called()

    def test_single_key_no_enter(self):
        master, slave = pty.openpty()
        self.addCleanup(os.close, master)
        with os.fdopen(slave, "rb") as terminal, patch("sys.stdin", terminal):
            tty.setcbreak(slave)
            os.write(master, b"\x1b[A\x1b[B\x1bOD\x1bOC ql")
            for key in ("up", "down", "left", "right", " "):
                self.assertEqual(h.read_key(False), key)
            self.assertEqual(h.read_key(False), "q")
            self.assertEqual(h.read_key(False), "l")
            with patch.object(h.cv2, "waitKey", return_value=ord("l")):
                self.assertEqual(h.read_key(True), "l")
