"""Offline diagnostics. All input tests use fake backends, including the child process."""

import sys

sys.dont_write_bytecode = True

from dataclasses import replace
import multiprocessing
import queue
import time
import unittest
from unittest.mock import patch
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from prairieking.controller import ActionExpired, GuardedActuator, KeyLatch, keys_for
from prairieking.safety import Conditions, Permit, SafetyGate
from prairieking.state import Action, Box, Direction, Scene


class FakeKeyboard:
    def __init__(self):
        self.events = []

    def send(self, key, down):
        self.events.append((key, down))


def _fake_worker_entry(connection, statuses, events):
    """Exercise the real worker loop without ever constructing a Windows keyboard."""
    from prairieking import controller
    class FakeDesktop:
        def set_dpi_awareness(self):
            pass

        def bound_window_exists(self, target):
            return True

        def executable(self, pid):
            return "stardew valley.exe"

        def foreground(self, target):
            return True

        def client_box(self, target):
            return Box(0, 0, 480, 360)

        def modifiers_down(self):
            return False

    class QueueKeyboard:
        def send(self, key, down):
            events.put((key, down))

    controller.WindowsDesktop = FakeDesktop
    controller.Win32Keyboard = QueueKeyboard
    from prairieking.windows import GameWindow

    controller.run_input_worker(connection, statuses, GameWindow(1, 123, "test"), (480, 360))


class SafetyTests(unittest.TestCase):
    def setUp(self):
        self.action = Action(Direction.UP_LEFT, Direction.RIGHT)
        self.permit = Permit(1, 10.0, Scene.BATTLE, 0.99)
        self.keyboard = FakeKeyboard()
        self.actuator = GuardedActuator(self.keyboard)

    def test_all_direction_pairs_stay_in_whitelist(self):
        allowed = {"w", "a", "s", "d", "up", "down", "left", "right", "space"}
        for move in Direction:
            for aim in Direction:
                keys = keys_for(Action(move, aim))
                self.assertLessEqual(keys, allowed)
                for opposite in ({"w", "s"}, {"a", "d"}, {"up", "down"}, {"left", "right"}):
                    self.assertFalse(opposite <= keys)

    def test_reject_arbitrary_keys_and_unbounded_lifetime(self):
        with self.assertRaises(ValueError):
            Action("win", Direction.STOP)
        for lifetime in (float("nan"), float("inf"), 0, -1, 1):
            with self.assertRaises(ValueError):
                Action(valid_for=lifetime)

    def test_item_action_uses_only_space_and_expiry_releases_it(self):
        from prairieking.controller import Win32Keyboard
        self.assertEqual(set(Win32Keyboard.SCANS), {"w", "a", "s", "d", "up", "down", "left", "right", "space"})
        action = Action(use_item=True)
        self.assertEqual(keys_for(action), {"space"})
        self.actuator.step(action, self.permit, Conditions(True), 10.01, toggle=True)
        self.assertEqual(self.actuator.latch.held, {"space"})
        self.actuator.step(action, self.permit, Conditions(True), 10.3)
        self.assertFalse(self.actuator.latch.held)
        with self.assertRaises(ValueError):
            Action(use_item="enter")

    def test_default_disarmed_and_expiry_releases(self):
        self.actuator.step(self.action, self.permit, Conditions(True), 10.01)
        self.assertEqual(self.keyboard.events, [])
        self.actuator.step(self.action, self.permit, Conditions(True), 10.02, toggle=True)
        self.assertEqual(self.actuator.latch.held, {"w", "a", "right"})
        self.actuator.step(self.action, self.permit, Conditions(True), 10.2)
        self.assertEqual(self.actuator.latch.held, set())
        self.assertFalse(self.actuator.armed)
        self.assertEqual(len(self.keyboard.events), 6)
        self.assertEqual(self.actuator.latch.sent_count, 6)

    def test_failed_input_is_not_counted_as_sent(self):
        with patch.object(self.keyboard, "send", side_effect=RuntimeError("rejected")):
            with self.assertRaises(RuntimeError):
                self.actuator.step(self.action, self.permit, Conditions(True), 10.02, toggle=True)
        self.assertEqual(self.actuator.latch.sent_count, 0)

    @unittest.skipUnless(sys.platform == "win32", "Windows INPUT structure")
    def test_native_receipt_measures_success_and_rejects_stale_keydown(self):
        import io
        from prairieking import controller

        events = []
        class Send:
            def __call__(self, count, pointer, size):
                events.append((pointer._obj.ki.wScan, pointer._obj.ki.dwFlags))
                return 1
        with patch.object(controller.ctypes, "WinDLL", return_value=SimpleNamespace(SendInput=Send())):
            backend = controller.Win32Keyboard()
        backend.begin_action(self.permit, self.action)
        output = io.StringIO()
        with patch.object(controller.time, "monotonic", side_effect=(10.01, 10.012)), patch.object(sys, "stdout", output):
            backend.send("d", True)
        self.assertEqual(output.getvalue(), "", "The native input path must not block on console output")
        self.assertEqual(backend.last_receipt["send_input_result"], 1)
        self.assertAlmostEqual(backend.last_receipt["latency_ms"], 12)
        self.assertEqual(backend.last_receipt["source_sequence"], self.permit.sequence)
        with patch.object(controller.time, "monotonic", return_value=10.06):
            with self.assertRaisesRegex(RuntimeError, "状态超过 50 毫秒"):
                backend.send("right", True)
        self.assertEqual(len(events), 1)
        with patch.object(controller.time, "monotonic", side_effect=(10.07, 10.071)):
            backend.send("d", False)
        self.assertEqual(len(events), 2, "Cleanup releases must remain possible after expiry")

    def test_deadline_miss_releases_and_accepts_only_a_newer_state(self):
        class SlowKeyboard(FakeKeyboard):
            failed = False

            def send(self, key, down):
                super().send(key, down)
                if down and not self.failed:
                    self.failed = True
                    raise ActionExpired("59.09 ms; released")

        backend = SlowKeyboard()
        actuator = GuardedActuator(backend)
        status = actuator.step(self.action, self.permit, Conditions(True), 10.01, toggle=True)
        self.assertTrue(status.startswith("PAUSED"))
        self.assertFalse(actuator.latch.held)
        self.assertEqual(actuator.expired_count, 1)
        downs = len([event for event in backend.events if event[1]])
        actuator.step(self.action, self.permit, Conditions(True), 10.02, toggle=True)
        self.assertEqual(len([event for event in backend.events if event[1]]), downs)
        fresh = replace(self.permit, sequence=2, captured_at=10.03)
        status = actuator.step(self.action, fresh, Conditions(True), 10.04, toggle=True)
        self.assertEqual(status, "ARMED")
        self.assertTrue(actuator.latch.held)

    def test_failed_cleanup_after_deadline_remains_fatal(self):
        class BrokenRelease(FakeKeyboard):
            def send(self, key, down):
                if down:
                    raise ActionExpired("deadline")
                raise RuntimeError("release failed")

        actuator = GuardedActuator(BrokenRelease())
        with self.assertRaisesRegex(RuntimeError, "release"):
            actuator.step(self.action, self.permit, Conditions(True), 10.01, toggle=True)

    @unittest.skipUnless(sys.platform == "win32", "Windows INPUT structure")
    def test_late_native_receipt_is_released_and_not_reported_as_within_target(self):
        from prairieking import controller

        class Send:
            def __call__(self, count, pointer, size):
                return 1

        with patch.object(controller.ctypes, "WinDLL", return_value=SimpleNamespace(SendInput=Send())):
            backend = controller.Win32Keyboard()
        backend.begin_action(self.permit, self.action)
        with patch.object(controller.time, "monotonic", side_effect=(10.04, 10.05909, 10.06, 10.061)):
            with self.assertRaises(ActionExpired):
                backend.send("a", True)
        self.assertEqual(backend.sent_count, 2)
        self.assertFalse(backend.receipts[0]["within_deadline"])
        self.assertFalse(backend.receipts[-1]["down"])

    def test_each_unsafe_condition_disarms_without_auto_resume(self):
        for change in ({"foreground": False}, {"bound": False}, {"geometry_valid": False},
                       {"modifiers": True}, {"emergency": True}):
            with self.subTest(change=change):
                actuator = GuardedActuator(FakeKeyboard())
                actuator.step(self.action, self.permit, Conditions(True), 10.01, toggle=True)
                actuator.step(self.action, self.permit, replace(Conditions(True), **change), 10.02)
                self.assertFalse(actuator.armed)
                self.assertFalse(actuator.latch.held)
                actuator.step(self.action, self.permit, Conditions(True), 10.03)
                self.assertFalse(actuator.latch.held)

    def test_unknown_unconfident_and_future_observations_rejected(self):
        for change in ({"scene": Scene.UNKNOWN}, {"scene": Scene.BLOCKED},
                       {"confidence": 0.8},
                       {"confidence": float("nan")}, {"captured_at": 11.0}):
            with self.subTest(change=change):
                self.assertIsNotNone(SafetyGate().check(
                    self.action, replace(self.permit, **change), Conditions(True), 10.01))

    def test_first_verified_frame_can_send_without_continuity_wait(self):
        permit = self.permit
        self.assertIsNone(SafetyGate().check(self.action, permit, Conditions(True), 10.01))
        self.actuator.step(self.action, permit, Conditions(True), 10.01, toggle=True)
        self.assertEqual(self.actuator.latch.held, {"w", "a", "right"})

    def test_key_difference_does_not_repeat_down_events(self):
        latch = KeyLatch(self.keyboard)
        latch.apply(self.action)
        latch.apply(self.action)
        self.assertEqual(len(self.keyboard.events), 3)
        latch.apply(Action(Direction.DOWN, Direction.STOP))
        self.assertEqual(latch.held, {"s"})
        latch.release()
        self.assertEqual(latch.held, set())
        self.assertNotIn(("ctrl", False), self.keyboard.events)

    def test_partial_failed_press_is_included_in_cleanup(self):
        class FailingKeyboard(FakeKeyboard):
            def send(self, key, down):
                super().send(key, down)
                if down:
                    raise RuntimeError("simulated partially failed press")

        keyboard = FailingKeyboard()
        latch = KeyLatch(keyboard)
        with self.assertRaises(RuntimeError):
            latch.apply(Action(Direction.UP))
        latch.release()
        self.assertEqual(keyboard.events, [("w", True), ("w", False)])

    def test_worker_process_releases_without_new_frames(self):
        self._check_worker_expiry(fill_status_queue=False)

    def test_full_status_queue_cannot_block_worker_expiry(self):
        self._check_worker_expiry(fill_status_queue=True)


    def _check_worker_expiry(self, fill_status_queue):
        context = multiprocessing.get_context("spawn")
        child, connection = context.Pipe(duplex=False)
        statuses = context.Queue(maxsize=1)
        events = context.Queue()
        process = context.Process(target=_fake_worker_entry, args=(child, statuses, events))
        process.start()
        child.close()
        try:
            statuses.get(timeout=5)  # Ready and disarmed; only a frontend command may arm.
            if fill_status_queue:
                statuses.put("intentionally occupied; parent stops reading")
            now = time.monotonic()
            action = Action(Direction.UP, Direction.RIGHT, valid_for=0.2)
            connection.send((action, Permit(1, now, Scene.BATTLE, 0.99), True))
            observed = [events.get(timeout=3) for _ in range(4)]
            self.assertEqual(set(observed[:2]), {("w", True), ("right", True)})
            self.assertEqual(set(observed[2:]), {("w", False), ("right", False)})
        except queue.Empty:
            self.fail("worker did not press/release the simulated keys before timeout")
        finally:
            try:
                connection.send("close")
            except (OSError, EOFError):
                pass
            connection.close()
            process.join(3)
            if process.is_alive():
                process.terminate()  # This process only has the fake backend.
                process.join(3)
            events.close()
            events.join_thread()
            statuses.close()
            statuses.join_thread()
        self.assertEqual(process.exitcode, 0)


class WorkflowTests(unittest.TestCase):

    def test_bind_empty_title_foreground_window_only_for_allowed_game_process(self):
        from prairieking.windows import WindowsDesktop, GameWindow

        desktop = object.__new__(WindowsDesktop)
        def rectangle(handle, pointer):
            pointer._obj.right, pointer._obj.bottom = 1280, 720
            return True
        desktop.user32 = SimpleNamespace(GetForegroundWindow=lambda: 101,
            IsWindowVisible=lambda handle: True, IsIconic=lambda handle: False,
            GetClientRect=rectangle, GetWindowTextLengthW=lambda handle: 0,
            GetWindowTextW=lambda handle, buffer, length: 0)
        desktop.process_id = lambda handle: 501
        desktop.executable = lambda pid: "stardew valley.exe"
        target = desktop.foreground_game_window()
        self.assertEqual(target, GameWindow(101, 501, "Stardew Valley"))
        self.assertIn("已绑定", desktop.discovery_status)
        desktop.executable = lambda pid: "pycharm64.exe"
        self.assertIsNone(desktop.foreground_game_window())
        self.assertIn("pycharm64.exe", desktop.discovery_status)
        desktop.executable = lambda pid: ""
        self.assertIsNone(desktop.foreground_game_window())
        self.assertIn("无法读取", desktop.discovery_status)

    def test_game_process_without_a_drawable_foreground_window_is_not_bound(self):
        from prairieking.windows import WindowsDesktop

        desktop = object.__new__(WindowsDesktop)
        desktop.user32 = SimpleNamespace(GetForegroundWindow=lambda: 101,
            IsWindowVisible=lambda handle: True, IsIconic=lambda handle: False,
            GetClientRect=lambda handle, pointer: True)
        desktop.process_id = lambda handle: 501
        desktop.executable = lambda pid: "stardew valley.exe"
        self.assertIsNone(desktop.foreground_game_window())
        self.assertIn("等待可用", desktop.discovery_status)

    def test_gamepad_feedback_requires_fresh_input_receipts(self):
        from prairieking.floating_panel import FloatingPanel
        from prairieking.desktop_session import PanelState
        panel = object.__new__(FloatingPanel)
        panel.input_lit, panel.input_epoch = frozenset(), 0
        panel.last_presses, panel.pulse_until = {}, {}
        panel.paint_icon = lambda: None
        with patch("prairieking.floating_panel.time.monotonic", return_value=100):
            panel.update_input_feedback(PanelState(controlling=True))
            self.assertFalse(panel.input_lit)
            receipt = PanelState(input_keys=("w", "right"), input_presses=(("w", 1), ("right", 2)),
                                 input_ack_at=99.99, input_epoch=1)
            panel.update_input_feedback(receipt)
            self.assertEqual(panel.input_lit, {"w", "right"})
        with patch("prairieking.floating_panel.time.monotonic", return_value=100.3):
            panel.update_input_feedback(receipt)
            self.assertFalse(panel.input_lit)

    def test_observation_failure_keeps_traceback_and_original_error(self):
        import io
        from prairieking.desktop_session import DesktopSession

        session = DesktopSession()
        session.control_gate.set()
        output, errors = io.StringIO(), io.StringIO()
        with patch.object(sys, "stdout", output), patch.object(sys, "stderr", errors):
            try:
                raise ValueError("observation failed")
            except ValueError as error:
                session._report_failure(error)
            session._report_failure(RuntimeError("cleanup failed"))
        self.assertFalse(session.control_gate.is_set())
        self.assertIn("ValueError: observation failed", session.view().error)
        self.assertIn("RuntimeError: cleanup failed", session.view().error)
        self.assertIn("观察异常", output.getvalue())
        self.assertIn("Traceback (most recent call last)", errors.getvalue())
        self.assertIn("ValueError: observation failed", errors.getvalue())


if __name__ == "__main__":
    unittest.main()
