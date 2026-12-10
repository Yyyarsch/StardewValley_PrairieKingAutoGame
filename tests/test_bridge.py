"""User-run contract checks only. No live pipe, game, capture, or native input."""

from copy import deepcopy
from contextlib import contextmanager
from dataclasses import replace
import io
import ctypes
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from prairieking.bridge import BridgeUnavailable, Decoder, LatestBridge
from prairieking.policy import RulePolicy
from prairieking.state import Direction, Scene


def packet():
    patterns = []
    for direction in Direction:
        if direction is Direction.STOP:
            continue
        dx, dy = direction.value
        diagonal = dx != 0 and dy != 0
        ox, oy = 24, 18
        if diagonal:
            ox += dx * 24
            oy += -24 if dy < 0 else 12
        elif dy < 0:
            oy -= 22
        elif dy > 0:
            oy += 10
        else:
            ox += dx * 16
            oy -= 6
        patterns.append({"dx": dx, "dy": dy, "rays": [dict(ox=ox, oy=oy,
                          vx=dx * (300 if diagonal else 480), vy=dy * (300 if diagonal else 480))]})
    return {"protocol": 3, "phase": "battle", "instance": "a" * 32, "encounter": 1, "pid": 42,
            "sequence": 1, "stamp": 1000000, "frequency": 100000,
            "active": True, "read_only": True,
            "player": {"x": 100, "y": 100, "width": 24, "height": 24},
            "enemies": [{"id": 2, "x": 200, "y": 100, "width": 24, "height": 24}],
            "enemy_bullets": [], "pickups": [], "blocked": [0, 15],
            "own_bullet_count": 0,
            "shot_blocked": [],
            "combat": {"sprite_x": 72, "sprite_y": 94, "shot_wait_ms": 0, "shot_interval_ms": 300,
                       "damage": 1, "move_speed": 180, "diagonal_speed": 120, "patterns": patterns},
            "capabilities": dict.fromkeys(("player", "enemies", "enemy_bullets", "pickups", "map", "coin_types_verified"), True),
            "world": {"tile": 48, "width": 768, "height": 768},
            "flags": {"menu": False, "over": False, "restart": 0, "battle": True}, "read_ms": .3}


class ProtocolTests(unittest.TestCase):
    def decode(self, value, decoder=None, pid=42, qpc=10.01, now=100):
        return (decoder or Decoder()).decode(json.dumps(value).encode(), pid, qpc, now)

    def test_first_valid_state_fires_without_a_continuity_gate(self):
        snapshot = self.decode(packet())
        self.assertIs(snapshot.state.scene, Scene.BATTLE)
        self.assertAlmostEqual(snapshot.state.captured_at, 99.99)
        self.assertIs(RulePolicy().choose(snapshot.state).aim, Direction.RIGHT)

    def test_actor_extension_reads_own_bullet_motion_without_filling_legacy_gaps(self):
        legacy = self.decode(packet())
        self.assertIsNone(legacy.state.own_bullets)
        self.assertIsNone(legacy.state.battle_elapsed)
        value = packet()
        value["policy_state"] = {"battle_elapsed_seconds": 2.5, "loot_phase": False,
            "own_bullets": [{"id": 91, "x": 110, "y": 100,
                             "motion_x_per_tick": 8, "motion_y_per_tick": 0}]}
        state = self.decode(value).state
        self.assertEqual(state.battle_elapsed, 2.5)
        self.assertEqual(len(state.own_bullets), 1)
        self.assertEqual(state.own_bullets[0].vx, 480)
        self.assertEqual(state.own_bullets[0].box.width, 12)
        value["policy_state"]["loot_phase"] = "false"
        with self.assertRaises(ValueError):
            self.decode(value)

    def test_owner_clock_order_and_schema_are_enforced(self):
        for change in ({"pid": 43}, {"stamp": 1002000}, {"stamp": 1},
                       {"protocol": 1}, {"read_only": False}, {"sequence": True}):
            value = packet()
            value.update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.decode(value)
        decoder = Decoder()
        self.decode(packet(), decoder)
        with self.assertRaises(ValueError):
            self.decode(packet(), decoder)

    def test_empty_menu_or_inactive_state_never_enables_battle(self):
        value = packet()
        value["active"] = False
        snapshot = self.decode(value)
        self.assertFalse(snapshot.battle)
        self.assertIsNone(snapshot.state.player)
        value = packet()
        value["flags"]["menu"] = True
        self.assertFalse(self.decode(value).battle)

    def test_bridge_errors_remain_read_only_and_reach_the_client(self):
        value = packet()
        value.update(active=False, error="InvalidOperationException: example")
        result = self.decode(value)
        self.assertFalse(result.battle)
        self.assertEqual(result.error, value["error"])

    def test_incomplete_or_unbounded_entities_rejected(self):
        value = packet()
        value["capabilities"]["enemies"] = False
        with self.assertRaises(ValueError):
            self.decode(value)
        value = packet()
        value["enemies"] *= 513
        with self.assertRaises(ValueError):
            self.decode(value)
        value = packet()
        value["enemies"] *= 2
        with self.assertRaises(ValueError):
            self.decode(value)

    def test_coins_do_not_include_other_powerups(self):
        value = packet()
        value["pickups"] = [{"id": i, "x": 200, "y": 100, "coin_value": coin}
                            for i, coin in ((1, 1), (2, 5), (3, 0))]
        self.assertEqual(len(self.decode(value).state.coins), 2)

    def test_motion_uses_identity_and_resets_on_encounter_change(self):
        decoder = Decoder()
        first = packet()
        self.decode(first, decoder)
        second = deepcopy(first)
        second["sequence"], second["stamp"] = 2, 1002000
        second["enemies"][0]["x"] += 2
        result = self.decode(second, decoder, qpc=10.03, now=100.02)
        self.assertAlmostEqual(result.state.enemies[0].vx, 100)
        second["sequence"], second["stamp"], second["encounter"] = 3, 1004000, 2
        second["enemies"][0]["x"] += 2
        result = self.decode(second, decoder, qpc=10.05, now=100.04)
        self.assertEqual(result.state.enemies[0].vx, 0)

    def test_coin_collection_keeps_shooting_and_avoids_immediate_enemy(self):
        value = packet()
        value["enemies"][0]["x"] = 133
        value["pickups"] = [{"id": 3, "x": 250, "y": 100, "coin_value": 1}]
        action = RulePolicy().choose(self.decode(value).state)
        self.assertIs(action.aim, Direction.RIGHT)
        self.assertLess(action.move.value[0], 0)


@unittest.skipUnless(sys.platform == "win32", "Windows overlapped I/O contract")
class PipeReadTests(unittest.TestCase):
    class Operation(ctypes.Structure):
        _fields_ = [("hEvent", ctypes.c_void_p)]

    def test_pending_read_wakes_on_completion_without_polling(self):
        source = LatestBridge()
        calls = []

        def read(handle, buffer, size, received, operation):
            calls.append("read")
            ctypes.memmove(buffer, b"{}\n", 3)
            ctypes.set_last_error(997)
            return False

        def complete(handle, operation, received, wait):
            received._obj.value = 3
            calls.append(("complete", wait))
            return True

        api = SimpleNamespace(ResetEvent=lambda event: True, ReadFile=read,
                              WaitForSingleObject=lambda event, timeout: 0, GetOverlappedResult=complete,
                              CancelIoEx=lambda *args: self.fail("Completed reads must not be cancelled"))
        self.assertEqual(source._read(api, 1, 2, self.Operation), b"{}\n")
        self.assertEqual(calls, ["read", ("complete", False)])

    def test_shutdown_cancels_and_drains_before_releasing_native_buffers(self):
        source = LatestBridge()
        calls = []

        def read(*args):
            ctypes.set_last_error(997)
            source._stop.set()
            return False

        api = SimpleNamespace(ResetEvent=lambda event: True, ReadFile=read,
                              WaitForSingleObject=lambda *args: self.fail("Shutdown must cancel immediately"),
                              CancelIoEx=lambda *args: calls.append("cancel"),
                              GetOverlappedResult=lambda handle, operation, received, wait: calls.append(("drain", wait)))
        with self.assertRaises(BridgeUnavailable):
            source._read(api, 1, 2, self.Operation)
        self.assertEqual(calls, ["cancel", ("drain", True)])


class SessionPermissionTests(unittest.TestCase):
    @contextmanager
    def session(self, age=.005, pid=42):
        from prairieking import desktop_session as module
        from prairieking.state import Box
        from prairieking.windows import GameWindow

        original = Decoder().decode(json.dumps(packet()).encode(), 42, 10.01, 100)
        control = SimpleNamespace(age=age, pid=pid, foreground=True, size=(1280, 720),
                                  phase="battle", encounter=1, changed_map=False)
        controllers = []

        class Source:
            sequence = 0

            def __init__(self, notify=None):
                self.notify = notify

            def start(self):
                return self

            def view(self):
                self.sequence += 1
                state = replace(original.state, sequence=self.sequence,
                                captured_at=time.monotonic() - control.age,
                                scene=Scene.BATTLE if control.phase == "battle" else Scene.EXIT if control.phase == "exit" else Scene.BLOCKED,
                                destination=(384, 744) if control.phase == "exit" else None,
                                exit_direction=Direction.DOWN if control.phase == "exit" else Direction.STOP,
                                obstacles=original.state.obstacles + ((Box(400, 400, 48, 48),) if control.changed_map else ()))
                return replace(original, pid=control.pid, state=state, phase=control.phase,
                               encounter=control.encounter), "fake read-only bridge"

            def close(self):
                pass

        class Desktop:
            discovery_status = "fake foreground unavailable"

            def set_dpi_awareness(self):
                pass

            def foreground_game_window(self):
                return GameWindow(1, 42, "fake") if control.foreground else None

            def client_box(self, target):
                return Box(0, 0, *control.size)

        class Controller:
            status = "DISARMED"
            sent_count = 0
            held_keys = press_sequences = receipts = ()
            ack_at = 0
            closed = False

            def __init__(self, *args):
                self.submissions = []
                controllers.append(self)

            def submit(self, action, state):
                self.submissions.append((action, state))
                self.status = "ARMED"

            def invalidate(self):
                self.status = "DISARMED"

            def close(self):
                self.closed = True

        with patch.object(module, "load_policy", return_value=(RulePolicy(), "isolated rule fixture")), \
                patch.object(module, "LatestBridge", Source), patch.object(module, "WindowsDesktop", Desktop), \
                patch.object(module, "LiveController", Controller), patch.object(sys, "stdout", io.StringIO()):
            session = module.DesktopSession().start()
            try:
                yield session, control, controllers
            finally:
                session.command("stop")
                session.thread.join(2)
                self.assertFalse(session.thread.is_alive())
                self.assertFalse(session.view().error)

    def wait_for(self, predicate):
        deadline = time.monotonic() + 1
        while not predicate() and time.monotonic() < deadline:
            time.sleep(.005)
        self.assertTrue(predicate())

    def test_observation_and_no_never_create_input_worker(self):
        with self.session() as (session, control, controllers):
            self.wait_for(lambda: session.view().offer_id > 0)
            self.assertFalse(controllers)
            session.command("cancel")
            self.wait_for(lambda: session.view().offer_id == 0)
            control.phase = "transition"
            self.wait_for(lambda: not session.view().ready)
            control.changed_map, control.phase = True, "battle"
            self.wait_for(lambda: session.view().ready)
            time.sleep(.03)
            self.assertFalse(session.view().offer_id)
            self.assertFalse(controllers)
            self.assertFalse(session.control_gate.is_set())

    def test_confirmed_stale_state_waits_and_fresh_state_can_send(self):
        with self.session(age=.08) as (session, control, controllers):
            self.wait_for(lambda: session.view().offer_id > 0)
            session.command("takeover", session.view().offer_id)
            time.sleep(.04)
            self.assertFalse(controllers)
            control.age = .005
            self.wait_for(lambda: controllers and controllers[0].submissions)
            self.assertIs(controllers[0].submissions[0][0].aim, Direction.RIGHT)
            session.command("cancel")
            self.wait_for(lambda: controllers[0].closed)
            self.assertFalse(session.control_gate.is_set())

    def test_pid_mismatch_cannot_offer_or_create_worker(self):
        with self.session(pid=43) as (session, control, controllers):
            time.sleep(.04)
            self.assertFalse(session.view().offer_id)
            self.assertFalse(controllers)

    def test_focus_loss_releases_and_resumes_the_same_run_without_another_yes(self):
        with self.session() as (session, control, controllers):
            self.wait_for(lambda: session.view().offer_id > 0)
            session.command("takeover", session.view().offer_id)
            self.wait_for(lambda: controllers and controllers[0].submissions)
            control.foreground = False
            self.wait_for(lambda: controllers[0].closed)
            control.foreground = True
            self.wait_for(lambda: len(controllers) == 2 and controllers[1].submissions)
            self.assertFalse(session.view().offer_id)

    def test_transition_and_exit_keep_consent_across_map_change(self):
        with self.session() as (session, control, controllers):
            self.wait_for(lambda: session.view().offer_id > 0)
            session.command("takeover", session.view().offer_id)
            self.wait_for(lambda: controllers and controllers[0].submissions)
            control.phase = "transition"
            self.wait_for(lambda: not session.view().ready)
            self.assertFalse(session.view().offer_id)
            control.changed_map, control.phase = True, "exit"
            self.wait_for(lambda: any(state.scene is Scene.EXIT for action, state in controllers[0].submissions))
            control.phase = "battle"
            self.wait_for(lambda: session.view().controlling)
            self.assertFalse(session.view().offer_id)
            self.assertEqual(len(controllers), 1)

    def test_game_over_ends_consent_and_new_run_requires_yes(self):
        with self.session() as (session, control, controllers):
            self.wait_for(lambda: session.view().offer_id > 0)
            session.command("takeover", session.view().offer_id)
            self.wait_for(lambda: controllers and controllers[0].submissions)
            control.phase = "game_over"
            self.wait_for(lambda: controllers[0].closed)
            self.assertFalse(session.view().offer_id)
            control.encounter, control.phase = 2, "battle"
            self.wait_for(lambda: session.view().offer_id > 0)
            self.assertEqual(len(controllers), 1)


class ExitNavigationTests(unittest.TestCase):
    def test_exit_conflicting_with_game_over_is_rejected(self):
        value = packet()
        value.update(phase="exit", exit={"x": 384, "y": 744, "dx": 0, "dy": 1}, transit_obstacles=[])
        value["flags"]["over"] = True
        with self.assertRaises(ValueError):
            Decoder().decode(json.dumps(value).encode(), 42, 10.01, 100)

    def test_verified_bottom_exit_sends_movement_without_shooting(self):
        value = packet()
        value.update(phase="exit", exit={"x": 384, "y": 744, "dx": 0, "dy": 1}, transit_obstacles=[])
        value["flags"]["battle"] = False
        value["player"].update(x=372, y=732)
        snapshot = Decoder().decode(json.dumps(value).encode(), 42, 10.01, 100)
        action = RulePolicy().choose(snapshot.state)
        self.assertIs(action.move, Direction.DOWN)
        self.assertIs(action.aim, Direction.STOP)
        self.assertFalse(action.use_item)

    def test_closed_passage_never_blindly_walks_through_a_wall(self):
        value = packet()
        value.update(phase="exit", exit={"x": 384, "y": 744, "dx": 0, "dy": 1}, transit_obstacles=[])
        value["flags"]["battle"] = False
        value["blocked"] = list(range(8 * 16, 9 * 16))
        snapshot = Decoder().decode(json.dumps(value).encode(), 42, 10.01, 100)
        self.assertIs(RulePolicy().choose(snapshot.state).move, Direction.STOP)


if __name__ == "__main__":
    unittest.main()
