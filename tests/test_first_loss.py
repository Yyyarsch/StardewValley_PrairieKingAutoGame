"""Offline checks for the bounded pre-loss decision window."""

import json
from pathlib import Path
import sys
import unittest
from unittest.mock import mock_open, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from prairieking.state import Action, Box, Direction, GameState, Scene, TacticalAction, TacticalContext, TacticalDecision, Track
from prairieking_training.env import OriginalGameEnv
from prairieking_training.train import load_config, record_episode


class FirstLossTests(unittest.TestCase):
    def setUp(self):
        config, _ = load_config("stage2_deathless")
        with patch("prairieking_training.env.OriginalConnection"):
            self.env = OriginalGameEnv(config["environment"], config["rewards"])
        self.env._reset_combat_stats()
        self.env._deaths(reset=True)
        self.env.raw = {"scalars": [0] * 28, "held_item": 10, "effects": [0] * 11, "guidance": {"phase": "battle"}}
        self.env.raw["scalars"][2:4] = [1, 9]
        self.player = Track(0, "player", Box(20, 70, 24, 24), 1)

    def record(self, time_ms, *, phase="battle", tactic=TacticalAction.KITE_CENTER, forced=False,
               move=1, use=0, enemies=(), x=None):
        env = self.env
        env.raw["scalars"][12] = time_ms
        env.raw["guidance"]["phase"] = phase
        scene = Scene.BATTLE if phase == "battle" else Scene.BLOCKED
        player = self.player if x is None else Track(0, "player", Box(x-12, 388, 24, 24), 1)
        env.state = GameState(0, time_ms / 1000, 768, 768, scene, player, enemies=enemies)
        fixed = Action(move=Direction.UP)
        env.decision = (TacticalDecision((fixed,), TacticalContext(clearance=(1,) + (-1,) * 7, threat_ttc=.08))
                        if forced else TacticalDecision((Action(),) * 3 + (fixed,), TacticalContext(clearance=(1,) * 8)))
        env._remember_decision(tactic, {"action": [move, 0, use], "input_ticks": 3}, time_ms + 50)

    def lose(self):
        env = self.env
        env._record_loss(env.raw, env.state, env.decision, "observe", 1)
        return env.episode_deaths["first"]

    def test_boss_route_bullets_count_later_losses_and_exclude_other_causes(self):
        from prairieking_training.evaluate import _combat_metrics
        env = self.env
        self.record(50)
        with patch("prairieking_training.env._likely_cause", side_effect=["bullet", "bullet", "enemy_3", "bullet"]):
            for stage, reason in [((0, 4), "observe"), ((0, 4), "route around blockers"),
                                  ((2, 8), "route around blockers"), ((2, 8), "distant recovery")]:
                env.raw["scalars"][2:4] = stage
                env._record_loss(env.raw, env.state, env.decision, reason, 1)
        metrics = _combat_metrics([{"combat_stats": env.combat_stats}])
        self.assertEqual(metrics["boss_route_bullet_losses"], {"0-4": 1, "2-8": 1})

    def test_only_first_loss_includes_eight_anchors_over_three_seconds(self):
        for ms in range(0, 3500, 50):
            self.record(ms, x=295 if ms < 2100 else 100)
        enemies = tuple(Track(i, "enemy", Box(x, y, 10, 10), 1)
                        for i, (x, y) in enumerate([(20, 20), (30, 600), (450, 600), (470, 600)]))
        self.record(3500, forced=True, tactic=TacticalAction.BALANCED, x=100, enemies=enemies)
        self.assertEqual(len(self.env._loss_window), 60)
        first = self.lose()
        history = first["trace"]
        self.assertEqual([s.split()[0] for s in history],
                         ["-3000ms", "-2000ms", "-1500ms", "-1000ms", "-600ms", "-300ms", "-150ms", "-50ms"])
        self.assertTrue(history[-2].endswith("rl=K"))
        self.assertEqual(history[-1], "-50ms (100,400) e=100 sd=1 ttc=80 q=1/0/1/2 m=U a=0 u=0 rl=-")
        self.assertEqual((first["edge"], first["edge_3s_ago"], first["wall_ms"]), (100, 295, 1450))
        self.assertAlmostEqual(first["rl_ratio"], 59/60, places=3)
        self.assertEqual(first["category"], "route_blunder")
        self.assertEqual(first["flags"], ["trap", "item:10", "rule"])
        self.env.raw["scalars"][3] = 10
        self.record(1550)
        self.assertIs(self.lose(), first)
        self.assertEqual(self.env.episode_deaths["by_stage"], {"1-9": 1, "1-10": 1})
        self.assertEqual(len(self.env._loss_window), 0)
        self.assertEqual(json.loads(json.dumps(first, allow_nan=False)), first)
        self.assertIsNone(self.env._deaths(reset=True)["first"])
        self.assertEqual(len(first["trace"]), 8)

    def test_mutually_exclusive_counts_on_later_lives_and_compact_training_log(self):
        env = self.env
        env.progression.last_reason = "route around blockers"
        self.record(0, move=3, forced=True)
        self.record(50, move=4, forced=True)
        self.assertEqual(self.lose()["category"], "route_blunder")
        env.progression.last_reason = "observe"
        self.record(100, forced=True)  # Unused badge.
        self.lose()
        env.raw["held_item"] = None
        self.record(150, move=0, forced=True)
        self.record(200, forced=True)
        self.lose()
        for ms in range(250, 1250, 50):
            self.record(ms, x=139, forced=True)
        self.lose()
        env.raw["held_item"] = 9
        self.record(1250, x=140, forced=True, use=1)
        self.lose()
        deaths = env.episode_deaths
        self.assertEqual(deaths["by_category"], {"route_blunder": 1, "freeze_or_item": 2,
                                                 "corner_trap": 1, "center_overwhelmed": 1})
        with patch.object(Path, "open", mock_open()) as stream:
            record_episode(Path("."), {"metrics": {"deaths": deaths}})
        entry = json.loads(stream().write.call_args.args[0])
        self.assertEqual(entry["death_cat"], [1, 2, 1, 1])
        self.assertNotIn("trace", entry["metrics"]["deaths"]["first"])
        self.assertTrue(deaths["first"]["trace"])

    def test_approach_from_interior_and_short_history_fallback(self):
        self.env.raw["held_item"] = 5
        for ms in range(0, 1200, 50):
            self.record(ms, x=160 if ms < 500 else 105, forced=True)
        first = self.lose()
        self.assertEqual((first["category"], first["wall_ms"]), ("corner_trap", 700))
        self.assertNotIn("inferred", first["flags"])
        self.env._deaths(reset=True)
        self.record(1200, x=105, forced=True)
        first = self.lose()
        self.assertIn("inferred", first["flags"])
        self.assertIsNone(first["edge_3s_ago"])

    def test_reversal_expires_and_active_buff_is_not_a_missed_item(self):
        env = self.env
        env.raw["effects"][10] = 200
        env.progression.last_reason = "distant recovery"
        self.record(0, move=3, x=320, forced=True)
        for ms in range(50, 1150, 50):
            self.record(ms, move=4, x=320, forced=True)
        self.assertEqual(self.lose()["category"], "center_overwhelmed")

    def test_each_loss_in_multi_life_receipt_is_counted_once(self):
        self.record(0, forced=True)
        env = self.env
        env._record_loss(env.raw, env.state, env.decision, "observe", 2)
        self.assertEqual(env.episode_deaths["by_category"]["freeze_or_item"], 2)
        self.assertEqual(sum(env.episode_deaths["by_category"].values()), 2)

    def test_window_excludes_earlier_rooms_phases_and_episodes(self):
        for boundary in ("new_stage", "transition", "reset", "time_gap"):
            with self.subTest(boundary=boundary):
                self.env._deaths(reset=True)
                self.record(0)
                if boundary == "new_stage":
                    self.env.raw["scalars"][3] += 1
                elif boundary == "transition":
                    self.record(50, phase="transition")
                elif boundary == "reset":
                    self.env._deaths(reset=True)
                self.record(4000 if boundary == "time_gap" else 100, tactic=None)
                first = self.lose()
                history = first["trace"]
                self.assertEqual(len(history), 1)
                self.assertEqual(first["rl_ratio"], 0)
                self.assertTrue(history[0].endswith("rl=-"))

    def test_delayed_nonbattle_loss_does_not_reuse_stale_context(self):
        self.record(0)
        self.record(50, phase="respawn")
        first = self.lose()
        self.assertEqual(first["phase"], "respawn")
        self.assertEqual(first["trace"], [])
        self.assertIn("inferred", first["flags"])
