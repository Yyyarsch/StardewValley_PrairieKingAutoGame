"""Offline checks for the bounded pre-loss decision window."""

import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from prairieking.state import Action, Box, Direction, GameState, Scene, TacticalAction, TacticalContext, TacticalDecision, Track
from prairieking_training.env import OriginalGameEnv
from prairieking_training.train import load_config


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

    def record(self, time_ms, *, phase="battle", tactic=TacticalAction.KITE_CENTER, forced=False):
        env = self.env
        env.raw["scalars"][12] = time_ms
        env.raw["guidance"]["phase"] = phase
        scene = Scene.BATTLE if phase == "battle" else Scene.BLOCKED
        env.state = GameState(0, time_ms / 1000, 768, 768, scene, self.player)
        fixed = Action(move=Direction.UP)
        env.decision = (TacticalDecision((fixed,), TacticalContext(clearance=(1,) + (-1,) * 7, threat_ttc=.08))
                        if forced else TacticalDecision((Action(),) * 3 + (fixed,), TacticalContext(clearance=(1,) * 8)))
        env._remember_decision(tactic, {"action": [1, 0, 0], "input_ticks": 3})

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

    def test_only_first_loss_includes_one_second_of_native_commands(self):
        for ms in range(0, 1500, 50):
            self.record(ms)
        self.record(1500, forced=True, tactic=TacticalAction.BALANCED)
        first = self.lose()
        history = first["decisions"]
        self.assertEqual([row["time_ms"] for row in history], list(range(550, 1550, 50)))
        self.assertEqual(history[-2]["ppo_tactic"], "KITE_CENTER")
        self.assertIsNone(history[-2]["threat_ttc_ms"])
        self.assertEqual(history[-1], {
            "time_ms": 1500, "position": [32, 82], "safe_directions": 1, "threat_ttc_ms": 80,
            "held_item": 10, "can_use_item": True, "rl_effective": False, "ppo_tactic": None,
            "action": [1, 0, 0], "input_ticks": 3,
        })
        self.assertEqual(first["flags"], ["trap", "item:10", "rule"])
        self.env.raw["scalars"][3] = 10
        self.record(1550)
        self.assertIs(self.lose(), first)
        self.assertEqual(self.env.episode_deaths["by_stage"], {"1-9": 1, "1-10": 1})
        self.assertEqual(len(self.env._loss_window), 0)
        self.assertEqual(json.loads(json.dumps(first, allow_nan=False)), first)
        self.assertIsNone(self.env._deaths(reset=True)["first"])
        self.assertEqual(len(first["decisions"]), 20)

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
                self.record(2000 if boundary == "time_gap" else 100, tactic=None)
                history = self.lose()["decisions"]
                self.assertEqual(len(history), 1)
                self.assertTrue(history[0]["rl_effective"])
                self.assertIsNone(history[0]["ppo_tactic"])  # Pure-rule baseline.

    def test_delayed_nonbattle_loss_does_not_reuse_stale_context(self):
        self.record(0)
        self.record(50, phase="respawn")
        first = self.lose()
        self.assertEqual(first["phase"], "respawn")
        self.assertEqual(first["decisions"], [])
