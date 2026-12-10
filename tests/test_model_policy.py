"""User-run artifact contracts. No desktop, game, remote host or training process."""

import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from prairieking import SURVIVAL_SELECTION
from prairieking.real_observation import OBSERVATION_SIZE, metadata
from prairieking.model_policy import POLICY_FORMAT, ModelPolicy, PolicyUnavailable, load_policy
from prairieking.policy import RulePolicy
from prairieking.state import Action, Box, CombatPreference, Direction, GameState, Scene, Track
from prairieking.navigation import exit_action


def actor_files(folder, timestamp="2026-11-14T00:00:00+00:00", preference=CombatPreference.AIM, selected=True):
    folder.mkdir(parents=True, exist_ok=True)
    output = np.zeros(len(CombatPreference), dtype=np.float32)
    output[preference] = 1
    artifact = folder / "policy.npz"
    np.savez_compressed(artifact, w0=np.zeros((8, OBSERVATION_SIZE), dtype=np.float32),
        b0=np.zeros(8, dtype=np.float32), w1=np.zeros((len(CombatPreference), 8), dtype=np.float32), b1=output)
    document = {"schema": 1, "format": POLICY_FORMAT, "observation": metadata(),
        "layers": [8], "num_timesteps": 200192, "action_repeat": 3, "max_steps": 1800,
        "engine": {"game_version": "1.6.15.24356", "game_sha256": "a" * 64},
        "exported_at": timestamp, "sha256": hashlib.sha256(artifact.read_bytes()).hexdigest()}
    if selected:
        document["evaluation"] = {"selection": SURVIVAL_SELECTION}
    manifest = folder / "policy.json"
    manifest.write_text(json.dumps(document), encoding="utf-8")
    return manifest


class ActorTests(unittest.TestCase):
    def test_exported_actor_preserves_verified_exit_navigation(self):
        with TemporaryDirectory() as directory:
            actor = ModelPolicy(actor_files(Path(directory)))
            state = GameState(1, 1.0, 768, 768, Scene.EXIT,
                Track(0, "player", Box(372, 372, 24, 24), 1),
                destination=(384, 744), exit_direction=Direction.DOWN, tile_size=48,
                native={"origin": "stardew-original", "game_version": "1.6.15.24356"})
            with patch.object(actor, "predict", side_effect=AssertionError("Exit must keep its established controller")):
                self.assertEqual(actor.choose(state), exit_action(state))

    def test_rule_preference_and_pinned_weights_survive_file_replacement(self):
        with TemporaryDirectory() as directory:
            path = actor_files(Path(directory))
            actor = ModelPolicy(path)
            observation = np.zeros(OBSERVATION_SIZE, dtype=np.float32)
            self.assertIs(actor.predict(observation), CombatPreference.AIM)
            actor_files(Path(directory), preference=CombatPreference.LOOT)
            self.assertIs(actor.predict(observation), CombatPreference.AIM)
            self.assertIs(ModelPolicy(path).predict(observation), CombatPreference.LOOT)

    def test_battle_preference_goes_to_rules_and_recalculates_on_fresh_state(self):
        from dataclasses import replace
        with TemporaryDirectory() as directory:
            actor = ModelPolicy(actor_files(Path(directory)))
            state = GameState(1, 1.0, 768, 768, Scene.BATTLE,
                Track(0, "player", Box(372, 372, 24, 24), 1),
                native={"origin": "stardew-original", "game_version": "1.6.15.24356"})
            updated = replace(state, sequence=2, captured_at=1.01)
            with patch("prairieking.model_policy.encode_frame", return_value=np.zeros(728, dtype=np.float32)):
                with patch.object(actor.progression, "choose", side_effect=(Action(Direction.RIGHT), Action(Direction.UP))) as choose:
                    self.assertEqual(actor.choose(state).move, Direction.RIGHT)
                    self.assertEqual(actor.choose(updated).move, Direction.UP)
                    choose.assert_called_with(updated, preference=CombatPreference.AIM, command_seconds=.05)

    def test_newest_local_export_is_selected_and_hash_mismatch_is_rejected(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            actor_files(root / "build/rl/old", "2026-11-13T00:00:00+00:00", CombatPreference.LOOT)
            path = actor_files(root / "build/rl/new", "2026-11-14T00:00:00+00:00", CombatPreference.AIM)
            actor_files(root / "models", "2026-11-15T00:00:00+00:00", selected=False)
            actor, description = load_policy(root)
            self.assertEqual(actor.path, path.resolve())
            self.assertIn("RL", description)
            path.with_suffix(".npz").write_bytes(b"incomplete upload")
            with self.assertRaises(PolicyUnavailable):
                load_policy(root)

    def test_legacy_direct_actor_and_unselected_model_leave_rule_control_enabled(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = actor_files(root / "models")
            document = json.loads(manifest.read_text(encoding="utf-8"))
            document["format"] = "prairieking.numpy_actor.original.v1"
            manifest.write_text(json.dumps(document), encoding="utf-8")
            actor_files(root / "build/rl/unselected", selected=False)
            actor, description = load_policy(root)
            self.assertIsInstance(actor, RulePolicy)
            self.assertIn("当前使用原有规则", description)

    def test_missing_live_features_and_incompatible_schema_do_not_infer(self):
        with TemporaryDirectory() as directory:
            path = actor_files(Path(directory))
            actor = ModelPolicy(path)
            state = GameState(1, 1.0, 768, 768, Scene.BATTLE,
                              Track(0, "player", Box(100, 100, 24, 24), 1))
            with self.assertRaises(PolicyUnavailable):
                actor.choose(state)
            document = json.loads(path.read_text(encoding="utf-8"))
            document["observation"]["schema"] = "another-task"
            path.write_text(json.dumps(document), encoding="utf-8")
            with self.assertRaises(PolicyUnavailable):
                ModelPolicy(path)


if __name__ == "__main__":
    unittest.main()
