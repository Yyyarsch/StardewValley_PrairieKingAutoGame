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
from prairieking.state import Action, Box, Direction, GameState, Scene, TacticalAction, TacticalDecision, Track
from prairieking.navigation import exit_action


def actor_files(folder, timestamp="2026-11-14T00:00:00+00:00", preference=TacticalAction.AGGRESSIVE_AIM, selected=True):
    folder.mkdir(parents=True, exist_ok=True)
    output = np.zeros(len(TacticalAction), dtype=np.float32)
    output[preference] = 1
    artifact = folder / "policy.npz"
    np.savez_compressed(artifact, w0=np.zeros((8, OBSERVATION_SIZE), dtype=np.float32),
        b0=np.zeros(8, dtype=np.float32), w1=np.zeros((len(TacticalAction), 8), dtype=np.float32), b1=output,
        obs_mean=np.zeros(OBSERVATION_SIZE, dtype=np.float32),
        obs_std=np.ones(OBSERVATION_SIZE, dtype=np.float32), clip_obs=np.float32(5))
    document = {"schema": 3, "format": POLICY_FORMAT, "observation": metadata(), "clip_obs": 5.0,
        "layers": [8], "num_timesteps": 200192, "action_repeat": 3, "max_steps": 0,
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
            self.assertIs(actor.predict(observation), TacticalAction.AGGRESSIVE_AIM)
            actor_files(Path(directory), preference=TacticalAction.PRIORITY_LOOT)
            self.assertIs(actor.predict(observation), TacticalAction.AGGRESSIVE_AIM)
            self.assertIs(ModelPolicy(path).predict(observation), TacticalAction.PRIORITY_LOOT)

    def test_tactical_inference_reuses_index_but_replans_native_input_on_fresh_frames(self):
        from dataclasses import replace
        with TemporaryDirectory() as directory:
            actor = ModelPolicy(actor_files(Path(directory)))
            state = GameState(1, 1.0, 768, 768, Scene.BATTLE,
                Track(0, "player", Box(372, 372, 24, 24), 1),
                native={"origin": "stardew-original", "game_version": "1.6.15.24356"})
            updated = replace(state, sequence=2, captured_at=1.01)
            plans = [TacticalDecision((Action(), Action(move), *(Action(),) * 6))
                     for move in (Direction.RIGHT, Direction.UP)]
            with patch("prairieking.model_policy.validate_native"), patch(
                    "prairieking.model_policy.encode_observation", return_value=np.zeros(OBSERVATION_SIZE, dtype=np.float32)
                    ) as encode, patch.object(actor.progression, "plan", side_effect=plans) as plan:
                self.assertEqual(actor.choose(state).move, Direction.RIGHT)
                self.assertEqual(actor.choose(updated).move, Direction.UP)
                plan.assert_called_with(updated, age=0.0, command_seconds=.05)
                encode.assert_called_once_with(state, plans[0].context)

    def test_forced_rule_frame_does_not_infer(self):
        with TemporaryDirectory() as directory:
            actor = ModelPolicy(actor_files(Path(directory)))
            state = GameState(1, 1.0, 768, 768, Scene.BATTLE,
                Track(0, "player", Box(372, 372, 24, 24), 1),
                native={"origin": "stardew-original", "game_version": "1.6.15.24356"})
            action = Action(Direction.DOWN, reason="rule recovery")
            with patch("prairieking.model_policy.validate_native"), patch.object(
                    actor.progression, "plan", return_value=TacticalDecision((action,))
                    ), patch.object(actor, "predict") as predict:
                self.assertEqual(actor.choose(state), action)
                predict.assert_not_called()

    def test_newest_local_export_is_selected_and_hash_mismatch_is_rejected(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            actor_files(root / "build/rl/old", "2026-11-13T00:00:00+00:00", TacticalAction.PRIORITY_LOOT)
            path = actor_files(root / "build/rl/new", "2026-11-14T00:00:00+00:00", TacticalAction.AGGRESSIVE_AIM)
            actor_files(root / "models", "2026-11-15T00:00:00+00:00", selected=False)
            actor, description = load_policy(root)
            self.assertEqual(actor.path, path.resolve())
            self.assertIn("RL", description)
            path.with_suffix(".npz").write_bytes(b"incomplete upload")
            with self.assertRaises(PolicyUnavailable):
                load_policy(root)

    def test_legacy_actor_formats_and_unselected_models_leave_rule_control_enabled(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = actor_files(root / "models")
            document = json.loads(manifest.read_text(encoding="utf-8"))
            document["format"] = "prairieking.numpy_actor.original.v1"
            manifest.write_text(json.dumps(document), encoding="utf-8")
            legacy = actor_files(root / "build/rl/survival")
            document = json.loads(legacy.read_text(encoding="utf-8"))
            document["format"] = "prairieking.numpy_rule_preferences.v1"
            legacy.write_text(json.dumps(document), encoding="utf-8")
            tactical = actor_files(root / "build/rl/tactical_v2")
            document = json.loads(tactical.read_text(encoding="utf-8"))
            document["format"] = "prairieking.numpy_tactical_v2"
            tactical.write_text(json.dumps(document), encoding="utf-8")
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

    def test_numpy_export_matches_all_sb3_predictions(self):
        from gymnasium import spaces
        from stable_baselines3 import PPO
        from prairieking_training.export import export_actor
        from prairieking_training.normalization import CLIP_OBS, CLIP_REWARD, EPSILON, make_normalizer
        from prairieking_training.train import load_config

        config, _ = load_config()
        config["engine"] = {"game_version": "fixture", "game_sha256": "a" * 64}
        actor = PPO("MlpPolicy", None, device="cpu", seed=41, _init_setup_model=False,
                    policy_kwargs={"net_arch": config["net_arch"]})
        actor.observation_space = spaces.Box(-1, 1, shape=(OBSERVATION_SIZE,), dtype=np.float32)
        actor.action_space = spaces.Discrete(8)
        actor.n_envs = 1
        actor._setup_model()
        stats = {"obs_mean": np.linspace(-.4, .4, OBSERVATION_SIZE),
                 "obs_var": np.geomspace(.01, 1, OBSERVATION_SIZE),
                 **{k: np.float64(v) for k, v in dict(obs_count=512, ret_mean=0, ret_var=2, ret_count=512,
                     clip_obs=CLIP_OBS, clip_reward=CLIP_REWARD, epsilon=EPSILON, gamma=config["gamma"]).items()}}
        frozen = make_normalizer(None, config["gamma"], stats, training=False)
        observations = np.random.default_rng(13).uniform(-1, 1, (256, OBSERVATION_SIZE)).astype(np.float32)
        expected, _ = actor.predict(frozen.normalize_obs(observations), deterministic=True)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            export_actor(actor, root, {"origin": "stardew-original", "observation": metadata(),
                         "config": config, "num_timesteps": 512, "sha256": "a" * 64,
                         "source_checkpoint": "fixture.zip"}, stats)
            model = ModelPolicy(root / "policy.json")
            self.assertEqual(model.document["layers"], [128, 128])
            self.assertEqual(model.document["export_action_agreement_samples"], 32)
            self.assertEqual(model.clip_obs, 5)
            np.testing.assert_array_equal(model.obs_mean, stats["obs_mean"].astype(np.float32))
            np.testing.assert_array_equal(model.obs_std, np.sqrt(stats["obs_var"] + EPSILON).astype(np.float32))
            np.testing.assert_array_equal([int(model.predict(o)) for o in observations], expected)


if __name__ == "__main__":
    unittest.main()
