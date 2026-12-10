"""User-run original training memory contracts. No game, simulator or training run."""

from pathlib import Path
from contextlib import ExitStack, nullcontext, redirect_stderr, redirect_stdout
import copy
import hashlib
from io import StringIO
import json
import sys
from tempfile import TemporaryDirectory
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from prairieking import SURVIVAL_SELECTION
from prairieking_training.evaluate import promotion_reason
from prairieking_training.train import load_config, main, read_bundle, resolve_resume, save_model, trim_terminal_padding
from prairieking_training.memory import MemoryGuard, parse_cgroup_memory
from prairieking_training.env import EVENT_KEYS, NavigationProgress, NavigationStalled, RuleController, STALL_REQUESTS
from prairieking.real_observation import DIRECTIONS, encode_frame, FRAME_SIZE
from prairieking.state import Action, CombatPreference, Direction, Scene


class StartupTests(unittest.TestCase):
    def test_default_uses_rule_preferences_and_a_separate_output(self):
        config, output = load_config()
        self.assertEqual(config["startup"], {"resume": "auto"})
        self.assertEqual(output.name, "original_rule_ppo_survival")
        self.assertEqual(config["session_episodes"], 5)
        self.assertEqual(config["environment"]["max_steps"], 0)

    def test_automatic_start_requires_selection_and_latest_recovers_explicitly(self):
        with TemporaryDirectory() as directory:
            output = Path(directory)
            (output / "train.log").write_text("previous attempt failed before saving", encoding="utf-8")
            self.assertIsNone(resolve_resume(output))
            archive = output / "latest.zip"
            archive.write_bytes(b"fixture only, not a model")
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                resolve_resume(output, "latest")
            (output / "latest.json").write_text(json.dumps({"sha256": hashlib.sha256(archive.read_bytes()).hexdigest()}), encoding="utf-8")
            self.assertEqual(resolve_resume(output, "latest"), archive)
            self.assertIsNone(resolve_resume(output))
            self.assertTrue(archive.is_file())
            best = output / "best_model.zip"
            best.write_bytes(archive.read_bytes())
            best.with_suffix(".json").write_bytes(archive.with_suffix(".json").read_bytes())
            with patch("prairieking_training.train.read_bundle", return_value={"evaluation": None}) as read:
                self.assertIsNone(resolve_resume(output))
                read.return_value = {"evaluation": {"selection": SURVIVAL_SELECTION}}
                self.assertEqual(resolve_resume(output), best)
                self.assertEqual(resolve_resume(output, "latest"), archive)

    def test_cli_replaces_previous_log_and_captures_failing_run(self):
        with TemporaryDirectory() as directory:
            output = Path(directory)
            path = output / "train.log"
            path.write_text("previous run", encoding="utf-8")

            def fail(*_args):
                print("episode 4 reached stage 2/13", flush=True)
                self.assertIn("stage 2/13", path.read_text(encoding="utf-8"))
                print("adapter warning", file=sys.stderr)
                raise RuntimeError("adapter disconnected")

            with patch("prairieking_training.train.load_config", return_value=({}, output)), patch(
                    "prairieking_training.train.run_training", side_effect=fail), redirect_stdout(
                    StringIO()) as console, redirect_stderr(StringIO()) as errors:
                self.assertEqual(main([], write_log=True), 1)
            log = path.read_text(encoding="utf-8")
            self.assertNotIn("previous run", log)
            self.assertIn("stage 2/13", console.getvalue())
            self.assertIn("adapter warning", log)
            self.assertIn("Traceback", log)
            self.assertIn("RuntimeError: adapter disconnected", errors.getvalue())

    def test_complete_pending_checkpoint_precedes_older_committed_and_recovery_pairs(self):
        with TemporaryDirectory() as directory:
            output = Path(directory)
            for name, contents in (("latest", b"old committed"),
                                   ("latest.recovery", b"older recovery"),
                                   ("latest.pending", b"completed pending")):
                archive = output / (name + ".zip")
                archive.write_bytes(contents)
                archive.with_suffix(".json").write_text(
                    json.dumps({"sha256": hashlib.sha256(contents).hexdigest()}), encoding="utf-8")
            self.assertEqual(resolve_resume(output, "latest"), output / "latest.pending.zip")
            self.assertEqual((output / "latest.zip").read_bytes(), b"old committed")
            self.assertEqual((output / "latest.recovery.zip").read_bytes(), b"older recovery")


class TrainingFlowTests(unittest.TestCase):
    def test_both_terminal_reasons_are_accepted_before_the_next_round(self):
        from prairieking_training.train import episode_progress
        # Replace all execution endpoints: no game, network, optimizer or files.
        for mode in ("fresh", "resume", "single", "close_failure", "optimizer_failure", "sampling_failure",
                     "acceptance_failure", "sampling_interrupt", "optimizer_interrupt",
                     "navigation_recovery", "persistent_navigation_stall"):
            with self.subTest(mode=mode):
                config, output = load_config()
                config["session_episodes"] = 3
                if mode == "single":
                    config["session_episodes"] = 1
                model = Mock(num_timesteps=0, _n_updates=0, rollout_buffer=SimpleNamespace(buffer_size=512))
                model.policy.action_net.bias = [0.0] * len(CombatPreference)
                events = []
                attempts = 0

                def complete_episode(_steps, *, callback, **kwargs):
                    nonlocal attempts
                    attempts += 1
                    events.append("PPO")
                    callback._on_rollout_start()
                    if ((mode == "navigation_recovery" and attempts == 2)
                            or (mode == "persistent_navigation_stall" and attempts >= 2)):
                        model.num_timesteps += 3
                        raise NavigationStalled("original exit stayed blocked")
                    if mode in ("sampling_failure", "sampling_interrupt") and model._n_updates:
                        model.num_timesteps += 3
                        if mode == "sampling_interrupt":
                            raise KeyboardInterrupt
                        raise RuntimeError("adapter disconnected")
                    callback.update_in_progress = True
                    if mode == "optimizer_interrupt":
                        raise KeyboardInterrupt
                    if mode == "optimizer_failure":
                        raise RuntimeError("optimizer interrupted")
                    if mode not in ("sampling_failure", "sampling_interrupt"):
                        callback.completed_episodes += 1
                        goal = callback.completed_episodes == 2
                        callback.last_episode = {"terminal_reason": "before_final_boss_defeat" if goal else "game_over",
                                                 "levels": [(0, 0), (1, 12)] if goal else [(0, 0)],
                                                 "r": 50.0 if goal else -26.0}
                        callback.boundary_reached = True
                        callback.padding_steps = 482
                    model.num_timesteps += 512
                    model._n_updates += 4

                model.learn.side_effect = complete_episode
                def accept(*_args):
                    if mode == "acceptance_failure":
                        raise ValueError("acceptance fixture failed")
                    events.append("accepted")
                    metrics = model.learn.call_args.kwargs["callback"].last_episode
                    return {"updates_this_episode": 4, "metrics": metrics, "progress": episode_progress(metrics)}
                vector = Mock()
                vector.env_method.side_effect = lambda method, *args: events.append("restart") if method == "allow_next_episode" else None
                def close():
                    events.append("close")
                    if mode == "close_failure":
                        raise OSError("adapter close failed")
                vector.close.side_effect = close
                connection = Mock()
                connection.hello = {"instance": "original-fixture", "pid": 1,
                                    "game_sha256": "a" * 64, "game_version": "fixture"}
                ppo = Mock(return_value=model)
                ppo.load.return_value = model
                resume = Mock(return_value=output / "latest.zip" if mode in ("resume", "optimizer_interrupt") else None)
                modules = {
                    "torch": SimpleNamespace(set_num_threads=Mock(), no_grad=nullcontext),
                    "stable_baselines3": SimpleNamespace(PPO=ppo),
                    "stable_baselines3.common": SimpleNamespace(),
                    "stable_baselines3.common.callbacks": SimpleNamespace(BaseCallback=object),
                    "stable_baselines3.common.logger": SimpleNamespace(configure=Mock(
                        return_value=SimpleNamespace(name_to_value={"train/approx_kl": .003}))),
                    "stable_baselines3.common.vec_env": SimpleNamespace(
                        DummyVecEnv=Mock(return_value=vector)),
                }
                with ExitStack() as stack:
                    stack.enter_context(patch.dict(sys.modules, modules))
                    replacements = {
                        "prairieking_training.train.load_config": Mock(return_value=(config, output)),
                        "prairieking_training.train.resolve_resume": resume,
                        "prairieking_training.train.read_bundle": Mock(return_value={"num_timesteps": 0}),
                        "prairieking_training.train.save_model": Mock(side_effect=lambda _model, _output, name, *_args, **_kwargs: events.append(name)),
                        "prairieking_training.train.accept_episode": Mock(side_effect=accept),
                        "prairieking_training.train.record_episode": Mock(side_effect=lambda *_args: events.append("record")),
                        "prairieking_training.train.copy_checkpoint": Mock(),
                        "prairieking_training.train.parameter_fingerprint": Mock(side_effect=(f"weights-{i}" for i in range(20))),
                        "prairieking_training.env.OriginalConnection": Mock(return_value=connection),
                        "prairieking_training.memory.MemoryGuard": Mock(),
                    }
                    for target, replacement in replacements.items():
                        stack.enter_context(patch(target, replacement))
                    save = replacements["prairieking_training.train.save_model"]
                    if mode in ("fresh", "resume", "close_failure"):
                        self.assertEqual(main([]), 2 if mode == "close_failure" else 0)
                        expected = ["PPO", "latest", "accepted", "record", "restart",
                                    "PPO", "latest", "accepted", "record", "restart",
                                    "PPO", "latest", "accepted", "record", "close"]
                        self.assertEqual(events, expected)
                        self.assertTrue(all(call.args[2] == "latest" and not call.kwargs.get("publish")
                                            for call in save.call_args_list))
                        self.assertEqual(model.learn.call_count, 3)
                        self.assertEqual(model._n_updates, 12)
                        self.assertEqual(model.num_timesteps, 90)  # Terminal padding is never counted.
                        self.assertEqual(model.rollout_buffer.buffer_size, 512)
                    elif mode == "optimizer_failure":
                        with self.assertRaisesRegex(RuntimeError, "optimizer interrupted"):
                            main([])
                        self.assertEqual(events, ["PPO", "close"])
                        save.assert_not_called()
                    elif mode == "sampling_failure":
                        with self.assertRaisesRegex(RuntimeError, "adapter disconnected"):
                            main([])
                        self.assertEqual(events, ["PPO", "latest", "PPO", "latest", "close"])
                        self.assertEqual(model._n_updates, 4)  # Completed updates survive sampling failure.
                    elif mode == "sampling_interrupt":
                        self.assertEqual(main([]), 0)
                        self.assertEqual(events, ["PPO", "latest", "PPO", "latest", "close"])
                        self.assertEqual(model._n_updates, 4)
                    elif mode == "optimizer_interrupt":
                        self.assertEqual(main([]), 0)
                        self.assertEqual(events, ["PPO", "close"])
                        save.assert_not_called()
                    elif mode == "single":
                        self.assertEqual(main([]), 0)
                        self.assertEqual(events, ["PPO", "latest", "accepted", "record", "close"])
                        model.learn.assert_called_once()
                    elif mode == "acceptance_failure":
                        with self.assertRaisesRegex(ValueError, "acceptance fixture failed"):
                            main([])
                        self.assertEqual(events, ["PPO", "latest", "close"])
                    elif mode == "navigation_recovery":
                        self.assertEqual(main([]), 0)
                        self.assertEqual(model.learn.call_count, 4)
                        self.assertEqual(model.num_timesteps, 93)
                        self.assertEqual(events, ["PPO", "latest", "accepted", "record", "restart",
                                                  "PPO", "latest",
                                                  "PPO", "latest", "accepted", "record", "restart",
                                                  "PPO", "latest", "accepted", "record", "close"])
                    elif mode == "persistent_navigation_stall":
                        with self.assertRaisesRegex(NavigationStalled, "original exit stayed blocked"):
                            main([])
                        self.assertEqual(model.learn.call_count, 5)
                        self.assertEqual(events.count("accepted"), 1)
                        self.assertEqual(events[-2:], ["latest", "close"])
                    self.assertEqual(vector.env_method.call_args_list[0].args, ("set_episode_limit", 1))
                    self.assertEqual(model.policy.action_net.bias[CombatPreference.BALANCED],
                                     0.0 if mode in ("resume", "optimizer_interrupt") else 2.0)
                    vector.reset.assert_not_called()
                    vector.close.assert_called_once()


class CheckpointRecoveryTests(unittest.TestCase):
    def test_record_episode_keeps_each_saved_pair_when_latest_advances(self):
        from prairieking_training.train import record_episode
        with TemporaryDirectory() as directory:
            output = Path(directory)
            for episode in (1, 2):
                content = f"checkpoint {episode}".encode("utf-8")
                (output / "latest.zip").write_bytes(content)
                (output / "latest.json").write_text(
                    json.dumps({"sha256": hashlib.sha256(content).hexdigest()}), encoding="utf-8")
                record_episode(output, {"checkpoint": f"runs/test/episode_{episode:02d}.zip"})
            histories = (output / "episodes.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(histories), 2)
            for episode, entry in enumerate(histories, 1):
                archive = output / json.loads(entry)["checkpoint"]
                self.assertEqual(archive.read_bytes(), f"checkpoint {episode}".encode("utf-8"))
                self.assertEqual(json.loads(archive.with_suffix(".json").read_text(encoding="utf-8"))["sha256"],
                                 hashlib.sha256(archive.read_bytes()).hexdigest())

    def test_model_promotion_prioritizes_finishing_without_losing_lives(self):
        reference = {"deathless_pre_final_boss_rate": 0.0, "pre_final_boss_rate": 1.0,
                     "mean_stages_reached": 13.0, "mean_lives_lost": 2.0, "mean_return": 5.0,
                     "item_pickup_rate": 0.5, "goal_seconds_by_seed": {2000000: 100.0}}
        cases = (
            ({"deathless_pre_final_boss_rate": 1.0, "goal_seconds_by_seed": {2000000: 120.0}},
             "deathless_pre_final_boss_rate"),
            ({"mean_lives_lost": 3.0, "item_pickup_rate": 1.0, "mean_return": 100.0}, None),
            ({"mean_lives_lost": 1.0, "mean_stages_reached": 12.0}, None),
            ({"mean_lives_lost": 1.0, "goal_seconds_by_seed": {2000000: 120.0}}, "mean_lives_lost"),
            ({"goal_seconds_by_seed": {2000000: 99.0}, "item_pickup_rate": 0.0}, "paired_goal_seconds"),
            ({"goal_seconds_by_seed": {2000000: 101.0}, "item_pickup_rate": 1.0}, None),
            ({"item_pickup_rate": 0.6}, "item_pickup_rate"),
            ({}, None),
        )
        for changes, reason in cases:
            with self.subTest(changes=changes):
                self.assertEqual(promotion_reason(reference, {**reference, **changes}), reason)

    def test_evaluation_publishes_only_a_winner_against_the_rule_baseline(self):
        from prairieking_training import evaluate as evaluation
        config, output = load_config()
        candidate = output / "runs/test/episode_01.zip"
        document = {"config": config, "training_contract": {}, "num_timesteps": 512,
                    "ppo_updates": 4, "sha256": "checkpoint"}
        baseline = {"deathless_pre_final_boss_rate": 0.0, "pre_final_boss_rate": 1.0,
                    "mean_stages_reached": 13.0, "mean_lives_lost": 2.0, "mean_return": 5.0,
                    "item_pickup_rate": 0.5, "goal_seconds_by_seed": {2000000: 100.0}}
        modules = {"torch": SimpleNamespace(set_num_threads=Mock()), "stable_baselines3": SimpleNamespace(PPO=Mock())}
        for losses, status in ((3.0, "kept"), (1.0, "promoted")):
            with self.subTest(losses=losses), ExitStack() as stack:
                stack.enter_context(patch.dict(sys.modules, modules))
                stack.enter_context(patch("prairieking_training.train.read_bundle", return_value=document))
                stack.enter_context(patch("prairieking_training.train.resolve_selected_model", return_value=None))
                stack.enter_context(patch("prairieking_training.memory.MemoryGuard"))
                save = stack.enter_context(patch("prairieking_training.train.save_model"))
                replay = stack.enter_context(patch.object(
                    evaluation, "evaluate", side_effect=[{**baseline, "mean_lives_lost": losses}, baseline]))
                console = stack.enter_context(redirect_stdout(StringIO()))
                self.assertEqual(evaluation.main([str(candidate), "--promote"]), 0)
                self.assertIsNone(replay.call_args_list[-1].args[0])
                result = json.loads(console.getvalue())
                self.assertEqual(result["promotion"]["status"], status)
                if status == "promoted":
                    self.assertEqual(save.call_args.args[1:3], (output, "best_model"))
                    self.assertEqual(save.call_args.kwargs["report"]["selection"], SURVIVAL_SELECTION)
                else:
                    save.assert_not_called()

    def test_acceptance_requires_a_real_terminal_updated_parameters_and_verified_reload(self):
        from prairieking_training.train import accept_episode
        config, output = load_config()
        model = Mock(num_timesteps=512, _n_updates=4)
        for reason, event in (("game_over", "game_over"), ("before_final_boss_defeat", "pre_final_boss")):
            metrics = {"terminal_reason": reason, "time_limit": False,
                       "game_over": 0, "pre_final_boss": 0, "victory": 0}
            metrics[event] = 1
            document = {"num_timesteps": 512, "ppo_updates": 4,
                        "checkpoint_validation": {"reload": True, "parameters_equal": True, "optimizer_finite": True},
                        "training_episode": {"source": "original-ppo-training", "updates_this_episode": 4,
                                             "num_timesteps": 512, "ppo_updates": 4,
                                             "parameters_changed": True, "metrics": metrics}}
            with patch("prairieking_training.train.read_bundle", return_value=document):
                self.assertEqual(accept_episode(output / "latest.zip", config, model)["metrics"], metrics)
                document["training_episode"]["parameters_changed"] = False
                with self.assertRaisesRegex(ValueError, "acceptance failed"):
                    accept_episode(output / "latest.zip", config, model)
                document["training_episode"]["parameters_changed"] = True
                metrics["time_limit"] = True
                with self.assertRaisesRegex(ValueError, "acceptance failed"):
                    accept_episode(output / "latest.zip", config, model)

    def test_real_checkpoint_roundtrip_without_environment_or_optimizer_updates(self):
        import psutil
        if psutil.virtual_memory().available < 1536 * 1024**2:
            self.skipTest("Checkpoint serialization check needs 1536 MiB available memory")
        import numpy as np
        import random
        import torch
        from gymnasium import spaces
        from stable_baselines3 import PPO
        from prairieking_training.train import parameter_fingerprint
        # Network/serialization fixture only: no environment, reset, step,
        # learn or optimizer update, and nothing is exported for deployment.
        model = PPO("MlpPolicy", None, n_steps=512, batch_size=64, n_epochs=4, device="cpu",
                    policy_kwargs={"net_arch": [64, 64]}, seed=42, _init_setup_model=False)
        model.observation_space = spaces.Box(-1, 1, shape=(1456,), dtype=np.float32)
        model.action_space = spaces.Discrete(len(CombatPreference))
        model.n_envs = 1
        model._setup_model()
        for parameter in model.policy.parameters():
            model.policy.optimizer.state[parameter] = {
                "step": torch.tensor(0.0), "exp_avg": torch.zeros_like(parameter),
                "exp_avg_sq": torch.zeros_like(parameter)}
        config, _ = load_config()
        config["engine"] = {"game_sha256": "a" * 64, "game_version": "serialization-fixture"}
        with TemporaryDirectory() as directory:
            output = Path(directory)
            python_rng, numpy_rng = random.getstate(), np.random.get_state()
            torch_rng = torch.random.get_rng_state().clone()
            save_model(model, output, "latest", config)
            self.assertEqual(random.getstate(), python_rng)
            np.testing.assert_array_equal(np.random.get_state()[1], numpy_rng[1])
            self.assertEqual(np.random.get_state()[2:], numpy_rng[2:])
            self.assertTrue(torch.equal(torch.random.get_rng_state(), torch_rng))
            document = read_bundle(output / "latest.zip", config)
            self.assertTrue(document["checkpoint_validation"]["reload"])
            restored = PPO.load(str(output / "latest.zip"), device="cpu")
            self.assertIsNone(restored.get_env())
            self.assertTrue(restored.policy.optimizer.state)
            self.assertEqual(parameter_fingerprint(restored), parameter_fingerprint(model))
            self.assertEqual(restored._n_updates, 0)

    def test_interrupted_manifest_commit_keeps_a_resumable_pair_and_export_failure_is_separate(self):
        from prairieking_training import train
        config, _ = load_config()
        config["engine"] = {"game_sha256": "a" * 64, "game_version": "fixture"}
        model = Mock(num_timesteps=512, _n_updates=4)
        model.policy.state_dict.return_value = {}
        model.policy.optimizer.state = {}
        with TemporaryDirectory() as directory:
            output = Path(directory)
            model.save.side_effect = lambda filename, **_kw: Path(filename).write_bytes(str(model._n_updates).encode())
            real_replace = train.os.replace
            def interrupted(source, target):
                if Path(source).name == "latest.pending.json":
                    raise OSError("interrupted manifest commit")
                return real_replace(source, target)
            with patch("prairieking_training.train.importlib.metadata.version", return_value="fixture"), patch(
                    "prairieking_training.train.verify_checkpoint",
                    return_value={"reload": True, "parameters_equal": True, "optimizer_finite": True}):
                save_model(model, output, "latest", config)
                model._n_updates = 8
                with patch("prairieking_training.train.os.replace", side_effect=interrupted):
                    with self.assertRaisesRegex(OSError, "manifest"):
                        save_model(model, output, "latest", config)
                # A previously committed pair is retained even between the two replaces.
                self.assertEqual(read_bundle(output / "latest.recovery.zip")["ppo_updates"], 4)
                recovered = resolve_resume(output, "latest")
                self.assertEqual(read_bundle(recovered)["ppo_updates"], 8)
                with patch("prairieking_training.export.export_actor", side_effect=ValueError("export fixture failed")):
                    save_model(model, output, "latest", config, publish=True)
                self.assertEqual(read_bundle(output / "latest.zip")["ppo_updates"], 8)
                self.assertFalse((output / "latest.recovery.zip").exists())


def rule_packet():
    """A protocol fixture only; no stepping, physics or game simulation."""
    scalars = [0] * 28
    scalars[12] = 1000
    return {"schema": 1, "origin": "stardew-original", "phase": "battle",
        "width": 768, "height": 768, "player": [372, 372, 24, 24], "scalars": scalars,
        "enemies": [{"id": 1, "x": 120, "y": 120, "width": 48, "height": 48, "health": 1, "kind": 0}],
        "enemy_bullets": [], "own_bullets": [], "pickups": [], "store": [],
        "tiles": [0] * 256, "effects": [0] * 11, "held_item": -1,
        "guidance": {"phase": "battle", "exit": None, "blocked": [0], "shot_blocked": [7], "transit_obstacles": [],
            "combat": {"sprite_x": 360, "sprite_y": 360, "shot_wait_ms": 0, "shot_interval_ms": 300,
                "damage": 1, "move_speed": 180, "diagonal_speed": 120,
                "patterns": [{"dx": d.value[0], "dy": d.value[1],
                    "rays": [{"ox": 24, "oy": 18, "vx": d.value[0] * 480, "vy": d.value[1] * 480}]}
                    for d in Direction if d is not Direction.STOP]}}}


class RuleControllerTests(unittest.TestCase):
    def test_native_type_six_units_are_all_attack_targets(self):
        packet = rule_packet()
        packet["enemies"] = [dict(packet["enemies"][0], id=i, kind=6, health=1) for i in range(3)]
        state = RuleController().state(packet)
        self.assertEqual(len(state.enemies), 3)
        self.assertTrue(all(t.kind == "enemy" and t.health == 1 for t in state.enemies))

    def test_preference_selects_rule_priorities_without_exposing_native_actions(self):
        teacher = RuleController()
        teacher.policy = Mock()
        teacher.policy.choose.return_value = Action(Direction.UP, Direction.RIGHT)
        action, state = teacher.choose(rule_packet(), CombatPreference.AIM)
        self.assertEqual(action.tolist(), [1, 4, 0])
        teacher.policy.choose.assert_called_once_with(state, age=0.0, command_seconds=.05, preference=CombatPreference.AIM)
        self.assertEqual(state.captured_at, 1.0)
        self.assertEqual(state.scene, Scene.BATTLE)
        self.assertEqual(state.obstacles[0].x, 0)
        self.assertEqual(state.shot_obstacles[0].x, 336)

    def test_velocity_comes_from_native_game_time_and_resets(self):
        teacher = RuleController()
        packet = rule_packet()
        teacher.state(packet)
        next_packet = copy.deepcopy(packet)
        next_packet["scalars"][12] = 1050
        next_packet["enemies"][0]["x"] += 3
        self.assertAlmostEqual(teacher.state(next_packet).enemies[0].vx, 60)
        teacher.reset()
        self.assertEqual(teacher.state(next_packet).enemies[0].vx, 0)

    def test_missing_native_guidance_is_rejected(self):
        packet = rule_packet()
        del packet["guidance"]
        with self.assertRaisesRegex(ValueError, "Missing original rule guidance"):
            RuleController().state(packet)


class ShopChoiceTests(unittest.TestCase):
    def packet(self, coins=30, lives=3):
        raw = rule_packet()
        raw["scalars"][0:2] = [lives, coins]
        raw["scalars"][17] = 1
        raw["guidance"]["phase"] = "exit"
        raw["guidance"]["exit"] = {"x": 384, "y": 744, "dx": 0, "dy": 1}
        raw["store"] = [{"id": 0, "kind": 0, "price": 10, "x": 216, "y": 312},
                        {"id": 5, "kind": 5, "price": 10, "x": 312, "y": 312},
                        {"id": 6, "kind": 6, "price": 15, "x": 504, "y": 312}]
        return raw

    def test_selects_affordable_damage_upgrade_and_does_not_buy_twice(self):
        teacher = RuleController()
        raw = self.packet()
        teacher.choose(raw)
        self.assertIn("type=6", teacher.last_reason)
        bought = copy.deepcopy(raw)
        bought["scalars"][1] = 15
        bought["store"] = raw["store"][:2]
        teacher.choose(bought)
        self.assertIn("purchase observed", teacher.last_reason)
        teacher.choose(bought)
        self.assertIn("choice completed", teacher.last_reason)

    def test_low_lives_prioritizes_life_and_zero_budget_skips(self):
        teacher = RuleController()
        teacher.choose(self.packet(lives=1))
        self.assertIn("type=5", teacher.last_reason)
        teacher = RuleController()
        teacher.choose(self.packet(coins=0, lives=20))
        self.assertIn("no affordable", teacher.last_reason)

    def offset_shop_packet(self, player=(65, 358, 24, 24)):
        # Geometry regression fixture, not an exact recording of the user's
        # shop: its log did not contain product or merchant rectangles.
        raw = self.packet(coins=11, lives=4)
        raw["player"] = list(player)
        raw["enemies"] = []
        raw["scalars"][2:4] = [0, 2]
        raw["store"] = [{"id": 3, "kind": 3, "price": 8, "x": 372, "y": 312},
                        {"id": 0, "kind": 0, "price": 10, "x": 432, "y": 312},
                        {"id": 6, "kind": 6, "price": 15, "x": 492, "y": 312}]
        raw["guidance"]["transit_obstacles"] = [
            {"x": 348, "y": 288, "width": 48, "height": 48},
            {"x": 408, "y": 288, "width": 48, "height": 48},
            {"x": 468, "y": 288, "width": 48, "height": 48},
            {"x": 384, "y": 240, "width": 48, "height": 48}]
        return raw

    def test_shop_routes_to_offset_product_while_preserving_other_obstacles(self):
        teacher = RuleController()
        raw = self.offset_shop_packet()
        original = copy.deepcopy(raw)
        action, state = teacher.choose(raw)
        self.assertNotEqual(action[0], 0)
        self.assertEqual(list(action[1:]), [0, 0])
        self.assertIn("type=0", teacher.last_reason)
        self.assertIn("target=(432, 312)", teacher.last_reason)
        self.assertNotIn("blocked", teacher.last_reason)
        self.assertEqual(raw, original)
        self.assertEqual(len(state.obstacles), 5)  # Map tile, three products, merchant.

    def test_shop_final_turn_aligns_with_product_instead_of_blocked_tile_centre(self):
        teacher = RuleController()
        # x=456 would touch the right-hand product; first align to x=432.
        action, _ = teacher.choose(self.offset_shop_packet(player=(444, 348, 24, 24)))
        self.assertEqual(action[0], DIRECTIONS.index(Direction.LEFT))
        self.assertIn("waypoint=(432, 360)", teacher.last_reason)
        # Both surrounding tile centres (408 and 456) are blocked by products,
        # but the actual selected contact point (432,312) has a clear approach.
        action, _ = teacher.choose(self.offset_shop_packet(player=(420, 348, 24, 24)))
        self.assertEqual(action[0], DIRECTIONS.index(Direction.UP))
        self.assertIn("waypoint=(432, 312)", teacher.last_reason)

    def test_shop_does_not_remove_a_merchant_overlapping_the_selected_approach(self):
        teacher = RuleController()
        raw = self.offset_shop_packet()
        raw["guidance"]["transit_obstacles"][-1] = {
            "x": 420, "y": 300, "width": 48, "height": 48}
        action, _ = teacher.choose(raw)
        self.assertEqual(list(action), [0, 0, 0])
        self.assertIn("destination is blocked", teacher.last_reason)

    def test_shop_keeps_moving_near_item_until_purchase_is_observed(self):
        controller = RuleController()
        # A player box near the reported sprite location and selected product.
        raw = self.offset_shop_packet(player=(472, 303.5, 24, 24))
        raw["scalars"][1] = 17
        action, _ = controller.choose(raw)
        self.assertEqual(action.tolist(), [DIRECTIONS.index(Direction.RIGHT), 0, 0])
        self.assertIn("step into the selected item", controller.last_reason)
        raw["scalars"][1] = 2
        raw["store"].pop()
        controller.choose(raw)
        self.assertIn("purchase observed", controller.last_reason)

    def test_shop_crosses_purchase_target_without_reversing(self):
        for blocked in (True, False):
            with self.subTest(blocked=blocked):
                controller = RuleController()
                raw = self.offset_shop_packet()
                raw["scalars"][1:4] = [18, 2, 6]
                raw["store"][1]["price"] = raw["store"][2]["price"] = 19
                if not blocked:
                    del raw["guidance"]["transit_obstacles"][1]
                # Fixed observations on both sides of x=372. The contact
                # command must retain its direction after crossing the point.
                for x in (358.5, 367.5):
                    raw["player"] = [x, 300, 24, 24]
                    action, _ = controller.choose(raw)
                    self.assertEqual(action[0], DIRECTIONS.index(Direction.RIGHT))
                raw["player"][0] = 376.5
                action, _ = controller.choose(raw)
                if blocked:
                    self.assertIn("contact path became blocked", controller.last_reason)
                else:
                    self.assertEqual(action[0], DIRECTIONS.index(Direction.RIGHT))
                    raw["player"][0] = 385.5
                    controller.choose(raw)
                    self.assertIn("contact attempt ended without purchase", controller.last_reason)
                self.assertEqual(raw["scalars"][1], 18)
                controller.choose(raw)
                self.assertIn("choice completed", controller.last_reason)


class OriginalRewardObservationTests(unittest.TestCase):
    @staticmethod
    def reward_packet(kind, duration):
        packet = rule_packet()
        packet["enemies"] = []
        packet["phase"] = packet["guidance"]["phase"] = "reward"
        packet["guidance"]["exit"] = {"x": 384, "y": 648, "dx": 0, "dy": 0}
        packet["pickups"] = [{"id": 11, "x": 384, "y": 648, "kind": kind,
                              "remaining_ms": duration, "value": 5 if kind == 1 else 0}]
        return packet

    def test_long_lived_native_rewards_keep_feature_shape_and_navigation(self):
        import numpy as np
        for kind in (-3, -2, -1, 1):
            packet = self.reward_packet(kind, 2**31 - 1)
            observation = encode_frame(packet)
            self.assertEqual(observation.shape, (FRAME_SIZE,))
            self.assertTrue(np.isfinite(observation).all())
            self.assertLessEqual(float(np.max(np.abs(observation))), 1)
            _, state = RuleController().choose(packet)
            self.assertEqual(state.scene, Scene.EXIT)
            self.assertEqual(state.destination, (384, 648))
            self.assertEqual(packet["pickups"][0]["remaining_ms"], 2**31 - 1)

    def test_invalid_duration_remains_an_explicit_field_error(self):
        for duration in (float("nan"), float("inf"), 2**31, "forever"):
            with self.assertRaisesRegex(ValueError, "pickup remaining_ms"):
                encode_frame(self.reward_packet(-1, duration))


class OriginalTransitionTests(unittest.TestCase):
    """Static RPC reply fixtures, with no server, game loop or simulated world."""

    def environment(self, replies, battle_action=(0, 0, 0)):
        import numpy as np
        from prairieking.real_observation import encode_frame
        from prairieking_training.env import OriginalGameEnv
        config, _ = load_config()
        env = object.__new__(OriginalGameEnv)
        env.settings, env.weights = config["environment"], config["rewards"]
        env.connection = Mock()
        env.check_resources = None
        env.connection.hello = {"instance": "a" * 32}
        env.connection.request.side_effect = replies
        env.sequence, env.steps, env.finished, env.total_reward = 0, 0, False, 0.0
        env.levels = set()
        env.parked, env.episode_limit, env.episodes_started = False, None, 0
        env.navigation_stalled = False
        env.battle_progress = None
        env.frame = encode_frame(rule_packet())
        rule = RuleController()
        env.progression = Mock(wraps=rule, last_reason="fixed RPC fixture")
        env.progression.choose.side_effect = lambda raw, preference=None: (
            rule.choose(raw) if preference is None else (np.array(battle_action, dtype=np.int64), None))
        env.raw = rule_packet()
        env.episode_events = dict.fromkeys(EVENT_KEYS, 0)
        env.episode_reward_terms = dict.fromkeys(env.weights, 0.0)
        return env

    def test_room_time_penalty_increases_caps_and_resets_by_level(self):
        env = self.environment([])
        raw = rule_packet()
        self.assertAlmostEqual(env.time_cost_units(raw, 60), 90)
        self.assertAlmostEqual(env.time_cost_units(raw, 60), 150)
        env.time_cost_units(raw, 60)
        self.assertAlmostEqual(env.time_cost_units(raw, 10), 40)
        raw["scalars"][3] += 1
        self.assertAlmostEqual(env.time_cost_units(raw, 60), 90)

    def test_forced_transition_does_not_grow_room_time_cost(self):
        env = self.environment([])
        raw = rule_packet()
        raw["guidance"]["phase"] = "respawn"
        self.assertEqual(env.time_cost_units(raw, 30), 0)
        self.assertEqual(env.room_elapsed_seconds, 0)

    def reply(self, sequence, phase, action, **changes):
        raw = rule_packet()
        raw["phase"] = raw["guidance"]["phase"] = phase
        if phase == "exit":
            raw["player"] = [396, 396, 24, 24]  # Centre of a passable tile, aligned for downward travel.
            raw["guidance"]["exit"] = {"x": 384, "y": 744, "dx": 0, "dy": 1}
        events = dict.fromkeys(EVENT_KEYS, 0)
        events.update(seconds=.05, **changes)
        reason = "game_over" if phase == "game_over" else "before_final_boss_defeat" if events["pre_final_boss"] else None
        return {"protocol": 1, "origin": "stardew-original", "instance": "a" * 32,
            "sequence": sequence, "terminated": reason is not None, "terminal_reason": reason, "state": raw, "events": events,
            "input": {"action": action, "input_ticks": 3, "move_ticks": 0, "aim_ticks": 0,
                      "moved_ticks": 0, "shots_observed": 0, "before": [384, 384], "after": [384, 384]}}

    def test_exit_uses_existing_navigation_and_resets_frame_history(self):
        import numpy as np
        env = self.environment([self.reply(1, "exit", [0, 0, 0], damage_dealt=4),
                                self.reply(2, "battle", [2, 0, 0], stage_cleared=1)])
        observation, reward, done, truncated, info = env.step(CombatPreference.BALANCED)
        self.assertFalse(done or truncated)
        self.assertEqual(info["navigation_steps"], 1)
        self.assertEqual(env.connection.request.call_args_list[1].args[0]["action"], [2, 0, 0])
        self.assertAlmostEqual(info["seconds"], .1)
        self.assertAlmostEqual(reward, .1 * env.weights["seconds"])
        self.assertEqual((info["damage_dealt"], info["stage_cleared"]), (4, 1))
        self.assertEqual((env.episode_events["damage_dealt"], env.episode_events["stage_cleared"]), (4, 1))
        np.testing.assert_array_equal(observation[:728], observation[728:])

    def test_missing_or_fractional_native_damage_receipt_is_rejected(self):
        for value in (None, 0.5):
            with self.subTest(value=value):
                packet = self.reply(1, "battle", [0, 0, 0], damage_dealt=value)
                if value is None:
                    del packet["events"]["damage_dealt"]
                with self.assertRaisesRegex(ValueError, "original-engine event report|Native damage"):
                    self.environment([packet]).step(CombatPreference.BALANCED)

    def test_preference_is_translated_to_the_rules_native_action(self):
        action = [1, 2, 0]
        env = self.environment([self.reply(1, "battle", action)])
        env.progression = RuleController()
        env.progression.policy = Mock()
        env.progression.policy.choose.return_value = Action(Direction.UP, Direction.DOWN, reason="rule fixture")
        with self.assertRaisesRegex(ValueError, "preference index"):
            env.step(action)
        env.connection.request.assert_not_called()
        _, _, _, _, info = env.step(CombatPreference.LOOT)
        self.assertEqual(env.progression.policy.choose.call_args.kwargs["preference"], CombatPreference.LOOT)
        self.assertEqual(env.connection.request.call_args.args[0]["action"], action)
        self.assertEqual(info["preference"], "LOOT")

    def test_respawn_keeps_life_penalty_and_continues_same_episode(self):
        env = self.environment([self.reply(1, "respawn", [4, 4, 0], life_lost=1),
                                self.reply(2, "battle", [0, 0, 0])], battle_action=(4, 4, 0))
        _, _, done, truncated, info = env.step(CombatPreference.BALANCED)
        self.assertFalse(done or truncated)
        self.assertEqual(info["life_lost"], 1)
        self.assertEqual(info["reward_terms"]["life_lost"], env.weights["life_lost"])
        self.assertAlmostEqual(info["seconds"], .1)

    def test_long_lived_boss_reward_advances_without_resetting_episode(self):
        import numpy as np
        reward = self.reply(1, "reward", [0, 0, 0])
        reward["state"] = OriginalRewardObservationTests.reward_packet(-1, 2**31 - 1)
        env = self.environment([reward, self.reply(2, "battle", [2, 0, 0])])
        env.progression = Mock()
        env.progression.choose.side_effect = [(np.array([0, 0, 0]), None), (np.array([2, 0, 0]), None)]
        _, _, done, truncated, info = env.step(CombatPreference.BALANCED)
        self.assertFalse(done or truncated)
        self.assertEqual(info["navigation_steps"], 1)
        self.assertEqual([call.args[0]["op"] for call in env.connection.request.call_args_list], ["step", "step"])

    def navigation_environment(self, replies):
        import numpy as np
        env = self.environment(replies)
        env.progression = Mock()
        env.progression.last_reason = "static protocol fixture"
        env.progression.choose.return_value = (np.array([0, 0, 0]), None)
        return env

    def test_navigation_returning_to_battle_at_old_limit_is_not_aborted(self):
        replies = (self.reply(i, "battle" if i == 1201 else "reward", [0, 0, 0])
                   for i in range(1, 1202))
        env = self.navigation_environment(replies)
        _, _, done, truncated, info = env.step(CombatPreference.BALANCED)
        self.assertFalse(done or truncated)
        self.assertEqual(info["navigation_steps"], 1200)
        self.assertEqual(env.connection.request.call_count, 1201)

    def test_navigation_with_native_pickup_progress_can_exceed_old_limit(self):
        replies = (self.reply(i, "battle" if i == 1302 else "reward", [0, 0, 0],
                              coin_value=int(i == 601)) for i in range(1, 1303))
        env = self.navigation_environment(replies)
        env.check_resources = Mock()
        _, _, done, truncated, info = env.step(CombatPreference.BALANCED)
        self.assertFalse(done or truncated)
        self.assertEqual(info["navigation_steps"], 1301)
        self.assertEqual(info["coin_value"], 1)
        self.assertEqual(env.check_resources.call_count, 1301)

    def test_navigation_without_native_progress_reports_actual_stalled_phase(self):
        replies = (self.reply(i, "reward", [0, 0, 0]) for i in range(1, 1202))
        env = self.navigation_environment(replies)
        with self.assertRaisesRegex(NavigationStalled, "no native progress.*phase=reward"):
            env.step(CombatPreference.BALANCED)
        self.assertFalse(env.finished)
        self.assertEqual(env.connection.request.call_count, 1201)
        env.episode_limit = env.episodes_started = 1
        env.connection.request.side_effect = [self.reply(1202, "battle", [0, 0, 0])]
        env.reset(seed=23)
        self.assertEqual(env.connection.request.call_args.args[0]["op"], "reset")
        self.assertEqual(env.episodes_started, 1)
        self.assertFalse(env.navigation_stalled or env.parked or env.finished)

    def test_stalled_shop_can_leave_without_restarting_the_episode(self):
        def replies():
            for index in range(1, 1202):
                packet = self.reply(index, "exit", [0, 0, 0])
                packet["state"]["scalars"][17] = 1
                yield packet
            yield self.reply(1202, "battle", [0, 0, 0])

        env = self.navigation_environment(replies())
        shop = env.progression.policy.shop
        shop.skip_stalled_purchase.return_value = True
        _, _, terminated, truncated, info = env.step(CombatPreference.BALANCED)
        shop.skip_stalled_purchase.assert_called_once_with()
        self.assertFalse(terminated or truncated or env.navigation_stalled)
        self.assertEqual(info["navigation_steps"], 1201)

    def test_battle_stall_requires_no_damage_or_wave_progress(self):
        for progressed in ("none", "damage", "wave"):
            with self.subTest(progressed=progressed):
                packet = self.reply(1, "battle", [0, 0, 0])
                env = self.environment([packet])
                env.raw["scalars"][4] = 1500
                packet["state"]["scalars"][4] = 1450 if progressed == "wave" else 1500
                env.raw["enemies"][0]["health"] = 2
                packet["state"]["enemies"][0]["health"] = 1 if progressed == "damage" else 2
                env.battle_progress = NavigationProgress(env.raw)
                env.battle_progress.idle_steps = STALL_REQUESTS - 1
                if progressed == "none":
                    with self.assertRaisesRegex(NavigationStalled, "no native progress.*phase=battle"):
                        env.step(CombatPreference.BALANCED)
                    self.assertTrue(env.navigation_stalled)
                    self.assertFalse(env.finished)
                else:
                    _, _, terminated, truncated, _ = env.step(CombatPreference.BALANCED)
                    self.assertFalse(terminated or truncated or env.navigation_stalled)
                    self.assertEqual(env.battle_progress.idle_steps, 0)

    def test_navigation_does_not_treat_repeated_positions_or_ttl_as_progress(self):
        raw = OriginalRewardObservationTests.reward_packet(-1, 2**31 - 1)
        raw["player"][0] = 384  # Both positions stay within an already visited tile.
        progress = NavigationProgress(raw)
        for x in (raw["player"][0] - 1, raw["player"][0]):
            after = copy.deepcopy(raw)
            after["player"][0] = x
            after["pickups"][0]["remaining_ms"] -= 1
            progress.observe(raw, after, {"seconds": .05})
            raw = after
        self.assertEqual(progress.idle_steps, 2)

    def test_game_over_does_not_request_another_action(self):
        env = self.environment([self.reply(1, "game_over", [0, 0, 0], game_over=1)])
        _, _, done, truncated, info = env.step(CombatPreference.BALANCED)
        self.assertTrue(done)
        self.assertFalse(truncated)
        self.assertEqual(env.connection.request.call_count, 1)
        self.assertEqual(info["episode"]["game_over"], 1)

    def test_episode_reports_applied_reward_terms_across_steps(self):
        env = self.environment([self.reply(1, "battle", [0, 0, 0], kills=2, items_picked=1),
                                self.reply(2, "game_over", [0, 0, 0], game_over=1, life_lost=1)])
        env.step(CombatPreference.BALANCED)
        _, _, done, _, info = env.step(CombatPreference.BALANCED)
        self.assertTrue(done)
        report = info["episode"]
        terms = report["reward_terms"]
        self.assertAlmostEqual(terms["kills"], .006)
        self.assertAlmostEqual(terms["items_picked"], .02)
        self.assertAlmostEqual(terms["life_lost"], -40.0)
        self.assertAlmostEqual(terms["game_over"], -15.0)
        self.assertAlmostEqual(terms["seconds"], -.012 * (.1 + .1**2 / 120))
        self.assertAlmostEqual(sum(terms.values()), report["r"])

    def test_old_step_budget_does_not_cut_a_live_game(self):
        env = self.environment([self.reply(1, "battle", [0, 0, 0])])
        env.steps = 999999
        _, _, done, truncated, _ = env.step(CombatPreference.BALANCED)
        self.assertFalse(done or truncated)

    def test_final_boss_stop_is_a_goal_boundary_not_an_actual_victory(self):
        env = self.environment([self.reply(1, "battle", [4, 4, 0], pre_final_boss=1)], battle_action=(4, 4, 0))
        _, _, done, truncated, info = env.step(CombatPreference.BALANCED)
        self.assertTrue(done)
        self.assertFalse(truncated)
        self.assertEqual(info["episode"]["victory"], 0)
        self.assertEqual(info["episode"]["pre_final_boss"], 1)
        self.assertEqual(info["terminal_reason"], "before_final_boss_defeat")
        self.assertEqual(env.connection.request.call_count, 1)

    def test_finished_session_parks_without_resetting_or_advancing_game(self):
        env = self.environment([])
        env.set_episode_limit(1)
        env.finished, env.episodes_started = True, 1
        _, reset_info = env.reset()
        _, reward, done, truncated, info = env.step(CombatPreference.BALANCED)
        self.assertTrue(reset_info["session_padding"] and info["session_padding"])
        self.assertEqual(reward, 0)
        self.assertTrue(done)
        self.assertFalse(truncated)
        env.connection.request.assert_not_called()

    def test_next_original_game_requires_release_of_the_terminal_pause(self):
        env = self.environment([self.reply(1, "game_over", [0, 0, 0], game_over=1),
                                self.reply(2, "battle", [0, 0, 0])])
        env.set_episode_limit(1)
        env.episodes_started = 1
        _, _, done, _, _ = env.step(CombatPreference.BALANCED)
        self.assertTrue(done)
        with self.assertRaisesRegex(RuntimeError, "Save"):
            env.allow_next_episode()
        _, parked = env.reset()
        self.assertTrue(parked["session_padding"])
        self.assertEqual(env.connection.request.call_count, 1)
        env.allow_next_episode()
        _, info = env.reset(seed=42)
        self.assertEqual(env.episodes_started, 2)
        self.assertFalse(env.parked)
        self.assertEqual(env.connection.request.call_args.args[0]["op"], "reset")
        self.assertEqual(info["origin"], "stardew-original")


class FinalRolloutTests(unittest.TestCase):
    def test_trimming_removes_only_padding_and_keeps_terminal_reward(self):
        import numpy as np
        names = ("observations", "actions", "rewards", "returns", "episode_starts", "values", "log_probs", "advantages")
        buffer = SimpleNamespace(buffer_size=5, pos=5, n_envs=1, generator_ready=False, full=True)
        for name in names:
            setattr(buffer, name, np.zeros((5, 1)))
        buffer.rewards[1, 0] = 50
        self.assertEqual(trim_terminal_padding(buffer, 2), 3)
        self.assertEqual(buffer.buffer_size, 2)
        self.assertEqual(buffer.rewards[-1, 0], 50)
        self.assertTrue(all(getattr(buffer, name).shape == (2, 1) for name in names))


class CgroupMemoryTests(unittest.TestCase):
    @staticmethod
    def reader(files):
        def read(path):
            if path not in files:
                raise FileNotFoundError(path)
            return files[path]
        return read

    def test_v2_reads_finite_ancestors_below_unlimited_leaf(self):
        files = {"/cg/team/job/memory.max": "max", "/cg/team/job/memory.current": "20",
                 "/cg/team/memory.max": "1000", "/cg/team/memory.current": "950",
                 "/cg/memory.max": "2000", "/cg/memory.current": "100"}
        result = parse_cgroup_memory("0::/team/job", "1 0 0:1 / /cg rw - cgroup2 cgroup rw",
                                     self.reader(files))
        self.assertEqual(result, ((1000, 950, "v2"), (2000, 100, "v2")))

    def test_v1_handles_namespaced_root_and_unlimited_sentinel(self):
        mount = "1 0 0:1 /docker/job /cg/memory rw - cgroup cgroup rw,memory"
        files = {"/cg/memory/memory.limit_in_bytes": str((1 << 63) - 4096),
                 "/cg/memory/memory.usage_in_bytes": "300"}
        self.assertEqual(parse_cgroup_memory("5:memory:/", mount, self.reader(files)), ())
        files["/cg/memory/memory.limit_in_bytes"] = "2048"
        self.assertEqual(parse_cgroup_memory("5:memory:/", mount, self.reader(files)),
                         ((2048, 300, "v1"),))

    def test_missing_limits_are_unknown_and_parent_traversal_is_rejected(self):
        mount = "1 0 0:1 / /cg rw - cgroup2 cgroup rw"
        self.assertEqual(parse_cgroup_memory("0::/", mount, self.reader({})), ())
        read = Mock(side_effect=AssertionError("must not read outside the mount"))
        self.assertEqual(parse_cgroup_memory("0::/../outside", mount, read), ())
        read.assert_not_called()


class MemoryGuardTests(unittest.TestCase):
    def test_counts_child_process_memory_and_low_system_headroom(self):
        unit = 1024 ** 2
        guard = object.__new__(MemoryGuard)
        guard.last_check = 0
        guard.max_rss, guard.min_available = 300, 100
        child = SimpleNamespace(memory_info=lambda: SimpleNamespace(rss=200 * unit))
        guard.root = SimpleNamespace(memory_info=lambda: SimpleNamespace(rss=150 * unit),
                                     children=lambda recursive: [child])
        guard.psutil = SimpleNamespace(NoSuchProcess=ProcessLookupError,
            virtual_memory=lambda: SimpleNamespace(available=500 * unit))
        with patch("prairieking_training.memory.time.monotonic", return_value=1), \
                patch("prairieking_training.memory.cgroup_memory", return_value=()):
            with self.assertRaisesRegex(MemoryError, "process tree reached.*limit 300 MiB"):
                guard.check(force=True)
            guard.max_rss = 1000
            guard.psutil.virtual_memory = lambda: SimpleNamespace(available=50 * unit)
            with self.assertRaisesRegex(MemoryError, "system available memory.*minimum 100 MiB"):
                guard.check(force=True)

    def test_container_headroom_overrides_large_host_available_memory(self):
        unit = 1024 ** 2
        guard = object.__new__(MemoryGuard)
        guard.last_check, guard.max_rss, guard.min_available = 0, 3072, 100
        guard.root = SimpleNamespace(memory_info=lambda: SimpleNamespace(rss=20 * unit),
                                     children=lambda recursive: [])
        guard.psutil = SimpleNamespace(NoSuchProcess=ProcessLookupError,
            virtual_memory=lambda: SimpleNamespace(available=400000 * unit))
        with patch("prairieking_training.memory.time.monotonic", return_value=1), \
                patch("prairieking_training.memory.cgroup_memory",
                      return_value=((2048 * unit, 2040 * unit, "v2"),)):
            with self.assertRaisesRegex(MemoryError, "minimum 100 MiB; source=host\\+cgroup-v2"):
                guard.check(force=True)
        self.assertEqual(guard.available_mb, 8)
        self.assertEqual(guard.host_available_mb, 400000)
        self.assertEqual(guard.container_limit_mb, 2048)


if __name__ == "__main__":
    unittest.main()
