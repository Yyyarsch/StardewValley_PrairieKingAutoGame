"""User-run original training memory contracts. No game, simulator or training run."""

from pathlib import Path
from contextlib import ExitStack, nullcontext, redirect_stderr, redirect_stdout
import copy
import hashlib
from io import StringIO
import json
import os
import sys
from tempfile import TemporaryDirectory
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch
from zipfile import ZipFile

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from prairieking import SURVIVAL_SELECTION
from prairieking_training.evaluate import promotion_reason
from prairieking_training.train import linear_schedule, load_config, main, read_bundle, resolve_resume, save_model
from prairieking_training.normalization import CLIP_OBS, CLIP_REWARD, EPSILON, STAT_SHAPES, read_stats
from prairieking_training.memory import MemoryGuard, parse_cgroup_memory
from prairieking_training.env import EVENT_KEYS, NavigationProgress, NavigationStalled, RuleController, STALL_REQUESTS
from prairieking.real_observation import DIRECTIONS, OBSERVATION_SIZE, encode_observation
from prairieking.state import Action, Direction, Scene, TacticalAction, TacticalContext, TacticalDecision


class RuleTuningTests(unittest.TestCase):
    def test_rule_params_round_trip_bounds_and_reset(self):
        from prairieking.state import RULE_PARAM_BOUNDS, RuleParams

        params = RuleParams(crowd_radius=200)
        self.assertEqual(RuleParams.from_dict(params.to_dict()), params)
        controller = RuleController(params=params)
        controller.reset()
        self.assertIs(controller.policy.params, params)
        self.assertEqual(RuleController().policy.params, RuleParams())
        for key, (low, high) in RULE_PARAM_BOUNDS.items():
            for value in (low - .01, high + .01, float("nan"), float("inf"), True):
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    RuleParams.from_dict({**params.to_dict(), key: value})
        with self.assertRaises(ValueError):
            RuleParams.from_dict({})

    @staticmethod
    def report(clear, lives=0):
        return {**dict.fromkeys(EVENT_KEYS, 0), "pre_final_boss": int(clear), "life_lost": lives,
                "levels": [[1, 12 if clear else 9]], "r": 1, "seconds": 55, "time_limit": False,
                "terminal_reason": "before_final_boss_defeat" if clear else "game_over",
                "deaths": {"by_stage": {"1-9": lives}, "last": "trap" if lives else None}}

    def test_parallel_seed_reports_match_serial_including_deaths(self):
        from prairieking_training.evaluate import evaluate

        config, _ = load_config("stage1_clear")
        config["engine"] = {}
        sessions = {}

        def connect(*args, index, **kwargs):
            env = sessions[index] = Mock()
            env.reset.return_value = (None, {})

            def step(action):
                seed = env.reset.call_args.kwargs["seed"]
                return None, 0, True, False, {"episode": self.report(seed != 17, seed % 3)}

            env.step.side_effect = step
            return env

        seeds = [41, 17, 9]
        with patch("prairieking_training.env.OriginalGameEnv", side_effect=connect) as factory:
            serial = evaluate(None, config, seeds=seeds)
            parallel = evaluate(None, config, seeds=seeds, parallel=True)
            self.assertEqual(factory.call_count, 3)
            for invalid in ([], [1, 1], [True], [1.5], list(range(101))):
                with self.assertRaises(ValueError):
                    evaluate(None, config, seeds=invalid)
        self.assertEqual(serial, parallel)
        self.assertEqual(parallel["seeds"], seeds)
        self.assertEqual(parallel["deaths"]["failed_seeds"], {"17": "trap"})
        for index, env in sessions.items():
            self.assertEqual([c.kwargs["seed"] for c in env.reset.call_args_list], seeds[index::2])
            env.close.assert_called_once()

    def test_tuning_reuses_screen_and_only_commits_full_winner(self):
        from prairieking_training import tune_rules as tuning

        config, _ = load_config("stage1_clear")
        config["engine"] = {}
        win, loss = self.report(True), self.report(False, 2)
        batches = [[win, loss, self.report(True, 3), win], [loss, loss],
                   [win, win], [loss, loss], [win, win], [win, win]]
        options = dict(episodes=4, screen=2, seed=42, guard=None)
        with TemporaryDirectory() as tmp, patch.object(tuning, "evaluate_reports", side_effect=batches) as run, \
                patch.object(tuning, "_replace", wraps=tuning._replace) as write:
            output = Path(tmp)
            winner = tuning.tune(config, output, iterations=3, **options)
            start = tuning.EVALUATION_SEED
            first, rest = [start + 1, start + 2], [start, start + 3]
            self.assertEqual([c.args[2] for c in run.call_args_list],
                             [list(range(start, start + 4)), first, first, rest, first, rest])
            best = output / "best_rule_params.json"
            self.assertEqual(sum(c.args[0] == best for c in write.call_args_list), 2)
            saved = json.loads(best.read_text())
            self.assertEqual(saved["params"], winner.to_dict())
            self.assertEqual(saved["metrics"]["pre_final_boss_rate"], 1)
            history = (output / "history.jsonl").read_text().splitlines()
            self.assertEqual([json.loads(line)["status"] for line in history],
                             ["baseline", "rejected_screen", "rejected_full", "promoted"])
            self.assertEqual(tuning.tune(config, output, iterations=0, **options), winner)
            original = best.read_bytes()
            with patch.object(tuning.os, "replace", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
                tuning._replace(best, [{}])
            self.assertEqual(best.read_bytes(), original)

    def test_replay_runs_the_saved_seeds_and_exact_params_without_reusing_or_replacing_results(self):
        from prairieking.state import RuleParams
        from prairieking_training import tune_rules as tuning

        config, _ = load_config("stage1_clear")
        config["engine"] = {"game_version": "fixture"}
        params = RuleParams(crowd_radius=223.49323028810906)
        seeds = [1002, 1001]
        rewards = config["rewards"].copy()
        del rewards["stage_dps_bonus"]
        saved = {"engine": config["engine"], "seeds": seeds, "rewards": rewards, "gamma": config["gamma"],
                 "action_repeat": config["environment"]["action_repeat"], "params": params.to_dict(),
                 "seed_reports": [self.report(True), self.report(True, 1)]}
        with TemporaryDirectory() as tmp, patch.object(tuning, "evaluate_reports") as run:
            output = Path(tmp)
            best = output / "best_rule_params.json"
            best.write_text(json.dumps(saved), encoding="utf-8")
            original = best.read_bytes()
            run.return_value = [self.report(False, 4), self.report(True)]
            report = tuning.replay(config, best, output, guard=None)
            run.assert_called_once_with(None, config, seeds, guard=None, parallel=True, rule_params=params)
            self.assertEqual(best.read_bytes(), original)
            self.assertFalse((output / "history.jsonl").exists())
            result = json.loads(report.read_text(encoding="utf-8"))
            self.assertEqual(result["comparison"]["pre_final_boss_rate_delta"], -.5)
            self.assertEqual([(row["seed"], row["lost"]) for row in result["pairs"]], [(1002, 4), (1001, 0)])
            with self.assertRaises(ValueError):
                tuning.replay({**config, "engine": {}}, best, output, guard=None)
            self.assertEqual(run.call_count, 1)


class StartupTests(unittest.TestCase):
    def test_default_uses_tactics_and_a_separate_output(self):
        config, output = load_config()
        self.assertEqual(config["startup"], {"resume": "auto"})
        self.assertEqual((config["schema"], output.name), (7, "original_tactical_ppo_v3"))
        self.assertEqual(config["min_available_mb"], 512)
        self.assertEqual(config["total_timesteps"], 300000)
        self.assertEqual(config["net_arch"], {"pi": [128, 128], "vf": [256, 256]})
        self.assertEqual(config["environment"]["max_steps"], 0)

    def test_linear_learning_rate_and_supported_batch_contract(self):
        config, _ = load_config()
        schedule = linear_schedule(config["learning_rate"], config["learning_rate_end"])
        self.assertAlmostEqual(schedule(1), .0003)
        self.assertAlmostEqual(schedule(.5), .000165)
        self.assertAlmostEqual(schedule(0), .00003)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            config["n_envs"] = 4
            config["environment"]["ports"] = [17400, 17401, 17402, 17403]
            path.write_text(json.dumps(config), encoding="utf-8")
            self.assertEqual(load_config(str(path))[0]["n_envs"], 4)
            config["n_envs"] = 5
            path.write_text(json.dumps(config), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "n_envs"):
                load_config(str(path))

    def test_curriculum_profiles_share_schema_and_stage_settings(self):
        base, _ = load_config()
        stages = (
            ("stage1_clear", .0003, .00003, .005, [100, 100, 60, 12, 6, -10, -50, .008, .01, -.015, .5, .3, 3]),
            ("stage2_deathless", .00015, .00002, .005, [80, 80, 60, 10, 10, -16, -40, .006, .01, -.015, .5, .3, 3]),
            ("stage3_polish", .00002, .000008, .001, [80, 80, 60, 10, 10, -16, -40, .006, .01, -.03, 1, .6, 6]),
        )
        reward_keys = ("victory", "pre_final_boss", "deathless_bonus", "stage_cleared", "stage_deathless_bonus",
                       "life_lost", "game_over", "damage_dealt", "kills", "seconds",
                       "stage_loot_bonus", "stage_speed_bonus", "clear_polish_bonus")
        zero = dict.fromkeys(("items_picked", "missed_items", "coin_value", "missed_coin_value", "items_used"), 0)
        for name, lr, end, entropy, rewards in stages:
            with self.subTest(profile=name):
                config, output = load_config(name)
                directory = "curriculum_stage1_clear_v2" if name == "stage1_clear" else "curriculum_" + name
                self.assertEqual(output.name, directory)
                self.assertEqual(config, {**base, "output": "build/rl/" + directory, "n_envs": 2,
                                          "environment": {**base["environment"], "ports": [17400, 17401]},
                                          "learning_rate": lr, "learning_rate_end": end, "ent_coef": entropy,
                                          "rewards": zero | dict(zip(reward_keys, rewards)) | {
                                              "stage_dps_bonus": {"stage1_clear": 0, "stage2_deathless": .15,
                                                                  "stage3_polish": .6}[name]}})

    def test_stage_one_auto_stays_in_v2_and_stage_two_references_it(self):
        from prairieking_training import train
        from prairieking_training.evaluate import CURRICULUM_REFERENCES

        _, output = load_config("stage1_clear")
        self.assertEqual(CURRICULUM_REFERENCES["curriculum_stage2_deathless"][0], output.name)
        with patch.object(train, "resolve_checkpoint", return_value=None) as latest, patch.object(
                train, "resolve_selected_model", return_value=None) as champion:
            self.assertEqual(train.training_start(output, "auto", None), (None, None))
            latest.assert_called_once_with(output, "latest")
            champion.assert_called_once_with(output)
            champion.reset_mock()
            latest.return_value = output / "latest.zip"
            self.assertEqual(train.training_start(output, "auto", None), (latest.return_value, None))
            champion.assert_not_called()
            latest.return_value = None
            champion.return_value = output / "best_model.zip"
            self.assertEqual(train.training_start(output, "auto", None), (champion.return_value, None))
            champion.assert_called_once_with(output)

    def test_transfer_refuses_explicit_resume_or_existing_target_checkpoint(self):
        with TemporaryDirectory() as directory, redirect_stderr(StringIO()) as errors:
            output = Path(directory)
            config, _ = load_config("stage2_deathless")
            with patch("prairieking_training.train.load_config", return_value=(config, output)):
                with self.assertRaises(SystemExit) as explicit:
                    main(["--init-from", "source.zip", "--resume", "latest"])
                self.assertEqual(explicit.exception.code, 2)
                self.assertIn("cannot be combined", errors.getvalue())
                for name in ("latest.pending.zip", "best_model.recovery.zip"):
                    archive = output / name
                    archive.write_bytes(b"valid pair fixture")
                    document = archive.with_suffix(".json")
                    document.write_text(json.dumps({"sha256": hashlib.sha256(archive.read_bytes()).hexdigest()}),
                                        encoding="utf-8")
                    with self.assertRaises(SystemExit) as existing:
                        main(["--init-from", "source.zip"])
                    self.assertEqual(existing.exception.code, 2)
                    self.assertIn("without an existing checkpoint", errors.getvalue())
                    self.assertEqual(archive.read_bytes(), b"valid pair fixture")
                    archive.unlink()
                    document.unlink()

    def test_transfer_refuses_changed_actor_architecture_or_engine(self):
        from prairieking_training.train import read_transfer_source

        config, _ = load_config("stage2_deathless")
        config["engine"] = {"game_sha256": "a" * 64, "game_version": "fixture"}
        for changes, message in (({"net_arch": {"pi": [64, 64], "vf": [256, 256]}}, "actor net_arch"),
                                 ({"engine": {**config["engine"], "game_version": "other"}}, "game version")):
            with patch("prairieking_training.train.read_bundle", return_value={"config": {**config, **changes}}):
                with self.assertRaisesRegex(ValueError, message):
                    read_transfer_source(Path("source.zip"), config)

    def test_invalid_reward_sign_nonfinite_value_and_item_use_bonus_are_rejected(self):
        config, _ = load_config()
        with TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            for key, value in (("damage_dealt", -.03), ("life_lost", float("inf")), ("items_used", .1),
                               ("stage_loot_bonus", -.1), ("stage_speed_bonus", 21), ("clear_polish_bonus", float("nan"))):
                with self.subTest(key=key):
                    path.write_text(json.dumps({**config, "rewards": {**config["rewards"], key: value}}), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, key):
                        load_config(str(path))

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
    def test_full_rollouts_periodic_archives_and_completed_episode_metrics(self):
        self.run_fixture("continuous")

    def test_single_worker_discards_stalled_rollout_without_advancing_the_budget(self):
        self.run_fixture("stall")

    def test_multiple_workers_discard_stalled_rollout_and_resume(self):
        self.run_fixture("multi_stall")

    def test_persistent_worker_stall_preserves_checkpoint_and_exits_without_traceback(self):
        self.run_fixture("multi_stall_exhausted")

    def test_resume_restores_optimizer_entry_point_and_normalization(self):
        self.run_fixture("resume")

    def test_transfer_preserves_only_actor_and_observation_statistics_across_worker_counts(self):
        self.run_fixture("transfer")

    def test_optimizer_interrupt_preserves_last_completed_checkpoint(self):
        self.run_fixture("interrupt")

    def run_fixture(self, mode):
        from prairieking_training import train

        with TemporaryDirectory() as directory, ExitStack() as stack:
            output = Path(directory)
            dual = mode in ("transfer", "multi_stall", "multi_stall_exhausted")
            config, _ = load_config("stage2_deathless" if dual else "real_game")
            config["save_freq"] = 10000
            rollout_size = config["n_steps"] * config["n_envs"]
            engine = {"instance": "original-fixture", "pid": 1, "game_sha256": "a" * 64, "game_version": "fixture"}
            engines = [engine]
            if config["n_envs"] == 2:
                engines.append(dict(engine, instance="original-fixture-two", pid=2))
            normalization = norm_fixture(config["gamma"], .25)
            initial = 8192 if mode == "resume" else 0
            model = Mock(num_timesteps=initial, _n_updates=4 if initial else 0)
            model.policy.action_net.bias = [0.0] * 8
            vector = Mock(waiting=False)
            ppo = Mock(return_value=model)
            ppo.load.return_value = model
            init_path = (output / "source.zip").resolve()
            source_model = Mock(num_timesteps=98765, _n_updates=60)
            source_config, _ = load_config("stage1_clear")
            source_config["n_envs"] = 1
            source_config["environment"]["ports"] = [17400]
            source_config["engine"] = {key: engine[key] for key in ("game_sha256", "game_version")}
            source_config["net_arch"]["vf"] = [64]
            source_config["gamma"] = .99
            source_document = {"config": source_config, "num_timesteps": source_model.num_timesteps}
            source_stats = norm_fixture(source_config["gamma"], -.5)
            source_stats["ret_mean"][()] = 23
            source_stats["ret_var"][()] = 42
            source_stats["ret_count"][()] = 200
            if mode == "transfer":
                ppo.load.return_value = source_model
            counters_at_start = []
            attempts = 0

            def learn(total, *, callback, **kwargs):
                nonlocal attempts
                if mode == "transfer":
                    counters_at_start.append((model.num_timesteps, model._n_updates))
                self.assertFalse(kwargs["reset_num_timesteps"])
                self.assertEqual(total + model.num_timesteps, 12288)
                for _ in range(total // rollout_size):
                    attempts += 1
                    callback._on_rollout_start()
                    if ((attempts == 2 and mode in ("stall", "multi_stall"))
                            or (attempts >= 2 and mode == "multi_stall_exhausted")):
                        model.num_timesteps += 25
                        raise NavigationStalled("fixture navigation stall")
                    model.num_timesteps += rollout_size
                    callback.num_timesteps = model.num_timesteps
                    checkpoint = {"terminal_reason": "game_over", "victory": 0, "levels": [[0, 1]],
                                  "life_lost": 1, "seconds": 5.0, "r": -30, "item_pickup_rate": .75}
                    callback.locals = {"infos": [{"episode": checkpoint}] + [{} for _ in engines[1:]]}
                    callback._on_step()
                    callback._on_rollout_end()
                    if attempts == 2 and mode == "interrupt":
                        raise KeyboardInterrupt
                    model._n_updates += 4

            model.learn.side_effect = learn
            stack.enter_context(patch.dict(sys.modules, {"torch": SimpleNamespace(set_num_threads=Mock(), no_grad=nullcontext),
                "stable_baselines3": SimpleNamespace(PPO=ppo),
                "stable_baselines3.common.callbacks": SimpleNamespace(BaseCallback=object),
                "stable_baselines3.common.logger": SimpleNamespace(configure=Mock(
                    return_value=SimpleNamespace(name_to_value={
                        "train/entropy_loss": -1.23456789, "train/explained_variance": .123456789,
                        "train/approx_kl": .0123456789})))}))
            stack.enter_context(patch.object(train, "probe_engines", return_value=engines))
            stack.enter_context(patch.object(train, "load_config", return_value=(config, output)))
            make_vector = stack.enter_context(patch.object(train, "make_vector", return_value=vector))
            stack.enter_context(patch.object(train, "resolve_resume",
                                            return_value=output / "latest.zip" if initial else None))
            read = stack.enter_context(patch.object(train, "read_bundle",
                return_value=source_document if mode == "transfer"
                else {"num_timesteps": initial, "ppo_updates": model._n_updates}))
            stack.enter_context(patch.object(train, "load_verified_model", side_effect=ppo.load))
            stack.enter_context(patch("prairieking_training.memory.MemoryGuard",
                                      return_value=Mock(**{"describe.return_value": "fixture"})))
            stack.enter_context(patch("prairieking_training.normalization.read_stats",
                                      return_value=source_stats if mode == "transfer" else normalization))
            make = stack.enter_context(patch("prairieking_training.normalization.make_normalizer", return_value=vector))
            stack.enter_context(patch("prairieking_training.normalization.snapshot", return_value=normalization))
            restore = stack.enter_context(patch("prairieking_training.normalization.set_stats"))
            saved_steps = []
            save = stack.enter_context(patch.object(train, "save_model",
                side_effect=lambda m, *_a, **_kw: saved_steps.append(m.num_timesteps)))
            archive = stack.enter_context(patch.object(train, "copy_checkpoint"))
            console = stack.enter_context(redirect_stdout(StringIO()))

            arguments = ["--timesteps", "11500"]
            if mode == "transfer":
                arguments += ["--init-from", str(init_path)]
            exhausted = mode == "multi_stall_exhausted"
            errors = stack.enter_context(redirect_stderr(StringIO()))
            self.assertEqual(main(arguments), 2 if exhausted else 0)
            self.assertIn("'train/entropy_loss': -1.234568", console.getvalue())
            self.assertIn("'train/explained_variance': 0.123457", console.getvalue())
            self.assertIn("'train/approx_kl': 0.012346", console.getvalue())
            if mode == "resume":
                self.assertIs(ppo.load.call_args.kwargs["env"], vector)
                self.assertIs(make.call_args.args[2], normalization)
                self.assertEqual(archive.call_args_list[0].args[1].name, "start.zip")
            elif mode == "transfer":
                self.assertEqual(counters_at_start, [(0, 0)])
                self.assertEqual((source_config["n_envs"], config["n_envs"]), (1, 2))
                self.assertNotEqual(source_config["rewards"], config["rewards"])
                self.assertEqual(make_vector.call_args.args[:2], (config, engines))
                read.assert_called_once_with(init_path)
                ppo.load.assert_called_once_with(init_path, source_document)
                model.policy.mlp_extractor.policy_net.load_state_dict.assert_called_once_with(
                    source_model.policy.mlp_extractor.policy_net.state_dict.return_value)
                model.policy.action_net.load_state_dict.assert_called_once_with(
                    source_model.policy.action_net.state_dict.return_value)
                model.policy.mlp_extractor.value_net.load_state_dict.assert_not_called()
                model.policy.value_net.load_state_dict.assert_not_called()
                model.policy.optimizer.load_state_dict.assert_not_called()
                self.assertEqual(model.policy.action_net.bias, [0.0] * 8)
                self.assertEqual(ppo.call_args.kwargs["policy_kwargs"]["net_arch"], config["net_arch"])
                stats = make.call_args.args[2]
                for key in ("obs_mean", "obs_var", "obs_count"):
                    self.assertTrue((stats[key] == source_stats[key]).all())
                self.assertEqual(tuple(float(stats[key]) for key in ("ret_mean", "ret_var", "ret_count")),
                                 (0.0, 1.0, 1e-4))
                self.assertEqual(float(stats["gamma"]), config["gamma"])
                self.assertEqual(float(source_stats["ret_mean"]), 23.0)
                self.assertEqual(archive.call_args_list[0].args[0], init_path)
                self.assertEqual(archive.call_args_list[0].args[1].name, "start.zip")
                self.assertIn(f"[RL transfer] initialized actor + obs stats from {init_path} (steps=98765)",
                              console.getvalue())
            else:
                self.assertEqual(ppo.call_args.kwargs["n_steps"], 2048)
                self.assertEqual(ppo.call_args.kwargs["gae_lambda"], .95)
                self.assertEqual(model.policy.action_net.bias, [0.6, 0, 0, 0] + [-0.3] * 4)
            self.assertIs(save.call_args.kwargs["normalization"], normalization)
            if mode == "interrupt":
                self.assertEqual(saved_steps, [2048])
                archive.assert_not_called()
            elif exhausted:
                self.assertEqual(model.num_timesteps, 4096)
                self.assertEqual(saved_steps, [4096])
                self.assertEqual(archive.call_args.args[1].name, "step_004096.zip")
                self.assertEqual(console.getvalue().count("[RL recover]"), train.MAX_NAVIGATION_RETRIES)
                self.assertIn("[RL stopped] Navigation stalled", console.getvalue())
                self.assertNotIn("Traceback", errors.getvalue())
            else:
                self.assertEqual(model.num_timesteps, 12288)
                self.assertEqual(archive.call_args.args[1].name, "step_012288.zip")
                if dual:
                    self.assertEqual(saved_steps, [4096, 12288])
                else:
                    self.assertEqual(saved_steps, [10240, 12288] if initial else [2048, 10240, 12288])
                entries = [json.loads(line) for line in (output / "episodes.jsonl").read_text(encoding="utf-8").splitlines()]
                self.assertEqual(len(entries), (12288 - initial) // rollout_size)
                self.assertEqual(entries[-1]["progress"]["reached_stages"], 2)
                self.assertEqual(restore.call_count, 2 if mode in ("stall", "multi_stall") else 1)
            vector.close.assert_called_once()

    def test_distinct_ports_use_subprocesses_only_for_multiple_workers(self):
        from prairieking_training.train import PROJECT, make_vector, probe_engines
        from prairieking_training.workers import TrainingWorkerEnv
        config, _ = load_config()
        connection = Mock()
        connection.hello = {"instance": "a", "pid": 123, "game_version": "fixture", "game_sha256": "a" * 64}
        config["n_envs"] = 2
        config["environment"]["ports"] = [17400, 17401]
        with patch("prairieking_training.env.OriginalConnection", return_value=connection):
            with self.assertRaisesRegex(ValueError, "distinct"):
                probe_engines(config)
        other = Mock()
        other.hello = dict(connection.hello, instance="b", pid=124)
        with patch("prairieking_training.env.OriginalConnection", side_effect=[connection, other]) as open_port:
            engines = probe_engines(config)
            self.assertEqual([call.args[0] for call in open_port.call_args_list], [17400, 17401])
        source = str(PROJECT / "src")
        original_path = os.pathsep.join(["first", source, "second", source])
        expected_path = os.pathsep.join([source, "first", "second"])

        def spawn(*_args, **_kwargs):
            self.assertEqual(os.environ["PYTHONPATH"], expected_path)

        with patch.dict(os.environ, {"PYTHONPATH": original_path}), patch(
                "stable_baselines3.common.vec_env.DummyVecEnv") as dummy, patch(
                "prairieking_training.workers.RecoverableSubprocVecEnv", side_effect=spawn) as subprocess:
            make_vector(config, engines, Mock())
            factories = subprocess.call_args.args[0]
            self.assertEqual(subprocess.call_args.kwargs["start_method"], "spawn")
            self.assertTrue(all(factory.func is TrainingWorkerEnv for factory in factories))
            self.assertEqual([f.args[2] for f in factories], [0, 1])
            self.assertEqual([f.keywords["expected_engine"] for f in factories], engines)
            self.assertTrue(all(f.keywords["check_resources"] is None for f in factories))
            config["n_envs"] = 1
            with patch.dict(sys.modules, {"prairieking_training.workers": None}):
                make_vector(config, engines[:1], Mock())
            dummy.assert_called_once()
            self.assertEqual(os.environ["PYTHONPATH"], expected_path)

    def test_subprocess_reports_navigation_stalls_to_parent_before_learning(self):
        import numpy as np
        from stable_baselines3.common.vec_env import SubprocVecEnv
        from prairieking_training.env import OriginalGameEnv
        from prairieking_training.workers import RecoverableSubprocVecEnv, STALL_INFO, TrainingWorkerEnv

        worker = object.__new__(TrainingWorkerEnv)
        worker.observation_space = SimpleNamespace(shape=(OBSERVATION_SIZE,), dtype=np.float32)
        vector = object.__new__(RecoverableSubprocVecEnv)
        with patch.object(OriginalGameEnv, "step", side_effect=NavigationStalled("blocked passage")):
            observation, reward, terminated, truncated, signal = worker.step(0)
        self.assertEqual(observation.shape, (OBSERVATION_SIZE,))
        self.assertEqual((reward, terminated, truncated), (0.0, False, False))
        self.assertEqual(signal, {STALL_INFO: "blocked passage"})
        with patch.object(OriginalGameEnv, "reset", side_effect=NavigationStalled("blocked spawn")):
            _, reset_signal = worker.reset(seed=123)

        for operation, step_infos, reset_infos in (("step", ({}, signal), ({}, {})),
                                                   ("automatic reset", ({}, {}), ({}, reset_signal))):
            with self.subTest(operation=operation):
                vector.reset_infos = reset_infos
                reply = (None, None, None, step_infos)
                with patch.object(SubprocVecEnv, "step_wait", return_value=reply):
                    with self.assertRaisesRegex(NavigationStalled, f"worker=1, {operation}"):
                        vector.step_wait()
        vector.reset_infos = (reset_signal, {})
        with patch.object(SubprocVecEnv, "reset", return_value=None):
            with self.assertRaisesRegex(NavigationStalled, "worker=0, reset: blocked spawn"):
                vector.reset()
        with patch.object(OriginalGameEnv, "step", side_effect=ConnectionError("connection lost")):
            with self.assertRaisesRegex(ConnectionError, "connection lost"):
                worker.step(0)


def norm_fixture(gamma, mean=0.0):
    import numpy as np
    values = dict(obs_mean=mean, obs_var=.25, obs_count=512, ret_mean=2, ret_var=4, ret_count=512,
                  clip_obs=CLIP_OBS, clip_reward=CLIP_REWARD, epsilon=EPSILON, gamma=gamma)
    return {key: np.full(shape, values[key], dtype=np.float64) for key, shape in STAT_SHAPES.items()}


class CheckpointRecoveryTests(unittest.TestCase):
    def test_curriculum_promotion_enforces_previous_stage_rates(self):
        from prairieking_training import evaluate as evaluation

        reference = {"deathless_pre_final_boss_rate": .8, "pre_final_boss_rate": .9, "stall_rate": 0.0,
                     "mean_stages_reached": 13.0, "mean_lives_lost": 1.0, "mean_return": 5.0,
                     "item_pickup_rate": .5, "goal_seconds_by_seed": {2000000: 100.0}}
        cases = (
            ("stage1_clear", "stage2_deathless", {"pre_final_boss_rate": .8, "deathless_pre_final_boss_rate": .9},
             ["pre_final_boss_rate"]),
            ("stage1_clear", "stage2_deathless", {"pre_final_boss_rate": 1.0, "mean_lives_lost": 1.1},
             ["mean_lives_lost"]),
            ("stage2_deathless", "stage3_polish", {"pre_final_boss_rate": 1.0, "deathless_pre_final_boss_rate": .7},
             ["deathless_pre_final_boss_rate"]),
            ("stage2_deathless", "stage3_polish", {"item_pickup_rate": .6}, []),
        )
        for previous, current, changes, regressions in cases:
            with self.subTest(stage=current, changes=changes), ExitStack() as stack:
                predecessor_config, previous_output = load_config(previous)
                config, output = load_config(current)
                predecessor_config["engine"] = config["engine"] = {"game_version": "fixture"}
                predecessor_config["gamma"] = .99
                candidate, champion = output / "latest.zip", previous_output / "best_model.zip"
                documents = {
                    path: {"config": settings, "training_contract": {}, "num_timesteps": 2048,
                           "ppo_updates": 4, "sha256": path.name}
                    for path, settings in ((candidate, config), (champion, predecessor_config))
                }
                stack.enter_context(patch.dict(sys.modules, {"torch": SimpleNamespace(set_num_threads=Mock())}))
                stack.enter_context(patch("prairieking_training.train.read_bundle",
                                          side_effect=lambda path, *_: documents[path]))
                stack.enter_context(patch("prairieking_training.train.resolve_selected_model",
                                          side_effect=lambda directory: champion if directory == previous_output else None))
                stack.enter_context(patch("prairieking_training.train.load_verified_model"))
                stack.enter_context(patch("prairieking_training.memory.MemoryGuard"))
                stack.enter_context(patch("prairieking_training.normalization.read_stats"))
                freeze = stack.enter_context(patch("prairieking_training.normalization.make_normalizer"))
                stack.enter_context(patch.object(evaluation, "evaluate", side_effect=[{**reference, **changes}, reference]))
                save = stack.enter_context(patch("prairieking_training.train.save_model"))
                stdout = stack.enter_context(redirect_stdout(StringIO()))
                self.assertEqual(evaluation.main([str(candidate), "--promote", "--episodes", "10", "--stdout-json"]), 0)
                result = json.loads(stdout.getvalue())
                self.assertEqual(freeze.call_args_list[1].args[1], predecessor_config["gamma"])
                self.assertEqual(result["curriculum_reference"]["checkpoint"], str(champion))
                self.assertEqual(result["checkpoints"][0]["curriculum_regressions"], regressions)
                if regressions:
                    save.assert_not_called()
                else:
                    save.assert_called_once()
                    self.assertEqual(result["promotion"]["criterion"], "item_pickup_rate")

    def test_default_evaluation_replays_ten_seeds_with_frozen_observations(self):
        import numpy as np
        from prairieking_training.evaluate import EVALUATION_SEED, evaluate
        from prairieking_training.normalization import make_normalizer, snapshot

        config, _ = load_config()
        config["engine"] = {"game_version": "fixture"}
        stats = norm_fixture(config["gamma"], .25)
        frozen = make_normalizer(None, config["gamma"], stats, training=False)
        raw = np.full(OBSERVATION_SIZE, .75, dtype=np.float32)
        model = Mock()
        model.predict.return_value = (np.array(0), None)
        env = Mock()
        env.connection.hello = config["engine"]
        env.reset.return_value = (raw, {})
        episode = {**dict.fromkeys(EVENT_KEYS, 0), "levels": [[0, 0]], "time_limit": False,
                   "terminal_reason": "game_over", "r": -10}
        env.step.return_value = (raw, -10, True, False, {"episode": episode})
        with patch("prairieking_training.env.OriginalGameEnv", return_value=env):
            result = evaluate(model, config, normalizer=frozen)
        self.assertEqual(result["episodes"], 10)
        self.assertEqual([c.kwargs["seed"] for c in env.reset.call_args_list],
                         list(range(EVALUATION_SEED, EVALUATION_SEED + 10)))
        self.assertEqual(model.predict.call_count, 10)
        for call in model.predict.call_args_list:
            np.testing.assert_array_equal(call.args[0], frozen.normalize_obs(raw))
            self.assertTrue(call.kwargs["deterministic"])

        unexpected = {**episode, "terminal_reason": "victory", "victory": 1}
        env.step.return_value = (raw, 0, True, False, {"episode": unexpected})
        with patch("prairieking_training.env.OriginalGameEnv", return_value=env):
            with self.assertRaisesRegex(RuntimeError, "terminal outcome"):
                evaluate(model, config, episodes=1, normalizer=frozen)
        for key, value in snapshot(frozen).items():
            np.testing.assert_array_equal(value, stats[key])



    def test_evaluation_aggregates_deaths_and_only_logs_failed_seeds_to_stderr(self):
        from prairieking_training import evaluate as evaluation

        config, _ = load_config()
        config["engine"] = {}
        last = "2-8 bullet (412,520) [route,item:9]"
        deaths = {"by_stage": {"2-8": 1}, "by_cause": {"bullet": 1},
                  "flags": {"route": 1, "item": 1}, "last": last}
        loss = {**dict.fromkeys(EVENT_KEYS, 0), "levels": [(2, 8)], "r": -10, "time_limit": False,
                "terminal_reason": "game_over", "life_lost": 1, "game_over": 1, "deaths": deaths}
        goal = {**loss, "game_over": 0, "pre_final_boss": 1, "terminal_reason": "before_final_boss_defeat"}
        env = Mock(episode_events={"life_lost": 1}, episode_reward_terms={}, levels={(2, 8)},
                   episode_deaths={"by_stage": {"0-4": 1}, "by_cause": {"enemy_-1": 1},
                                   "flags": {}, "last": "0-4 enemy_-1 (100,200)"})
        env.reset.return_value = (None, {})
        env.step.side_effect = [(None, 0, True, False, {"episode": loss}), NavigationStalled("blocked"),
                                (None, 0, True, False, {"episode": goal})]
        stdout, stderr = StringIO(), StringIO()
        with patch("prairieking_training.env.OriginalGameEnv", return_value=env), \
                redirect_stdout(stdout), redirect_stderr(stderr):
            result = evaluation.evaluate(None, config, episodes=3, seed=71)
            self.assertEqual(stdout.getvalue(), "")
            with patch.object(evaluation, "_run_evaluation", return_value=result):
                self.assertEqual(evaluation.main(["latest.zip", "--stdout-json"]), 0)
        self.assertEqual(json.loads(stdout.getvalue())["deaths"], {
            "by_stage": {"2-8": 2, "0-4": 1}, "by_cause": {"bullet": 2, "enemy_-1": 1},
            "flags": {"route": 2, "item": 2}, "failed_seeds": {"71": last}})
        self.assertEqual([s for s in stderr.getvalue().splitlines() if " failed: " in s],
                         [f"[RL evaluate] seed=71 failed: {last}"])

    def test_evaluation_counts_stalled_seed_and_continues(self):
        from prairieking_training.evaluate import compare_reports, evaluate

        config, _ = load_config()
        config["engine"] = {}
        complete = {**dict.fromkeys(EVENT_KEYS, 0), "levels": [(0, 1)], "r": 5,
                    "pre_final_boss": 1, "terminal_reason": "before_final_boss_defeat", "time_limit": False}
        env = Mock(episode_events={"life_lost": 2, "seconds": 33, "kills": 4},
                   episode_reward_terms={"life_lost": -20}, levels={(0, 0), (0, 3)})
        env.reset.return_value = (None, {})
        env.step.side_effect = [(None, 0, True, False, {"episode": complete}),
                                NavigationStalled("blocked exit"),
                                (None, 0, True, False, {"episode": complete})]
        with patch("prairieking_training.env.OriginalGameEnv", return_value=env):
            result = evaluate(None, config, episodes=3, seed=2000002)
        self.assertEqual([call.kwargs["seed"] for call in env.reset.call_args_list], [2000002, 2000003, 2000004])
        env.close.assert_called_once()
        self.assertEqual(result["stall_rate"], 1 / 3)
        self.assertEqual(result["stalled_seeds"], [{"seed": 2000003, "detail": "blocked exit"}])
        self.assertEqual(set(result["goal_seconds_by_seed"]), {2000002, 2000004})
        self.assertEqual(result["mean_lives_lost"], 2 / 3)
        self.assertEqual(result["mean_stages_reached"], 8 / 3)
        self.assertEqual(result["mean_return"], -10 / 3)
        reference = {**result, "stall_rate": 0, "deathless_pre_final_boss_rate": 0}
        self.assertEqual(compare_reports(reference, result)["stall_rate_delta"], 1 / 3)
        self.assertIsNone(promotion_reason(reference, result))
        reference["stall_rate"] = 1 / 3
        self.assertIsNone(promotion_reason(reference, result))
        reference["stall_rate"] = 2 / 3
        self.assertEqual(promotion_reason(reference, result), "deathless_pre_final_boss_rate")
        reference["mean_stages_reached"] += 1
        self.assertIsNone(promotion_reason(reference, result))

    def test_model_promotion_prioritizes_finishing_without_losing_lives(self):
        reference = {"deathless_pre_final_boss_rate": 0.0, "pre_final_boss_rate": 1.0,
                     "mean_stages_reached": 13.0, "mean_lives_lost": 2.0, "mean_return": 5.0,
                     "item_pickup_rate": 0.5, "goal_seconds_by_seed": {2000000: 100.0}}
        cases = (
            ({"pre_final_boss_rate": 0.9, "deathless_pre_final_boss_rate": 1.0}, None),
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
        old = {**reference, "pre_final_boss_rate": .8, "deathless_pre_final_boss_rate": .5}
        for regression in ({"deathless_pre_final_boss_rate": .4}, {"mean_lives_lost": 2.1}):
            self.assertIsNone(promotion_reason(old, {**old, "pre_final_boss_rate": .9, **regression}))

    def test_evaluation_publishes_only_a_winner_against_the_rule_baseline(self):
        from prairieking_training import evaluate as evaluation
        config, output = load_config()
        candidate = output / "runs/test/step_002048.zip"
        document = {"config": config, "training_contract": {}, "num_timesteps": 512,
                    "ppo_updates": 4, "sha256": "checkpoint"}
        baseline = {"deathless_pre_final_boss_rate": 0.0, "pre_final_boss_rate": 1.0,
                    "mean_stages_reached": 13.0, "mean_lives_lost": 2.0, "mean_return": 5.0,
                    "item_pickup_rate": 0.5, "goal_seconds_by_seed": {2000000: 100.0}}
        modules = {"torch": SimpleNamespace(set_num_threads=Mock()), "stable_baselines3": SimpleNamespace(PPO=Mock())}
        stats = norm_fixture(config["gamma"], .4)
        for losses, status in ((3.0, "kept"), (1.0, "promoted")):
            with self.subTest(losses=losses), ExitStack() as stack:
                stack.enter_context(patch.dict(sys.modules, modules))
                stack.enter_context(patch("prairieking_training.train.read_bundle", return_value=document))
                stack.enter_context(patch("prairieking_training.train.load_verified_model"))
                stack.enter_context(patch("prairieking_training.train.resolve_selected_model", return_value=None))
                stack.enter_context(patch("prairieking_training.memory.MemoryGuard"))
                stack.enter_context(patch("prairieking_training.normalization.read_stats", return_value=stats))
                frozen = Mock()
                freeze = stack.enter_context(patch("prairieking_training.normalization.make_normalizer",
                                                  return_value=frozen))
                save = stack.enter_context(patch("prairieking_training.train.save_model"))
                replay = stack.enter_context(patch.object(
                    evaluation, "evaluate", side_effect=[{**baseline, "mean_lives_lost": losses}, baseline]))
                console = stack.enter_context(redirect_stdout(StringIO()))
                self.assertEqual(evaluation.main([str(candidate), "--promote", "--stdout-json"]), 0)
                self.assertIsNone(replay.call_args_list[-1].args[0])
                self.assertTrue(all(c.args[2] == 10 for c in replay.call_args_list))
                self.assertIs(replay.call_args_list[0].kwargs["normalizer"], frozen)
                self.assertIs(freeze.call_args.args[2], stats)
                self.assertIs(freeze.call_args.kwargs["training"], False)
                result = json.loads(console.getvalue())
                self.assertEqual(result["promotion"]["status"], status)
                if status == "promoted":
                    self.assertEqual(save.call_args.args[1:3], (output, "best_model"))
                    self.assertEqual(save.call_args.kwargs["report"]["selection"], SURVIVAL_SELECTION)
                    self.assertIs(save.call_args.kwargs["normalization"], stats)
                    self.assertTrue(save.call_args.kwargs["publish"])
                else:
                    save.assert_not_called()

    def test_checkpoint_roundtrip_restores_optimizer_and_running_statistics(self):
        import psutil
        if psutil.virtual_memory().available < 768 * 1024**2:
            self.skipTest("Checkpoint serialization check needs 768 MiB available memory")
        import numpy as np
        import random
        import torch
        from gymnasium import spaces
        from stable_baselines3 import PPO
        from stable_baselines3.common.vec_env import DummyVecEnv
        from prairieking_training.env import OriginalGameEnv
        from prairieking_training.normalization import make_normalizer, snapshot

        config, _ = load_config()
        config["engine"] = {"game_sha256": "a" * 64, "game_version": "serialization-fixture"}
        model = PPO("MlpPolicy", None, device="cpu", policy_kwargs={"net_arch": config["net_arch"]},
                    seed=42, _init_setup_model=False)
        model.observation_space = spaces.Box(-1, 1, shape=(OBSERVATION_SIZE,), dtype=np.float32)
        model.action_space = spaces.Discrete(len(TacticalAction))
        model.n_envs = 1
        model._setup_model()
        for parameter in model.policy.parameters():
            model.policy.optimizer.state[parameter] = {
                "step": torch.tensor(3.0), "exp_avg": torch.ones_like(parameter),
                "exp_avg_sq": torch.ones_like(parameter)}
        stats = norm_fixture(config["gamma"], .1)
        with TemporaryDirectory() as directory:
            output = Path(directory)
            python_rng, numpy_rng = random.getstate(), np.random.get_state()
            torch_rng = torch.random.get_rng_state().clone()
            save_model(model, output, "latest", config, normalization=stats)
            self.assertEqual(random.getstate(), python_rng)
            np.testing.assert_array_equal(np.random.get_state()[1], numpy_rng[1])
            self.assertEqual(np.random.get_state()[2:], numpy_rng[2:])
            self.assertTrue(torch.equal(torch.random.get_rng_state(), torch_rng))
            archive = output / "latest.zip"
            document = read_bundle(archive, config)
            self.assertTrue(document["checkpoint_validation"]["reload"])
            with patch("prairieking_training.env.OriginalConnection"):
                vector = DummyVecEnv([lambda: OriginalGameEnv(config["environment"], config["rewards"])])
                normalizer = make_normalizer(vector, config["gamma"], read_stats(archive, document))
                try:
                    from prairieking_training.train import load_verified_model
                    restored = load_verified_model(archive, document, env=normalizer)
                    self.assertTrue(normalizer.training and normalizer.norm_reward)
                    for key, value in snapshot(normalizer).items():
                        np.testing.assert_array_equal(value, stats[key])
                    expected_state = model.policy.optimizer.state_dict()["state"]
                    actual_state = restored.policy.optimizer.state_dict()["state"]
                    self.assertEqual(expected_state.keys(), actual_state.keys())
                    for index, state in expected_state.items():
                        for name, value in state.items():
                            self.assertTrue(torch.equal(actual_state[index][name], value))
                finally:
                    normalizer.close()

    def test_incumbent_and_candidate_are_evaluated_with_separate_statistics(self):
        from prairieking_training import evaluate as evaluation

        config, output = load_config()
        candidate = output / "runs/test/step_002048.zip"
        incumbent = output / "best_model.zip"
        documents = {path: {"config": config, "training_contract": {}, "num_timesteps": 2048,
                            "ppo_updates": 4, "sha256": path.name} for path in (candidate, incumbent)}
        stats = {candidate: norm_fixture(config["gamma"], .4), incumbent: norm_fixture(config["gamma"], -.4)}
        reference = {"deathless_pre_final_boss_rate": 0.0, "pre_final_boss_rate": 1.0,
                     "mean_stages_reached": 13.0, "mean_lives_lost": 2.0, "mean_return": 5.0,
                     "item_pickup_rate": 0.5, "goal_seconds_by_seed": {2000000: 100.0}}
        with ExitStack() as stack:
            stack.enter_context(patch.dict(sys.modules, {"torch": SimpleNamespace(set_num_threads=Mock())}))
            stack.enter_context(patch("prairieking_training.train.read_bundle",
                                      side_effect=lambda path, *_: documents[path]))
            stack.enter_context(patch("prairieking_training.train.resolve_selected_model", return_value=incumbent))
            stack.enter_context(patch("prairieking_training.train.load_verified_model"))
            stack.enter_context(patch("prairieking_training.memory.MemoryGuard"))
            stack.enter_context(patch("prairieking_training.normalization.read_stats",
                                      side_effect=lambda path, _doc: stats[path]))
            freeze = stack.enter_context(patch("prairieking_training.normalization.make_normalizer"))
            save = stack.enter_context(patch("prairieking_training.train.save_model"))
            evaluate = stack.enter_context(patch.object(evaluation, "evaluate",
                                            side_effect=[{**reference, "mean_lives_lost": 1.0}, reference]))
            stack.enter_context(redirect_stdout(StringIO()))
            self.assertEqual(evaluation.main([str(candidate), "--promote", "--stdout-json"]), 0)
            self.assertIs(freeze.call_args_list[0].args[2], stats[candidate])
            self.assertIs(freeze.call_args_list[1].args[2], stats[incumbent])
            self.assertIs(save.call_args.kwargs["normalization"], stats[candidate])

            evaluate.side_effect = [reference, reference]
            save.reset_mock()
            with patch("prairieking_training.train.matching_pair", return_value=False), \
                    patch("prairieking_training.export.export_actor") as export:
                self.assertEqual(evaluation.main([str(candidate), "--promote", "--stdout-json"]), 0)
            save.assert_not_called()
            self.assertIs(export.call_args.args[2], documents[incumbent])
            self.assertIs(export.call_args.args[3], stats[incumbent])

    def test_recovery_pairs_preserve_their_own_normalization(self):
        import numpy as np
        from prairieking_training import train

        config, _ = load_config()
        config["engine"] = {"game_sha256": "a" * 64, "game_version": "fixture"}
        model = Mock(num_timesteps=2048, _n_updates=4)
        model.policy.state_dict.return_value = {}
        model.policy.optimizer.state = {}

        def weights(filename, **_kwargs):
            with ZipFile(filename, "w") as stream:
                stream.writestr("fixture", str(model._n_updates))

        model.save.side_effect = weights
        old = norm_fixture(config["gamma"], .2)
        new = norm_fixture(config["gamma"], -.4)
        with TemporaryDirectory() as directory, patch.object(train.importlib.metadata, "version", return_value="fixture"), patch.object(
                train, "verify_checkpoint", return_value={"reload": True}):
            output = Path(directory)
            save_model(model, output, "latest", config, normalization=old)
            model._n_updates = 8
            with patch.object(train, "commit_checkpoint", side_effect=OSError("commit interrupted")):
                with self.assertRaisesRegex(OSError, "commit"):
                    save_model(model, output, "latest", config, normalization=new)
            staged = resolve_resume(output, "latest")
            self.assertEqual(staged.name, "latest.pending.zip")
            np.testing.assert_array_equal(read_stats(staged, read_bundle(staged))["obs_mean"], new["obs_mean"])

            replace_file = train.os.replace
            manifest_commits = 0

            def interrupted(source, target):
                nonlocal manifest_commits
                if Path(source).name == "latest.pending.json":
                    manifest_commits += 1
                    if manifest_commits == 2:
                        raise OSError("manifest commit interrupted")
                return replace_file(source, target)

            with patch.object(train.os, "replace", side_effect=interrupted):
                with self.assertRaisesRegex(OSError, "manifest"):
                    save_model(model, output, "latest", config, normalization=new)
            recovery = output / "latest.recovery.zip"
            # A fully verified pending pair is committed before staging the next save.
            np.testing.assert_array_equal(read_stats(recovery, read_bundle(recovery))["obs_mean"], new["obs_mean"])
            resumed = resolve_resume(output, "latest")
            self.assertEqual(resumed.name, "latest.zip")
            np.testing.assert_array_equal(read_stats(resumed, read_bundle(resumed))["obs_mean"], new["obs_mean"])
            raw = read_bundle(resumed)
            budgets = dict(total_timesteps=600000, save_freq=25000, min_available_mb=1536, max_tree_rss_mb=4096)
            expanded = {**config, **budgets}
            self.assertEqual(read_bundle(resumed, expanded)["training_contract"], raw["training_contract"])
            # A checkpoint saved before budgets were removed remains resumable.
            old_manifest = {**raw, "training_contract": {
                **raw["training_contract"], **{key: config[key] for key in budgets}}}
            resumed.with_suffix(".json").write_text(json.dumps(old_manifest), encoding="utf-8")
            self.assertEqual(read_bundle(resumed, expanded)["training_contract"], raw["training_contract"])
            with self.assertRaisesRegex(ValueError, "training contract changed"):
                read_bundle(resumed, {**expanded, "gae_lambda": .9})
            raw["normalization"]["sha256"] = "0" * 64
            with self.assertRaisesRegex(ValueError, "VecNormalize"):
                read_stats(resumed, raw)

    def test_prune_archived_checkpoints_keeps_recent_window_and_top_level_models(self):
        from prairieking_training.train import ARCHIVE_RETENTION_STEPS, prune_archived_checkpoints
        self.assertEqual(ARCHIVE_RETENTION_STEPS, 500000)
        with TemporaryDirectory() as directory:
            output = Path(directory)
            for name in ("latest.zip", "latest.json", "best_model.zip", "best_model.json"):
                (output / name).write_text("keep", encoding="utf-8")
            old_run = output / "runs" / "20261210T000000Z"
            recent_run = output / "runs" / "20261211T000000Z"
            old_run.mkdir(parents=True)
            recent_run.mkdir(parents=True)
            for directory_path, stem, steps in (
                (old_run, "start", 0),
                (old_run, "step_051200", 51200),
                (old_run, "step_159744", 159744),
                (recent_run, "start", 159744),
                (recent_run, "step_200704", 200704),
                (recent_run, "step_700416", 700416),
            ):
                (directory_path / f"{stem}.zip").write_bytes(b"zip")
                (directory_path / f"{stem}.json").write_text(json.dumps({"num_timesteps": steps}), encoding="utf-8")
            removed = prune_archived_checkpoints(output, 700416)
            self.assertEqual(removed, 3)
            self.assertFalse(old_run.exists())
            self.assertTrue((recent_run / "step_200704.zip").is_file())
            self.assertTrue((recent_run / "step_700416.zip").is_file())
            self.assertTrue((recent_run / "start.zip").is_file())
            for name in ("latest.zip", "best_model.zip"):
                self.assertTrue((output / name).is_file())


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


def native_action(controller, packet, tactic=TacticalAction.BALANCED):
    state = controller.state(packet)
    return controller.choose(controller.plan(state), tactic), state


class RuleControllerTests(unittest.TestCase):
    def test_only_positive_bonus_ppo_environments_enable_tactical_aim(self):
        from prairieking_training.env import OriginalGameEnv

        with patch("prairieking_training.env.OriginalConnection"):
            for profile in ("real_game", "stage1_clear", "stage2_deathless", "stage3_polish"):
                config, _ = load_config(profile)
                for baseline in (True, False):
                    with self.subTest(profile=profile, baseline=baseline):
                        env = OriginalGameEnv(config["environment"], config["rewards"], baseline=baseline)
                        self.assertEqual(env.progression.dps_aim,
                                         not baseline and profile in ("stage2_deathless", "stage3_polish"))
                        env.close()

    def test_native_type_six_units_are_all_attack_targets(self):
        packet = rule_packet()
        packet["enemies"] = [dict(packet["enemies"][0], id=i, kind=6, health=1) for i in range(3)]
        state = RuleController().state(packet)
        self.assertEqual(len(state.enemies), 3)
        self.assertTrue(all(t.kind == "enemy" and t.health == 1 for t in state.enemies))

    def test_tactical_index_selects_a_planned_native_action(self):
        teacher = RuleController()
        teacher.policy = Mock()
        action = Action(Direction.UP, Direction.RIGHT, use_item=True)
        teacher.policy.plan.return_value = TacticalDecision((Action(),) * 5 + (action,) + (Action(),) * 2)
        command, state = native_action(teacher, rule_packet(), TacticalAction.AGGRESSIVE_AIM_USE_NOW)
        self.assertEqual(command, [1, 4, 1])
        teacher.policy.plan.assert_called_once_with(state, age=0.0, command_seconds=.05)
        teacher.policy.tactical_action.assert_not_called()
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


class TacticalPolicyTests(unittest.TestCase):
    def plan(self, raw):
        controller = RuleController()
        return controller.plan(controller.state(raw))

    def test_no_damage_recovery_switches_routes_and_releases_on_damage(self):
        from prairieking.ballistics import Shot

        controller = RuleController()
        raw = rule_packet()
        raw["enemies"][0]["health"] = 2
        with patch("prairieking.policy.solutions", side_effect=lambda state, *_a, **_kw: (
                Shot(state.enemies[0], Direction.UP, False, 50, 2, -50),)), patch(
                "prairieking.policy.firing_destination", return_value=(312, 384)) as search, patch(
                "prairieking.policy.exit_action", return_value=Action(Direction.LEFT, reason="fixture route")):
            for count in range(1, 151):
                raw["scalars"][12] += 50
                decision = controller.plan(controller.state(raw))
                if count in (59, 60, 149, 150):
                    action = decision.action_for(TacticalAction.BALANCED)
                    self.assertEqual("no-damage recovery" in action.reason, count >= 60)
                    self.assertEqual("distant recovery" in action.reason, count >= 150)
                    if count >= 60:
                        self.assertFalse(decision.rl_effective)
                        self.assertIs(action.move, Direction.LEFT)
                        self.assertTrue(all(decision.action_for(tactic) == action for tactic in TacticalAction))
            goal = controller.policy.distant_goal
            self.assertIsNotNone(goal)
            next_decision = controller.plan(controller.state(raw))
            self.assertIn("distant recovery", next_decision.actions[0].reason)
            self.assertEqual(controller.policy.distant_goal, goal)
            raw["enemies"][0]["health"] -= 1
            search.return_value = None
            controller.policy.firing_goal = None
            decision = controller.plan(controller.state(raw))
            self.assertEqual(controller.policy.no_damage_steps, 0)
            self.assertIsNone(controller.policy.distant_goal)
            self.assertNotIn("no-damage recovery", decision.actions[0].reason)

    def test_corner_pressure_leaves_room_for_center_kiting(self):
        raw = rule_packet()
        raw["player"] = [60, 60, 24, 24]
        raw["guidance"]["combat"].update(sprite_x=48, sprite_y=48)
        raw["enemies"][0].update(x=72, y=18, width=24, height=24)
        raw["pickups"] = [{"id": 2, "kind": 8, "value": 0, "x": 84, "y": 42, "remaining_ms": 500}]
        with patch("prairieking.policy.alignment_error", side_effect=AssertionError("unsafe frame scored aim")):
            decision = self.plan(raw)
        self.assertFalse(decision.context.attack_mode)
        self.assertTrue(decision.rl_effective)
        self.assertIs(decision.action_for(TacticalAction.BALANCED).move, Direction.DOWN)
        self.assertIs(decision.action_for(TacticalAction.AGGRESSIVE_AIM).move, Direction.DOWN)
        self.assertIs(decision.action_for(TacticalAction.PRIORITY_LOOT).move, Direction.DOWN)
        self.assertIs(decision.action_for(TacticalAction.KITE_CENTER).move, Direction.DOWN_RIGHT)

    def test_tactical_modes_share_baseline_combat_buffs_while_saving_sheriff_badge(self):
        for kind in (2, 3, 5, 6, 7, 10):
            with self.subTest(kind=kind):
                raw = rule_packet()
                raw["held_item"] = kind
                controller = RuleController()
                state = controller.state(raw)
                self.assertTrue(controller.policy.choose(state, age=0).use_item)
                self.assertTrue(controller.plan(state).action_for(TacticalAction.BALANCED).use_item)
                raw["effects"][kind] = 100
                self.assertFalse(self.plan(raw).action_for(None).use_item)
                self.assertFalse(self.plan(raw).action_for(TacticalAction.BALANCED).use_item)
                raw["effects"][kind] = 0
                raw["enemies"] = []
                self.assertFalse(self.plan(raw).action_for(None).use_item)
                self.assertFalse(self.plan(raw).action_for(TacticalAction.BALANCED).use_item)
        raw = rule_packet()
        raw["held_item"] = 9
        decision = self.plan(raw)
        self.assertFalse(decision.action_for(None).use_item)
        self.assertFalse(decision.action_for(TacticalAction.BALANCED).use_item)
        self.assertTrue(decision.action_for(TacticalAction.BALANCED_USE_NOW).use_item)

    def test_boss_item_retention_release_and_animation_lock(self):
        raw = rule_packet()
        raw["scalars"][3] = 12
        raw["held_item"] = 4
        raw["enemies"][0].update(x=390, y=120, kind=-2, health=40)
        decision = self.plan(raw)
        self.assertTrue(decision.rl_effective)
        hold = decision.action_for(TacticalAction.AGGRESSIVE_AIM)
        use = decision.action_for(TacticalAction.AGGRESSIVE_AIM_USE_NOW)
        self.assertFalse(hold.use_item)
        self.assertTrue(use.use_item)
        raw["effects"][4] = 1
        self.assertFalse(self.plan(raw).action_for(TacticalAction.BALANCED_USE_NOW).use_item)
        raw["effects"][4] = 0
        raw["scalars"][22] = 1
        self.assertFalse(self.plan(raw).action_for(TacticalAction.BALANCED_USE_NOW).use_item)
        raw["scalars"][22] = 0
        raw["enemies"][0].update(x=384, y=384)
        self.assertTrue(self.plan(raw).action_for(TacticalAction.BALANCED).use_item)

    def test_boss_high_aim_weight_can_change_the_move_independently_of_item_use(self):
        raw = rule_packet()
        raw["scalars"][3] = 12
        raw["enemies"][0].update(x=384, y=120, kind=-2, health=40)
        with patch("prairieking.policy.alignment_error", side_effect=lambda _s, _shot, shift, _age:
                   0.0 if shift[0] < 0 and shift[1] > 0 else .5):
            decision = self.plan(raw)
        self.assertTrue(decision.context.attack_mode and decision.context.clear_hit)
        self.assertIs(decision.action_for(TacticalAction.BALANCED).move, Direction.DOWN)
        self.assertIs(decision.action_for(TacticalAction.AGGRESSIVE_AIM).move, Direction.DOWN_LEFT)

    def test_loot_priority_beats_near_coin_and_can_collect_with_full_slot(self):
        raw = rule_packet()
        raw["held_item"] = 6
        raw["enemies"] = []
        raw["pickups"] = [
            {"id": 21, "kind": 0, "value": 1, "x": 384, "y": 445, "remaining_ms": 10000},
            {"id": 22, "kind": 3, "value": 0, "x": 444, "y": 384, "remaining_ms": 350},
            {"id": 23, "kind": 4, "value": 0, "x": 460, "y": 384, "remaining_ms": 8000},
            {"id": 24, "kind": 3, "value": 0, "x": 530, "y": 384, "remaining_ms": 50},
            {"id": 25, "kind": 1, "value": 5, "x": 384, "y": 460, "remaining_ms": 10000},
        ]
        decision = self.plan(raw)
        self.assertEqual([p.track.identifier for p in decision.context.loot], [22, 23, 25, 21, 24])
        self.assertFalse(decision.context.loot[-1].reachable)
        self.assertIs(decision.action_for(TacticalAction.BALANCED).move, Direction.DOWN)
        self.assertIs(decision.action_for(TacticalAction.PRIORITY_LOOT).move, Direction.RIGHT)
        self.assertIs(decision.action_for(TacticalAction.BALANCED_USE_NOW).move, Direction.RIGHT)
        raw["pickups"].append({"id": 26, "kind": 8, "value": 0, "x": 500, "y": 384, "remaining_ms": 10000})
        self.assertEqual(self.plan(raw).context.loot[0].track.identifier, 26)

    def test_empty_arena_uses_item_only_to_collect_a_reachable_replacement(self):
        raw = rule_packet()
        raw["enemies"] = []
        raw["held_item"] = 4
        coin = {"id": 1, "kind": 0, "value": 1, "x": 420, "y": 384, "remaining_ms": 2000}
        life = dict(coin, id=2, kind=8, value=0)
        ordinary = dict(coin, id=3, kind=3, value=0, x=500, remaining_ms=1)
        for ground in ([], [coin], [life], [ordinary]):
            raw["pickups"] = ground
            self.assertFalse(self.plan(raw).action_for(TacticalAction.BALANCED_USE_NOW).use_item)
        raw["pickups"] = [coin, dict(ordinary, remaining_ms=1000)]
        self.assertTrue(self.plan(raw).action_for(TacticalAction.BALANCED_USE_NOW).use_item)
        self.assertFalse(self.plan(raw).action_for(TacticalAction.BALANCED).use_item)

    def test_training_and_desktop_encode_the_same_native_state_and_velocity(self):
        import numpy as np
        from prairieking.bridge import Decoder
        trainer = RuleController()
        desktop = Decoder()
        raw = rule_packet()
        raw["enemy_bullets"] = [{"id": 5, "x": 510, "y": 290, "dx": -5, "dy": 2}]
        raw["enemies"][0].update(width=25, height=25, kind=6)
        guide = raw["guidance"]
        for index in (1, 2):
            raw = copy.deepcopy(raw)
            raw["scalars"][12] += 50
            raw["enemies"][0]["x"] += 3
            snapshot = {"protocol": 3, "phase": "battle", "instance": "a" * 32, "encounter": 1, "pid": 42,
                        "sequence": index, "stamp": index * 5000, "frequency": 100000,
                        "active": True, "read_only": True,
                        "player": dict(zip(("x", "y", "width", "height"), raw["player"])),
                        "enemies": [dict(e, x=e["x"] - e["width"] // 2, y=e["y"] - e["height"] // 2)
                                    for e in raw["enemies"]],
                        "enemy_bullets": [dict(b, motion_x_per_tick=b["dx"], motion_y_per_tick=b["dy"])
                                          for b in raw["enemy_bullets"]],
                        "pickups": [], "blocked": guide["blocked"], "shot_blocked": guide["shot_blocked"],
                        "combat": guide["combat"], "own_bullet_count": 0,
                        "capabilities": dict.fromkeys(("player", "enemies", "enemy_bullets",
                                                       "pickups", "map", "coin_types_verified"), True),
                        "world": {"tile": 48, "width": 768, "height": 768},
                        "flags": {"menu": False, "over": False, "restart": 0, "battle": True},
                        "read_ms": .3, "native": raw}
            trained = trainer.state(raw)
            seen = desktop.decode(json.dumps(snapshot).encode(), 42, index * .05 + .001, 100 + index * .05).state
        self.assertAlmostEqual(trained.enemies[0].vx, 60)
        self.assertEqual(trained.enemies, seen.enemies)
        self.assertEqual(trained.bullets, seen.bullets)
        self.assertEqual((trained.bullets[0].box.width, trained.bullets[0].box.height), (12, 12))
        feature = encode_observation(trained, trainer.plan(trained).context)
        other = encode_observation(seen, RuleController().plan(seen).context)
        np.testing.assert_array_equal(feature, other)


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

    def test_selects_two_affordable_upgrades_then_leaves(self):
        teacher = RuleController()
        raw = self.packet()
        native_action(teacher, raw)
        self.assertIn("type=6", teacher.last_reason)
        bought = copy.deepcopy(raw)
        bought["scalars"][1] = 15
        bought["store"] = raw["store"][:2]
        native_action(teacher, bought)
        self.assertIn("purchase observed", teacher.last_reason)
        self.assertIn("type=0", teacher.last_reason)
        final = copy.deepcopy(bought)
        final["scalars"][1] = 5  # Only the life upgrade remains and costs 10.
        final["store"] = bought["store"][1:]
        native_action(teacher, final)
        self.assertIn("purchase observed", teacher.last_reason)
        self.assertIn("follow exit", teacher.last_reason)

    def test_low_lives_prioritizes_life_and_zero_budget_skips(self):
        teacher = RuleController()
        native_action(teacher, self.packet(lives=1))
        self.assertIn("type=5", teacher.last_reason)
        teacher = RuleController()
        native_action(teacher, self.packet(coins=0, lives=20))
        self.assertIn("no affordable", teacher.last_reason)
        teacher = RuleController()
        raw = self.packet(coins=10, lives=3)
        raw["store"] = [raw["store"][1]]
        native_action(teacher, raw)
        self.assertIn("type=5", teacher.last_reason)

    def test_stalled_shop_exit_rotates_then_resumes_route_after_movement(self):
        for normal_move in (Direction.LEFT, Direction.STOP):
            with self.subTest(normal_move=normal_move):
                controller = RuleController()
                raw = self.packet(coins=11)
                raw["enemies"] = []
                raw["scalars"][2:4] = [0, 4]
                raw["store"] = [{"id": 3, "kind": 3, "price": 8, "x": 372, "y": 312}]
                raw["player"][:2] = [390, 273]
                raw["guidance"]["combat"].update(sprite_x=378, sprite_y=261)
                with patch("prairieking.navigation.exit_action", return_value=Action(normal_move)):
                    native_action(controller, raw)
                    self.assertTrue(controller.policy.shop.skip_stalled_purchase())
                    for _ in range(5):
                        action, _ = native_action(controller, raw)
                        self.assertEqual(DIRECTIONS[action[0]], normal_move)
                        self.assertIn("follow exit", controller.last_reason)
                    for _ in range(6):
                        decision = controller.plan(controller.state(raw)).action_for(TacticalAction.BALANCED)
                        self.assertIs(decision.move, Direction.DOWN)
                        self.assertEqual(decision.valid_for, controller.command_seconds)
                    action, _ = native_action(controller, raw)
                    self.assertIs(DIRECTIONS[action[0]], Direction.LEFT)
                    self.assertIn("exit recovery left", controller.last_reason)
                    raw["player"][1] += 24
                    raw["guidance"]["combat"]["sprite_y"] += 24
                    action, _ = native_action(controller, raw)
                    self.assertIs(DIRECTIONS[action[0]], normal_move)
                    self.assertNotIn("exit recovery", controller.last_reason)

    def test_stationary_reward_with_stop_route_recovers_after_six_intervals(self):
        controller = RuleController()
        raw = self.packet(coins=0)
        raw["scalars"][17] = 0
        raw["enemies"] = raw["store"] = []
        raw["guidance"].update(phase="reward", exit={"x": 384, "y": 480, "dx": 0, "dy": 0})
        with patch("prairieking.policy.exit_action", return_value=Action(reason="destination is blocked")):
            for _ in range(6):
                action, _ = native_action(controller, raw)
                self.assertIs(DIRECTIONS[action[0]], Direction.STOP)
            action, _ = native_action(controller, raw)
            self.assertIs(DIRECTIONS[action[0]], Direction.DOWN)
            self.assertIn("exit recovery", controller.last_reason)

    def test_small_forward_steps_do_not_trigger_exit_escape(self):
        controller = RuleController()
        raw = self.packet(coins=0)
        raw["enemies"] = raw["store"] = []
        with patch("prairieking.navigation.exit_action", return_value=Action(Direction.RIGHT)):
            for _ in range(18):
                raw["player"][0] += 3
                raw["guidance"]["combat"]["sprite_x"] += 3
                action, _ = native_action(controller, raw)
                self.assertIs(DIRECTIONS[action[0]], Direction.RIGHT)
                self.assertNotIn("exit recovery", controller.last_reason)

    def test_stationary_shop_skips_only_the_blocked_offer_even_with_move_commands(self):
        controller = RuleController()
        raw = self.packet()
        raw["enemies"] = []
        with patch("prairieking.navigation.exit_action", return_value=Action(Direction.LEFT)):
            for _ in range(30):
                native_action(controller, raw)
                self.assertIn("type=6", controller.last_reason)
            native_action(controller, raw)
            self.assertIn("stationary for 30", controller.last_reason)
            self.assertIn("type=0", controller.last_reason)

    def test_shop_exit_recovery_breaks_nine_pixel_horizontal_oscillation(self):
        controller = RuleController()
        raw = self.packet(coins=0)
        raw["enemies"] = []
        raw["store"] = []
        raw["scalars"][2:4] = [0, 4]
        with patch("prairieking.navigation.exit_action") as route:
            for sprite_x, move in ((378, Direction.RIGHT), (387, Direction.LEFT)) * 3:
                raw["player"][:2] = [sprite_x + 12, 273]
                raw["guidance"]["combat"].update(sprite_x=sprite_x, sprite_y=261)
                route.return_value = Action(move)
                action, _ = native_action(controller, raw)
                self.assertIs(DIRECTIONS[action[0]], move)
                self.assertNotIn("exit recovery", controller.last_reason)

            route.return_value = Action(Direction.RIGHT)
            for offset in (0, 9, 18):
                raw["player"][:2] = [390, 273 + offset]
                raw["guidance"]["combat"].update(sprite_x=378, sprite_y=261 + offset)
                action, _ = native_action(controller, raw)
                self.assertIs(DIRECTIONS[action[0]], Direction.DOWN)
                self.assertIn("exit recovery down", controller.last_reason)

            raw["player"][1] = 297
            raw["guidance"]["combat"]["sprite_y"] = 285
            action, _ = native_action(controller, raw)
            self.assertIs(DIRECTIONS[action[0]], Direction.RIGHT)
            self.assertNotIn("exit recovery", controller.last_reason)

    def test_shop_exit_vertical_loop_tries_both_sides_before_moving_down_again(self):
        controller = RuleController()
        raw = self.packet(coins=0)
        raw["enemies"] = []
        raw["store"] = []
        raw["scalars"][2:4] = [2, 6]
        raw["guidance"]["combat"]["sprite_x"] = 352.5
        # Fixed observations within the reported vertical band, including a still
        # frame at the trigger. The log only samples some of the native requests.
        with patch("prairieking.navigation.exit_action") as route:
            for index, sprite_y in enumerate((234, 243, 252, 243, 234, 243, 243)):
                raw["player"][:2] = [364.5, sprite_y + 12]
                raw["guidance"]["combat"]["sprite_y"] = sprite_y
                move = Direction.UP if sprite_y == 252 else Direction.DOWN
                route.return_value = Action(move, reason="fixture exit waypoint")
                action, _ = native_action(controller, raw)
                self.assertIn("fixture exit waypoint", controller.last_reason)
                self.assertIs(DIRECTIONS[action[0]], move if index < 6 else Direction.LEFT)
            for _ in range(5):
                action, _ = native_action(controller, raw)
                self.assertIs(DIRECTIONS[action[0]], Direction.LEFT)
            action, _ = native_action(controller, raw)
            self.assertIs(DIRECTIONS[action[0]], Direction.RIGHT)
            raw["guidance"]["combat"]["sprite_x"] += 27
            raw["player"][0] += 27
            action, _ = native_action(controller, raw)
            self.assertIs(DIRECTIONS[action[0]], Direction.DOWN)
            self.assertNotIn("exit recovery", controller.last_reason)

    def test_exit_recovery_does_not_step_into_progression_reward_while_collecting(self):
        controller = RuleController()
        raw = self.packet(coins=0)
        raw["enemies"] = []
        raw["store"] = []
        raw["pickups"] = [
            {"id": 1, "x": 500, "y": 375, "kind": 0, "remaining_ms": 3000, "value": 1},
            {"id": 2, "x": 384, "y": 426, "kind": -1, "remaining_ms": 3000, "value": 0},
        ]
        with patch("prairieking.policy.exit_action", return_value=Action(Direction.LEFT)):
            for _ in range(6):
                action, _ = native_action(controller, raw)
                self.assertIs(DIRECTIONS[action[0]], Direction.LEFT)
            action, _ = native_action(controller, raw)
        self.assertIs(DIRECTIONS[action[0]], Direction.RIGHT)
        self.assertIn("collect remaining drops before exit", controller.last_reason)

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

    def test_shop_exit_escapes_when_player_is_wedged_in_skipped_product_box(self):
        teacher = RuleController()
        raw = self.offset_shop_packet(player=(426, 289.5, 24, 24))
        raw["scalars"][1] = 24
        raw["store"][1]["kind"] = 1
        raw["store"][1]["price"] = 20
        raw["store"][2]["price"] = 30
        teacher.policy.shop.visit = (("original",), 0, 2)
        teacher.policy.shop.excluded = {(3, 372, 312), (1, 432, 312)}
        action, _ = native_action(teacher, raw)
        self.assertIn(DIRECTIONS[action[0]], (Direction.LEFT, Direction.DOWN))
        self.assertIn("follow exit", teacher.last_reason)

    def test_shop_routes_to_offset_product_while_preserving_other_obstacles(self):
        teacher = RuleController()
        raw = self.offset_shop_packet()
        original = copy.deepcopy(raw)
        action, state = native_action(teacher, raw)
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
        action, _ = native_action(teacher, self.offset_shop_packet(player=(444, 348, 24, 24)))
        self.assertEqual(action[0], DIRECTIONS.index(Direction.LEFT))
        self.assertIn("waypoint=(432, 360)", teacher.last_reason)
        # Both surrounding tile centres (408 and 456) are blocked by products,
        # but the actual selected contact point (432,312) has a clear approach.
        action, _ = native_action(teacher, self.offset_shop_packet(player=(420, 348, 24, 24)))
        self.assertEqual(action[0], DIRECTIONS.index(Direction.UP))
        self.assertIn("waypoint=(432, 312)", teacher.last_reason)

    def test_shop_does_not_remove_a_merchant_overlapping_the_selected_approach(self):
        teacher = RuleController()
        raw = self.offset_shop_packet()
        raw["guidance"]["transit_obstacles"][-1] = {
            "x": 420, "y": 300, "width": 48, "height": 48}
        action, _ = native_action(teacher, raw)
        self.assertEqual(list(action), [0, 0, 0])
        self.assertIn("destination is blocked", teacher.last_reason)

    def test_shop_keeps_moving_near_item_until_purchase_is_observed(self):
        controller = RuleController()
        # A player box near the reported sprite location and selected product.
        raw = self.offset_shop_packet(player=(472, 303.5, 24, 24))
        raw["scalars"][1] = 17
        action, _ = native_action(controller, raw)
        self.assertEqual(action, [DIRECTIONS.index(Direction.RIGHT), 0, 0])
        self.assertIn("step into the selected item", controller.last_reason)
        raw["scalars"][1] = 2
        raw["store"].pop()
        native_action(controller, raw)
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
                    action, _ = native_action(controller, raw)
                    self.assertEqual(action[0], DIRECTIONS.index(Direction.RIGHT))
                raw["player"][0] = 376.5
                action, _ = native_action(controller, raw)
                if blocked:
                    self.assertIn("contact path became blocked", controller.last_reason)
                else:
                    self.assertEqual(action[0], DIRECTIONS.index(Direction.RIGHT))
                    raw["player"][0] = 385.5
                    native_action(controller, raw)
                    self.assertIn("contact attempt ended without purchase", controller.last_reason)
                self.assertEqual(raw["scalars"][1], 18)
                native_action(controller, raw)
                self.assertIn("no affordable supported upgrade", controller.last_reason)

    def test_shop_auto_skips_persistently_blocked_offer_for_desktop_and_training(self):
        controller = RuleController()
        raw = self.offset_shop_packet(player=(264, 648, 24, 24))
        raw["scalars"][1] = 15
        # A fence tile at col 10, row 6 (x=480..528, y=288..336) overlaps the
        # 15-coin bullet damage offer at (492, 312).
        raw["guidance"]["blocked"] = [6 * 16 + 10]
        for index in range(9):
            action, _ = native_action(controller, raw)
            if index < 6:
                self.assertEqual(list(action), [0, 0, 0])
            else:
                self.assertIn("exit recovery", controller.last_reason)
            self.assertIn("type=6", controller.last_reason)
            self.assertIn("destination is blocked", controller.last_reason)
        action, _ = native_action(controller, raw)
        self.assertNotEqual(action[0], 0)
        self.assertIn("shop skip: destination is blocked", controller.last_reason)
        self.assertIn("type=0", controller.last_reason)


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
            controller = RuleController()
            state = controller.state(packet)
            observation = encode_observation(state, controller.plan(state).context)
            self.assertEqual(observation.shape, (164,))
            self.assertEqual(observation.dtype, np.float32)
            self.assertTrue(np.isfinite(observation).all())
            self.assertLessEqual(float(np.max(np.abs(observation))), 1)
            self.assertEqual(state.scene, Scene.EXIT)
            self.assertEqual(state.destination, (384, 648))
            self.assertEqual(packet["pickups"][0]["remaining_ms"], 2**31 - 1)

    def test_invalid_duration_remains_an_explicit_field_error(self):
        for duration in (float("nan"), float("inf"), 2**31, "forever"):
            with self.assertRaisesRegex(ValueError, "pickup remaining_ms"):
                RuleController().state(self.reward_packet(-1, duration))


class OriginalTransitionTests(unittest.TestCase):
    """Static RPC reply fixtures, with no server, game loop or simulated world."""

    def environment(self, replies, battle_action=(0, 0, 0), *, profile="real_game"):
        from prairieking_training.env import OriginalGameEnv
        config, _ = load_config(profile)
        env = object.__new__(OriginalGameEnv)
        env.settings, env.weights = config["environment"], config["rewards"]
        env.gamma = config["gamma"]
        env.baseline = False
        env.connection = Mock()
        env.check_resources = None
        env.connection.hello = {"instance": "a" * 32}
        env.connection.request.side_effect = replies
        env.sequence, env.steps, env.finished, env.policy_return = 0, 0, False, 0.0
        env.levels = set()
        env.navigation_stalled = False
        env.last_shop_reason, env.last_navigation_log = None, float("inf")
        env.progression = RuleController()
        plan = env.progression.plan
        move, aim, use_item = battle_action
        action = Action(DIRECTIONS[move], DIRECTIONS[aim], use_item=bool(use_item))
        effective = TacticalDecision((action,) * 7 + (Action(Direction.UP_LEFT, Direction.RIGHT, use_item=True),))
        env.progression.plan = Mock(side_effect=lambda state: (
            effective if state.scene is Scene.BATTLE else plan(state)))
        env.raw = rule_packet()
        env.state = env.progression.state(env.raw)
        env.decision = effective
        env.progress = NavigationProgress(env.raw)
        env.episode_events = dict.fromkeys(EVENT_KEYS, 0)
        env._reset_combat_stats()
        env.episode_reward_terms = dict.fromkeys((*env.weights, "danger_shaping"), 0.0)
        return env

    def test_combat_diagnostics_exclude_transitions_and_weight_by_totals(self):
        from prairieking_training.evaluate import _combat_metrics

        env = self.environment([])
        env.raw["scalars"][2:4] = [1, 10]
        events = dict(seconds=1, damage_dealt=4, kills=1, kill_latency_sum=3)
        receipt = dict(action=[0, 1, 0], shots_observed=2)
        for identifier in (2, 2, 3):
            decision = TacticalDecision((Action(),), TacticalContext(firing_target_id=identifier))
            env._record_combat(env.raw, decision, events, receipt)
        env.raw["guidance"]["phase"] = "transition"
        env._record_combat(env.raw, decision, events, receipt)
        stats = _combat_metrics([{"combat_stats": env.combat_stats},
                                 {"combat_stats": {"damage": 3, "shots_observed": 4, "seconds": 2}}])
        self.assertEqual(stats["damage_per_shot"], 1.5)
        self.assertEqual(stats["damage_per_second"], 3)
        self.assertEqual(stats["graveyard_damage_per_second"], 4)
        self.assertEqual(stats["graveyard_kill_latency"], 3)
        self.assertEqual(stats["target_switch_rate"], .5)
        self.assertIsNone(_combat_metrics([{}])["damage_per_shot"])

    def test_dps_counts_only_changed_commands_and_their_observed_projectiles(self):
        from prairieking_training.evaluate import _combat_metrics

        env = self.environment([])
        env.progression.dps_aim = True
        changed = Action(aim=Direction.LEFT, aim_target_id=42)
        events = dict(seconds=.05, damage_dealt=0, kills=0, kill_latency_sum=0)
        with patch.object(env.progression.policy, "tactical_action", side_effect=[changed, changed, Action(aim=Direction.UP)]):
            for shots, ticks in ((3, 3), (0, 0), (7, 3)):
                command = env.progression.choose(env.decision, TacticalAction.AGGRESSIVE_AIM)
                env._record_combat(env.raw, env.decision, events,
                                   dict(action=command, shots_observed=shots, input_ticks=ticks, aim_ticks=ticks))
        stats = _combat_metrics([{"combat_stats": env.combat_stats}])
        self.assertEqual((stats["dps_aim_changes"], stats["dps_shots_observed"]), (1, 3))
        self.assertIsNone(_combat_metrics([{"combat_stats": {}}])["dps_aim_changes"])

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

    def test_fixed_wave_timer_is_free_but_boss_and_cleanup_time_are_charged(self):
        env = self.environment([])
        raw = rule_packet()
        raw["scalars"][4] = 10000
        self.assertEqual(env.time_cost_units(raw, 10), 0)
        self.assertEqual(env.room_elapsed_seconds, 0)
        raw["scalars"][3] = 4
        self.assertGreater(env.time_cost_units(raw, 10), 10)
        raw["scalars"][3:5] = [5, 0]
        self.assertGreater(env.time_cost_units(raw, 10), 10)

    def reply(self, sequence, phase, action, **changes):
        raw = rule_packet()
        raw["phase"] = raw["guidance"]["phase"] = phase
        if phase == "exit":
            raw["player"] = [396, 396, 24, 24]  # Centre of a passable tile, aligned for downward travel.
            raw["guidance"]["exit"] = {"x": 384, "y": 744, "dx": 0, "dy": 1}
        events = dict.fromkeys(EVENT_KEYS, 0)
        events["seconds"] = .05
        events.update(changes)
        reason = "game_over" if phase == "game_over" else "before_final_boss_defeat" if events["pre_final_boss"] else None
        return {"protocol": 1, "origin": "stardew-original", "instance": "a" * 32,
            "sequence": sequence, "terminated": reason is not None, "terminal_reason": reason, "state": raw, "events": events,
            "input": {"action": action, "input_ticks": 3, "move_ticks": 0, "aim_ticks": 0,
                      "moved_ticks": 0, "shots_observed": 0, "before": [384, 384], "after": [384, 384]}}

    def test_death_telemetry_uses_pre_step_state_and_resets_without_init(self):
        second = self.reply(1, "battle", [0, 0, 0], life_lost=1)
        second["state"]["scalars"][2:4] = [2, 8]
        second["state"]["enemies"][0].update(x=420, y=384, kind=-1)
        env = self.environment([second, self.reply(2, "respawn", [0, 0, 0], life_lost=1),
                                self.reply(3, "game_over", [0, 0, 0], game_over=1),
                                self.reply(4, "battle", [0, 0, 0])])
        env.raw["scalars"][2:4] = [0, 4]
        env.raw["enemy_bullets"] = [{"id": 3, "x": 450, "y": 380, "dx": -10, "dy": 0}]
        env.raw["held_item"] = 9
        env.state = env.progression.state(env.raw)
        env.decision = TacticalDecision((Action(reason="route around blockers"),),
                                        TacticalContext(clearance=(1,) + (-1,) * 7))
        self.assertFalse(hasattr(env, "episode_deaths"))
        env.step(TacticalAction.BALANCED)
        self.assertEqual(env.episode_deaths["last"], "0-4 bullet (384,384) [trap,item:9,route,rule]")
        env.decision = TacticalDecision(env.decision.actions, TacticalContext(clearance=(1,) * 8))
        _, _, done, _, info = env.step(TacticalAction.BALANCED)
        self.assertTrue(done)
        deaths = info["episode"]["deaths"]
        self.assertEqual(info["episode"]["combat_stats"]["trap:bullet"], 1)
        first = deaths["first"]
        self.assertEqual((first["stage"], first["cause"], first["flags"]),
                         ("0-4", "bullet", ["trap", "item:9", "route", "rule"]))
        self.assertEqual(deaths, {"first": first, "by_stage": {"0-4": 1, "2-8": 1},
                                  "by_category": {"route_blunder": 1, "freeze_or_item": 1,
                                                  "corner_trap": 0, "center_overwhelmed": 0},
                                  "by_cause": {"bullet": 1, "enemy_-1": 1},
                                  "flags": {"trap": 1, "item": 1, "route": 1, "rule": 1},
                                  "last": "2-8 enemy_-1 (384,384)"})
        env.reset(seed=42)
        self.assertEqual(env.episode_deaths, {"by_stage": {}, "by_cause": {}, "flags": {}, "first": None,
                                              "last": None, "by_category": dict.fromkeys(deaths["by_category"], 0)})
        self.assertEqual(deaths["by_cause"], {"bullet": 1, "enemy_-1": 1})

    def test_death_telemetry_counts_automatic_losses_and_unknown_causes(self):
        forced = self.reply(1, "battle", [0, 0, 0])
        forced["state"]["enemies"] = []
        env = self.environment([forced, self.reply(2, "game_over", [0, 0, 0], life_lost=1, game_over=1)])
        env.progression.plan = Mock(return_value=TacticalDecision(
            (Action(reason="idle recovery"),), TacticalContext(clearance=(1,) * 8)))
        _, _, _, _, info = env.step(TacticalAction.BALANCED)
        self.assertEqual(info["navigation_steps"], 1)
        deaths = info["episode"]["deaths"]
        self.assertEqual(deaths["by_cause"], {"unknown": 1})
        self.assertEqual(deaths["last"], "0-0 unknown (384,384) [route,rule]")

    def test_death_cause_resolves_competing_threats_and_distance_fallback(self):
        for enemy_x, bullet_x, speed, cause in (
                (422, 440, -10, "bullet"),   # Imminent impact, enemy nearby.
                (422, 414, 10, "enemy_6"),   # Receding bullet, enemy closer.
                (480, 450, 0, "bullet"),     # Both beyond 24px, inside 80px.
                (470, 480, 0, "enemy_6"),
                (510, 500, 0, "unknown")):
            with self.subTest(cause=cause, bullet_x=bullet_x):
                env = self.environment([self.reply(1, "game_over", [0, 0, 0], life_lost=1, game_over=1)])
                env.raw["enemies"][0].update(x=enemy_x, y=384, kind=6)
                env.raw["enemy_bullets"] = [{"id": 2, "x": bullet_x, "y": 380, "dx": speed, "dy": 0}]
                env.state = env.progression.state(env.raw)
                info = env.step(TacticalAction.BALANCED)[-1]
                self.assertEqual(info["episode"]["deaths"]["by_cause"], {cause: 1})

    def test_exit_uses_existing_navigation_and_only_credits_wave_progress(self):
        import numpy as np
        env = self.environment([self.reply(1, "exit", [0, 0, 0], damage_dealt=4),
                                self.reply(2, "battle", [2, 0, 0], stage_cleared=1, missed_items=1)])
        observation, reward, done, truncated, info = env.step(TacticalAction.BALANCED)
        self.assertFalse(done or truncated)
        self.assertEqual(info["navigation_steps"], 1)
        self.assertEqual(env.connection.request.call_args_list[1].args[0]["action"], [2, 0, 0])
        self.assertAlmostEqual(info["seconds"], .1)
        cost_units = .05 + .05**2 / 120
        self.assertAlmostEqual(reward, 4 * .008 + 10.0 + 6.0 - .04 * cost_units)
        self.assertEqual(info["reward_terms"]["missed_items"], 0)
        self.assertEqual(env.episode_reward_terms["missed_items"], -.15)
        self.assertLess(env.episode_reward_terms["seconds"], info["reward_terms"]["seconds"])
        self.assertEqual((info["damage_dealt"], info["stage_cleared"]), (4, 1))
        self.assertEqual((env.episode_events["damage_dealt"], env.episode_events["stage_cleared"]), (4, 1))
        np.testing.assert_array_equal(observation, encode_observation(env.state, env.decision.context))

    def test_missing_or_fractional_native_damage_receipt_is_rejected(self):
        for value in (None, 0.5):
            with self.subTest(value=value):
                packet = self.reply(1, "battle", [0, 0, 0], damage_dealt=value)
                if value is None:
                    del packet["events"]["damage_dealt"]
                with self.assertRaisesRegex(ValueError, "original-engine event report|Native damage"):
                    self.environment([packet]).step(TacticalAction.BALANCED)

    def test_discrete_tactics_and_macro_step_skip_identical_native_inputs(self):
        from prairieking_training.env import OriginalGameEnv
        config, _ = load_config()
        with patch("prairieking_training.env.OriginalConnection"):
            declared = OriginalGameEnv(config["environment"], config["rewards"])
        self.assertEqual(declared.action_space.n, 8)
        self.assertEqual(declared.observation_space.shape, (164,))

        forced = self.reply(1, "battle", [0, 0, 0])
        forced["state"]["enemies"] = []
        forced["state"]["scalars"][4] = 10000
        env = self.environment([forced, self.reply(2, "battle", [0, 0, 0], damage_dealt=5)])
        effective = env.decision
        env.progression.plan = Mock(side_effect=lambda state: (
            effective if state.enemies else TacticalDecision((Action(),))))
        _, reward, done, _, info = env.step(TacticalAction.BALANCED)
        self.assertFalse(done)
        self.assertEqual((env.steps, info["navigation_steps"], env.connection.request.call_count), (1, 1, 2))
        self.assertAlmostEqual(reward, 5 * .008 - .04 * (.05 + .05**2 / 120))

    def test_reset_advances_forced_start_before_first_policy_input(self):
        waiting = self.reply(1, "battle", [0, 0, 0])
        waiting["state"]["enemies"] = []
        env = self.environment([waiting, self.reply(2, "battle", [0, 0, 0])])
        effective = env.decision
        env.progression.plan = Mock(side_effect=lambda state: (
            effective if state.enemies else TacticalDecision((Action(),))))
        observation, _ = env.reset(seed=42)
        self.assertEqual(observation.shape, (164,))
        self.assertEqual(env.steps, 0)
        self.assertEqual([c.args[0]["op"] for c in env.connection.request.call_args_list], ["reset", "step"])
        self.assertTrue(env.decision.rl_effective)

    def test_tactic_is_translated_to_the_rules_native_action(self):
        action = [1, 2, 0]
        env = self.environment([self.reply(1, "battle", action)], battle_action=tuple(action))
        with self.assertRaisesRegex(ValueError, "tactical action index"):
            env.step(action)
        env.connection.request.assert_not_called()
        _, _, _, _, info = env.step(TacticalAction.PRIORITY_LOOT)
        self.assertEqual(env.connection.request.call_args.args[0]["action"], action)
        self.assertEqual(info["tactic"], "PRIORITY_LOOT")

    def test_respawn_keeps_life_penalty_and_continues_same_episode(self):
        env = self.environment([self.reply(1, "respawn", [4, 4, 0], life_lost=1),
                                self.reply(2, "battle", [0, 0, 0])], battle_action=(4, 4, 0))
        _, _, done, truncated, info = env.step(TacticalAction.BALANCED)
        self.assertFalse(done or truncated)
        self.assertEqual(info["life_lost"], 1)
        self.assertEqual(info["reward_terms"]["life_lost"], env.weights["life_lost"])
        self.assertAlmostEqual(info["seconds"], .1)

    def test_long_lived_boss_reward_advances_without_resetting_episode(self):
        reward = self.reply(1, "reward", [0, 0, 0])
        reward["state"] = OriginalRewardObservationTests.reward_packet(-1, 2**31 - 1)
        env = self.environment([reward, self.reply(2, "battle", [2, 0, 0])])
        env.progression.choose = Mock(side_effect=([0, 0, 0], [2, 0, 0]))
        _, _, done, truncated, info = env.step(TacticalAction.BALANCED)
        self.assertFalse(done or truncated)
        self.assertEqual(info["navigation_steps"], 1)
        self.assertEqual([call.args[0]["op"] for call in env.connection.request.call_args_list], ["step", "step"])

    def navigation_environment(self, replies):
        env = self.environment(replies)
        plan = env.progression.plan
        env.progression.plan = Mock(side_effect=lambda state: (
            plan(state) if state.scene is Scene.BATTLE else TacticalDecision((Action(),))))
        env.progression.policy.shop = Mock()
        return env

    def test_navigation_returning_to_battle_at_old_limit_is_not_aborted(self):
        replies = (self.reply(i, "battle" if i == 1201 else "reward", [0, 0, 0])
                   for i in range(1, 1202))
        env = self.navigation_environment(replies)
        _, _, done, truncated, info = env.step(TacticalAction.BALANCED)
        self.assertFalse(done or truncated)
        self.assertEqual(info["navigation_steps"], 1200)
        self.assertEqual(env.connection.request.call_count, 1201)

    def test_navigation_with_native_pickup_progress_can_exceed_old_limit(self):
        replies = (self.reply(i, "battle" if i == 1302 else "reward", [0, 0, 0],
                              coin_value=int(i == 601)) for i in range(1, 1303))
        env = self.navigation_environment(replies)
        env.check_resources = Mock()
        _, _, done, truncated, info = env.step(TacticalAction.BALANCED)
        self.assertFalse(done or truncated)
        self.assertEqual(info["navigation_steps"], 1301)
        self.assertEqual(info["coin_value"], 1)
        self.assertEqual(env.check_resources.call_count, 1302)

    def test_navigation_without_native_progress_reports_actual_stalled_phase(self):
        replies = (self.reply(i, "reward", [0, 0, 0]) for i in range(1, 1202))
        env = self.navigation_environment(replies)
        with self.assertRaisesRegex(NavigationStalled, "no native progress.*phase=reward"):
            env.step(TacticalAction.BALANCED)
        self.assertFalse(env.finished)
        self.assertEqual(env.connection.request.call_count, 1201)
        env.connection.request.side_effect = [self.reply(1202, "battle", [0, 0, 0])]
        env.reset(seed=23)
        self.assertEqual(env.connection.request.call_args.args[0]["op"], "reset")
        self.assertFalse(env.navigation_stalled or env.finished)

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
        _, _, terminated, truncated, info = env.step(TacticalAction.BALANCED)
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
                env.progress = NavigationProgress(env.raw)
                env.progress.idle_steps = STALL_REQUESTS - 1
                if progressed == "none":
                    with self.assertRaisesRegex(NavigationStalled, "no native progress.*phase=battle"):
                        env.step(TacticalAction.BALANCED)
                    self.assertTrue(env.navigation_stalled)
                    self.assertFalse(env.finished)
                else:
                    _, _, terminated, truncated, _ = env.step(TacticalAction.BALANCED)
                    self.assertFalse(terminated or truncated or env.navigation_stalled)
                    self.assertEqual(env.progress.idle_steps, 0)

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
        _, _, done, truncated, info = env.step(TacticalAction.BALANCED)
        self.assertTrue(done)
        self.assertFalse(truncated)
        self.assertEqual(env.connection.request.call_count, 1)
        self.assertEqual(info["episode"]["game_over"], 1)

    def test_delayed_game_over_after_respawn_penalizes_the_battle_action(self):
        respawn = self.reply(1, "respawn", [0, 0, 0], life_lost=1)
        respawn["state"]["scalars"][11] = 2500
        ended = self.reply(2, "game_over", [0, 0, 0], game_over=1, missed_items=1)
        env = self.environment([respawn, ended])
        _, reward, terminated, truncated, info = env.step(TacticalAction.BALANCED)
        self.assertTrue(terminated and not truncated)
        self.assertEqual(info["navigation_steps"], 1)
        self.assertEqual(info["reward_terms"]["life_lost"], -12.0)
        self.assertEqual(info["reward_terms"]["game_over"], -40.0)
        self.assertEqual(info["reward_terms"]["missed_items"], 0)
        self.assertEqual(info["episode"]["reward_terms"]["missed_items"], -.15)
        self.assertAlmostEqual(reward, -52.0 + info["reward_terms"]["seconds"])

    def test_delayed_boss_goal_preserves_terminal_bonus_and_life_loss(self):
        for lives_lost in (0, 1):
            with self.subTest(lives_lost=lives_lost):
                pickup_animation = self.reply(1, "transition", [0, 0, 0])
                pickup_animation["state"]["scalars"][22] = 1
                goal = self.reply(2, "transition", [0, 0, 0], pre_final_boss=1, life_lost=lives_lost)
                env = self.environment([pickup_animation, goal])
                _, reward, terminated, truncated, info = env.step(TacticalAction.BALANCED)
                self.assertTrue(terminated and not truncated)
                self.assertEqual(info["navigation_steps"], 1)
                self.assertEqual(info["reward_terms"]["pre_final_boss"], 80)
                self.assertEqual(info["reward_terms"]["deathless_bonus"], 0 if lives_lost else 40)
                self.assertEqual(info["reward_terms"]["life_lost"], -12 * lives_lost)
                self.assertAlmostEqual(reward, (68 if lives_lost else 120) + info["reward_terms"]["seconds"])

    def test_evaluate_without_model_uses_rule_item_actions(self):
        from prairieking_training.evaluate import evaluate

        start = self.reply(1, "battle", [0, 0, 0])
        start["state"]["held_item"] = 3
        env = self.environment([start, self.reply(2, "game_over", [0, 0, 1], game_over=1)])
        baseline = Action(use_item=True)
        env.progression.plan = Mock(return_value=TacticalDecision((Action(),), baseline=baseline))
        env.baseline = True
        config, _ = load_config()
        config["engine"] = {}
        with patch("prairieking_training.env.OriginalGameEnv", return_value=env) as make_env:
            evaluate(None, config, episodes=1)
        self.assertIs(make_env.call_args.kwargs["baseline"], True)
        self.assertEqual(env.connection.request.call_args.args[0]["action"], [0, 0, 1])
        env.connection.close.assert_called_once()

    def test_episode_reports_applied_reward_terms_across_steps(self):
        env = self.environment([self.reply(1, "battle", [0, 0, 0], kills=2, items_picked=1),
                                self.reply(2, "game_over", [0, 0, 0], game_over=1, life_lost=1)])
        env.step(TacticalAction.BALANCED)
        _, _, done, _, info = env.step(TacticalAction.BALANCED)
        self.assertTrue(done)
        report = info["episode"]
        terms = report["reward_terms"]
        self.assertAlmostEqual(terms["kills"], .02)
        self.assertAlmostEqual(terms["items_picked"], .35)
        self.assertAlmostEqual(terms["life_lost"], -12.0)
        self.assertAlmostEqual(terms["game_over"], -40.0)
        self.assertAlmostEqual(terms["seconds"], -.04 * (.1 + .1**2 / 120))
        self.assertAlmostEqual(sum(terms.values()), report["r"])

    def test_progression_item_detour_and_deathless_rewards(self):
        first_death = self.reply(1, "game_over", [0, 0, 0], game_over=1, life_lost=1)
        late_death = self.reply(1, "game_over", [0, 0, 0], game_over=1, life_lost=1, stage_cleared=11)
        results = [self.environment([packet]).step(TacticalAction.BALANCED)[1]
                   for packet in (first_death, late_death)]
        self.assertGreater(results[1], results[0])
        pickup = self.reply(1, "battle", [0, 0, 0], items_picked=1, seconds=1.5)
        self.assertGreater(self.environment([pickup]).step(TacticalAction.BALANCED)[1], 0)
        clean = self.reply(1, "battle", [0, 0, 0], pre_final_boss=1)
        injured = self.reply(1, "battle", [0, 0, 0], pre_final_boss=1, life_lost=1)
        clean_reward, injured_reward = (
            self.environment([packet]).step(TacticalAction.BALANCED)[1] for packet in (clean, injured))
        self.assertAlmostEqual(clean_reward - injured_reward, 52.0)
        env = self.environment([clean])
        env.episode_events["life_lost"] = 1
        _, _, _, _, info = env.step(TacticalAction.BALANCED)
        self.assertEqual(info["reward_terms"]["deathless_bonus"], 0)
        # Per-stage deathless bonus resets on each stage clear.
        stage_env = self.environment([
            self.reply(1, "battle", [0, 0, 0], life_lost=1),
            self.reply(2, "battle", [0, 0, 0], stage_cleared=1),
            self.reply(3, "battle", [0, 0, 0], stage_cleared=1),
        ])
        stage_env.step(TacticalAction.BALANCED)
        _, _, _, _, injured_clear = stage_env.step(TacticalAction.BALANCED)
        _, _, _, _, clean_clear = stage_env.step(TacticalAction.BALANCED)
        self.assertEqual(injured_clear["reward_terms"]["stage_deathless_bonus"], 0.0)
        self.assertEqual(clean_clear["reward_terms"]["stage_deathless_bonus"], 6.0)

    def test_delayed_dps_is_credited_once_and_only_for_clean_battle(self):
        hit = self.reply(1, "exit", [0, 0, 0], damage_dealt=4, seconds=2)
        hit["input"]["shots_observed"] = 8
        env = self.environment([hit,
            self.reply(2, "battle", [2, 0, 0], stage_cleared=1, damage_dealt=50, seconds=30),
            self.reply(3, "battle", [0, 0, 0], damage_dealt=5, life_lost=1),
            self.reply(4, "battle", [0, 0, 0], stage_cleared=1, damage_dealt=5),
            self.reply(5, "battle", [0, 0, 0], stage_cleared=1),
        ], profile="stage3_polish")
        rewards = [env.step(TacticalAction.BALANCED)[4]["reward_terms"]["stage_dps_bonus"] for _ in range(4)]
        self.assertAlmostEqual(rewards[0], .6 * (.6 * .5 + .4 * .25))
        self.assertEqual(rewards[1:], [0, 0, 0])
        self.assertAlmostEqual(env.episode_reward_terms["stage_dps_bonus"], rewards[0])

    def test_conditional_polish_rewards_gate_on_deathless_stage_and_clear(self):
        env = self.environment([
            self.reply(1, "exit", [0, 0, 0], items_picked=3, seconds=30),
            self.reply(2, "battle", [2, 0, 0], stage_cleared=1, missed_items=1, seconds=15),
            self.reply(3, "battle", [0, 0, 0], life_lost=1, seconds=5),
            self.reply(4, "battle", [0, 0, 0], stage_cleared=1, items_picked=1, seconds=10),
            self.reply(5, "transition", [0, 0, 0], seconds=10),
            self.reply(6, "transition", [0, 0, 0], pre_final_boss=1, missed_items=3, seconds=5),
        ], profile="stage1_clear")
        def step():
            return env.step(TacticalAction.BALANCED)[4]

        clean = step()["reward_terms"]
        self.assertEqual(clean["items_picked"], 0)
        self.assertAlmostEqual(clean["stage_loot_bonus"], .5 * .75)
        self.assertAlmostEqual(clean["stage_speed_bonus"], .3 * .5)
        step()
        injured = step()["reward_terms"]
        self.assertEqual(injured["stage_loot_bonus"], 0)
        self.assertEqual(injured["stage_speed_bonus"], 0)
        self.assertEqual((env.stage_life_lost, env.stage_items_picked, env.stage_missed_items, env.stage_seconds),
                         (0, 0, 0, 0))
        goal = step()
        bonus = 3 * (.6 * .5 + .4 * (1 - 75 / 1500)) / 2
        self.assertAlmostEqual(goal["reward_terms"]["clear_polish_bonus"], bonus)
        ledger = goal["episode"]["reward_terms"]
        self.assertAlmostEqual(ledger["clear_polish_bonus"], bonus)
        self.assertAlmostEqual(ledger["stage_loot_bonus"], .375)
        self.assertEqual(goal["episode"]["r"], sum(ledger.values()))
        failed = self.environment([self.reply(1, "game_over", [0, 0, 0], game_over=1, items_picked=2)],
                                  profile="stage1_clear")
        self.assertEqual(failed.step(TacticalAction.BALANCED)[4]["reward_terms"]["clear_polish_bonus"], 0)

    def test_danger_shaping_uses_discounted_potential_across_decisions(self):
        env = self.environment([self.reply(1, "battle", [0, 0, 0]),
                                self.reply(2, "game_over", [0, 0, 0], game_over=1)])
        danger = TacticalContext(clearance=(0.0,) * 8, threat_distance=2.0)
        env.progression.plan = Mock(return_value=TacticalDecision(env.decision.actions, danger))
        _, _, _, _, entry = env.step(TacticalAction.BALANCED)
        _, _, _, _, end = env.step(TacticalAction.BALANCED)
        self.assertAlmostEqual(entry["reward_terms"]["danger_shaping"], -.05 * env.gamma)
        self.assertAlmostEqual(end["reward_terms"]["danger_shaping"], .05)

    def test_old_step_budget_does_not_cut_a_live_game(self):
        env = self.environment([self.reply(1, "battle", [0, 0, 0])])
        env.steps = 999999
        _, _, done, truncated, _ = env.step(TacticalAction.BALANCED)
        self.assertFalse(done or truncated)

    def test_final_boss_stop_is_a_goal_boundary_not_an_actual_victory(self):
        env = self.environment([self.reply(1, "battle", [4, 4, 0], pre_final_boss=1)], battle_action=(4, 4, 0))
        _, _, done, truncated, info = env.step(TacticalAction.BALANCED)
        self.assertTrue(done)
        self.assertFalse(truncated)
        self.assertEqual(info["episode"]["victory"], 0)
        self.assertEqual(info["episode"]["pre_final_boss"], 1)
        self.assertEqual(info["terminal_reason"], "before_final_boss_defeat")
        self.assertEqual(env.connection.request.call_count, 1)

    def test_finished_episode_resets_immediately_to_a_new_game(self):
        env = self.environment([self.reply(1, "game_over", [0, 0, 0], game_over=1),
                                self.reply(2, "battle", [0, 0, 0])])
        _, _, done, _, info = env.step(TacticalAction.BALANCED)
        self.assertTrue(done)
        self.assertEqual(info["episode"]["game_over"], 1)
        _, reset = env.reset(seed=42)
        self.assertFalse(env.finished)
        self.assertEqual(env.steps, 0)
        self.assertEqual(env.episode_events["game_over"], 0)
        self.assertEqual(env.connection.request.call_args.args[0]["op"], "reset")
        self.assertEqual(reset["origin"], "stardew-original")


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
                guard.check()
            guard.max_rss = 1000
            guard.psutil.virtual_memory = lambda: SimpleNamespace(available=50 * unit)
            with patch("prairieking_training.memory.gc.collect") as collect:
                with self.assertRaisesRegex(MemoryError, "system available memory.*minimum 100 MiB"):
                    guard.check(force=True)
                collect.assert_not_called()

    def test_runtime_low_headroom_rechecks_recovers_and_counts_consecutive_samples(self):
        unit = 1024 ** 2
        guard = object.__new__(MemoryGuard)
        guard.last_check, guard.max_rss, guard.min_available = 0, 3072, 512
        guard.root = SimpleNamespace(memory_info=lambda: SimpleNamespace(rss=20 * unit),
                                     children=lambda recursive: [])
        host = Mock(return_value=SimpleNamespace(available=1024 * unit))
        guard.psutil = SimpleNamespace(virtual_memory=host, NoSuchProcess=ProcessLookupError)
        low = ((1024 * unit, 600 * unit, "v2"),)
        recovered = ((1024 * unit, 512 * unit, "v2"),)
        with patch("prairieking_training.memory.time.monotonic", return_value=1) as clock, \
                patch("prairieking_training.memory.cgroup_memory") as budgets, \
                patch("prairieking_training.memory.gc.collect") as collect:
            # The first dip recovers to the threshold on the post-GC read.
            budgets.side_effect = [low, recovered]
            guard.check()
            self.assertEqual((guard.available_mb, guard.low_available_strikes), (512, 0))
            self.assertEqual(host.call_count, 2)
            collect.assert_called_once_with()

            budgets.side_effect = None
            budgets.return_value = low
            for count in (1, 2):
                clock.return_value += .5
                guard.check()
                guard.check()  # Same timestamp: no new sample.
                self.assertEqual(guard.low_available_strikes, count)
            budgets.return_value = recovered
            clock.return_value += .5
            guard.check()
            self.assertEqual(guard.low_available_strikes, 0)

            budgets.return_value = low
            self.assertEqual(guard.low_available_limit, 6)
            for count in range(1, guard.low_available_limit):
                clock.return_value += .5
                guard.check()
                self.assertEqual(guard.low_available_strikes, count)
            clock.return_value += .5
            with self.assertRaisesRegex(MemoryError, "system available memory"):
                guard.check()
            self.assertEqual(guard.low_available_strikes, guard.low_available_limit)
            self.assertEqual(collect.call_count, 3)  # Once per low-memory streak.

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
