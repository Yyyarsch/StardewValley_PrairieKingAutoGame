"""Paired holdout reports, using in-memory episode receipts only."""

from contextlib import ExitStack, redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, mock_open, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from prairieking_training import evaluate as evaluation
from prairieking_training.env import EVENT_KEYS
from prairieking_training.train import load_config


class HoldoutTests(unittest.TestCase):
    seeds = list(range(2000010, 2000030))

    @staticmethod
    def episode(lost=0):
        first = {"stage": "1-9", "cause": "enemy_3", "flags": ["trap"], "decisions": [{"safe": 1}]}
        return {**dict.fromkeys(EVENT_KEYS, 0), "pre_final_boss": 1, "life_lost": lost, "seconds": 100,
                "levels": [(1, 12)], "r": 1, "time_limit": False, "terminal_reason": "before_final_boss_defeat",
                "deaths": {"by_stage": {"1-9": lost}, "first": first if lost else None}}

    def test_rules_against_replays_only_rules_and_pairs_saved_json_times(self):
        config, _ = load_config("stage2_deathless")
        document = {"config": config, "training_contract": {}, "sha256": "a" * 64}
        old = evaluation._aggregate_reports([self.episode(2)] * 20, self.seeds)
        prior = {"baseline": old, "holdout": {"checkpoint_sha256": document["sha256"], "pairs": [
            {"seed": s, "baseline": {"life_lost": 2}} for s in self.seeds]}}
        with patch.object(Path, "read_text", return_value=json.dumps(prior)), patch(
                "prairieking_training.train.read_bundle", return_value=document), patch(
                "prairieking_training.memory.MemoryGuard"), patch(
                "prairieking_training.train.load_verified_model") as model, patch.object(
                evaluation, "evaluate_reports", return_value=[self.episode(1)] * 20) as replay:
            result = evaluation._run_evaluation(["best_model.zip", "--rules-against", "eval_old.json", "--parallel"])
        model.assert_not_called()
        replay.assert_called_once()
        self.assertIsNone(replay.call_args.args[0])
        self.assertEqual(replay.call_args.args[2], self.seeds)
        self.assertTrue(replay.call_args.kwargs["parallel"])
        self.assertEqual(result["comparison_to_previous"]["successful_seed_pairs"], 20)
        self.assertEqual(result["comparison_to_previous"]["mean_lives_lost_delta"], -1)
        self.assertEqual(result["pairs"][-1]["life_lost_delta"], -1)

    def test_cli_preserves_metrics_and_matches_first_losses_by_seed_without_publishing(self):
        seeds = self.seeds[::-1]
        config, output = load_config("stage2_deathless")
        document = {"config": config, "training_contract": {}, "sha256": "a" * 64, "num_timesteps": 303104}
        rows = [self.episode(3)] + [self.episode()] * 19
        baseline = [self.episode(1)] * 20
        with ExitStack() as stack:
            stack.enter_context(patch.dict(sys.modules, {"torch": Mock()}))
            stack.enter_context(patch("prairieking_training.train.read_bundle", return_value=document))
            stack.enter_context(patch("prairieking_training.train.load_verified_model"))
            stack.enter_context(patch("prairieking_training.normalization.read_stats"))
            stack.enter_context(patch("prairieking_training.normalization.make_normalizer"))
            stack.enter_context(patch("prairieking_training.memory.MemoryGuard"))
            save = stack.enter_context(patch("prairieking_training.train.save_model"))
            replay = stack.enter_context(patch.object(evaluation, "evaluate_reports", side_effect=[rows, baseline]))
            stdout = stack.enter_context(redirect_stdout(StringIO()))
            stderr = stack.enter_context(redirect_stderr(StringIO()))
            stack.enter_context(patch.object(Path, "exists", return_value=False))
            stack.enter_context(patch.object(Path, "is_symlink", return_value=False))
            file = stack.enter_context(patch.object(Path, "open", mock_open()))
            rc = evaluation.main([str(output / "best_model.zip"), "--seeds", ",".join(map(str, seeds)),
                                  "--parallel", "--compare-baseline", "--output", "eval_unseen20.json"])
        self.assertEqual(rc, 0)
        save.assert_not_called()
        file.assert_called_once_with("x", encoding="utf-8")
        self.assertEqual([c.args[2] for c in replay.call_args_list], [seeds, seeds])
        self.assertTrue(all(c.kwargs["parallel"] for c in replay.call_args_list))
        self.assertIsNone(replay.call_args_list[-1].args[0])
        self.assertIn("[RL holdout]", stderr.getvalue())
        result = json.loads(stdout.getvalue())
        self.assertEqual(json.loads("".join(c.args[0] for c in file().write.call_args_list)), result)
        self.assertEqual(result["optimized"]["deaths"]["by_stage"]["1-9"], 3)
        self.assertEqual(result["optimized"]["deaths"]["first_loss_by_stage"], {"1-9": 1})
        self.assertNotIn("decisions", json.dumps(result["optimized"]))
        holdout = result["holdout"]
        self.assertTrue(holdout["passed"])
        self.assertTrue(holdout["target_90_met"])
        self.assertFalse(holdout["target_100_met"])
        self.assertEqual((holdout["checkpoint_sha256"], holdout["steps"]), ("a" * 64, 303104))
        self.assertEqual([p["seed"] for p in holdout["pairs"]], seeds)
        self.assertEqual(holdout["pairs"][0]["optimized"]["first_loss"], rows[0]["deaths"]["first"])
        self.assertEqual(holdout["pairs"][0]["life_lost_delta"], 2)
        self.assertIsNone(holdout["pairs"][1]["optimized"]["first_loss"])
        self.assertEqual(holdout["comparison_to_baseline"]["successful_seed_pairs"], 20)

    def test_relative_gates_are_independent_from_absolute_goals(self):
        doc = {"sha256": "b" * 64, "num_timesteps": 1}
        rows = [self.episode()] * 20
        full = evaluation._aggregate_reports(rows, self.seeds)
        tied = evaluation._holdout(full, full, doc, rows, rows)
        self.assertTrue(tied["target_100_met"])
        self.assertFalse(tied["passed"])
        self.assertFalse(tied["checks"]["fewer_lives_lost"])
        baseline = {**full, "pre_final_boss_rate": .9, "deathless_pre_final_boss_rate": .4, "mean_lives_lost": 2}
        optimized = {**baseline, "mean_lives_lost": 1}
        self.assertTrue(all(evaluation.holdout_checks(optimized, baseline, doc).values()))
        for changes in ({"stall_rate": .05}, {"pre_final_boss_rate": .85}, {"deathless_pre_final_boss_rate": .35},
                        {"mean_lives_lost": 2}, {"seeds": self.seeds[::-1]}, {"episodes": 19}):
            with self.subTest(changes=changes):
                checks = evaluation.holdout_checks({**optimized, **changes}, baseline, doc)
                self.assertFalse(all(checks.values()))

    def test_short_or_reused_seeds_do_not_certify_a_holdout(self):
        document = {"sha256": "c" * 64, "num_timesteps": 1, "evaluation": {"metrics": {"seeds": [123]}}}
        for seeds in (self.seeds[:19], [2000000, *self.seeds[1:]], [123, *self.seeds[1:]],
                      list(evaluation.CONFIRMATION_SEEDS)):
            rows = [self.episode()] * len(seeds)
            full = evaluation._aggregate_reports(rows, seeds)
            result = evaluation._holdout(full, {**full, "mean_lives_lost": 1}, document, rows, rows)
            self.assertFalse(result["passed"] or result["target_90_met"] or result["target_100_met"])

    def test_invalid_and_existing_output_paths_fail_before_replay(self):
        with redirect_stderr(StringIO()), patch.object(evaluation, "evaluate_reports") as replay:
            for path in ("best_model.json", "eval_test.zip", "policy.json", "eval_already_saved.json"):
                with self.subTest(path=path), patch.object(Path, "exists", return_value="already" in path):
                    with self.assertRaises(SystemExit):
                        evaluation.main(["best_model.zip", "--output", path])
            replay.assert_not_called()

    def test_survival_selection_does_not_promote_speed_or_pickups_alone(self):
        reference = {"stall_rate": 0, "pre_final_boss_rate": 1, "deathless_pre_final_boss_rate": .3,
                     "mean_stages_reached": 13, "mean_lives_lost": 2.7, "mean_return": 10,
                     "goal_seconds_by_seed": {2000000: 1000}, "item_pickup_rate": .8}
        for change, criterion in (({"goal_seconds_by_seed": {2000000: 900}}, "paired_goal_seconds"),
                                  ({"item_pickup_rate": .9}, "item_pickup_rate")):
            candidate = {**reference, **change}
            self.assertEqual(evaluation.promotion_reason(reference, candidate), criterion)
            self.assertIsNone(evaluation.promotion_reason(reference, candidate, survival_only=True))
        candidate = {**reference, "mean_lives_lost": 2.6}
        self.assertEqual(evaluation.promotion_reason(reference, candidate, survival_only=True), "mean_lives_lost")
        for change in ({"pre_final_boss_rate": .9}, {"deathless_pre_final_boss_rate": .2}, {"stall_rate": .1}):
            self.assertIsNone(evaluation.promotion_reason(reference, {**candidate, **change}, survival_only=True))

    def test_confirmation_rechecks_both_champions_before_publishing(self):
        config, output = load_config("stage3_polish")
        old_config, old_output = load_config("stage2_deathless")
        config["engine"] = old_config["engine"] = {"game_version": "fixture"}
        candidate = output / "latest.zip"
        champion, previous = output / "best_model.zip", old_output / "best_model.zip"
        docs = {path: {"sha256": str(path), "training_contract": {}, "num_timesteps": 4096, "ppo_updates": 4,
                       "config": settings} for path, settings in
                ((candidate, config), (champion, config), (previous, old_config))}
        confirmation_seeds = list(evaluation.CONFIRMATION_SEEDS)
        self.assertEqual(len(set(confirmation_seeds)), 20)
        self.assertTrue(set(confirmation_seeds).isdisjoint(self.seeds))
        for stronger, regression in (("champion", "deathless_pre_final_boss_rate"),
                                     ("previous_stage", "mean_lives_lost"), (None, None)):
            with self.subTest(stronger=stronger), ExitStack() as stack:
                def replay(model_path, settings, seeds, **kwargs):
                    if seeds != confirmation_seeds:
                        return [self.episode(1 if model_path == candidate else 2)] * len(seeds)
                    lost, count = (2, 10) if model_path == candidate else (4, 10)
                    if model_path == champion and stronger == "champion":
                        count = 9
                    if model_path == previous and stronger == "previous_stage":
                        lost = 1
                    return [self.episode(lost)] * count + [self.episode()] * (len(seeds) - count)

                stack.enter_context(patch.dict(sys.modules, {"torch": Mock()}))
                stack.enter_context(patch("prairieking_training.train.read_bundle", side_effect=lambda p, *_: docs[p]))
                stack.enter_context(patch("prairieking_training.train.load_verified_model", side_effect=lambda p, _: p))
                stack.enter_context(patch("prairieking_training.train.resolve_selected_model",
                                          side_effect=lambda root: root / "best_model.zip"))
                stack.enter_context(patch("prairieking_training.normalization.read_stats"))
                stack.enter_context(patch("prairieking_training.normalization.make_normalizer"))
                stack.enter_context(patch("prairieking_training.memory.MemoryGuard"))
                stack.enter_context(patch("prairieking_training.train.matching_pair", return_value=True))
                stack.enter_context(patch.object(Path, "read_text",
                                                 return_value=json.dumps({"source_sha256": docs[champion]["sha256"]})))
                save = stack.enter_context(patch("prairieking_training.train.save_model"))
                evaluate = stack.enter_context(patch.object(evaluation, "evaluate_reports", side_effect=replay))
                stdout = stack.enter_context(redirect_stdout(StringIO()))
                stack.enter_context(redirect_stderr(StringIO()))
                self.assertEqual(evaluation.main([str(candidate), "--promote", "--survival-only", "--parallel"]), 0)
                result = json.loads(stdout.getvalue())
                self.assertEqual(evaluate.call_count, 6)
                for calls, seeds in ((evaluate.call_args_list[:3], list(range(2000000, 2000010))),
                                     (evaluate.call_args_list[3:], confirmation_seeds)):
                    self.assertEqual({c.args[0] for c in calls}, set(docs))
                    self.assertTrue(all(c.args[2] == seeds and c.kwargs["parallel"] for c in calls))
                confirmation = result["confirmation"]
                self.assertEqual(confirmation["passed"], stronger is None)
                self.assertEqual(set(confirmation["controls"]), {"champion", "previous_stage"})
                if stronger is not None:
                    self.assertEqual(confirmation["regressions"][stronger], [regression])
                    self.assertEqual(result["promotion"]["status"], "kept")
                    save.assert_not_called()
                else:
                    self.assertEqual(result["promotion"]["status"], "promoted")
                    self.assertEqual(result["promotion"]["criterion"], "mean_lives_lost")
                    save.assert_called_once()
                    self.assertEqual(save.call_args.args[:3], (candidate, output, "best_model"))
                    self.assertTrue(save.call_args.kwargs["publish"])
                    self.assertNotIn("decisions", json.dumps(save.call_args.kwargs["report"]))

    def test_confirmation_seeds_cannot_be_used_for_selection(self):
        with redirect_stderr(StringIO()), patch.object(evaluation, "evaluate_reports") as replay:
            with self.assertRaises(SystemExit):
                evaluation.main(["latest.zip", "--promote", "--survival-only", "--seeds",
                                 str(evaluation.CONFIRMATION_SEEDS[0])])
            replay.assert_not_called()
