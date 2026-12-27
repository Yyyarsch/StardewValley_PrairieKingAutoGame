"""Paired holdout reports, using in-memory episode receipts only."""

from contextlib import ExitStack, redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from prairieking_training import evaluate as evaluation
from prairieking_training.env import EVENT_KEYS
from prairieking_training.train import load_config


class HoldoutTests(unittest.TestCase):
    seeds = list(range(2000010, 2000030))

    @staticmethod
    def episode(lost=0):
        first = {"stage": "1-9", "cause": "enemy_3", "flags": ["trap"], "category": "corner_trap",
                 "trace": ["-50ms (100,147) e=100 sd=0 ttc=50 q=0/1/5/3 m=0 a=D u=0 rl=-"]}
        return {**dict.fromkeys(EVENT_KEYS, 0), "pre_final_boss": 1, "life_lost": lost, "seconds": 100,
                "levels": [(1, 12)], "r": 1, "time_limit": False, "terminal_reason": "before_final_boss_defeat",
                "deaths": {"by_stage": {"1-9": lost}, "by_category": {"corner_trap": lost},
                           "first": first if lost else None}}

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
            result = evaluation._run_evaluation(*evaluation._parse_args(
                ["best_model.zip", "--rules-against", "eval_old.json", "--parallel"]))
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
            stack.enter_context(patch.object(Path, "exists", return_value=True))
            stack.enter_context(patch.object(Path, "is_file", return_value=True))
            files = {}
            stack.enter_context(patch.object(evaluation, "write_json", side_effect=files.__setitem__))
            rc = evaluation.main([str(output / "best_model.zip"), "--seeds", ",".join(map(str, seeds)),
                                  "--parallel", "--compare-baseline", "--output", "eval_unseen20.json"])
        self.assertEqual(rc, 0)
        save.assert_not_called()
        self.assertEqual([c.args[2] for c in replay.call_args_list], [seeds, seeds])
        self.assertTrue(all(c.kwargs["parallel"] for c in replay.call_args_list))
        self.assertIsNone(replay.call_args_list[-1].args[0])
        self.assertEqual(stderr.getvalue(), "")
        self.assertIn("saved=eval_latest.json", stdout.getvalue())
        self.assertIn("delta goal=", stdout.getvalue())
        self.assertLessEqual(len(stdout.getvalue().splitlines()), 8)
        self.assertNotIn("trace", stdout.getvalue())
        result = files[Path("eval_unseen20.json")]
        self.assertEqual(files[Path(__file__).resolve().parents[1] / "eval_latest.json"], result)
        self.assertEqual(result["optimized"]["deaths"]["by_category"]["corner_trap"], 3)
        self.assertEqual(result["optimized"]["deaths"]["first_loss_by_category"]["corner_trap"], 1)
        self.assertEqual(sum(result["baseline"]["deaths"]["by_category"].values()), 20)
        self.assertEqual(result["optimized"]["deaths"]["by_stage"]["1-9"], 3)
        self.assertEqual(result["optimized"]["deaths"]["first_loss_by_stage"], {"1-9": 1})
        self.assertNotIn("trace", json.dumps(result["optimized"]))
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

    def test_invalid_and_linked_output_paths_fail_before_replay(self):
        with redirect_stderr(StringIO()), patch.object(evaluation, "evaluate_reports") as replay:
            for path in ("best_model.json", "eval_test.zip", "policy.json", "eval_link.json", "eval_bad:stream.json"):
                with self.subTest(path=path), patch.object(Path, "is_symlink", return_value="link" in path):
                    with self.assertRaises(SystemExit):
                        evaluation.main(["best_model.zip", "--output", path])
            replay.assert_not_called()

    def test_report_replace_only_after_complete_serialization(self):
        destination = Path("eval_latest.json")
        with patch.object(evaluation, "NamedTemporaryFile") as temp, patch.object(Path, "replace") as replace, \
                patch.object(Path, "unlink") as unlink:
            stream = temp.return_value.__enter__.return_value
            stream.name = "only_this.pending.json"
            with self.assertRaises(ValueError):
                evaluation.write_json(destination, {"incomplete": float("nan")})
            replace.assert_not_called()
            unlink.assert_called_once_with(missing_ok=True)
            stream.write.reset_mock()
            evaluation.write_json(destination, {"complete": True})
            self.assertEqual(temp.call_args.kwargs["dir"], destination.parent)
            self.assertEqual(temp.call_args.kwargs["suffix"], ".pending.json")
            replace.assert_called_once_with(destination)
            self.assertEqual(json.loads("".join(c.args[0] for c in stream.write.call_args_list)), {"complete": True})

    def test_trace_lines_round_trip_without_splitting_strings_or_changing_escapes(self):
        trace = [f"-{age}ms (19,22) e=19 sd=0 ttc=- q=1/0/2/1 m=L a=D u=0 rl=B" for age in (1000, 50)]
        data = {"first_loss": {"trace": trace}, "error": 'quoted "name"\nnext line'}
        text = evaluation._report_text(data)
        self.assertEqual(json.loads(text), data)
        self.assertEqual(sum(line.startswith('"-') for line in text.splitlines()), 2)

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

    def test_residual_rejects_one_failure_in_confirmation_before_writing_champion(self):
        config, output = load_config("residual")
        candidate, best = output / "latest.zip", output / "best_model.zip"
        documents = {p: dict(config=config, sha256=str(p), num_timesteps=50000, ppo_updates=4,
                             training_contract={}) for p in (candidate, best)}
        scores = dict(pre_final_boss_rate=1., deathless_pre_final_boss_rate=0., mean_lives_lost=2.)
        documents[best]["evaluation"] = dict(phase="deathless", phase_start=4096, confirmation=scores,
                                             metrics=scores, anchors={"clear_anchor": "original"})

        def replay(model, settings, seeds, **kwargs):
            if model == best:
                return [self.episode(2)] * len(seeds)
            games = [self.episode()] * len(seeds)
            if fail and len(seeds) == 20:
                games[-1] = dict(self.episode(4), pre_final_boss=0, game_over=1, terminal_reason="game_over")
            return games

        for fail in (True, False):
            with self.subTest(fail=fail), ExitStack() as stack:
                for target in ("normalization.read_stats", "normalization.make_normalizer", "memory.MemoryGuard",
                               "train.ensure_phase_anchors"):
                    stack.enter_context(patch("prairieking_training." + target))
                stack.enter_context(patch("prairieking_training.train.read_bundle",
                                          side_effect=lambda p, *_: documents[p]))
                stack.enter_context(patch("prairieking_training.train.load_verified_model", side_effect=lambda p, _: p))
                stack.enter_context(patch("prairieking_training.train.resolve_selected_model", return_value=best))
                stack.enter_context(patch.object(evaluation, "evaluate_reports", side_effect=replay))
                save = stack.enter_context(patch("prairieking_training.train.save_model"))
                result = evaluation._run_evaluation(*evaluation._parse_args([str(candidate), "--promote"]))
                self.assertEqual(result["confirmation"]["passed"], not fail)
                if fail:
                    self.assertEqual(result["promotion"]["status"], "kept")
                    save.assert_not_called()
                else:
                    save.assert_called_once()
                    proof = save.call_args.kwargs["report"]
                    self.assertEqual(proof["phase"], "polish")
                    self.assertEqual(proof["phase_start"], 50000)
                    self.assertEqual(proof["anchors"], {"clear_anchor": "original", "deathless_anchor": str(candidate)})
                    self.assertFalse(save.call_args.kwargs["publish"])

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
                self.assertEqual(evaluation.main([str(candidate), "--promote", "--survival-only", "--parallel",
                                                  "--stdout-json"]), 0)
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
                    self.assertNotIn("trace", json.dumps(save.call_args.kwargs["report"]))

    def test_confirmation_seeds_cannot_be_used_for_selection(self):
        with redirect_stderr(StringIO()), patch.object(evaluation, "evaluate_reports") as replay:
            with self.assertRaises(SystemExit):
                evaluation.main(["latest.zip", "--promote", "--survival-only", "--seeds",
                                 str(evaluation.CONFIRMATION_SEEDS[0])])
            replay.assert_not_called()
