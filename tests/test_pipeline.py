"""Offline pipeline tests. Both child processes and checkpoint I/O are mocked."""

from contextlib import ExitStack, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from prairieking import SURVIVAL_SELECTION
from prairieking_training import pipeline, train


def entry(path, goal=.8, lost=3., stall=0., deathless=.1):
    return {"checkpoint": str(path), "metrics": {
        "pre_final_boss_rate": goal, "deathless_pre_final_boss_rate": deathless,
        "mean_lives_lost": lost, "stall_rate": stall, "mean_goal_seconds": 1000., "item_pickup_rate": .9}}


def report(*candidates, winner=None, reference="best_model.zip"):
    promotion = ({"status": "kept", "checkpoint": str(reference)} if winner is None else
                 {"status": "promoted", "candidate": candidates[winner]["checkpoint"], "checkpoint": "best_model.zip"})
    return {"checkpoints": list(candidates), "reference": entry(reference), "promotion": promotion}


class EarlyStopTests(unittest.TestCase):
    def test_severe_regression_including_exact_thresholds_bypasses_warmup(self):
        args = pipeline.options(["--patience", "0", "--warmup-rounds", "10"])
        for changes in ({"goal": .7}, {"lost": 4.5}, {"stall": .1}):
            with self.subTest(changes=changes):
                state = pipeline.EarlyStop()
                result = report(entry("latest", **changes))
                self.assertEqual(state.decide(result, args)[:2], ("rollback", "best"))
                self.assertEqual(state.decide(result, args)[:2], ("stop", "best"))
                self.assertEqual((state.rollbacks, state.no_improvement), (1, 0))
        args.max_rollbacks_per_best = 0
        self.assertEqual(pipeline.EarlyStop().decide(result, args)[:2], ("stop", "best"))

    def test_patience_only_counts_completed_post_warmup_rounds_and_resets_on_promotion(self):
        args = pipeline.options(["--warmup-rounds", "1"])
        state = pipeline.EarlyStop()
        slight = report(entry("latest", lost=4.4))
        improved = report(entry("new", goal=.9), winner=0)
        actions = [state.decide(r, args)[0] for r in (slight, slight, improved, slight, slight)]
        self.assertEqual(actions, ["continue", "continue", "continue", "continue", "stop"])

    def test_tie_or_small_change_allows_one_observation_round_from_latest(self):
        args = pipeline.options(["--config", "stage3_polish"])
        self.assertEqual(args.step_targets[-1], 300000)
        for changes in ({}, {"deathless": 0.}, {"goal": .75}, {"lost": 4.4}):
            with self.subTest(changes=changes):
                state = pipeline.EarlyStop()
                result = report(entry("latest", **changes))
                self.assertEqual(state.decide(result, args), ("continue", "latest", []))
                self.assertEqual((state.no_improvement, state.rollbacks), (1, 0))
                self.assertEqual(state.decide(result, args)[:2], ("stop", "best"))

    def test_rate_thresholds_include_exact_decimal_boundaries_and_can_be_overridden(self):
        args = pipeline.options(["--config", "stage3_polish"])
        for goal, deathless, reason in ((.9, .3, "pre_final_boss_rate_delta=-10.0%"),
                                        (1., .1, "deathless_pre_final_boss_rate_delta=-20.0%")):
            result = report(entry("latest", goal=goal, deathless=deathless))
            result["reference"] = entry("best_model.zip", goal=1., deathless=.3)
            self.assertEqual(pipeline.EarlyStop().decide(result, args), ("rollback", "best", [reason]))
            relaxed = pipeline.options(["--regression-goal-drop", ".2", "--regression-deathless-drop", ".3"])
            self.assertEqual(pipeline.EarlyStop().decide(result, relaxed)[0], "continue")

    def test_confirmation_failure_overrides_positive_screening_result(self):
        args = pipeline.options(["--config", "stage3_polish"])
        result = report(entry("latest", goal=.9, deathless=.4))
        result["confirmation"] = {"passed": False}
        state = pipeline.EarlyStop()
        self.assertEqual(state.decide(result, args), ("rollback", "best", ["confirmation failed"]))
        self.assertEqual(state.decide(result, args)[:2], ("stop", "best"))

    def test_promotion_does_not_hide_a_later_regression_against_the_new_winner(self):
        # The tail ties the old 80% reference but loses 20 points against the new champion.
        result = report(entry("step_1", goal=1.), entry("step_2"), winner=0)
        result["checkpoints"][-1]["comparison_to_reference"] = {"pre_final_boss_rate_delta": 0.}
        state = pipeline.EarlyStop(rounds=3, no_improvement=1, rollbacks=1)
        self.assertEqual(state.decide(result, pipeline.options([]))[:2], ("rollback", "best"))
        self.assertEqual((state.no_improvement, state.rollbacks), (0, 1))
        self.assertEqual(state.decide(report(entry("step_3", goal=.9), winner=0), pipeline.options([]))[:2],
                         ("continue", "latest"))
        self.assertEqual(state.rollbacks, 0)

    def test_no_rollback_to_rules_or_cross_stage_reference(self):
        for reference in ("balanced_rules", "../stage1/best_model.zip"):
            result = report(entry("latest", stall=.1), reference=reference)
            if reference != "balanced_rules":
                result["curriculum_reference"] = result["reference"]
            self.assertEqual(pipeline.EarlyStop().decide(result, pipeline.options([]))[:2], ("stop", "blocked"))

    def test_strict_graduation_and_missing_metrics(self):
        args = pipeline.options([])
        result = report(entry("new", goal=1., deathless=.9, lost=.1), winner=0)
        self.assertEqual(pipeline.EarlyStop().decide(result, args)[:2], ("graduate", "best"))
        result["checkpoints"][0]["metrics"]["mean_goal_seconds"] = None
        self.assertEqual(pipeline.EarlyStop().decide(result, args)[0], "continue")


class PipelineTests(unittest.TestCase):
    def test_rollback_requires_a_selected_checkpoint_including_pending_and_recovery(self):
        output = Path("stage")
        for suffix in ("", ".pending", ".recovery"):
            archive = output / f"best_model{suffix}.zip"
            with self.subTest(suffix=suffix), patch.object(train, "matching_pair", side_effect=lambda p, *_: p == archive), \
                    patch.object(train, "read_bundle", return_value={"evaluation": None}) as read, redirect_stdout(StringIO()):
                with self.assertRaisesRegex(ValueError, "No promoted champion"):
                    train.training_start(output, "best", None)
                read.return_value = {"evaluation": {"selection": SURVIVAL_SELECTION}}
                self.assertEqual(train.training_start(output, "best", None), (archive, None))

    def test_resume_guard_only_applies_to_the_exact_rejected_latest(self):
        output = Path("curriculum_stage1_clear_v2")
        marker = {"action": "stop", "latest_sha256": "rejected", "next_resume": "best"}
        with patch.object(train, "resolve_checkpoint", return_value=output / "latest.zip"), \
                patch.object(train, "read_bundle", return_value={"sha256": "rejected"}) as read, \
                patch.object(Path, "is_file", return_value=True), \
                patch.object(Path, "read_text", side_effect=lambda **kw: json.dumps(marker)), \
                patch.object(train, "resolve_selected_model", return_value=output / "best_model.zip") as selected:
            self.assertEqual(pipeline.pipeline_start(output, "guarded")[0], "best")
            self.assertEqual(train.training_start(output, "auto", None)[0], selected.return_value)
            marker["next_resume"] = "blocked"
            selected.return_value = None
            with self.assertRaisesRegex(ValueError, "No promoted champion"):
                train.training_start(output, "auto", None)
            self.assertEqual(pipeline.pipeline_start(output, "latest")[0], "latest")
            read.return_value = {"sha256": "newer"}
            self.assertEqual(pipeline.pipeline_start(output, "guarded")[0], "latest")

    def test_final_round_rollback_budget_survives_a_restart_until_champion_changes(self):
        marker = {"action": "rollback", "champion_sha256": "champion", "next_resume": "best",
                  "rounds": 1, "no_improvement": 0, "rollbacks": 1}
        with patch.object(train, "guarded_resume", return_value=("best", marker)), \
                patch.object(pipeline, "champion_hash", return_value="champion") as champion:
            mode, state = pipeline.pipeline_start(Path("stage"), "guarded")
            self.assertEqual(mode, "best")
            self.assertEqual(state.decide(report(entry("tail", stall=.1)), pipeline.options([]))[0], "stop")
            champion.return_value = "new"
            self.assertEqual(pipeline.pipeline_start(Path("stage"), "guarded")[1], pipeline.EarlyStop())

    def test_full_loop_skips_completed_targets_rolls_back_once_then_stops(self):
        args = pipeline.options(["--step-targets", "300000", "500000", "700000", "800000", "900000", "1000000",
                                 "--top-checkpoints", "2", "--config", "stage1_clear"])
        output = Path("stage")
        steps = [800000, 900000]
        logs = [f"[RL archived] step_{n-50000}.zip\n[RL archived] step_{n}.zip\n[RL complete] steps={n}\n"
                for n in steps]
        responses = [Mock(stdout=json.dumps(report(entry(f"step_{n-50000}.zip"), entry(f"step_{n}.zip", lost=5))))
                     for n in steps]
        bundle = {"num_timesteps": 700416, "sha256": "same", "evaluation": {"selection": SURVIVAL_SELECTION}}
        with ExitStack() as stack:
            stack.enter_context(redirect_stdout(StringIO()))
            stack.enter_context(patch.object(train, "load_config", return_value=({"n_envs": 2}, output)))
            stack.enter_context(patch.object(train, "resolve_checkpoint",
                                             side_effect=lambda root, name: root / f"{name}.zip"))
            stack.enter_context(patch.object(train, "read_bundle", return_value=bundle))
            stack.enter_context(patch.object(Path, "is_file", autospec=True,
                                             side_effect=lambda path: path.suffix == ".zip"))
            stack.enter_context(patch.object(Path, "read_text", side_effect=logs))
            write = stack.enter_context(patch.object(pipeline, "write_json"))
            train_proc = stack.enter_context(patch.object(pipeline.subprocess, "Popen"))
            train_proc.return_value.__enter__.return_value.wait.return_value = 0
            evaluate = stack.enter_context(patch.object(pipeline.subprocess, "run", side_effect=responses))
            pipeline.run(args)
        commands = [c.args[0] for c in train_proc.call_args_list]
        self.assertEqual([(cmd[cmd.index("--timesteps")+1], cmd[cmd.index("--resume")+1]) for cmd in commands],
                         [("800000", "latest"), ("900000", "best")])
        self.assertEqual(evaluate.call_count, 2)
        for call, n in zip(evaluate.call_args_list, steps):
            self.assertEqual(call.args[0][3:], [f"step_{n-50000}.zip", f"step_{n}.zip",
                                               "--episodes", "10", "--promote", "--parallel"])
        decisions = [c.args[1] for c in write.call_args_list if c.args[0] == output / "early_stop.json"]
        self.assertEqual([(d["action"], d["no_improvement"]) for d in decisions], [("rollback", 1), ("stop", 2)])
        self.assertEqual(float(commands[1][commands[1].index("--lr-cap")+1]), 1e-5)
        self.assertEqual(decisions[-1]["next_resume"], "best")

    def test_no_evaluation_after_an_interruption_or_zero_updates(self):
        args = pipeline.options(["--step-targets", "10000", "20000"])
        with patch.object(train, "load_config", return_value=({}, Path("stage"))), \
                patch.object(train, "resolve_checkpoint", return_value=None), \
                patch.object(pipeline, "train_round", side_effect=[[], None]), \
                patch.object(pipeline, "evaluate_round") as evaluate, \
                patch.object(pipeline, "write_json") as write, redirect_stdout(StringIO()):
            pipeline.run(args)
        evaluate.assert_not_called()
        write.assert_not_called()


class OvernightTests(unittest.TestCase):
    """Run the orchestrator against in-memory manifests, logs and evaluation results."""

    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(redirect_stdout(StringIO()))
        self.stage2 = Path("fixture/curriculum_stage2_deathless")
        self.stage3 = Path("fixture/curriculum_stage3_polish")
        self.previous = self.stage2 / "best_model.zip"
        self.best = self.stage3 / "best_model.zip"
        self.before = self.stage2 / "eval_unseen20.json"
        self.after = self.stage3 / "eval_unseen20.json"
        self.args = pipeline.options(["--config", "stage3_polish", "--top-checkpoints", "2"])
        self.files = {}
        self.docs = {self.previous: self.champion("stage2", 303104)}
        self.rounds = []
        self.holdouts = []
        self.results = []
        self.accepted = True
        stack.enter_context(patch.object(train, "load_config", return_value=({"n_envs": 2}, self.stage3)))
        stack.enter_context(patch.object(train, "resolve_checkpoint", side_effect=self.checkpoint))
        stack.enter_context(patch.object(train, "read_bundle", side_effect=self.docs.__getitem__))
        stack.enter_context(patch.object(Path, "is_file", autospec=True, side_effect=self.files.__contains__))
        stack.enter_context(patch.object(Path, "read_bytes", autospec=True,
                                         side_effect=lambda p: json.dumps(self.files[p]).encode("utf-16")))
        stack.enter_context(patch.object(Path, "read_text", autospec=True,
                                         side_effect=lambda p, **kw: json.dumps(self.files[p])))
        stack.enter_context(patch.object(pipeline, "write_json", side_effect=self.files.__setitem__))
        stack.enter_context(patch.object(pipeline, "train_round", side_effect=self.train_round))
        stack.enter_context(patch.object(pipeline.subprocess, "run", side_effect=self.evaluate))

    @staticmethod
    def champion(digest, steps):
        return {"sha256": digest, "num_timesteps": steps, "evaluation": {"selection": SURVIVAL_SELECTION}}

    def checkpoint(self, folder, name):
        path = folder / f"{name}.zip"
        return path if path in self.docs else None

    @staticmethod
    def holdout(digest, passed=True):
        seeds = list(range(2000010, 2000030))
        common = {"episodes": 20, "seeds": seeds}
        return {"holdout": {"checkpoint_sha256": digest, "passed": passed},
                "optimized": {**entry("model", goal=1. if passed else .8, lost=2.)["metrics"], **common},
                "baseline": {**entry("rules", goal=.9)["metrics"], **common}}

    def train_round(self, args, output, resume, target, init, lr_cap):
        self.assertEqual(output, self.stage3)
        self.rounds.append((resume, target, init, lr_cap))
        archive = output / f"step_{target}.zip"
        self.docs[archive] = self.docs[output / "latest.zip"] = {"sha256": str(archive), "num_timesteps": target}
        return [archive]

    def evaluate(self, cmd, **kwargs):
        self.assertIn("--parallel", cmd)
        if "--compare-baseline" in cmd:
            self.assertNotIn("--promote", cmd)
            self.assertEqual(cmd[cmd.index("--seeds") + 1], ",".join(map(str, range(2000010, 2000030))))
            model = Path(cmd[3])
            self.holdouts.append(model)
            reply = self.holdout(self.docs[model]["sha256"], self.accepted)
        else:
            self.assertIn("--promote", cmd)
            self.assertIn("--survival-only", cmd)
            result = self.results.pop(0)
            reference = self.best if self.best in self.docs else self.previous
            promoted = result in ("promote", "graduate")
            metrics = entry(cmd[3], goal=1. if promoted else .7 if result == "bad" else .8,
                            deathless=.9 if result == "graduate" else .1)
            reply = report(metrics, winner=0 if promoted else None, reference=reference)
            reply["curriculum_reference"] = entry(self.previous)
            if promoted:
                self.docs[self.best] = self.champion("stage3", self.rounds[-1][1])
                reply["confirmation"] = {"candidate": cmd[3], "metrics": metrics["metrics"], "passed": True}
        return Mock(stdout=json.dumps(reply))

    def test_missing_or_stale_report_is_replaced_and_graduation_rechecks_the_new_champion(self):
        self.files[self.before] = self.holdout("old")
        self.results = ["graduate"]
        pipeline.run(self.args)
        self.assertEqual(self.holdouts, [self.previous, self.best])
        self.assertEqual(self.rounds, [("auto", 50000, self.previous, 2e-5)])
        self.assertEqual(self.files[self.before]["holdout"]["checkpoint_sha256"], "stage2")
        self.assertEqual(self.files[self.after]["holdout"]["checkpoint_sha256"], "stage3")
        self.assertEqual(self.files[self.stage3 / train.EARLY_STOP]["action"], "graduate")

    def test_failed_precheck_saves_the_report_but_never_trains_or_retries_a_matching_failure(self):
        self.accepted = False
        for _ in range(2):
            with self.assertRaisesRegex(ValueError, "Stage 2 holdout failed"):
                pipeline.run(self.args)
        self.assertEqual(self.holdouts, [self.previous])
        self.assertFalse(self.files[self.before]["holdout"]["passed"])
        self.assertEqual(self.rounds, [])
        self.assertNotIn(self.after, self.files)

    def test_matching_report_is_reused_and_unpromoted_tie_observes_latest_then_stops(self):
        self.files[self.before] = self.holdout("stage2")
        self.results = ["tie", "tie"]
        pipeline.run(self.args)
        self.assertEqual(self.holdouts, [])
        self.assertEqual(self.rounds, [("auto", 50000, self.previous, 2e-5), ("latest", 100000, None, 2e-5)])
        self.assertEqual(self.files[self.stage3 / train.EARLY_STOP]["no_improvement"], 2)
        self.assertNotIn(self.best, self.docs)
        self.assertNotIn(self.after, self.files)

    def test_first_stage3_rejection_retries_the_transfer_at_the_lower_rate(self):
        self.results = ["bad", "bad"]
        pipeline.run(self.args)
        self.assertEqual(self.holdouts, [self.previous])
        self.assertEqual(self.rounds[1], ("retry-transfer", 50000, None, 1e-5))
        self.assertEqual(self.files[self.stage3 / train.EARLY_STOP]["action"], "stop")
        self.assertNotIn(self.after, self.files)

    def test_new_champion_is_rechecked_after_early_stop(self):
        self.files[self.before] = self.holdout("stage2")
        self.results = ["promote", "bad", "bad"]
        pipeline.run(self.args)
        self.assertEqual(self.holdouts, [self.best])
        self.assertEqual(self.rounds[-1], ("best", 100000, None, 1e-5))
        self.assertEqual(self.files[self.stage3 / train.EARLY_STOP]["action"], "stop")
        self.assertTrue(self.files[self.after]["holdout"]["passed"])

    def test_step_limit_only_rechecks_a_champion_promoted_in_this_run(self):
        self.args.step_targets = [50000]
        self.results = ["promote"]
        pipeline.run(self.args)
        self.assertEqual(self.holdouts, [self.previous, self.best])
        pipeline.run(self.args)
        self.assertEqual(self.holdouts, [self.previous, self.best])
        self.assertEqual(len(self.rounds), 1)
