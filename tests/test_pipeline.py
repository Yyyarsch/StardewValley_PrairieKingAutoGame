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
                                               "--episodes", "10", "--promote", "--parallel", "--stdout-json"])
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


class ResidualLadderTests(unittest.TestCase):
    def setUp(self):
        self.args = pipeline.options(["--config", "residual", "--step-targets", "150000"])
        self.state = pipeline.ResidualLadder()

    def test_no_champion_keeps_learning_through_the_three_observed_scores(self):
        for goal, lost in ((.6, 6.8), (.8, 7.5), (.6, 7.6)):
            result = report(entry("candidate", goal=goal, lost=lost), reference="balanced_rules")
            result["reference"] = entry("balanced_rules", goal=.7, lost=5.6)
            self.assertEqual(self.state.decide(result, self.args)[:2], ("continue", "latest"))
            self.assertEqual(self.state.tier, 0)
        self.assertEqual(self.state.decide(result, self.args, at_limit=True)[:2], ("stop", "blocked"))

    def test_cold_start_uses_same_batch_rules_for_severe_regressions(self):
        for confirm, goal, stall, expected in (
                (False, .5, 0., ("continue", "latest")), (False, .4, 0., ("stop", "blocked")),
                (False, .7, .1, ("stop", "blocked")), (True, .4, 0., ("continue", "latest")),
                (True, .3, 0., ("stop", "blocked")), (True, .6, .05, ("stop", "blocked"))):
            with self.subTest(confirm=confirm, goal=goal, stall=stall):
                candidate = entry("candidate", goal=goal, stall=stall)
                result = report(entry("candidate", goal=.9) if confirm else candidate, reference="balanced_rules")
                result["reference"] = entry("balanced_rules", goal=.7)
                if confirm:
                    result["confirmation"] = {"passed": False, "metrics": candidate["metrics"],
                                              "controls": {"balanced_rules": entry("rules", goal=.6)["metrics"]}}
                self.assertEqual(pipeline.ResidualLadder().decide(result, self.args)[:2], expected)

    def test_consecutive_ties_explore_once_per_champion(self):
        tied = report(entry("candidate"))
        for action, resume, tier in (("continue", "latest", 0), ("rollback", "best", 2),
                                     ("stop", "best", 2)):
            self.assertEqual(self.state.decide(tied, self.args)[:2], (action, resume))
            self.assertEqual(self.state.tier, tier)

    def test_any_survival_drop_and_failed_confirmation_skip_observation_round(self):
        for failed in (report(entry("candidate", goal=.7)), report(entry("candidate", lost=3.1)),
                       report(entry("candidate", deathless=0.)),
                       dict(report(entry("candidate", goal=1.)), confirmation={"passed": False})):
            state = pipeline.ResidualLadder()
            self.assertEqual(state.decide(failed, self.args)[:2], ("rollback", "best"))
            self.assertEqual(state.tier, 1)

    def test_both_batches_lock_phases_and_start_new_budgets(self):
        args = pipeline.options(["--config", "residual"])
        state = pipeline.ResidualLadder()
        for steps, clear, deathless, confirmed, phase, limit in (
                (50000, .95, .5, .5, "clear", 500000),
                (100000, 1., .5, .45, "deathless", 400000),
                (150000, 1., .9, .85, "deathless", 400000),
                (200000, 1., .9, .9, "polish", 350000)):
            promoted = report(dict(entry("candidate", goal=1., deathless=deathless), steps=steps), winner=0)
            with self.assertRaisesRegex(ValueError, "confirmation"):
                pipeline.ResidualLadder().decide(promoted, args)
            promoted["confirmation"] = {"passed": True, "candidate": "candidate",
                                        "metrics": entry("candidate", goal=clear, deathless=confirmed)["metrics"]}
            state.tier = 2
            self.assertEqual(state.decide(promoted, args)[:2], ("continue", "best"))
            self.assertEqual((state.phase, state.tier, state.no_improvement), (phase, 0, 0))
            self.assertEqual(state.targets(args), [limit])
        self.assertEqual(state.decide(report(entry("bad", goal=.95, deathless=.95)), args)[:2], ("rollback", "best"))

    @patch.object(train, "ensure_phase_anchors", return_value={})
    def test_guarded_resume_binds_exploration_to_exact_champion(self, anchors):
        marker = dict(action="rollback", tier=2, rounds=3, no_improvement=3, champion_sha256="abc")
        output = Path("fixture/autolearn_residual_v1")
        with patch.object(train, "guarded_resume", return_value=("best", marker)), \
                patch.object(train, "resolve_selected_model", return_value=output / "best_model.zip"), \
                patch.object(pipeline, "champion_hash", return_value="abc") as digest:
            self.assertEqual(pipeline.pipeline_start(output, "guarded"), ("best", pipeline.ResidualLadder(3, 3, 2)))
            digest.return_value = "new"
            self.assertEqual(pipeline.pipeline_start(output, "guarded"), ("best", pipeline.ResidualLadder()))

    def test_training_subprocess_receives_exact_round_parameters(self):
        with patch.object(pipeline.subprocess, "Popen") as launch, \
                patch.object(Path, "read_text", return_value="[RL complete] checkpoint already at 50000"):
            launch.return_value.__enter__.return_value.wait.return_value = 0
            for phase, tier, kl, std in (("clear", 0, .03, .2), ("clear", 1, .06, .2), ("clear", 2, .015, .25),
                                         ("deathless", 0, .03, .18), ("deathless", 1, .06, .15),
                                         ("deathless", 2, .025, .24), ("polish", 0, .03, .18)):
                pipeline.train_round(self.args, Path("fixture"), "best", 50000, None,
                                     pipeline.tiers(phase)[tier][2], tier=tier, phase=phase)
                cmd = launch.call_args.args[0]
                self.assertEqual(float(cmd[cmd.index("--kl-coef") + 1]), kl)
                self.assertEqual(float(cmd[cmd.index("--min-action-std") + 1]), std)
                self.assertEqual(cmd[cmd.index("--phase") + 1], phase)
                self.assertEqual(float(cmd[cmd.index("--lr-cap") + 1]), 1e-5 if tier == 1 else 2e-5)
            pipeline.train_round(self.args, Path("fixture"), "auto", 50000, None, tier=0, cold_start=True)
            cmd = launch.call_args.args[0]
            self.assertNotIn("--kl-coef", cmd)
            self.assertNotIn("--lr-cap", cmd)

    @patch.object(train, "ensure_phase_anchors", return_value={})
    def test_interrupted_exploration_resumes_latest_only_with_same_anchor(self, anchors):
        output = Path("fixture/autolearn_residual_v1")
        latest = {"num_timesteps": 65536, "residual_run": {"target": 100000, "anchor_sha256": "abc",
                  "kl_coef": .015, "min_action_std": .25, "phase": "clear"}}
        with patch.object(train, "guarded_resume", return_value=("latest", None)), \
                patch.object(train, "resolve_resume", return_value=output / "latest.zip"), \
                patch.object(train, "read_bundle", return_value=latest), \
                patch.object(train, "resolve_selected_model", return_value=output / "best_model.zip"), \
                patch.object(pipeline, "champion_hash", return_value="abc") as digest:
            self.assertEqual(pipeline.pipeline_start(output, "guarded"), ("latest", pipeline.ResidualLadder(tier=2)))
            digest.return_value = "changed"
            self.assertEqual(pipeline.pipeline_start(output, "guarded"), ("best", pipeline.ResidualLadder()))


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
        self.phases = []
        self.tiers = []
        self.cold_starts = []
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

    def train_round(self, args, output, resume, target, init, lr_cap, *, tier=None, cold_start=False, phase="clear"):
        self.assertEqual(output, self.stage3)
        self.rounds.append((resume, target, init, lr_cap))
        self.phases.append(phase)
        self.tiers.append(tier)
        self.cold_starts.append(cold_start)
        archive = output / f"step_{target}.zip"
        self.docs[archive] = self.docs[output / "latest.zip"] = {"sha256": str(archive), "num_timesteps": target}
        return [archive]

    def evaluate(self, cmd, **kwargs):
        self.assertIn("--parallel", cmd)
        self.assertIn("--stdout-json", cmd)
        if "--compare-baseline" in cmd:
            self.assertNotIn("--promote", cmd)
            seeds = list(map(int, cmd[cmd.index("--seeds") + 1].split(",")))
            self.assertIn(seeds, (pipeline.HOLDOUT_SEEDS, pipeline.evaluate.RELEASE_SEEDS))
            model = Path(cmd[3])
            self.holdouts.append(model)
            reply = self.holdout(self.docs[model]["sha256"], self.accepted)
            for group in ("baseline", "optimized"):
                reply[group].update(episodes=len(seeds), seeds=seeds)
        else:
            self.assertIn("--promote", cmd)
            self.assertIn("--survival-only", cmd)
            result = self.results.pop(0)
            reference = self.best if self.best in self.docs else (
                "balanced_rules" if self.stage3.name == pipeline.RESIDUAL_OUTPUT else self.previous)
            promoted = result in ("promote", "polish", "graduate")
            metrics = entry(cmd[3], goal=1. if promoted else {"bad": .7, "collapse": .5}.get(result, .8),
                            deathless={"graduate": .9, "polish": .5}.get(result, .1))
            metrics["steps"] = self.rounds[-1][1]
            reply = report(metrics, winner=0 if promoted else None, reference=reference)
            reply["curriculum_reference"] = entry(self.previous)
            if promoted:
                self.docs[self.best] = self.champion("stage3", self.rounds[-1][1])
                reply["confirmation"] = {"candidate": cmd[3], "metrics": metrics["metrics"], "passed": True}
        return Mock(stdout=json.dumps(reply))

    def test_residual_only_publishes_after_final_paired_pass(self):
        self.stage3 = Path("fixture/autolearn_residual_v1")
        self.best = self.stage3 / "best_model.zip"
        args = pipeline.options(["--config", "residual", "--step-targets", "50000"])
        exports = []

        def process(cmd, **kwargs):
            if Path(cmd[2]).name == "export.py":
                exports.append(Path(cmd[3]))
                return Mock(returncode=0)
            return self.evaluate(cmd, **kwargs)

        with patch.object(train, "load_config", return_value=({"schema": 8, "n_envs": 2}, self.stage3)), \
                patch.object(pipeline, "baseline_before_residual") as replay, \
                patch.object(pipeline.subprocess, "run", side_effect=process):
            for self.accepted in (False, True):
                self.docs.clear()
                self.files.clear()
                self.results = ["promote"]
                pipeline.run(args)
                self.assertEqual(self.rounds[-1], ("auto", 50000, None, None))
                self.assertEqual(exports, [self.best] if self.accepted else [])
            self.assertEqual(replay.call_count, 2)
            self.assertEqual(self.holdouts, [self.best] * 3)
            self.assertEqual(self.files[self.stage3 / pipeline.RELEASE_REPORT]["optimized"]["episodes"], 100)

    def test_automatic_phase_budgets_continue_past_the_clear_limit(self):
        self.stage3 = Path("fixture/autolearn_residual_v1")
        self.best = self.stage3 / "best_model.zip"
        self.results = ["promote", "graduate", "bad", "bad", "bad"]
        self.accepted = False
        config = {"schema": 8, "n_envs": 2, "total_timesteps": 50000}
        with patch.object(train, "load_config", return_value=(config, self.stage3)), \
                patch.object(pipeline, "baseline_before_residual"):
            pipeline.run(pipeline.options(["--config", "residual"]))
        self.assertEqual(self.phases, ["clear", "deathless", "polish", "polish", "polish"])
        self.assertEqual(self.tiers, [0, 0, 0, 1, 2])
        self.assertEqual([r[1] for r in self.rounds], [50000, 90000, 125000, 125000, 125000])
        self.assertEqual(self.files[self.stage3 / train.EARLY_STOP]["next_resume"], "best")

    def test_completed_latest_is_evaluated_before_overwrite(self):
        self.stage3 = Path("fixture/autolearn_residual_v1")
        self.best = self.stage3 / "best_model.zip"
        latest = self.stage3 / "latest.zip"
        marker = self.stage3 / train.EARLY_STOP
        self.files[marker] = dict(latest_sha256="old", champion_sha256=None, action="continue",
                                  tier=0, rounds=3, no_improvement=3)
        self.docs[latest] = dict(num_timesteps=212992, sha256="pending",
                                 residual_run=dict(kl_coef=.005, min_action_std=.2, target=209744, anchor_sha256=None))
        args = pipeline.options(["--config", "residual", "--step-targets", "250000"])
        rejected = report(dict(entry(latest, goal=.4), steps=212992), reference="balanced_rules")
        with patch.object(train, "load_config", return_value=({"schema": 8, "n_envs": 2}, self.stage3)), \
                patch.object(pipeline, "evaluate_round", return_value=rejected) as assess:
            pipeline.run(args)
        self.assertEqual(assess.call_args.args[-1], [latest])
        self.assertFalse(self.rounds)
        self.assertEqual(self.files[marker]["rounds"], 4)
        self.assertEqual(self.files[marker]["next_resume"], "blocked")

    def test_cold_start_continues_from_latest_until_full_budget_without_promotion(self):
        self.stage3 = Path("fixture/autolearn_residual_v1")
        self.best = self.stage3 / "best_model.zip"
        args = pipeline.options(["--config", "residual", "--step-targets", "250000"])
        self.results = ["bad", "tie", "bad"]
        with patch.object(train, "load_config", return_value=({"schema": 8, "n_envs": 2}, self.stage3)), \
                patch.object(pipeline, "baseline_before_residual") as precheck:
            pipeline.run(args)
        precheck.assert_called_once()
        self.assertEqual(self.rounds, [("auto", 100000, None, None), ("latest", 200000, None, None),
                                      ("latest", 250000, None, None)])
        self.assertEqual(self.cold_starts, [True] * 3)
        self.assertEqual(self.files[self.stage3 / train.EARLY_STOP]["next_resume"], "blocked")
        self.assertNotIn(self.best, self.docs)
        self.assertFalse(self.holdouts)

    def test_first_winner_switches_to_refinement_then_rolls_back_on_regression(self):
        self.stage3 = Path("fixture/autolearn_residual_v1")
        self.best = self.stage3 / "best_model.zip"
        self.accepted = False
        args = pipeline.options(["--config", "residual", "--step-targets", "200000"])
        self.results = ["promote", "bad", "tie", "tie"]
        with patch.object(train, "load_config", return_value=({"schema": 8, "n_envs": 2}, self.stage3)), \
                patch.object(pipeline, "baseline_before_residual"):
            pipeline.run(args)
        self.assertEqual(self.phases, ["clear", "deathless", "deathless", "deathless"])
        self.assertEqual(self.cold_starts, [True, False, False, False])
        self.assertEqual(self.rounds, [("auto", 100000, None, None), ("best", 140000, None, 2e-5),
                                      ("best", 140000, None, 1e-5), ("best", 140000, None, 2e-5)])
        self.assertEqual(self.docs[self.best]["num_timesteps"], 100000)
        self.assertEqual(self.holdouts, [self.best])

    def test_cold_collapse_stops_without_reinitializing(self):
        self.stage3 = Path("fixture/autolearn_residual_v1")
        self.best = self.stage3 / "best_model.zip"
        args = pipeline.options(["--config", "residual", "--step-targets", "150000"])
        self.results = ["collapse"]
        with patch.object(train, "load_config", return_value=({"schema": 8, "n_envs": 2}, self.stage3)), \
                patch.object(pipeline, "baseline_before_residual") as precheck:
            pipeline.run(args)
        precheck.assert_called_once()
        self.assertEqual(self.rounds, [("auto", 100000, None, None)])
        decision = self.files[self.stage3 / train.EARLY_STOP]
        self.assertEqual((decision["action"], decision["next_resume"]), ("stop", "blocked"))
        self.assertFalse(self.holdouts)

    def test_exploration_winner_becomes_polish_source_and_survives_failed_retries(self):
        self.stage3 = Path("fixture/autolearn_residual_v1")
        self.best = self.stage3 / "best_model.zip"
        self.docs[self.best] = self.champion("initial", 50000)
        self.accepted = False
        self.results = ["bad", "tie", "polish", "bad", "tie", "bad"]
        args = pipeline.options(["--config", "residual", "--step-targets", "200000"])
        with patch.object(train, "load_config", return_value=({"schema": 8, "n_envs": 2}, self.stage3)), \
                patch.object(pipeline, "baseline_before_residual") as precheck:
            pipeline.run(args)
        precheck.assert_not_called()
        self.assertEqual(self.tiers, [0, 1, 2, 0, 1, 2])
        self.assertEqual(self.rounds, [("best", 110000, None, 2e-5), ("best", 110000, None, 1e-5),
                                      ("best", 110000, None, 2e-5), ("best", 150000, None, 2e-5),
                                      ("best", 150000, None, 1e-5), ("best", 150000, None, 2e-5)])
        self.assertEqual(self.docs[self.best]["num_timesteps"], 110000)
        self.assertEqual(self.holdouts, [self.best])
        self.assertEqual(self.files[self.stage3 / train.EARLY_STOP]["action"], "stop")

    def test_missing_or_stale_report_is_replaced_and_graduation_rechecks_the_new_champion(self):
        self.files[self.before] = self.holdout("old")
        self.results = ["graduate"]
        pipeline.run(self.args)
        self.assertEqual(self.holdouts, [self.previous, self.best])
        self.assertEqual(self.rounds, [("auto", 50000, self.previous, 2e-5)])
        self.assertEqual(self.files[self.before]["holdout"]["checkpoint_sha256"], "stage2")
        self.assertEqual(self.files[self.after]["holdout"]["checkpoint_sha256"], "stage3")
        self.assertEqual(self.files[train.PROJECT / "eval_latest.json"], self.files[self.after])
        self.assertEqual(self.files[self.stage3 / train.EARLY_STOP]["action"], "graduate")

    def test_failed_precheck_saves_the_report_but_never_trains_or_retries_a_matching_failure(self):
        self.accepted = False
        for _ in range(2):
            self.files.pop(train.PROJECT / "eval_latest.json", None)
            with self.assertRaisesRegex(ValueError, "Stage 2 holdout failed"):
                pipeline.run(self.args)
            self.assertEqual(self.files[train.PROJECT / "eval_latest.json"], self.files[self.before])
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
