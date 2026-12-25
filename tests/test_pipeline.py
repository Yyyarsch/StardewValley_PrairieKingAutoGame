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
        for changes in ({"goal": .6}, {"lost": 4.5}, {"stall": .1}):
            with self.subTest(changes=changes):
                state = pipeline.EarlyStop()
                result = report(entry("latest", **changes))
                self.assertEqual(state.decide(result, args)[:2], ("rollback", "best"))
                self.assertEqual(state.decide(result, args)[:2], ("stop", "best"))
                self.assertEqual((state.rollbacks, state.no_improvement), (1, 0))
        args.max_rollbacks_per_best = 0
        self.assertEqual(pipeline.EarlyStop().decide(result, args)[:2], ("stop", "best"))

    def test_patience_only_counts_completed_post_warmup_rounds_and_resets_on_promotion(self):
        args = pipeline.options([])
        state = pipeline.EarlyStop()
        slight = report(entry("latest", goal=.7, lost=4.4))
        improved = report(entry("new", goal=.9), winner=0)
        actions = [state.decide(r, args)[0] for r in (slight, slight, improved, slight, slight)]
        self.assertEqual(actions, ["continue", "continue", "continue", "continue", "stop"])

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
        self.assertEqual([(d["action"], d["no_improvement"]) for d in decisions], [("rollback", 0), ("stop", 1)])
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
