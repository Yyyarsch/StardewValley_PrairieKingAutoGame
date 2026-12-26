"""Learning-rate and resume contracts, without loading a game or updating PPO."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from prairieking_training import train


def fixture(*rates):
    optimizer = SimpleNamespace(param_groups=[{"lr": rate} for rate in rates], state={"step": 57})
    return SimpleNamespace(policy=SimpleNamespace(optimizer=optimizer))


class LearningRateTests(unittest.TestCase):
    def test_cli_cap_is_optional_and_must_be_positive_and_finite(self):
        with patch.object(train, "run_training", return_value=0) as run, redirect_stderr(StringIO()):
            for value in ("0", "-1", "nan", "inf"):
                with self.subTest(value=value), self.assertRaises(SystemExit):
                    train.main(["--lr-cap", value])
            run.assert_not_called()
            train.main([])
            self.assertIsNone(run.call_args.args[0].lr_cap)
            train.main(["--config", "stage3_polish", "--lr-cap", "2e-5", "--init-from", "champion.zip"])
            args, config = run.call_args.args[:2]
            self.assertEqual((args.lr_cap, args.init_from), (2e-5, Path("champion.zip")))
            self.assertEqual((config["learning_rate"], config["learning_rate_end"]), (2e-5, 8e-6))

    def test_ordinary_runs_keep_the_configured_schedule(self):
        model = fixture(2e-5)
        model.learning_rate = model.lr_schedule = train.linear_schedule(1.5e-4, 2e-5)
        train.apply_lr_cap(model, model.learning_rate, None)
        self.assertAlmostEqual(model.lr_schedule(1), 1.5e-4)
        self.assertNotIn("lr_cap", vars(model))

    def test_cap_does_not_change_the_slope_or_floor_below_the_ceiling(self):
        model = fixture(5e-5)
        schedule = train.linear_schedule(5e-5, 1e-5)
        with redirect_stdout(StringIO()):
            train.apply_lr_cap(model, schedule, 2e-5)
        for progress in (1, .5, .1, 0):
            self.assertAlmostEqual(model.lr_schedule(progress), min(schedule(progress), 2e-5))
            self.assertEqual(model.learning_rate(progress), model.lr_schedule(progress))

    def test_retries_can_go_below_configured_end_without_resetting_optimizer(self):
        schedule = train.linear_schedule(1.5e-4, 2e-5)
        model = fixture(1.8e-5, 2e-5)
        optimizer = model.policy.optimizer
        with redirect_stdout(StringIO()):
            train.apply_lr_cap(model, schedule, 2e-5)
            self.assertEqual(model.lr_schedule(.56), 1.8e-5)
            train.apply_lr_cap(model, schedule, 1e-5)
        self.assertIs(model.policy.optimizer, optimizer)
        self.assertEqual(optimizer.state, {"step": 57})
        self.assertEqual([g["lr"] for g in optimizer.param_groups], [1e-5, 1e-5])
        self.assertEqual((model.lr_schedule(1), model.lr_schedule(0)), (1e-5, 1e-5))

    def test_resume_after_promotion_keeps_last_optimizer_rate_even_with_a_larger_target(self):
        import cloudpickle

        schedule = train.linear_schedule(5e-5, 1e-5)
        model = fixture(5e-5)
        with redirect_stdout(StringIO()):
            train.apply_lr_cap(model, schedule, 2e-5)
            model.policy.optimizer.param_groups[0]["lr"] = model.lr_schedule(0)
            # SB3 serializes algorithm attributes and reconstructs lr_schedule from learning_rate.
            champion = cloudpickle.loads(cloudpickle.dumps(model))
            self.assertEqual(champion.learning_rate(1), 2e-5)
            for requested in (None, 2e-5):
                restored = cloudpickle.loads(cloudpickle.dumps(champion))
                restored.learning_rate = restored.lr_schedule = schedule
                train.apply_lr_cap(restored, schedule, requested)
                self.assertEqual(restored.lr_schedule(.8), 1e-5)

    def test_invalid_restored_rate_aborts_before_an_update(self):
        schedule = train.linear_schedule(5e-5, 1e-5)
        for rate in (float("nan"), float("inf"), 0., -1.):
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                train.apply_lr_cap(fixture(rate), schedule, 2e-5)
