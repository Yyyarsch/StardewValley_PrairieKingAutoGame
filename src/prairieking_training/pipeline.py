"""Run complete PPO rounds, evaluate on paired seeds and choose the next starting point."""

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from prairieking_training import evaluate, train


REFINEMENT_STEPS = 50000
REFINEMENT_LR = 2e-5
RETRY_LR = 1e-5
HOLDOUT_SEEDS = list(range(2000010, 2000030))
HOLDOUT_REPORT = "eval_unseen20.json"


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="real_game")
    parser.add_argument("--step-targets", type=int, nargs="+")
    parser.add_argument("--resume", default="guarded", help="guarded, auto, best, latest or a checkpoint ZIP")
    parser.add_argument("--init-from", type=Path)
    parser.add_argument("--holdout-report", type=Path, help="Use an existing Stage 2 report instead of the automatic comparison")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--top-checkpoints", type=int, default=1)
    parser.add_argument("--stop-deathless-rate", type=float, default=.90)
    parser.add_argument("--stop-goal-rate", type=float, default=1.)
    parser.add_argument("--stop-pickup-rate", type=float)
    parser.add_argument("--stop-max-goal-seconds", type=float)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--warmup-rounds", type=int)
    parser.add_argument("--max-rollbacks-per-best", type=int, default=1)
    parser.add_argument("--regression-goal-drop", type=float, default=.10)
    parser.add_argument("--regression-deathless-drop", type=float, default=.20)
    parser.add_argument("--regression-lives-increase", type=float, default=1.5)
    args = parser.parse_args(argv)
    if args.step_targets is None:
        args.step_targets = [100000, 200000, 300000]
        if Path(args.config).stem != "stage3_polish":
            args.step_targets.extend([400000, 500000])
    targets = args.step_targets
    if (not train.MIN_TIMESTEPS <= targets[0] <= targets[-1] <= train.MAX_TIMESTEPS
            or any(a >= b for a, b in zip(targets, targets[1:]))):
        parser.error("Step targets must be strictly increasing and between 10000 and 10000000")
    for name, low, high in (("episodes", 1, 100), ("top_checkpoints", 1, 20), ("patience", 0, 20),
                            ("max_rollbacks_per_best", 0, 5)):
        if not low <= getattr(args, name) <= high:
            parser.error(f"{name} must be between {low} and {high}")
    if not (0 < args.regression_goal_drop <= 1 and 0 < args.regression_deathless_drop <= 1
            and 0 < args.regression_lives_increase < math.inf):
        parser.error("Rate drop thresholds must be in (0, 1] and the lives increase must be positive and finite")
    if args.warmup_rounds is not None and not 0 <= args.warmup_rounds <= 10:
        parser.error("warmup_rounds must be between 0 and 10")
    if not (0 <= args.stop_deathless_rate <= 1 and 0 <= args.stop_goal_rate <= 1):
        parser.error("Survival rate targets must be between 0 and 1")
    args.survival_only = args.config in ("stage2_deathless", "stage3_polish")
    return args


def regression_reasons(candidate, reference, args):
    reasons = []
    if candidate["stall_rate"] > 0:
        reasons.append(f"stall_rate={candidate['stall_rate']:.1%}")
    for key, threshold in (("pre_final_boss_rate", args.regression_goal_drop),
                           ("deathless_pre_final_boss_rate", args.regression_deathless_drop)):
        drop = reference[key] - candidate[key]
        if drop >= threshold or math.isclose(drop, threshold, rel_tol=1e-12):
            reasons.append(f"{key}_delta={-drop:+.1%}")
    lives = candidate["mean_lives_lost"] - reference["mean_lives_lost"]
    if lives >= args.regression_lives_increase or math.isclose(lives, args.regression_lives_increase, rel_tol=1e-12):
        reasons.append(f"mean_lives_lost_delta={lives:+.2f}")
    return reasons


def meets_target(metrics, args):
    if (metrics["stall_rate"] or metrics["pre_final_boss_rate"] < args.stop_goal_rate
            or metrics["deathless_pre_final_boss_rate"] < args.stop_deathless_rate):
        return False
    pickup = args.stop_pickup_rate
    seconds = args.stop_max_goal_seconds
    if not args.survival_only:
        pickup = .85 if pickup is None else pickup
        seconds = 1250. if seconds is None else seconds
    return ((pickup is None or (metrics["item_pickup_rate"] or 0) >= pickup)
            and (seconds is None or metrics["mean_goal_seconds"] is not None
                 and metrics["mean_goal_seconds"] <= seconds))


@dataclass
class EarlyStop:
    rounds: int = 0
    no_improvement: int = 0
    rollbacks: int = 0

    def decide(self, report, args, *, retry_transfer=False):
        """Only called for a newly trained round. A winner can precede the last checkpoint."""
        entries = report["checkpoints"]
        latest = entries[-1]
        promotion = report["promotion"]
        reference = report["reference"]
        previous = report.get("curriculum_reference") or {}
        self.rounds += 1
        if promotion["status"] == "promoted":
            champion = next(e for e in entries if e["checkpoint"] == promotion["candidate"])
            self.no_improvement = self.rollbacks = 0
        elif promotion["status"] == "kept":
            champion = (None if reference["checkpoint"] in ("balanced_rules", previous.get("checkpoint"))
                        else reference)
            warmup = args.warmup_rounds
            if warmup is None:
                warmup = 0 if champion or previous or retry_transfer else 1
            if self.rounds > warmup:
                self.no_improvement += 1
        else:
            raise ValueError("Missing promotion decision")

        best = (champion or reference)["metrics"]
        check = report.get("confirmation", {})
        confirmed = (not args.survival_only or
                     (promotion["status"] == "promoted" and check.get("passed")
                      and check["candidate"] == promotion["candidate"] and meets_target(check["metrics"], args)))
        if champion and confirmed and meets_target(best, args):
            return "graduate", "best", ["all graduation thresholds met"]

        reasons = regression_reasons(latest["metrics"], best, args)
        retry_mode = "best" if champion else "retry-transfer" if retry_transfer else None
        if check and not check["passed"]:
            reasons.append("confirmation failed")
        if args.patience and self.no_improvement >= args.patience:
            reasons.append(f"patience {self.no_improvement}/{args.patience}")
            return "stop", "best" if champion else "blocked", reasons
        if reasons:
            if retry_mode is None:
                return "stop", "blocked", reasons + ["no promoted champion in this stage"]
            if champion is latest:
                return "stop", "best", reasons + ["latest is already the champion"]
            if self.rollbacks >= args.max_rollbacks_per_best:
                return "stop", "best" if champion else "blocked", reasons + ["rollback limit reached"]
            self.rollbacks += 1
            return "rollback", retry_mode, reasons
        if promotion["status"] == "promoted" and champion is not latest:
            return "continue", "best", ["earlier checkpoint promoted"]
        if args.survival_only and promotion["status"] == "promoted":
            return "continue", "best", ["confirmed survival improvement"]
        return "continue", "latest", []


def champion_hash(output):
    champion = train.resolve_selected_model(output)
    return train.read_bundle(champion)["sha256"] if champion is not None else None


def pipeline_start(output, requested):
    if requested != "guarded":
        return requested, EarlyStop()
    resume, decision = train.guarded_resume(output)
    if (decision and decision["action"] in ("continue", "rollback")
            and decision["champion_sha256"] == champion_hash(output)):
        return resume, EarlyStop(decision["rounds"], decision["no_improvement"], decision["rollbacks"])
    if output.name in evaluate.CURRICULUM_REFERENCES and train.resolve_selected_model(output) is not None:
        return "best", EarlyStop()
    return resume, EarlyStop()


def run_evaluation(arguments):
    cmd = [sys.executable, "-B", str(Path(__file__).with_name("evaluate.py")), *arguments]
    result = subprocess.run(cmd, check=True, stdout=subprocess.PIPE, env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    return json.loads(result.stdout)


def matches_holdout(report, digest):
    return (report.get("holdout", {}).get("checkpoint_sha256") == digest
            and report.get("optimized", {}).get("seeds") == HOLDOUT_SEEDS
            and report.get("baseline", {}).get("seeds") == HOLDOUT_SEEDS)


def automatic_holdout(champion, digest):
    """Only publish a complete comparison while the evaluated ZIP is still the champion."""
    print(f"[Pipeline] Holdout: {champion} vs balanced rules, {len(HOLDOUT_SEEDS)} paired seeds", flush=True)
    report = run_evaluation([str(champion), "--seeds", ",".join(map(str, HOLDOUT_SEEDS)),
                             "--parallel", "--compare-baseline"])
    if not matches_holdout(report, digest) or champion_hash(champion.parent) != digest:
        raise ValueError("Holdout seeds or champion changed. The existing report was preserved.")
    path = champion.parent / HOLDOUT_REPORT
    write_json(path, report)
    print(f"[Pipeline] Holdout passed={report['holdout']['passed']}, report={path}", flush=True)
    return report


def verified_stage2(output, args):
    """Reuse only the paired comparison of the current Stage 2 champion."""
    if not set(HOLDOUT_SEEDS).isdisjoint(range(evaluate.EVALUATION_SEED, evaluate.EVALUATION_SEED + args.episodes)):
        raise ValueError("Stage 3 selection overlaps the 20 holdout seeds. Use at most 10 selection episodes.")
    folder = output.parent / evaluate.CURRICULUM_REFERENCES[output.name][0]
    champion = train.resolve_selected_model(folder)
    if champion is None:
        raise ValueError("Stage 3 requires a promoted Stage 2 champion")
    if args.init_from and (train.PROJECT / args.init_from).resolve() != champion.resolve():
        raise ValueError(f"Stage 3 must transfer from the selected Stage 2 champion: {champion}")
    document = train.read_bundle(champion)
    path = args.holdout_report or folder / HOLDOUT_REPORT
    report = {}
    if path.is_file():
        # PowerShell Tee-Object may produce UTF-16. json.loads detects the BOM.
        report = json.loads(path.read_bytes())
    if not matches_holdout(report, document["sha256"]):
        if args.holdout_report and path.resolve() != (folder / HOLDOUT_REPORT).resolve():
            raise ValueError(f"Custom report missing or mismatched: {path}. Omit --holdout-report to run it automatically.")
        report = automatic_holdout(champion, document["sha256"])
    else:
        print(f"[Pipeline] Reusing paired Stage 2 report: {path}", flush=True)
    try:
        summary = report["holdout"]
        checks = evaluate.holdout_checks(report["optimized"], report["baseline"], document)
        if summary["passed"] is not True or not all(checks.values()):
            failed = [key for key, ok in checks.items() if not ok]
            raise ValueError(f"Stage 2 holdout failed {failed}. Stage 3 was not started. Report: {path}")
    except (KeyError, TypeError) as error:
        raise ValueError(f"Incomplete paired holdout report: {path}") from error
    return champion, document["sha256"]


def train_round(args, output, resume, target, init, lr_cap=None):
    cmd = [sys.executable, "-B", str(Path(train.__file__)), "--config", args.config,
           "--resume", resume, "--timesteps", str(target)]
    if init is not None:
        cmd.extend(["--init-from", str(init)])
    if lr_cap is not None:
        cmd.extend(["--lr-cap", str(lr_cap)])
    # Ctrl+C also reaches the trainer. Allow its final complete-update save to finish.
    with subprocess.Popen(cmd) as child:
        try:
            code = child.wait()
        except KeyboardInterrupt:
            child.wait()
            raise
    if code:
        raise RuntimeError(f"Training failed (exit {code})")
    log = (output / train.TRAIN_LOG).read_text(encoding="utf-8")
    if "[RL complete] checkpoint already at " in log:
        return []
    if not re.search(r"^\[RL complete\] steps=", log, re.M):
        return None
    archives = [Path(line) for line in re.findall(r"^\[RL archived\] (.+)$", log, re.M)]
    if not archives or not archives[-1].is_file():
        raise ValueError("Completed round did not archive a checkpoint")
    # The trainer may have pruned older archives during the same long round.
    return [path for path in archives if path.is_file()][-args.top_checkpoints:]


def evaluate_round(args, config, archives):
    cmd = [*map(str, archives), "--episodes", str(args.episodes), "--promote"]
    if config["n_envs"] > 1:
        cmd.append("--parallel")
    if args.survival_only:
        cmd.append("--survival-only")
    return run_evaluation(cmd)


def write_json(path, data):
    pending = path.with_suffix(".pending.json")
    pending.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    pending.replace(path)


def run(args):
    config, output = train.load_config(args.config)
    args.survival_only = output.name in evaluate.CURRICULUM_REFERENCES
    transfer_sha = None
    promoted_sha = None
    if output.name == "curriculum_stage3_polish":
        args.init_from, transfer_sha = verified_stage2(output, args)
    resume, state = pipeline_start(output, args.resume)
    init = args.init_from if resume == "auto" and train.resolve_selected_model(output) is None else None
    targets = iter(args.step_targets)
    limit = next(targets)
    while limit is not None:
        source, _ = train.training_start(output, resume, init)
        start = train.read_bundle(source)["num_timesteps"] if source is not None else 0
        if start >= limit:
            print(f"[Pipeline] Skipping completed target {limit} ({resume})", flush=True)
            limit = next(targets, None)
            continue
        # Recompute from the actual champion after a rollback, not the rejected target.
        target = min(start + REFINEMENT_STEPS, limit) if args.survival_only else limit
        lr_cap = RETRY_LR if state.rollbacks else REFINEMENT_LR if args.survival_only else None
        print(f"[Pipeline] Training from {start} to {target} (resume={resume}, lr_cap={lr_cap})", flush=True)
        archives = train_round(args, output, resume, target, init, lr_cap)
        init = None
        if archives is None:
            print("[Pipeline] Training interrupted. Skipping evaluation.")
            return
        if not archives:
            limit = next(targets, None)
            continue
        final = train.read_bundle(archives[-1])
        if transfer_sha and champion_hash(args.init_from.parent) != transfer_sha:
            raise ValueError("Stage 2 champion changed during training. Repeat the holdout comparison.")
        report = evaluate_round(args, config, archives)
        latest = train.resolve_resume(output, "latest")
        if train.read_bundle(latest)["sha256"] != final["sha256"]:
            raise ValueError("Latest changed during evaluation. Stopping before the next round.")
        action, resume, reasons = state.decide(report, args, retry_transfer=transfer_sha is not None)
        decision = {"action": action, "next_resume": resume, "reasons": reasons, "target": target,
                    "start": start, "step_limit": limit, "lr_cap": lr_cap, "transfer_sha256": transfer_sha,
                    "latest_sha256": final["sha256"], "champion_sha256": champion_hash(output), **vars(state)}
        report["early_stop"] = decision
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        path = output / f"eval_{stamp}_round{state.rounds}_{target}.json"
        write_json(output / train.EARLY_STOP, decision)
        write_json(path, report)
        write_json(train.PROJECT / "eval_latest.json", report)
        if transfer_sha and report["promotion"]["status"] == "promoted":
            promoted_sha = decision["champion_sha256"]
            if not promoted_sha:
                raise ValueError("Stage 3 promotion did not produce a verified champion")
        metrics = report["checkpoints"][-1]["metrics"]
        print(f"[Pipeline] Round {state.rounds}: goal={metrics['pre_final_boss_rate']:.1%}, "
              f"deathless={metrics['deathless_pre_final_boss_rate']:.1%}, lives lost={metrics['mean_lives_lost']:.2f}, "
              f"promotion={report['promotion']['status']}, report={path}", flush=True)
        print(f"[Pipeline] {action.upper()} next_resume={resume}, patience={state.no_improvement}/{args.patience}, "
              f"rollbacks={state.rollbacks}/{args.max_rollbacks_per_best} {' '.join(reasons)}", flush=True)
        if action in ("stop", "graduate"):
            break
        if target == limit:
            limit = next(targets, None)
    if promoted_sha:
        champion = train.resolve_selected_model(output)
        if champion is None or train.read_bundle(champion)["sha256"] != promoted_sha:
            raise ValueError("Stage 3 champion changed before the final holdout")
        automatic_holdout(champion, promoted_sha)
    elif transfer_sha:
        print("[Pipeline] No new Stage 3 champion. Skipping the final holdout.", flush=True)


if __name__ == "__main__":
    try:
        run(options())
    except KeyboardInterrupt:
        raise SystemExit(130)
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as error:
        raise SystemExit(f"[Pipeline] {error}")
