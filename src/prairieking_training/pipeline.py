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

from prairieking_training import train


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="real_game")
    parser.add_argument("--step-targets", type=int, nargs="+", default=[100000, 200000, 300000, 400000, 500000])
    parser.add_argument("--resume", default="guarded", help="guarded, auto, best, latest or a checkpoint ZIP")
    parser.add_argument("--init-from", type=Path)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--top-checkpoints", type=int, default=1)
    parser.add_argument("--stop-deathless-rate", type=float, default=.90)
    parser.add_argument("--stop-goal-rate", type=float, default=1.)
    parser.add_argument("--stop-pickup-rate", type=float, default=.85)
    parser.add_argument("--stop-max-goal-seconds", type=float, default=1250.)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--warmup-rounds", type=int, default=1)
    parser.add_argument("--max-rollbacks-per-best", type=int, default=1)
    parser.add_argument("--regression-goal-drop", type=float, default=.20)
    parser.add_argument("--regression-lives-increase", type=float, default=1.5)
    args = parser.parse_args(argv)
    targets = args.step_targets
    if (not train.MIN_TIMESTEPS <= targets[0] <= targets[-1] <= train.MAX_TIMESTEPS
            or any(a >= b for a, b in zip(targets, targets[1:]))):
        parser.error("Step targets must be strictly increasing and between 10000 and 10000000")
    for name, low, high in (("episodes", 1, 100), ("top_checkpoints", 1, 20), ("patience", 0, 20),
                            ("warmup_rounds", 0, 10), ("max_rollbacks_per_best", 0, 5)):
        if not low <= getattr(args, name) <= high:
            parser.error(f"{name} must be between {low} and {high}")
    if not (0 < args.regression_goal_drop <= 1 and 0 < args.regression_lives_increase < math.inf):
        parser.error("Expected a positive goal drop up to 1 and a positive finite lives increase")
    return args


def regression_reasons(candidate, reference, args):
    reasons = []
    if candidate["stall_rate"] > 0:
        reasons.append(f"stall_rate={candidate['stall_rate']:.1%}")
    drop = reference["pre_final_boss_rate"] - candidate["pre_final_boss_rate"]
    lives = candidate["mean_lives_lost"] - reference["mean_lives_lost"]
    if drop >= args.regression_goal_drop - 1e-9:
        reasons.append(f"pre_final_boss_rate_delta={-drop:+.1%}")
    if lives >= args.regression_lives_increase - 1e-9:
        reasons.append(f"mean_lives_lost_delta={lives:+.2f}")
    return reasons


@dataclass
class EarlyStop:
    rounds: int = 0
    no_improvement: int = 0
    rollbacks: int = 0

    def decide(self, report, args):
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
            if self.rounds > args.warmup_rounds:
                self.no_improvement += 1
        else:
            raise ValueError("Missing promotion decision")

        best = (champion or reference)["metrics"]
        if champion and (best["deathless_pre_final_boss_rate"] >= args.stop_deathless_rate
                         and best["pre_final_boss_rate"] >= args.stop_goal_rate
                         and (best["item_pickup_rate"] or 0) >= args.stop_pickup_rate
                         and best["mean_goal_seconds"] is not None
                         and best["mean_goal_seconds"] <= args.stop_max_goal_seconds):
            return "graduate", "best", ["all graduation thresholds met"]

        reasons = regression_reasons(latest["metrics"], best, args)
        if args.patience and self.no_improvement >= args.patience:
            reasons.append(f"patience {self.no_improvement}/{args.patience}")
            return "stop", "best" if champion else "blocked", reasons
        if reasons:
            if champion is None:
                return "stop", "blocked", reasons + ["no promoted champion in this stage"]
            if champion is latest:
                return "stop", "best", reasons + ["latest is already the champion"]
            if self.rollbacks >= args.max_rollbacks_per_best:
                return "stop", "best", reasons + ["rollback limit reached"]
            self.rollbacks += 1
            return "rollback", "best", reasons
        if promotion["status"] == "promoted" and champion is not latest:
            return "continue", "best", ["earlier checkpoint promoted"]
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
    return resume, EarlyStop()


def train_round(args, output, resume, target, init):
    cmd = [sys.executable, "-B", str(Path(train.__file__)), "--config", args.config,
           "--resume", resume, "--timesteps", str(target)]
    if init is not None:
        cmd.extend(["--init-from", str(init)])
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
    cmd = [sys.executable, "-B", str(Path(__file__).with_name("evaluate.py")), *map(str, archives),
           "--episodes", str(args.episodes), "--promote"]
    if config["n_envs"] > 1:
        cmd.append("--parallel")
    result = subprocess.run(cmd, check=True, stdout=subprocess.PIPE, env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    return json.loads(result.stdout)


def write_json(path, data):
    pending = path.with_suffix(".pending.json")
    pending.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    pending.replace(path)


def run(args):
    config, output = train.load_config(args.config)
    resume, state = pipeline_start(output, args.resume)
    init = args.init_from if resume == "auto" and train.resolve_selected_model(output) is None else None
    for target in args.step_targets:
        source, _ = train.training_start(output, resume, init)
        if source is not None and train.read_bundle(source)["num_timesteps"] >= target:
            print(f"[Pipeline] Skipping completed target {target} ({resume})", flush=True)
            continue
        print(f"[Pipeline] Training to {target} steps (resume={resume})", flush=True)
        archives = train_round(args, output, resume, target, init)
        init = None
        if archives is None:
            print("[Pipeline] Training interrupted. Skipping evaluation.")
            return
        if not archives:
            continue
        final = train.read_bundle(archives[-1])
        report = evaluate_round(args, config, archives)
        latest = train.resolve_resume(output, "latest")
        if train.read_bundle(latest)["sha256"] != final["sha256"]:
            raise ValueError("Latest changed during evaluation. Stopping before the next round.")
        action, resume, reasons = state.decide(report, args)
        decision = {"action": action, "next_resume": resume, "reasons": reasons, "target": target,
                    "latest_sha256": final["sha256"], "champion_sha256": champion_hash(output), **vars(state)}
        report["early_stop"] = decision
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        path = output / f"eval_{stamp}_round{state.rounds}_{target}.json"
        write_json(output / train.EARLY_STOP, decision)
        write_json(path, report)
        write_json(train.PROJECT / "eval_latest.json", report)
        metrics = report["checkpoints"][-1]["metrics"]
        print(f"[Pipeline] Round {state.rounds}: goal={metrics['pre_final_boss_rate']:.1%}, "
              f"deathless={metrics['deathless_pre_final_boss_rate']:.1%}, lives lost={metrics['mean_lives_lost']:.2f}, "
              f"promotion={report['promotion']['status']}, report={path}", flush=True)
        print(f"[Pipeline] {action.upper()} next_resume={resume}, patience={state.no_improvement}/{args.patience}, "
              f"rollbacks={state.rollbacks}/{args.max_rollbacks_per_best} {' '.join(reasons)}", flush=True)
        if action in ("stop", "graduate"):
            break


if __name__ == "__main__":
    try:
        run(options())
    except KeyboardInterrupt:
        raise SystemExit(130)
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as error:
        raise SystemExit(f"[Pipeline] {error}")
