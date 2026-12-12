"""Tune bounded rule parameters on original-game seeds without updating PPO or desktop defaults."""

import argparse
from collections import Counter, deque
import json
import os
from pathlib import Path
import random
import sys
from tempfile import NamedTemporaryFile

if __name__ == "__main__":
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from prairieking.state import RULE_PARAM_BOUNDS, RuleParams
from prairieking_training.evaluate import EVALUATION_SEED, _aggregate_reports, evaluate_reports, promotion_reason
from prairieking_training.memory import MemoryGuard
from prairieking_training.train import PROJECT, load_config, probe_engines


def _replace(path, lines):
    temp = None
    try:
        with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as stream:
            temp = Path(stream.name)
            for row in lines:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def mutate(params, sigma, rng):
    values = params.to_dict()
    for key in rng.sample(list(values), rng.randint(2, 3)):
        low, high = RULE_PARAM_BOUNDS[key]
        delta = rng.gauss(0, sigma * (high - low))
        values[key] = min(high, max(low, values[key] + delta))
    return RuleParams.from_dict(values)


def passes_screen(old, new):
    if new["stall_rate"] > old["stall_rate"]:
        return False
    if new["pre_final_boss_rate"] != old["pre_final_boss_rate"]:
        return new["pre_final_boss_rate"] > old["pre_final_boss_rate"]
    return (new["deathless_pre_final_boss_rate"] >= old["deathless_pre_final_boss_rate"]
            and new["mean_stages_reached"] >= old["mean_stages_reached"]
            and new["mean_lives_lost"] <= old["mean_lives_lost"])


def tune(config, output, *, iterations, episodes, screen, seed, guard):
    if not 1 <= screen <= episodes <= 100 or iterations < 0:
        raise ValueError("Require 1 <= screen <= episodes <= 100 and iterations >= 0")
    output.mkdir(parents=True, exist_ok=True)
    best, log = output / "best_rule_params.json", output / "history.jsonl"
    seeds = list(range(EVALUATION_SEED, EVALUATION_SEED + episodes))
    contract = {"engine": config["engine"], "seeds": seeds, "rewards": config["rewards"],
                "action_repeat": config["environment"]["action_repeat"], "gamma": config["gamma"]}
    history = deque(maxlen=200)

    def run(params, subset):
        reports = evaluate_reports(None, config, subset, guard=guard, parallel=True, rule_params=params)
        return dict(zip(subset, reports, strict=True))

    def aggregate(rows, subset):
        return _aggregate_reports([rows[s] for s in subset], subset)

    def record(status, params, metrics, criterion=None, detail=""):
        row = {"iteration": iteration, "status": status, "criterion": criterion,
               "params": params.to_dict(), "sigma": sigma, "failures": failures,
               "champion_iteration": champion_iteration, "screen": screen, "seed": seed,
               **{k: metrics[k] for k in ("seeds", "pre_final_boss_rate", "stall_rate",
                                         "deathless_pre_final_boss_rate", "mean_lives_lost",
                                         "mean_stages_reached", "item_pickup_rate", "mean_goal_seconds",
                                         "mean_kill_latency_seconds", "damage_per_shot", "damage_per_second",
                                         "graveyard_damage_per_second", "graveyard_kill_latency",
                                         "target_switch_rate", "trap_deaths_by_cause")}}
        if status in ("baseline", "promoted"):
            _replace(best, [{**contract, **row, "metrics": metrics, "seed_reports": [rows[s] for s in seeds]}])
        history.append(row)
        _replace(log, history)
        print(f"[Tune {status}] iteration={iteration} clear={metrics['pre_final_boss_rate']:.1%} "
              f"lives_lost={metrics['mean_lives_lost']:.2f} sigma={sigma:.4f}{detail}", flush=True)

    if best.exists():
        saved = json.loads(best.read_text(encoding="utf-8"))
        if any(saved[key] != value for key, value in contract.items()):
            raise ValueError("Rule tuning context changed. Select another --output directory.")
        champion = RuleParams.from_dict(saved["params"])
        rows = dict(zip(seeds, saved["seed_reports"], strict=True))
        metrics = aggregate(rows, seeds)  # Rebuild integer keys for paired completion times.
        champion_iteration = saved["iteration"]
        if log.exists():
            with log.open(encoding="utf-8") as stream:
                history.extend(json.loads(line) for line in stream)
        last = history[-1] if history and history[-1]["champion_iteration"] == champion_iteration else saved
        iteration, sigma, failures = last["iteration"], last["sigma"], last["failures"]
        print(f"[Tune resumed] iteration={iteration} champion={champion_iteration}", flush=True)
    else:
        iteration = champion_iteration = failures = 0
        sigma = .15
        champion = RuleParams()
        rows = run(champion, seeds)
        metrics = aggregate(rows, seeds)
        record("baseline", champion, metrics)

    for iteration in range(iteration + 1, iteration + iterations + 1):
        candidate = mutate(champion, sigma, random.Random(f"{seed}:{iteration}"))
        subset = sorted(seeds, key=lambda s: (rows[s]["pre_final_boss"], -rows[s]["life_lost"]))[:screen]
        trial = run(candidate, subset)
        result = aggregate(trial, subset)
        criterion = None
        status = "rejected_screen"
        if passes_screen(aggregate(rows, subset), result):
            remaining = [s for s in seeds if s not in trial]
            if remaining:
                trial.update(run(candidate, remaining))
            result = aggregate(trial, seeds)
            criterion = promotion_reason(metrics, result)
            status = "promoted" if criterion else "rejected_full"
        detail = ""
        if criterion:
            detail = (f" criterion={criterion} previous_clear={metrics['pre_final_boss_rate']:.1%}"
                      f" previous_lives_lost={metrics['mean_lives_lost']:.2f}"
                      f" deaths.by_stage={Counter(result['deaths']['by_stage']).most_common(3)}")
            champion, rows, metrics = candidate, trial, result
            champion_iteration, failures, sigma = iteration, 0, min(.25, sigma * 1.1)
        else:
            failures += 1
            if failures == 5:
                failures, sigma = 0, max(.05, sigma * .75)
        record(status, candidate, result, criterion, detail)
    return champion


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="stage1_clear")
    parser.add_argument("--output", type=Path, default=Path("build/rl/rule_tuning"))
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--screen", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    try:
        config, _ = load_config(args.config)
        guard = MemoryGuard(config)
        guard.check(force=True)
        engine = probe_engines(config)[0]
        config["engine"] = {key: engine[key] for key in ("game_version", "game_sha256")}
        tune(config, (PROJECT / args.output).resolve(), iterations=args.iterations, episodes=args.episodes,
             screen=args.screen, seed=args.seed, guard=guard)
    except KeyboardInterrupt:
        print("[Tune stopped] Interrupted. Keeping the last committed champion.", file=sys.stderr)
        return 0
    except (MemoryError, OSError, ValueError, KeyError, RuntimeError) as error:
        print(f"[Tune stopped] {type(error).__name__}: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
