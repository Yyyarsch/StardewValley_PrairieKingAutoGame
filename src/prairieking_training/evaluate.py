"""Evaluation against the original game adapter, never a synthetic environment."""

import argparse
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from threading import Event, Lock
from contextlib import redirect_stderr, redirect_stdout
import json
import os
from pathlib import Path
import re
import sys
from tempfile import NamedTemporaryFile


EVALUATION_SEED = 2000000
DEFAULT_EPISODES = 10
CONFIRMATION_SEEDS = tuple(range(EVALUATION_SEED + 100, EVALUATION_SEED + 120))
SCREEN_SEEDS = list(range(EVALUATION_SEED, EVALUATION_SEED + DEFAULT_EPISODES))
RELEASE_SEEDS = list(range(2003000, 2003100))
POLISH_THRESHOLD = .90
SURVIVAL_LOCKS = ("pre_final_boss_rate", "deathless_pre_final_boss_rate", "mean_lives_lost")
CURRICULUM_REFERENCES = {
    "curriculum_stage2_deathless": ("curriculum_stage1_clear_v2", SURVIVAL_LOCKS),
    "curriculum_stage3_polish": ("curriculum_stage2_deathless", SURVIVAL_LOCKS),
}


def survival_regressions(reference, candidate, keys=SURVIVAL_LOCKS):
    return [key for key in keys if (candidate[key] > reference[key] if key == "mean_lives_lost"
                                    else candidate[key] < reference[key])]


def _seeds(episodes, seed, seeds):
    if seeds is None:
        if type(episodes) is not int or not 1 <= episodes <= 100 or type(seed) is not int:
            raise ValueError("Invalid original evaluation episode count or seed")
        seeds = list(range(seed, seed + episodes))
    if (not isinstance(seeds, list) or not 1 <= len(seeds) <= 100
            or any(type(n) is not int or n < 0 for n in seeds) or len(set(seeds)) != len(seeds)):
        raise ValueError("Expected 1..100 distinct nonnegative integer seeds")
    return seeds


def evaluate(model, config, episodes=DEFAULT_EPISODES, seed=EVALUATION_SEED, guard=None, *,
             normalizer=None, seeds=None, parallel=False, rule_params=None, outcomes=None, progress=None):
    seed_list = _seeds(episodes, seed, seeds)
    reports = evaluate_reports(model, config, seed_list, guard=guard, normalizer=normalizer,
                               parallel=parallel, rule_params=rule_params, progress=progress)
    if outcomes is not None:
        outcomes.extend({"terminal_reason": report["terminal_reason"], "life_lost": report["life_lost"],
                         "pre_final_boss": bool(report["pre_final_boss"]),
                         "first_loss": (report.get("deaths") or {}).get("first")} for report in reports)
    return _aggregate_reports(reports, seed_list)


def evaluate_reports(model, config, seeds, *, guard=None, normalizer=None, parallel=False,
                     rule_params=None, progress=None):
    """One connection per worker. Completion order never changes the seed/report pairing."""
    from prairieking_training.env import EVENT_KEYS, NavigationStalled, OriginalGameEnv

    seed_list = _seeds(None, None, seeds)
    if model is not None and (normalizer is None or normalizer.training or normalizer.norm_reward):
        raise ValueError("PPO evaluation requires frozen checkpoint normalization and raw rewards")
    ports = config["environment"]["ports"]
    if not 1 <= len(ports) <= 4 or len(set(ports)) != len(ports):
        raise ValueError("Expected distinct original game ports")
    workers = min(len(ports), len(seed_list)) if parallel else 1
    reports = [None] * len(seed_list)
    lock, stopped = Lock(), Event()
    log_stream = sys.stderr if progress is None else progress

    def check():
        if stopped.is_set():
            raise InterruptedError("Evaluation cancelled")
        if guard is not None:
            with lock:
                guard.check()

    def run(worker):
        env = OriginalGameEnv(config["environment"], config["rewards"], index=worker, rule_params=rule_params,
                              check_resources=check, gamma=config["gamma"],
                              baseline=model is None, **({"schema": 8} if config.get("schema") == 8 else {}))
        try:
            if any(env.connection.hello.get(key) != value for key, value in config["engine"].items()):
                raise ValueError("Evaluation must use the original game version recorded in the checkpoints")
            for index in range(worker, len(seed_list), workers):
                check()
                current = seed_list[index]
                print(f"[RL evaluate] episode={index + 1}/{len(seed_list)}; seed={current}", file=log_stream, flush=True)
                try:
                    observation, _ = env.reset(seed=current)
                    while True:
                        tactic = None
                        if model is not None:
                            with lock:
                                prediction = model.predict(normalizer.normalize_obs(observation), deterministic=True)[0]
                                tactic = prediction if config.get("schema") == 8 else int(prediction.item())
                        observation, _, terminated, truncated, info = env.step(tactic)
                        if truncated:
                            raise RuntimeError("Cannot compare an incomplete original game")
                        if terminated:
                            episode = info["episode"]
                            if episode["terminal_reason"] not in ("game_over", "before_final_boss_defeat") or episode["victory"]:
                                raise RuntimeError("Evaluation reached an unexpected original-game terminal outcome")
                            if episode["terminal_reason"] == "game_over":
                                last = (episode.get("deaths") or {}).get("last") or "unknown"
                                print(f"[RL evaluate] seed={current} failed: {last}", file=log_stream, flush=True)
                            reports[index] = episode
                            break
                except NavigationStalled as error:
                    detail = str(error)
                    events = getattr(env, "episode_events", {})
                    reward_terms = getattr(env, "episode_reward_terms", {})
                    levels = getattr(env, "levels", ())
                    episode = {key: events.get(key, 0) for key in EVENT_KEYS}
                    deaths = getattr(env, "episode_deaths", None)
                    if isinstance(deaths, dict):
                        episode["deaths"] = deaths.copy()
                    stats = getattr(env, "combat_stats", None)
                    if isinstance(stats, dict):
                        episode["combat_stats"] = dict(stats)
                    episode.update(victory=0, pre_final_boss=0, stalled=1, stall_detail=detail,
                                   terminal_reason="navigation_stalled", time_limit=0,
                                   r=sum(reward_terms.values()), levels=sorted(levels))
                    reports[index] = episode
                    print(f"[RL evaluate] seed={current} stalled: {detail}", file=log_stream, flush=True)
        finally:
            env.close()

    if workers == 1:
        run(0)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            try:
                pending = [pool.submit(run, i) for i in range(workers)]
                while pending:
                    # Periodically return control to Python for Ctrl+C on Windows.
                    done, pending = wait(pending, timeout=.25, return_when=FIRST_COMPLETED)
                    for future in done:
                        future.result()
            finally:
                stopped.set()
    return reports


def _combat_metrics(reports):
    # Older champions have no shot receipts. Never treat missing data as zero.
    stats = Counter()
    complete = all("combat_stats" in r for r in reports)
    if complete:
        for report in reports:
            stats.update(report["combat_stats"])

    def ratio(total, count):
        return stats[total] / stats[count] if stats[count] else None

    def total_if_recorded(key):
        return stats[key] if all(key in r.get("combat_stats", {}) for r in reports) else None

    return {"damage_per_shot": ratio("damage", "shots_observed"),
            "damage_per_second": ratio("damage", "seconds"),
            "dps_aim_changes": total_if_recorded("dps_aim_changes"),
            "dps_shots_observed": total_if_recorded("dps_shots_observed"),
            "boss_route_bullet_losses": {stage: total_if_recorded("route_bullet:" + stage)
                                         for stage in ("0-4", "2-8")},
            "graveyard_damage_per_second": ratio("grave_damage", "grave_seconds"),
            "graveyard_kill_latency": ratio("grave_latency", "grave_kills"),
            "target_switch_rate": ratio("target_switches", "target_pairs"),
            "trap_deaths_by_cause": {key[5:]: n for key, n in stats.items()
                                     if key.startswith("trap:")} if complete else None}


def _aggregate_reports(reports, seed_list):
    from prairieking_training.env import DEATH_CATEGORIES
    from prairieking_training.train import episode_progress

    episodes = len(seed_list)
    if not episodes or len(reports) != episodes:
        raise ValueError("Expected one report per seed")
    stalled_seeds = [{"seed": seed, "detail": r["stall_detail"]}
                     for seed, r in zip(seed_list, reports) if r.get("stalled")]
    totals = {key: Counter() for key in ("by_stage", "by_cause", "flags")}
    first_loss_stages = Counter()
    categories = Counter(dict.fromkeys(DEATH_CATEGORIES, 0))
    first_categories = categories.copy()
    failed_seeds = {}
    for index, report in enumerate(reports):
        deaths = report.get("deaths") or {}
        categories.update(deaths.get("by_category", {}))
        if deaths.get("first"):
            first_loss_stages[deaths["first"]["stage"]] += 1
            if category := deaths["first"].get("category"):
                first_categories[category] += 1
        for key, counts in totals.items():
            counts.update(deaths.get(key, {}))
        if not report["pre_final_boss"] and not report.get("stalled") and deaths.get("last"):
            failed_seeds[str(seed_list[index])] = deaths["last"]
    breakdown = {key: dict(counts.most_common()) for key, counts in totals.items()}
    # Never turn missing telemetry from older episodes into zero deaths.
    if sum(categories.values()) == sum(r["life_lost"] for r in reports):
        breakdown["by_category"] = dict(categories)
    if sum(first_categories.values()) == sum(r["life_lost"] > 0 for r in reports):
        breakdown["first_loss_by_category"] = dict(first_categories)
    if first_loss_stages or not any(r["life_lost"] for r in reports):
        breakdown["first_loss_by_stage"] = dict(first_loss_stages.most_common())
    wins = [r for r in reports if r["victory"] > 0]
    goals = [r for r in reports if r["pre_final_boss"] > 0]
    kills = sum(r["kills"] for r in reports)
    picked = sum(r["items_picked"] for r in reports)
    drops = picked + sum(r["missed_items"] for r in reports)
    return {"origin": "stardew-original", "episodes": episodes, "seed_start": seed_list[0], "seeds": seed_list,
        "deaths": {**breakdown, "failed_seeds": failed_seeds}, **_combat_metrics(reports),
        "goal": "stop before final boss lethal hit; not a recorded game victory",
        "pre_final_boss_rate": len(goals) / episodes,
        "mean_stages_reached": sum(episode_progress(r)["reached_stages"] if r["levels"] else 0
                                   for r in reports) / episodes,
        "stall_rate": len(stalled_seeds) / episodes, "stalled_seeds": stalled_seeds,
        "deathless_pre_final_boss_rate": sum(r["life_lost"] == 0 for r in goals) / episodes,
        "mean_goal_seconds": sum(r["seconds"] for r in goals) / len(goals) if goals else None,
        "goal_seconds_by_seed": {seed_list[i]: r["seconds"] for i, r in enumerate(reports) if r["pre_final_boss"] > 0},
        "win_rate": len(wins) / episodes,
        "deathless_win_rate": sum(r["life_lost"] == 0 for r in wins) / episodes,
        "mean_lives_lost": sum(r["life_lost"] for r in reports) / episodes,
        "mean_win_seconds": sum(r["seconds"] for r in wins) / len(wins) if wins else None,
        "mean_return": sum(r["r"] for r in reports) / episodes,
        "mean_coin_value": sum(r["coin_value"] for r in reports) / episodes,
        "mean_items_picked": picked / episodes,
        "item_pickup_rate": picked / drops if drops else None,
        "mean_items_used": sum(r["items_used"] for r in reports) / episodes,
        "mean_kills": kills / episodes,
        "mean_kill_latency_seconds": sum(r["kill_latency_sum"] for r in reports) / kills if kills else None,
        "timeout_rate": sum(r["time_limit"] for r in reports) / episodes}


def compare_reports(previous, current):
    comparison = {"stall_rate_delta": current.get("stall_rate", 0.0) - previous.get("stall_rate", 0.0)}
    for metric in ("deathless_pre_final_boss_rate", "pre_final_boss_rate", "mean_stages_reached",
                   "mean_lives_lost", "mean_return", "item_pickup_rate"):
        old, new = previous[metric], current[metric]
        comparison[metric + "_delta"] = None if old is None or new is None else new - old
    old_times, new_times = previous["goal_seconds_by_seed"], current["goal_seconds_by_seed"]
    matched = sorted(old_times.keys() & new_times.keys())
    comparison["successful_seed_pairs"] = len(matched)
    comparison["paired_goal_seconds_delta"] = (
        sum(new_times[seed] - old_times[seed] for seed in matched) / len(matched) if matched else None)
    return comparison


def holdout_checks(optimized, baseline, document):
    """Compare paired results separately from promotion and absolute survival targets."""
    seeds = _seeds(None, None, optimized["seeds"])
    selected = (document.get("evaluation") or {}).get("metrics", {}).get("seeds", [])
    selection_seeds = set(range(EVALUATION_SEED, EVALUATION_SEED + DEFAULT_EPISODES)).union(selected, CONFIRMATION_SEEDS)
    phase = (document.get("evaluation") or {}).get("phase", "clear")
    return {
        "phase_floor": phase_eligible(optimized, phase),
        "paired_seeds": baseline["seeds"] == seeds and optimized["episodes"] == baseline["episodes"] == len(seeds),
        "at_least_20_seeds": len(seeds) >= 20,
        "outside_selection_seeds": selection_seeds.isdisjoint(seeds),
        "goal_rate_at_least_90": optimized["pre_final_boss_rate"] >= .9,
        "goal_rate_preserved": optimized["pre_final_boss_rate"] >= baseline["pre_final_boss_rate"],
        "deathless_rate_preserved": (optimized["deathless_pre_final_boss_rate"]
                                     >= baseline["deathless_pre_final_boss_rate"]),
        "fewer_lives_lost": optimized["mean_lives_lost"] < baseline["mean_lives_lost"],
        "no_stalls": optimized["stall_rate"] == 0,
    }


def _holdout(optimized, baseline, document, model_rows, rule_rows):
    checks = holdout_checks(optimized, baseline, document)
    full_clear = (checks["paired_seeds"] and checks["at_least_20_seeds"] and checks["outside_selection_seeds"]
                  and checks["no_stalls"] and optimized["pre_final_boss_rate"] == 1)
    deathless = optimized["deathless_pre_final_boss_rate"]
    return {"passed": all(checks.values()), "checks": checks, "checkpoint_sha256": document["sha256"],
            "steps": document["num_timesteps"], "target_90_met": full_clear and deathless >= .9,
            "target_100_met": full_clear and deathless == 1,
            "comparison_to_baseline": compare_reports(baseline, optimized),
            "pairs": [{"seed": seed, "optimized": model, "baseline": rule,
                       "life_lost_delta": model["life_lost"] - rule["life_lost"]}
                      for seed, model, rule in zip(optimized["seeds"], model_rows, rule_rows, strict=True)]}


def phase_eligible(metrics, phase):
    if metrics["stall_rate"]:
        return False
    if phase == "clear":
        return True
    if phase not in ("deathless", "polish"):
        raise ValueError("Unknown residual curriculum phase")
    return (metrics["pre_final_boss_rate"] == 1 and
            (phase == "deathless" or metrics["deathless_pre_final_boss_rate"] >= POLISH_THRESHOLD))


def verified_phase(screen, confirmation):
    if screen["seeds"] != SCREEN_SEEDS or confirmation["seeds"] != list(CONFIRMATION_SEEDS):
        raise ValueError("Unexpected residual screen or confirmation seeds")
    return confirmed_phase(screen, confirmation)


def confirmed_phase(screen, confirmation):
    for phase in ("polish", "deathless"):
        if all(phase_eligible(m, phase) for m in (screen, confirmation)):
            return phase
    return "clear"


def residual_promotion(reference, candidate, phase="clear"):
    if not phase_eligible(candidate, phase) or survival_regressions(reference, candidate):
        return None
    for key in SURVIVAL_LOCKS:
        if candidate[key] != reference[key]:
            return key
    if phase != "polish":
        return None
    if candidate["mean_stages_reached"] < reference["mean_stages_reached"]:
        return None
    change = compare_reports(reference, candidate)
    seconds = change["paired_goal_seconds_delta"]
    if seconds is not None and round(seconds, 6):
        return "paired_goal_seconds" if seconds < 0 else None
    for key in ("item_pickup_rate", "damage_per_shot"):
        a, b = reference.get(key), candidate.get(key)
        if a is not None and b is not None and a != b:
            return key if b > a else None
    return None


def promotion_reason(reference, candidate, *, locked_metrics=(), survival_only=False):
    if survival_regressions(reference, candidate, set(SURVIVAL_LOCKS).union(locked_metrics)):
        return None
    stall_rate = candidate.get("stall_rate", 0.0)
    if survival_only and stall_rate:
        return None
    reference_stall = reference.get("stall_rate", 0.0)
    if stall_rate > 0 and stall_rate >= reference_stall:
        return None
    change = compare_reports(reference, candidate)
    if change["stall_rate_delta"] < 0 and change["mean_stages_reached_delta"] < 0:
        return None

    # Clear rate is the top criterion, zero-death clear rate second.
    goal_rate = change["pre_final_boss_rate_delta"]
    if goal_rate > 0:
        return "pre_final_boss_rate"

    deathless = change["deathless_pre_final_boss_rate_delta"]
    if deathless > 0:
        return "deathless_pre_final_boss_rate"

    if survival_only:
        return "mean_lives_lost" if change["mean_lives_lost_delta"] < 0 else None

    progress = change["mean_stages_reached_delta"]
    if progress < 0:
        return None

    lives = change["mean_lives_lost_delta"]
    if progress > 0:
        return "mean_stages_reached"
    if lives < 0:
        return "mean_lives_lost"

    seconds = change["paired_goal_seconds_delta"]
    if seconds is not None and round(seconds, 6):
        return "paired_goal_seconds" if seconds < 0 else None
    pickup = change["item_pickup_rate_delta"]
    return "item_pickup_rate" if pickup is not None and pickup > 0 else None


def _check_path(path):
    if not path.parent.is_dir() or (path.exists() and not path.is_file()):
        raise ValueError(f"Invalid report destination: {path}")
    for part in (path.absolute(), *path.absolute().parents):
        if part.is_symlink() or (hasattr(part, "is_junction") and part.is_junction()):
            raise ValueError(f"Refusing linked report destination: {part}")


def _report_text(data):
    # JSON escapes embedded newlines. Fold short fields, keeping each trace sample on its own line.
    encoded = json.dumps(data, ensure_ascii=False, allow_nan=False, indent=0, separators=(",", ":"))
    rows = []
    for token in encoded.split("\n"):
        if (not rows or token.startswith(('"-', '"seed":', '"first_loss":', '"trace":', '"by_category":'))
                or rows[-1].startswith('"-') or len(rows[-1]) + len(token) > 88):
            rows.append(token)
        else:
            rows[-1] += token
    return "\n".join(rows) + "\n"


def write_json(path, data):
    """Replace only after a complete, finite JSON document has been closed."""
    _check_path(path)
    pending = None
    try:
        with NamedTemporaryFile("w", encoding="utf-8", newline="\n", dir=path.parent,
                                suffix=".pending.json", delete=False) as stream:
            pending = Path(stream.name)
            stream.write(_report_text(data))
        pending.replace(path)
    finally:
        if pending is not None:
            pending.unlink(missing_ok=True)


def _summary(report):
    entries = report.get("checkpoints")
    if entries:
        winner = report.get("promotion", {}).get("candidate")
        entry = next((e for e in entries if e["checkpoint"] == winner), entries[-1])
        metrics = entry["metrics"]
        label = f"checkpoint={entry['steps']}"
        delta = entry.get("comparison_to_reference") or entry.get("comparison_to_previous")
    elif "holdout" in report:
        metrics, label = report["optimized"], "PPO"
        delta = report["holdout"]["comparison_to_baseline"]
    else:
        metrics, label = (report["baseline"], "rules") if "pairs" in report else (report, "PPO")
        delta = report.get("comparison_to_previous")

    def survival(m):
        return (f"goal={m['pre_final_boss_rate']:.1%} deathless={m['deathless_pre_final_boss_rate']:.1%} "
                f"lost={m['mean_lives_lost']:.2f} stalled={m['stall_rate']:.1%}")

    print(f"[RL evaluate] {label} episodes={metrics['episodes']}")
    print(survival(metrics))
    for key in ("by_category", "first_loss_by_category"):
        counts = metrics["deaths"].get(key, {})
        print(key, " ".join(f"{k}={v}" for k, v in counts.items()) or "unavailable")
    if "holdout" in report:
        print(f"rules {survival(report['baseline'])} passed={report['holdout']['passed']}")
    if delta:
        print(f"delta goal={delta['pre_final_boss_rate_delta']:+.1%} "
              f"deathless={delta['deathless_pre_final_boss_rate_delta']:+.1%} lost={delta['mean_lives_lost_delta']:+.2f}")
    if "promotion" in report:
        print(f"promotion={report['promotion']['status']}")
    print("saved=eval_latest.json", flush=True)


def main(argv=None):
    from prairieking_training import train

    parser, args, seeds = _parse_args(argv)
    latest = train.PROJECT / "eval_latest.json"
    if not args.stdout_json:
        _check_path(latest)
    with open(os.devnull, "w") as sink, redirect_stdout(sink):
        result = _run_evaluation(parser, args, seeds)
    if args.output is not None and (args.stdout_json or args.output.absolute() != latest):
        write_json(args.output, result)
    if args.stdout_json:
        # The parent validates the champion and seeds before publishing the report.
        print(json.dumps(result, allow_nan=False), flush=True)
    else:
        write_json(latest, result)
        _summary(result)
    return 0


def _parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", type=Path, nargs="+", metavar="MODEL",
                        help="Model archives in training order for same-seed comparison")
    parser.add_argument("--episodes", type=int, default=DEFAULT_EPISODES)
    parser.add_argument("--parallel", action="store_true")
    parser.add_argument("--seeds", help="Comma-separated unique evaluation seeds (overrides --episodes)")
    parser.add_argument("--compare-baseline", action="store_true", help="Replay the same seeds with balanced rules")
    parser.add_argument("--rules-against", type=Path, metavar="HOLDOUT",
                        help="Only replay the rules on a paired report's seeds using its checkpoint config")
    parser.add_argument("--output", type=Path, help="Atomically replace an additional eval_*.json report")
    parser.add_argument("--stdout-json", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--promote", action="store_true",
                        help="Publish only a candidate that improves on the selected model or balanced rules")
    parser.add_argument("--survival-only", action="store_true",
                        help="Require a survival improvement and recheck the winner on 20 additional seeds")
    parser.add_argument("--port", type=int, help="Override the local/SSH-forwarded original adapter port")
    parser.add_argument("--min-available-mb", type=int, help="Override the host available memory guard floor (256..8192)")
    args = parser.parse_args(argv)
    if args.min_available_mb is not None and not 256 <= args.min_available_mb <= 8192:
        parser.error("--min-available-mb must be between 256 and 8192")
    if args.rules_against and (len(args.models) != 1 or args.promote or args.compare_baseline or args.seeds is not None
                               or args.episodes != DEFAULT_EPISODES):
        parser.error("--rules-against requires one checkpoint and uses the report's seeds without promotion")
    if args.survival_only and not args.promote:
        parser.error("--survival-only requires --promote")
    try:
        if args.output is not None:
            if not re.fullmatch(r"eval_[\w.-]+\.json", args.output.name):
                parser.error("--output requires an eval_*.json filename")
            _check_path(args.output)
        seeds = _seeds(args.episodes, EVALUATION_SEED,
                       None if args.seeds is None else [int(n) for n in args.seeds.split(",")])
    except ValueError as error:
        parser.error(str(error))
    if args.survival_only and not set(seeds).isdisjoint(CONFIRMATION_SEEDS):
        parser.error("Selection and confirmation seeds must be distinct")
    return parser, args, seeds


def _run_evaluation(parser, args, seeds):
    options = {"seeds": seeds, "parallel": args.parallel}
    import torch
    from prairieking import SURVIVAL_SELECTION
    from prairieking_training.train import (PROJECT, load_verified_model, matching_pair, read_bundle,
                                           resolve_selected_model, save_model)
    from prairieking_training.memory import MemoryGuard
    from prairieking_training.normalization import make_normalizer, read_stats
    documents = [read_bundle(path) for path in args.models]
    contract = documents[0]["training_contract"]
    if any(doc["training_contract"] != contract for doc in documents[1:]):
        parser.error("Compare checkpoints with the same rules, rewards and original game contract")
    saved_config = documents[0]["config"]
    residual = saved_config.get("schema") == 8
    config = saved_config
    if residual and args.promote:
        if seeds != SCREEN_SEEDS:
            parser.error("Residual selection requires the ten designated selection seeds")
        args.survival_only = True
    if args.port is not None:
        config = {**config, "environment": {**config["environment"], "ports": [args.port]}}
    if args.min_available_mb is not None:
        config = {**config, "min_available_mb": args.min_available_mb}
    output = selected = selected_document = selected_sha256 = None
    previous_output = previous_champion = previous_document = None
    locked_metrics = ()
    if args.promote:
        output = (PROJECT / saved_config["output"]).resolve()
        if not output.is_relative_to((PROJECT / "build/rl").resolve()):
            parser.error("Promotion output must stay under this project's build/rl")
        if any(document["num_timesteps"] <= 0 or document["ppo_updates"] <= 0 for document in documents):
            parser.error("Only checkpoints with completed PPO updates can be promoted")
        selected = resolve_selected_model(output)
        if selected is not None:
            selected_document = read_bundle(selected, saved_config)
            selected_sha256 = selected_document["sha256"]
        if output.name in CURRICULUM_REFERENCES:
            previous_stage, locked_metrics = CURRICULUM_REFERENCES[output.name]
            previous_output = PROJECT / "build/rl" / previous_stage
            previous_champion = resolve_selected_model(previous_output)
            if previous_champion is None:
                parser.error(f"Promote a champion in {previous_stage} before promoting {output.name}")
            previous_document = read_bundle(previous_champion)
            if previous_document["config"]["engine"] != saved_config["engine"]:
                parser.error("Curriculum champions must use the same original game version and hash")
    torch.set_num_threads(config["torch_threads"])
    guard = MemoryGuard(config)
    guard.check(force=True)

    paired = args.compare_baseline and not args.promote and len(args.models) == 1
    model_rows = [] if len(args.models) == 1 and not args.promote else None
    rule_rows = [] if paired else None

    def replay(*positional, **kwargs):
        # Keep concise per-episode progress visible while silencing per-command shop/navigation chatter.
        progress = sys.stderr
        with open(os.devnull, "w") as sink, redirect_stderr(sink):
            return evaluate(*positional, progress=progress, **kwargs)

    def evaluate_checkpoint(path, document, *, batch=seeds):
        stats = read_stats(path, document)
        normalizer = make_normalizer(None, document["config"]["gamma"], stats, training=False)
        model = load_verified_model(path, document)
        # Preserve the predecessor's aim capability when comparing across curricula.
        own_config = {**config, "rewards": document["config"]["rewards"]}
        return replay(model, own_config, len(batch), guard=guard, normalizer=normalizer, outcomes=model_rows,
                        seeds=batch, parallel=args.parallel)

    if args.rules_against:
        prior = json.loads(args.rules_against.read_text(encoding="utf-8-sig"))
        if prior["holdout"]["checkpoint_sha256"] != documents[0]["sha256"]:
            parser.error("Holdout belongs to a different checkpoint")
        old = prior["baseline"]
        seeds = _seeds(None, None, old["seeds"])
        pairs = prior["holdout"]["pairs"]
        if seeds != [p["seed"] for p in pairs] or old["episodes"] != len(seeds):
            parser.error("Holdout baseline and paired seeds disagree")
        old["goal_seconds_by_seed"] = {int(k): v for k, v in old["goal_seconds_by_seed"].items()}
        rows = []
        current = replay(None, config, guard=guard, seeds=seeds, parallel=args.parallel, outcomes=rows)
        result = {"baseline": current, "comparison_to_previous": compare_reports(old, current),
                  "pairs": [{"seed": p["seed"], "current": row,
                             "life_lost_delta": row["life_lost"] - p["baseline"]["life_lost"]}
                            for p, row in zip(pairs, rows, strict=True)]}
    else:
        results = []
        for path, document in zip(args.models, documents):
            metrics = evaluate_checkpoint(path, document)
            entry = {"checkpoint": str(path), "steps": document["num_timesteps"], "metrics": metrics}
            if results:
                entry["comparison_to_previous"] = compare_reports(results[-1]["metrics"], metrics)
            results.append(entry)
        result = {"checkpoints": results} if len(results) > 1 or args.promote else results[0]["metrics"]
        if model_rows is not None and not paired:
            result["episodes_by_seed"] = dict(zip(seeds, model_rows, strict=True))
    if args.compare_baseline or (args.promote and selected is None and previous_champion is None):
        if paired:
            result = {"optimized": result}
        result["baseline"] = replay(None, config, len(seeds), guard=guard, outcomes=rule_rows, **options)
        if paired:
            summary = _holdout(result["optimized"], result["baseline"], documents[0], model_rows, rule_rows)
            result["holdout"] = summary
    if args.promote:
        stage_metrics = None
        if previous_champion is not None:
            stage_metrics = evaluate_checkpoint(previous_champion, previous_document)
            result["curriculum_reference"] = {"checkpoint": str(previous_champion), "metrics": stage_metrics,
                                              "locked_metrics": locked_metrics}
        if selected is not None:
            reference = evaluate_checkpoint(selected, selected_document)
        else:
            reference = stage_metrics if stage_metrics is not None else result["baseline"]
        reference_path = selected or previous_champion
        result["reference"] = {"checkpoint": str(reference_path) if reference_path else "balanced_rules",
                               "metrics": reference}
        incumbent_report = (selected_document or {}).get("evaluation") or {}
        phase = incumbent_report.get("phase", "clear")
        winner = None
        winning_reason = None
        def improvement(control, candidate):
            if residual:
                return residual_promotion(control, candidate, phase)
            return promotion_reason(control, candidate, locked_metrics=locked_metrics, survival_only=args.survival_only)

        for index, entry in enumerate(results):
            metrics = entry["metrics"]
            entry["comparison_to_reference"] = compare_reports(reference, metrics)
            if stage_metrics is not None:
                entry["curriculum_regressions"] = survival_regressions(stage_metrics, metrics, locked_metrics)
                if entry["curriculum_regressions"]:
                    continue
            if residual and incumbent_report.get("confirmation") and survival_regressions(
                    incumbent_report["metrics"], metrics):
                continue
            reason = improvement(reference, metrics)
            # A tied full screen can still improve the second batch and unlock a phase.
            if (residual and phase != "polish" and not reason and metrics["pre_final_boss_rate"] == 1
                    and phase_eligible(metrics, phase) and not survival_regressions(reference, metrics)):
                reason = "confirmation_only"
            if reason and (winner is None or improvement(results[winner]["metrics"], metrics)):
                winner = index
                winning_reason = reason
        if args.survival_only and winner is not None:
            screened = results[winner]["checkpoint"]
            batch = list(CONFIRMATION_SEEDS)
            candidate = evaluate_checkpoint(args.models[winner], documents[winner], batch=batch)
            controls = {}
            if selected is not None:
                controls["champion"] = evaluate_checkpoint(selected, selected_document, batch=batch)
            if previous_champion is not None:
                controls["previous_stage"] = evaluate_checkpoint(previous_champion, previous_document, batch=batch)
            if not controls:
                controls["balanced_rules"] = replay(None, config, len(batch), guard=guard, seeds=batch,
                                                       parallel=args.parallel)
            regressions = {name: survival_regressions(control, candidate) for name, control in controls.items()}
            passed = candidate["stall_rate"] == 0 and not any(regressions.values())
            if residual:
                if incumbent_report.get("confirmation"):
                    regressions["recorded_champion"] = survival_regressions(incumbent_report["confirmation"], candidate)
                control = next(iter(controls.values()))
                passed = phase_eligible(candidate, phase) and not any(regressions.values())
                if passed and winning_reason == "confirmation_only":
                    winning_reason = residual_promotion(control, candidate, phase)
                    if not winning_reason:
                        winner = None
            result["confirmation"] = {"candidate": screened, "metrics": candidate,
                                      "controls": controls, "regressions": regressions, "passed": passed}
            if not passed:
                winner = None
        if winner is None:
            result["promotion"] = {"status": "kept", "checkpoint": result["reference"]["checkpoint"]}
            if selected is not None and not residual:
                policy = output / "policy.npz"
                export_current = False
                if matching_pair(policy):
                    manifest = json.loads(policy.with_suffix(".json").read_text(encoding="utf-8"))
                    export_current = manifest.get("source_sha256") == selected_sha256
                if not export_current:
                    from prairieking_training.export import export_actor
                    incumbent = resolve_selected_model(output)
                    if incumbent is None or read_bundle(incumbent, saved_config)["sha256"] != selected_sha256:
                        raise ValueError("Selected model changed during evaluation; run the comparison again")
                    model = load_verified_model(incumbent, selected_document)
                    export_actor(model, output, selected_document, read_stats(incumbent, selected_document))
                    result["promotion"]["export_repaired"] = True
        else:
            entry = results[winner]
            if previous_champion is not None:
                predecessor = resolve_selected_model(previous_output)
                if predecessor is None or read_bundle(predecessor)["sha256"] != previous_document["sha256"]:
                    raise ValueError("Previous curriculum champion changed during evaluation; run the comparison again")
            incumbent = resolve_selected_model(output)
            incumbent_sha256 = read_bundle(incumbent, saved_config)["sha256"] if incumbent else None
            if incumbent_sha256 != selected_sha256:
                raise ValueError("Selected model changed during evaluation; run the comparison again")
            document = read_bundle(args.models[winner], saved_config)
            if document["sha256"] != documents[winner]["sha256"]:
                raise ValueError("Candidate changed during evaluation; run the comparison again")
            report = {"selection": SURVIVAL_SELECTION, "metrics": entry["metrics"],
                      "reference": reference, "comparison": entry["comparison_to_reference"],
                      "criterion": winning_reason, "candidate_sha256": document["sha256"],
                      "reference_sha256": selected_sha256 or (previous_document["sha256"] if previous_document else None)}
            if residual:
                confirmed = result["confirmation"]["metrics"]
                next_phase = verified_phase(entry["metrics"], confirmed)
                anchors = dict(incumbent_report.get("anchors", {}))
                if phase == "clear" and next_phase != "clear":
                    anchors["clear_anchor"] = document["sha256"]
                if phase != "polish" and next_phase == "polish":
                    anchors["deathless_anchor"] = document["sha256"]
                phase_start = (document["num_timesteps"] if next_phase != phase else
                               incumbent_report.get("phase_start", 0))
                report.update(phase=next_phase, phase_start=phase_start, anchors=anchors,
                              confirmation={k: confirmed[k] for k in (*SURVIVAL_LOCKS, "stall_rate", "seeds")})
            model = load_verified_model(args.models[winner], document)
            promotion_config = {**document["config"], "output": saved_config["output"]}
            save_model(model, output, "best_model", promotion_config, report=report, publish=not residual,
                       normalization=read_stats(args.models[winner], document))
            if residual:
                from prairieking_training.train import ensure_phase_anchors
                ensure_phase_anchors(output / "best_model.zip")
            result["promotion"] = {"status": "promoted", "candidate": entry["checkpoint"],
                                   "checkpoint": str(output / "best_model.zip"), "criterion": report["criterion"]}
    return result


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    raise SystemExit(main())
