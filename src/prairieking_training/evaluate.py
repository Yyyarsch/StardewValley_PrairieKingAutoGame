"""Evaluation against the original game adapter, never a synthetic environment."""

import argparse
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from threading import Event, Lock
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys


EVALUATION_SEED = 2000000
DEFAULT_EPISODES = 10
CONFIRMATION_SEEDS = tuple(range(EVALUATION_SEED + 100, EVALUATION_SEED + 120))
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
             normalizer=None, seeds=None, parallel=False, rule_params=None, outcomes=None):
    seed_list = _seeds(episodes, seed, seeds)
    reports = evaluate_reports(model, config, seed_list, guard=guard, normalizer=normalizer,
                               parallel=parallel, rule_params=rule_params)
    if outcomes is not None:
        outcomes.extend({"terminal_reason": report["terminal_reason"], "life_lost": report["life_lost"],
                         "pre_final_boss": bool(report["pre_final_boss"]),
                         "first_loss": (report.get("deaths") or {}).get("first")} for report in reports)
    return _aggregate_reports(reports, seed_list)


def evaluate_reports(model, config, seeds, *, guard=None, normalizer=None, parallel=False, rule_params=None):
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

    def check():
        if stopped.is_set():
            raise InterruptedError("Evaluation cancelled")
        if guard is not None:
            with lock:
                guard.check()

    def run(worker):
        env = OriginalGameEnv(config["environment"], config["rewards"], index=worker, rule_params=rule_params,
                              check_resources=check, gamma=config["gamma"],
                              baseline=model is None)
        try:
            if any(env.connection.hello.get(key) != value for key, value in config["engine"].items()):
                raise ValueError("Evaluation must use the original game version recorded in the checkpoints")
            for index in range(worker, len(seed_list), workers):
                check()
                current = seed_list[index]
                print(f"[RL evaluate] episode={index + 1}/{len(seed_list)}; seed={current}", file=sys.stderr, flush=True)
                try:
                    observation, _ = env.reset(seed=current)
                    while True:
                        tactic = None
                        if model is not None:
                            with lock:
                                tactic = int(model.predict(normalizer.normalize_obs(observation), deterministic=True)[0].item())
                        observation, _, terminated, truncated, info = env.step(tactic)
                        if truncated:
                            raise RuntimeError("Cannot compare an incomplete original game")
                        if terminated:
                            episode = info["episode"]
                            if episode["terminal_reason"] not in ("game_over", "before_final_boss_defeat") or episode["victory"]:
                                raise RuntimeError("Evaluation reached an unexpected original-game terminal outcome")
                            if episode["terminal_reason"] == "game_over":
                                last = (episode.get("deaths") or {}).get("last") or "unknown"
                                print(f"[RL evaluate] seed={current} failed: {last}", file=sys.stderr, flush=True)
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
                    print(f"[RL evaluate] seed={current} stalled: {detail}", file=sys.stderr, flush=True)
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
    from prairieking_training.train import episode_progress

    episodes = len(seed_list)
    if not episodes or len(reports) != episodes:
        raise ValueError("Expected one report per seed")
    stalled_seeds = [{"seed": seed, "detail": r["stall_detail"]}
                     for seed, r in zip(seed_list, reports) if r.get("stalled")]
    totals = {key: Counter() for key in ("by_stage", "by_cause", "flags")}
    first_loss_stages = Counter()
    failed_seeds = {}
    for index, report in enumerate(reports):
        deaths = report.get("deaths") or {}
        if deaths.get("first"):
            first_loss_stages[deaths["first"]["stage"]] += 1
        for key, counts in totals.items():
            counts.update(deaths.get(key, {}))
        if not report["pre_final_boss"] and not report.get("stalled") and deaths.get("last"):
            failed_seeds[str(seed_list[index])] = deaths["last"]
    breakdown = {key: dict(counts.most_common()) for key, counts in totals.items()}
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
    return {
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


def main(argv=None):
    # Recovery, checkpoint publishing and export can also print diagnostics.
    with redirect_stdout(sys.stderr):
        result = _run_evaluation(argv)
    print(json.dumps(result, indent=2), flush=True)
    return 0


def _run_evaluation(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", type=Path, nargs="+", metavar="MODEL",
                        help="Model archives in training order for same-seed comparison")
    parser.add_argument("--episodes", type=int, default=DEFAULT_EPISODES)
    parser.add_argument("--parallel", action="store_true")
    parser.add_argument("--seeds", help="Comma-separated unique evaluation seeds (overrides --episodes)")
    parser.add_argument("--compare-baseline", action="store_true", help="Replay the same seeds with balanced rules")
    parser.add_argument("--rules-against", type=Path, metavar="HOLDOUT",
                        help="Only replay the rules on a paired report's seeds using its checkpoint config")
    parser.add_argument("--output", type=Path, help="Also save a new eval_*.json report without overwriting files")
    parser.add_argument("--promote", action="store_true",
                        help="Publish only a candidate that improves on the selected model or balanced rules")
    parser.add_argument("--survival-only", action="store_true",
                        help="Require a survival improvement and recheck the winner on 20 additional seeds")
    parser.add_argument("--port", type=int, help="Override the local/SSH-forwarded original adapter port")
    args = parser.parse_args(argv)
    if args.rules_against and (len(args.models) != 1 or args.promote or args.compare_baseline or args.seeds is not None
                               or args.episodes != DEFAULT_EPISODES):
        parser.error("--rules-against requires one checkpoint and uses the report's seeds without promotion")
    if args.survival_only and not args.promote:
        parser.error("--survival-only requires --promote")
    if args.output is not None and (not args.output.match("eval_*.json") or not args.output.parent.is_dir()
                                    or args.output.exists() or args.output.is_symlink()):
        parser.error("--output requires an unused eval_*.json filename in an existing directory")
    try:
        seeds = _seeds(args.episodes, EVALUATION_SEED,
                       None if args.seeds is None else [int(n) for n in args.seeds.split(",")])
    except ValueError as error:
        parser.error(str(error))
    if args.survival_only and not set(seeds).isdisjoint(CONFIRMATION_SEEDS):
        parser.error("Selection and confirmation seeds must be distinct")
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
    config = saved_config
    if args.port is not None:
        config = {**saved_config, "environment": {**saved_config["environment"], "ports": [args.port]}}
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
    model_rows, rule_rows = ([], []) if paired else (None, None)

    def evaluate_checkpoint(path, document, *, batch=seeds):
        print(f"[RL evaluate] checkpoint={path}; steps={document['num_timesteps']}", file=sys.stderr, flush=True)
        stats = read_stats(path, document)
        normalizer = make_normalizer(None, document["config"]["gamma"], stats, training=False)
        model = load_verified_model(path, document)
        # Preserve the predecessor's aim capability when comparing across curricula.
        own_config = {**config, "rewards": document["config"]["rewards"]}
        return evaluate(model, own_config, len(batch), guard=guard, normalizer=normalizer, outcomes=model_rows,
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
        current = evaluate(None, config, guard=guard, seeds=seeds, parallel=args.parallel, outcomes=rows)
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
    if args.compare_baseline or (args.promote and selected is None and previous_champion is None):
        print("[RL evaluate] balanced rules", file=sys.stderr, flush=True)
        if paired:
            result = {"optimized": result}
        result["baseline"] = evaluate(None, config, len(seeds), guard=guard, outcomes=rule_rows, **options)
        if paired:
            summary = _holdout(result["optimized"], result["baseline"], documents[0], model_rows, rule_rows)
            result["holdout"] = summary
            failed = [name for name, ok in summary["checks"].items() if not ok]
            print(f"[RL holdout] pairs={len(seeds)} passed={summary['passed']} failed={failed} "
                  f"target_90_met={summary['target_90_met']} target_100_met={summary['target_100_met']}",
                  file=sys.stderr, flush=True)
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
        winner = None
        winning_reason = None
        for index, entry in enumerate(results):
            metrics = entry["metrics"]
            entry["comparison_to_reference"] = compare_reports(reference, metrics)
            if stage_metrics is not None:
                entry["curriculum_regressions"] = survival_regressions(stage_metrics, metrics, locked_metrics)
                if entry["curriculum_regressions"]:
                    continue
            reason = promotion_reason(reference, metrics, locked_metrics=locked_metrics, survival_only=args.survival_only)
            if reason and (winner is None or promotion_reason(results[winner]["metrics"], metrics,
                                                               locked_metrics=locked_metrics,
                                                               survival_only=args.survival_only)):
                winner = index
                winning_reason = reason
        if args.survival_only and winner is not None:
            print("[RL evaluate] confirming survival on 20 additional seeds", file=sys.stderr, flush=True)
            batch = list(CONFIRMATION_SEEDS)
            candidate = evaluate_checkpoint(args.models[winner], documents[winner], batch=batch)
            controls = {}
            if selected is not None:
                controls["champion"] = evaluate_checkpoint(selected, selected_document, batch=batch)
            if previous_champion is not None:
                controls["previous_stage"] = evaluate_checkpoint(previous_champion, previous_document, batch=batch)
            if not controls:
                controls["balanced_rules"] = evaluate(None, config, len(batch), guard=guard, seeds=batch,
                                                       parallel=args.parallel)
            regressions = {name: survival_regressions(control, candidate) for name, control in controls.items()}
            passed = candidate["stall_rate"] == 0 and not any(regressions.values())
            result["confirmation"] = {"candidate": results[winner]["checkpoint"], "metrics": candidate,
                                      "controls": controls, "regressions": regressions, "passed": passed}
            if not passed:
                print(f"[RL evaluate] confirmation failed: stalls={candidate['stall_rate']}, "
                      f"regressions={regressions}", file=sys.stderr, flush=True)
                winner = None
        if winner is None:
            result["promotion"] = {"status": "kept", "checkpoint": result["reference"]["checkpoint"]}
            if selected is not None:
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
            model = load_verified_model(args.models[winner], document)
            promotion_config = {**document["config"], "output": saved_config["output"]}
            save_model(model, output, "best_model", promotion_config, report=report, publish=True,
                       normalization=read_stats(args.models[winner], document))
            result["promotion"] = {"status": "promoted", "candidate": entry["checkpoint"],
                                   "checkpoint": str(output / "best_model.zip"), "criterion": report["criterion"]}
    if args.output is not None:
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
        print(f"[RL evaluate] report={args.output}", file=sys.stderr, flush=True)
        if args.rules_against:
            # The per-seed one-second traces are already saved in the report.
            return {key: result[key] for key in ("baseline", "comparison_to_previous")}
    return result


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    raise SystemExit(main())
