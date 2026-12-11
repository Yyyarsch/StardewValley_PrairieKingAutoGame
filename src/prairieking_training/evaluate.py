"""Evaluation against the original game adapter, never a synthetic environment."""

import argparse
import json
from pathlib import Path
import sys


EVALUATION_SEED = 2000000
DEFAULT_EPISODES = 10


def evaluate(model, config, episodes=DEFAULT_EPISODES, seed=EVALUATION_SEED, guard=None, *, normalizer=None):
    from prairieking_training.env import EVENT_KEYS, NavigationStalled, OriginalGameEnv
    from prairieking_training.train import episode_progress
    if type(episodes) is not int or not 1 <= episodes <= 100:
        raise ValueError("Invalid original evaluation episode count")
    if model is not None and (normalizer is None or normalizer.training or normalizer.norm_reward):
        raise ValueError("PPO evaluation requires frozen checkpoint normalization and raw rewards")
    env = OriginalGameEnv(config["environment"], config["rewards"],
                          check_resources=None if guard is None else guard.check, gamma=config["gamma"],
                          baseline=model is None)
    reports = []
    stalled_seeds = []
    try:
        if any(env.connection.hello.get(key) != value for key, value in config["engine"].items()):
            raise ValueError("Evaluation must use the original game version recorded in the checkpoints")
        for index in range(episodes):
            print(f"[RL evaluate] episode={index + 1}/{episodes}; seed={seed + index}", file=sys.stderr, flush=True)
            try:
                observation, _ = env.reset(seed=seed + index)
                while True:
                    if guard is not None:
                        guard.check()
                    tactic = None if model is None else int(
                        model.predict(normalizer.normalize_obs(observation), deterministic=True)[0].item())
                    observation, _, terminated, truncated, info = env.step(tactic)
                    if truncated:
                        raise RuntimeError("Cannot compare an incomplete original game")
                    if terminated:
                        episode = info["episode"]
                        if episode["terminal_reason"] not in ("game_over", "before_final_boss_defeat") or episode["victory"]:
                            raise RuntimeError("Evaluation reached an unexpected original-game terminal outcome")
                        reports.append(episode)
                        break
            except NavigationStalled as error:
                detail = str(error)
                events = getattr(env, "episode_events", {})
                reward_terms = getattr(env, "episode_reward_terms", {})
                levels = getattr(env, "levels", ())
                episode = {key: events.get(key, 0) for key in EVENT_KEYS}
                episode.update(victory=0, pre_final_boss=0, stalled=1, stall_detail=detail,
                               terminal_reason="navigation_stalled", time_limit=0,
                               r=sum(reward_terms.values()), levels=sorted(levels))
                reports.append(episode)
                stalled_seeds.append({"seed": seed + index, "detail": detail})
                print(f"[RL evaluate] seed={seed + index} stalled: {detail}", file=sys.stderr, flush=True)
    finally:
        env.close()
    wins = [r for r in reports if r["victory"] > 0]
    goals = [r for r in reports if r["pre_final_boss"] > 0]
    kills = sum(r["kills"] for r in reports)
    picked = sum(r["items_picked"] for r in reports)
    drops = picked + sum(r["missed_items"] for r in reports)
    return {"origin": "stardew-original", "episodes": episodes, "seed_start": seed,
        "goal": "stop before final boss lethal hit; not a recorded game victory",
        "pre_final_boss_rate": len(goals) / episodes,
        "mean_stages_reached": sum(episode_progress(r)["reached_stages"] if r["levels"] else 0
                                   for r in reports) / episodes,
        "stall_rate": len(stalled_seeds) / episodes, "stalled_seeds": stalled_seeds,
        "deathless_pre_final_boss_rate": sum(r["life_lost"] == 0 for r in goals) / episodes,
        "mean_goal_seconds": sum(r["seconds"] for r in goals) / len(goals) if goals else None,
        "goal_seconds_by_seed": {seed + i: r["seconds"] for i, r in enumerate(reports) if r["pre_final_boss"] > 0},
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


def promotion_reason(reference, candidate):
    stall_rate = candidate.get("stall_rate", 0.0)
    reference_stall = reference.get("stall_rate", 0.0)
    if stall_rate > 0 and stall_rate >= reference_stall:
        return None
    change = compare_reports(reference, candidate)
    if change["stall_rate_delta"] < 0 and (
            change["pre_final_boss_rate_delta"] < 0
            or change["deathless_pre_final_boss_rate_delta"] < 0
            or change["mean_stages_reached_delta"] < 0 or change["mean_lives_lost_delta"] > 0):
        return None

    # Clear rate is the top criterion, zero-death clear rate second.
    goal_rate = change["pre_final_boss_rate_delta"]
    if goal_rate > 0:
        return "pre_final_boss_rate"
    if goal_rate < 0:
        return None

    deathless = change["deathless_pre_final_boss_rate_delta"]
    if deathless > 0:
        return "deathless_pre_final_boss_rate"
    if deathless < 0:
        return None

    progress = change["mean_stages_reached_delta"]
    if progress < 0:
        return None

    lives = change["mean_lives_lost_delta"]
    if lives > 0:
        return None
    if lives < 0:
        return "mean_lives_lost"

    if progress > 0:
        return "mean_stages_reached"

    seconds = change["paired_goal_seconds_delta"]
    if seconds is not None and round(seconds, 6):
        return "paired_goal_seconds" if seconds < 0 else None
    pickup = change["item_pickup_rate_delta"]
    return "item_pickup_rate" if pickup is not None and pickup > 0 else None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", type=Path, nargs="+", metavar="MODEL",
                        help="Model archives in training order for same-seed comparison")
    parser.add_argument("--episodes", type=int, default=DEFAULT_EPISODES)
    parser.add_argument("--compare-baseline", action="store_true", help="Replay the same seeds with balanced rules")
    parser.add_argument("--promote", action="store_true",
                        help="Publish only a candidate that improves on the selected model or balanced rules")
    parser.add_argument("--port", type=int, help="Override the local/SSH-forwarded original adapter port")
    args = parser.parse_args(argv)
    if not 1 <= args.episodes <= 100:
        parser.error("--episodes must be between 1 and 100")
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
    torch.set_num_threads(config["torch_threads"])
    guard = MemoryGuard(config)
    guard.check(force=True)

    def evaluate_checkpoint(path, document):
        print(f"[RL evaluate] checkpoint={path}; steps={document['num_timesteps']}", file=sys.stderr, flush=True)
        stats = read_stats(path, document)
        normalizer = make_normalizer(None, config["gamma"], stats, training=False)
        model = load_verified_model(path, document)
        return evaluate(model, config, args.episodes, guard=guard, normalizer=normalizer)

    results = []
    for path, document in zip(args.models, documents):
        metrics = evaluate_checkpoint(path, document)
        entry = {"checkpoint": str(path), "steps": document["num_timesteps"], "metrics": metrics}
        if results:
            entry["comparison_to_previous"] = compare_reports(results[-1]["metrics"], metrics)
        results.append(entry)
    result = {"checkpoints": results} if len(results) > 1 or args.promote else results[0]["metrics"]
    if args.compare_baseline or (args.promote and selected is None):
        print("[RL evaluate] balanced rules", file=sys.stderr, flush=True)
        if len(results) == 1 and not args.promote:
            result = {"optimized": result}
        result["baseline"] = evaluate(None, config, args.episodes, guard=guard)
    if args.promote:
        if selected is None:
            reference = result["baseline"]
        else:
            reference = evaluate_checkpoint(selected, selected_document)
        result["reference"] = {"checkpoint": str(selected) if selected else "balanced_rules", "metrics": reference}
        winner = None
        for index, entry in enumerate(results):
            metrics = entry["metrics"]
            reason = promotion_reason(reference, metrics)
            entry["comparison_to_reference"] = compare_reports(reference, metrics)
            if reason and (winner is None or promotion_reason(results[winner]["metrics"], metrics)):
                winner = index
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
            incumbent = resolve_selected_model(output)
            incumbent_sha256 = read_bundle(incumbent, saved_config)["sha256"] if incumbent else None
            if incumbent_sha256 != selected_sha256:
                raise ValueError("Selected model changed during evaluation; run the comparison again")
            document = read_bundle(args.models[winner], saved_config)
            if document["sha256"] != documents[winner]["sha256"]:
                raise ValueError("Candidate changed during evaluation; run the comparison again")
            report = {"selection": SURVIVAL_SELECTION, "metrics": entry["metrics"],
                      "reference": reference, "comparison": entry["comparison_to_reference"],
                      "criterion": promotion_reason(reference, entry["metrics"]),
                      "candidate_sha256": document["sha256"], "reference_sha256": selected_sha256}
            model = load_verified_model(args.models[winner], document)
            promotion_config = {**document["config"], "output": saved_config["output"]}
            save_model(model, output, "best_model", promotion_config, report=report, publish=True,
                       normalization=read_stats(args.models[winner], document))
            result["promotion"] = {"status": "promoted", "candidate": entry["checkpoint"],
                                   "checkpoint": str(output / "best_model.zip"), "criterion": report["criterion"]}
    print(json.dumps(result, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    raise SystemExit(main())
