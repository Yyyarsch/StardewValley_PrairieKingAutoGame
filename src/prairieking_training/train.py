"""Explicit original-game PPO training; no simulation, game launch or fake fallback."""

import argparse
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
from functools import partial
import hashlib
import importlib.metadata
from io import BytesIO
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import sys
import time
import traceback
from zipfile import ZipFile

PROJECT = Path(__file__).resolve().parents[2]
TOTAL_STAGES = 13  # The original campaign reports global whichWave values 0 through 12.
TRAIN_LOG = "train.log"
EARLY_STOP = "early_stop.json"
MAX_NAVIGATION_RETRIES = 3
RESIDUAL_REFINEMENT_LR = 2e-5
MIN_TIMESTEPS, MAX_TIMESTEPS = 10000, 10000000
ARCHIVE_RETENTION_STEPS = 500000
CHECKPOINT_SCHEMA = 4
OPERATIONAL_SETTINGS = frozenset(("total_timesteps", "save_freq", "min_available_mb", "max_tree_rss_mb"))
CONFIG_PROFILES = ("real_game", "stage1_clear", "stage2_deathless", "stage3_polish", "residual")


def prepend_worker_pythonpath():
    source = str(PROJECT / "src")
    existing = os.environ.get("PYTHONPATH")
    entries = existing.split(os.pathsep) if existing else []
    normalized_source = os.path.normcase(source)
    entries = [entry for entry in entries if os.path.normcase(os.path.abspath(entry)) != normalized_source]
    os.environ["PYTHONPATH"] = os.pathsep.join([source, *entries])


def load_config(value="real_game"):
    path = Path(__file__).parent / "configs" / f"{value}.json" if value in CONFIG_PROFILES else Path(value)
    if not path.is_file():
        raise ValueError("Only original-game training is supported. Old simulated profiles were removed.")
    config = json.loads(path.read_text(encoding="utf-8"))
    if config.get("schema") not in (7, 8) or config.get("task") != "original-game":
        raise ValueError("Expected tactical config schema 7 or 8; upload the entire latest src directory")
    if "session_episodes" in config:
        raise ValueError("Use total_timesteps")
    limits = {"seed": (0, 100000), "total_timesteps": (MIN_TIMESTEPS, MAX_TIMESTEPS), "n_envs": (1, 4),
        "n_steps": (16, 2048), "batch_size": (8, 256), "n_epochs": (1, 8),
        "torch_threads": (1, 4), "save_freq": (10000, 1000000),
        "max_tree_rss_mb": (256, 8192), "min_available_mb": (256, 8192)}
    for key, (low, high) in limits.items():
        if type(config.get(key)) is not int or not low <= config[key] <= high:
            raise ValueError(f"Invalid bounded training setting: {key}")
    rollout = config["n_steps"] * config["n_envs"]
    if rollout > 8192 or rollout % config["batch_size"]:
        raise ValueError("Bound rollout memory and use whole batches")
    for key, low, high in (("learning_rate", 1e-6, .001), ("learning_rate_end", 1e-6, .001),
                          ("gamma", .9, .9999), ("gae_lambda", 0, 1), ("ent_coef", 0, .1)):
        if type(config.get(key)) not in (int, float) or not math.isfinite(config[key]) or not low <= config[key] <= high:
            raise ValueError(f"Invalid PPO parameter: {key}")
    if config["learning_rate_end"] > config["learning_rate"]:
        raise ValueError("The final learning rate must not exceed the starting learning rate")
    arch = config.get("net_arch")
    if (config["device"] != "cpu" or type(arch) is not dict or set(arch) != {"pi", "vf"}
            or any(type(layers) is not list or not 1 <= len(layers) <= 2
                   or any(type(size) is not int or not 8 <= size <= 256 for size in layers)
                   for layers in arch.values())):
        raise ValueError("Use bounded CPU MLP layers for both pi and vf")
    startup = config.get("startup")
    if startup != {"resume": "auto"}:
        raise ValueError("Configure automatic matching-checkpoint resume; evaluate separately with evaluate.py")
    env = config["environment"]
    if (type(env) is not dict or set(env) != {"ports", "action_repeat", "max_steps", "timeout",
                                           "time_cost_scale_seconds", "time_cost_max_multiplier"}
            or type(env["ports"]) is not list or len(env["ports"]) != config["n_envs"]
            or any(type(port) is not int or not 1024 <= port <= 65535 for port in env["ports"])
            or len(set(env["ports"])) != len(env["ports"])):
        raise ValueError("Each environment needs a distinct original-game endpoint")
    for key, low, high in (("action_repeat", 1, 8), ("max_steps", 0, 0), ("timeout", 5, 120),
                          ("time_cost_scale_seconds", 10, 600), ("time_cost_max_multiplier", 1, 10)):
        if type(env[key]) is not int or not low <= env[key] <= high:
            raise ValueError(f"Invalid original environment setting: {key}")
    signs = {"victory": 1, "pre_final_boss": 1, "deathless_bonus": 1, "stage_cleared": 1,
             "stage_deathless_bonus": 1, "life_lost": -1, "game_over": -1, "damage_dealt": 1,
             "kills": 1, "items_picked": 1, "missed_items": -1, "coin_value": 1,
             "missed_coin_value": -1, "items_used": 0, "seconds": -1}
    bonuses = {"stage_loot_bonus", "stage_speed_bonus", "stage_dps_bonus", "clear_polish_bonus"}
    rewards = config["rewards"]
    if type(rewards) is not dict or not signs.keys() <= rewards.keys() <= signs.keys() | bonuses:
        raise ValueError("Incomplete original event rewards")
    zero_allowed = {"items_picked", "missed_items", "coin_value", "missed_coin_value", "items_used"}
    for key, value in rewards.items():
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f"Invalid event reward: {key}")
        if key in bonuses:
            valid = 0 <= value <= 20
        else:
            valid = 0 < value * signs[key] <= 100 or value == 0 and key in zero_allowed
        if not valid:
            raise ValueError(f"Invalid event reward: {key}")
    output = (PROJECT / config["output"]).resolve()
    model_root = (PROJECT / "build/rl").resolve()
    if not output.is_relative_to(model_root):
        raise ValueError("Outputs must stay under this project's build/rl")
    if config["schema"] == 8:
        if (output != model_root / "autolearn_residual_v1" or type(config.get("kl_coef")) not in (int, float)
                or not 0 < config["kl_coef"] <= 1):
            raise ValueError("Schema 8 requires its isolated output and a positive bounded kl_coef")
    elif output == model_root / "autolearn_residual_v1":
        raise ValueError("Reserved schema 8 output")
    return config, output


def matching_pair(archive, document=None):
    document = archive.with_suffix(".json") if document is None else document
    try:
        saved = json.loads(document.read_text(encoding="utf-8"))
        return hashlib.sha256(archive.read_bytes()).hexdigest() == saved.get("sha256")
    except (OSError, ValueError, AttributeError):
        return False


def guarded_resume(output):
    """Only apply a pipeline decision to the exact latest ZIP evaluated in this stage."""
    latest = resolve_checkpoint(output, "latest")
    if latest is None:
        return "auto", None
    marker = output / EARLY_STOP
    if marker.is_file():
        decision = json.loads(marker.read_text(encoding="utf-8"))
        if decision["latest_sha256"] == read_bundle(latest)["sha256"]:
            mode = decision["next_resume"]
            if mode not in ("best", "latest", "blocked", "retry-transfer"):
                raise ValueError("Invalid early-stop resume decision")
            # A previously blocked stage can resume once a champion has been promoted.
            return ("best" if mode == "blocked" else mode), decision
    return "latest", None


def resolve_resume(output, requested="auto"):
    """Start new sessions from the verified winner; resume interrupted work explicitly."""
    if requested == "auto":
        return resolve_selected_model(output)
    if requested == "best":
        checkpoint = resolve_selected_model(output)
        if checkpoint is None:
            raise ValueError("No promoted champion in this stage to roll back to. "
                             "Use --resume latest only to explicitly override early stopping.")
        return checkpoint
    if requested == "latest":
        checkpoint = resolve_checkpoint(output, "latest")
        if checkpoint is None:
            raise ValueError("No latest checkpoint to resume")
        return checkpoint
    path = Path(requested)
    path = (PROJECT / path).resolve()
    if path.suffix == ".zip" and not path.stem.endswith((".pending", ".recovery")):
        return resolve_checkpoint(path.parent, path.stem) or path
    return path


def resolve_selected_model(output):
    from prairieking import has_survival_selection

    checkpoint = resolve_checkpoint(output, "best_model")
    if checkpoint is not None and has_survival_selection(read_bundle(checkpoint)):
        return checkpoint
    return None


def resolve_checkpoint(output, name):
    archive = output / (name + ".zip")
    document = archive.with_suffix(".json")
    staged = archive.with_suffix(".pending.zip")
    pending = staged.with_suffix(".json")
    recovery = archive.with_suffix(".recovery.zip")
    if matching_pair(staged):
        print(f"[RL recovery] found fully written pending {name} checkpoint", flush=True)
        return staged
    if matching_pair(archive):
        return archive
    if matching_pair(archive, pending):
        os.replace(pending, document)
        print(f"[RL recovery] completed interrupted {name} checkpoint commit", flush=True)
        return archive
    if matching_pair(recovery):
        print(f"[RL recovery] {name} pair incomplete; using its verified recovery pair", flush=True)
        return recovery
    if any(path.exists() for path in (archive, document, staged, pending, recovery, recovery.with_suffix(".json"))):
        raise ValueError(f"Incomplete or damaged {name} model/JSON pair; preserve files and finish the save/copy")
    return None


def reward_contract(config):
    rewards = config["rewards"].copy()
    # A disabled bonus keeps the original stage-one checkpoint contract.
    if rewards.get("stage_dps_bonus") == 0:
        del rewards["stage_dps_bonus"]
    return rewards


def contract(config):
    from prairieking_training.normalization import CLIP_OBS, CLIP_REWARD, EPSILON
    return {"origin": "stardew-original", "engine": config["engine"],
        **({"control": "guided-residual-v1", "kl_coef": config["kl_coef"]} if config.get("schema") == 8
           else {"control": "tactical-macro-step-v3"}), "progression": "continuous-full-rollout-v1",
        "normalization": {"clip_obs": CLIP_OBS, "clip_reward": CLIP_REWARD, "epsilon": EPSILON},
        "rewards": reward_contract(config),
        **{key: config[key] for key in ("n_steps", "n_envs", "batch_size", "n_epochs",
            "learning_rate", "learning_rate_end", "gamma", "gae_lambda", "ent_coef", "net_arch")},
        "environment": {key: config["environment"][key] for key in
                        ("action_repeat", "max_steps", "time_cost_scale_seconds", "time_cost_max_multiplier")}}


def linear_schedule(start, end):
    return lambda remaining: end + (start - end) * max(0.0, min(1.0, remaining))


def residual_settings(config, args, resumed):
    """Round-local overrides. Keep the base contract and evaluation rewards identical."""
    previous = (resumed or {}).get("residual_run", {}) if args.resume == "latest" else {}
    phase = args.phase or previous.get("phase", "clear")
    if previous.get("phase", "clear") != phase:
        previous = {}
    kl = args.kl_coef if args.kl_coef is not None else previous.get(
        "kl_coef", config["kl_coef"] if phase == "clear" else .03)
    floor = args.min_action_std if args.min_action_std is not None else previous.get(
        "min_action_std", 0. if phase == "clear" else .18)
    rewards = {}
    if phase != "clear":
        rewards.update(first_life_lost_penalty=-12., deathless_bonus=120., stage_deathless_bonus=20.,
                       game_over=-80., pre_final_boss=100., victory=100.)
    if phase == "polish":
        for key in ("stage_dps_bonus", "stage_speed_bonus", "stage_loot_bonus"):
            rewards[key] = min(20., config["rewards"][key] * 1.5)
    return {"kl_coef": kl, "min_action_std": floor, "phase": phase, "reward_overrides": rewards}


def apply_lr_cap(model, schedule, requested):
    """Clamp after SB3 has restored the optimizer. Keep the ceiling in the PPO ZIP."""
    previous = vars(model).get("lr_cap")
    if requested is None and previous is None:
        return
    groups = model.policy.optimizer.param_groups
    rates = [group["lr"] for group in groups]
    limits = rates + [value for value in (previous, requested) if value is not None]
    if not groups or any(not math.isfinite(value) or value <= 0 for value in limits):
        raise ValueError("Expected a positive finite optimizer learning rate and cap")
    cap = min(limits)
    model.lr_cap = cap
    # SB3 uses lr_schedule during updates, and rebuilds it from learning_rate on load.
    model.learning_rate = model.lr_schedule = lambda remaining: min(cap, schedule(remaining))
    for group in groups:
        group["lr"] = cap
    print(f"[RL lr] requested={requested}; optimizer={min(rates):g}; cap={cap:g}", flush=True)


def read_bundle(path, config=None):
    from prairieking.real_observation import metadata
    from prairieking_training.normalization import read_stats
    path = Path(path).resolve()
    document = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    if (document.get("schema") != CHECKPOINT_SCHEMA or document.get("origin") != "stardew-original"
            or document.get("observation") != metadata(document["config"].get("schema", 7))
            or hashlib.sha256(path.read_bytes()).hexdigest() != document.get("sha256")):
        raise ValueError("Expected a matching normalized tactical PPO checkpoint and JSON")
    # Early schema-7 manifests recorded these budgets as contract fields.
    document["training_contract"] = {key: value for key, value in document["training_contract"].items()
                                     if key not in OPERATIONAL_SETTINGS}
    if config is not None and document["training_contract"] != contract(config):
        raise ValueError("Original engine or training contract changed; choose a compatible model")
    read_stats(path, document)
    return document


def load_verified_model(path, document, **kwargs):
    from stable_baselines3 import PPO

    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != document["sha256"]:
        raise ValueError("Checkpoint changed after validation")
    if document["config"].get("schema") == 8:
        from prairieking_training.guided import GuidedPPO
        return GuidedPPO.load(BytesIO(data), device="cpu", **kwargs)
    return PPO.load(BytesIO(data), device="cpu", **kwargs)


def read_transfer_source(path, config):
    """Check actor compatibility independently of rewards and rollout worker count."""
    import numpy as np
    from prairieking_training.normalization import CLIP_OBS, CLIP_REWARD, EPSILON, read_stats

    document = read_bundle(path)
    source = document["config"]
    if 8 in (source.get("schema"), config.get("schema")):
        raise ValueError("Residual training starts from the rules or resumes its own checkpoint")
    if source["engine"] != config["engine"]:
        raise ValueError("--init-from requires the same original game version and hash")
    if source["net_arch"]["pi"] != config["net_arch"]["pi"]:
        raise ValueError("--init-from requires the same actor net_arch['pi']")
    stats = read_stats(path, document)
    return document, {
        **{key: stats[key] for key in ("obs_mean", "obs_var", "obs_count")},
        "ret_mean": np.array(0.0, dtype=np.float64),
        "ret_var": np.array(1.0, dtype=np.float64),
        "ret_count": np.array(1e-4, dtype=np.float64),
        "clip_obs": np.array(CLIP_OBS, dtype=np.float64),
        "clip_reward": np.array(CLIP_REWARD, dtype=np.float64),
        "epsilon": np.array(EPSILON, dtype=np.float64),
        "gamma": np.array(config["gamma"], dtype=np.float64),
    }


def check_model_finite(model):
    import torch
    tensors = list(model.policy.state_dict().values())
    for state in model.policy.optimizer.state.values():
        tensors.extend(value for value in state.values() if torch.is_tensor(value))
    if any(not torch.isfinite(value).all() for value in tensors):
        raise ValueError("Non-finite model/optimizer state; existing checkpoints were preserved")


def verify_checkpoint(archive, model):
    """Load weights/optimizer without an environment; preserve exploration RNGs."""
    import numpy as np
    import torch
    from stable_baselines3 import PPO
    python_rng, numpy_rng = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng(devices=[]):
            cls = type(model) if "reference" in vars(model) else PPO
            restored = cls.load(str(archive), device="cpu")
            if "reference" in vars(model) and any(
                    not torch.equal(value, restored.reference.state_dict()[name])
                    for name, value in model.reference.state_dict().items()):
                raise ValueError("Reloaded reference actor changed")
            check_model_finite(restored)
            cap = vars(model).get("lr_cap")
            if cap is not None and (vars(restored).get("lr_cap") != cap or restored.lr_schedule(1.0) > cap
                                    or [g["lr"] for g in restored.policy.optimizer.param_groups] !=
                                    [g["lr"] for g in model.policy.optimizer.param_groups]):
                raise ValueError("Reloaded checkpoint changed the learning rate or its cap")
            expected, actual = model.policy.state_dict(), restored.policy.state_dict()
            if (restored.num_timesteps != model.num_timesteps or restored._n_updates != model._n_updates
                    or expected.keys() != actual.keys()
                    or any(not torch.equal(value.cpu(), actual[name].cpu()) for name, value in expected.items())):
                raise ValueError("Reloaded checkpoint differs from the saved training state")
    finally:
        random.setstate(python_rng)
        np.random.set_state(numpy_rng)
    return {"reload": True, "parameters_equal": True, "optimizer_finite": True}


def episode_progress(metrics):
    # 'world' distinguishes themes and does not determine campaign order.
    waves = {wave for _, wave in metrics["levels"] if type(wave) is int and 0 <= wave < TOTAL_STAGES}
    if not waves:
        raise ValueError("Completed episode has no recognized original stage")
    return {"reached_stages": max(waves) + 1, "total_stages": TOTAL_STAGES,
            "final_boss_threshold_reached": metrics["terminal_reason"] == "before_final_boss_defeat"}


def commit_checkpoint(artifact):
    staging = artifact.with_suffix(".pending.zip")
    pending = staging.with_suffix(".json")
    if not matching_pair(staging):
        raise OSError("Pending checkpoint does not match its manifest")
    recovery = artifact.with_suffix(".recovery.zip")
    if matching_pair(artifact):
        shutil.copy2(artifact, recovery)
        shutil.copy2(artifact.with_suffix(".json"), recovery.with_suffix(".json"))
    os.replace(staging, artifact)
    os.replace(pending, artifact.with_suffix(".json"))
    if not matching_pair(artifact):
        raise OSError("Checkpoint verification failed; recovery files were preserved")
    for path in (recovery, recovery.with_suffix(".json")):
        path.unlink(missing_ok=True)


def copy_checkpoint(source, archive):
    # The normalizer travels inside the ZIP, so one commit covers both.
    archive.parent.mkdir(parents=True, exist_ok=True)
    staging = archive.with_suffix(".pending.zip")
    shutil.copy2(source, staging)
    shutil.copy2(source.with_suffix(".json"), staging.with_suffix(".json"))
    commit_checkpoint(archive)


def ensure_phase_anchors(champion):
    """Preserve the first verified winner at each boundary, including its embedded stats."""
    document = read_bundle(champion)
    report = document["evaluation"]
    phase = report.get("phase", "clear")
    if phase == "clear":
        return report
    from prairieking_training.evaluate import verified_phase
    if verified_phase(report["metrics"], report["confirmation"]) != phase:
        raise ValueError("Champion does not satisfy its recorded phase")
    names = ("clear_anchor", "deathless_anchor") if phase == "polish" else ("clear_anchor",)
    for name in names:
        source = report.get("anchors", {}).get(name)
        if not source:
            raise ValueError(f"Missing provenance for {name}")
        path = resolve_checkpoint(champion.parent, name)
        if path is None:
            if source != report["candidate_sha256"] or report["phase_start"] != document["num_timesteps"]:
                raise ValueError(f"Missing original {name}; restore its verified pair")
            path = champion.with_name(name + ".zip")
            copy_checkpoint(champion, path)
        elif path.name == name + ".pending.zip":
            path = champion.with_name(name + ".zip")
            commit_checkpoint(path)
        anchor = read_bundle(path, document["config"])
        proof = anchor["evaluation"]
        if (proof.get("candidate_sha256") != source
                or verified_phase(proof["metrics"], proof["confirmation"]) != proof["phase"]
                or proof["phase"] not in (("polish",) if name == "deathless_anchor" else ("deathless", "polish"))):
            raise ValueError(f"Invalid {name} checkpoint")
        for file in (path, path.with_suffix(".json")):
            if file.stat().st_mode & 0o222:
                file.chmod(0o444)
    return report


def prune_archived_checkpoints(output, current_steps, retention_steps=ARCHIVE_RETENTION_STEPS):
    """Remove archived runs/*/step_*.zip older than current_steps - retention_steps."""
    cutoff = current_steps - retention_steps
    runs_root = output / "runs"
    if cutoff <= 0 or not runs_root.is_dir():
        return 0
    removed = 0
    for run_dir in sorted(runs_root.iterdir()):
        if not run_dir.is_dir():
            continue
        remaining_steps = 0
        for archive in sorted(run_dir.glob("step_*.zip")):
            match = re.fullmatch(r"step_(\d+)\.zip", archive.name)
            if not match:
                continue
            if int(match.group(1)) < cutoff:
                archive.unlink(missing_ok=True)
                archive.with_suffix(".json").unlink(missing_ok=True)
                removed += 1
            else:
                remaining_steps += 1
        if remaining_steps == 0:
            start_zip = run_dir / "start.zip"
            start_json = run_dir / "start.json"
            if start_zip.is_file() and start_json.is_file():
                try:
                    start_steps = json.loads(start_json.read_text(encoding="utf-8")).get("num_timesteps", cutoff)
                except (OSError, ValueError):
                    start_steps = cutoff
                if type(start_steps) is int and start_steps < cutoff:
                    start_zip.unlink(missing_ok=True)
                    start_json.unlink(missing_ok=True)
                    removed += 1
            try:
                if not any(run_dir.iterdir()):
                    run_dir.rmdir()
            except OSError:
                pass
    return removed


def record_episode(output, report):
    entry = {"recorded_at": datetime.now(timezone.utc).isoformat(), **report}
    deaths = report["metrics"].get("deaths")
    if deaths and "by_category" in deaths:
        from prairieking_training.env import DEATH_CATEGORIES
        entry["death_cat"] = [deaths["by_category"][key] for key in DEATH_CATEGORIES]
        compact = {k: v for k, v in deaths.items() if k != "by_category"}
        if compact.get("first"):
            compact["first"] = {k: v for k, v in compact["first"].items() if k != "trace"}
        entry["metrics"] = {**report["metrics"], "deaths": compact}
    with (output / "episodes.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(entry, allow_nan=False) + "\n")
    return entry


def save_model(model, output, name, config, *, normalization, report=None, publish=False):
    from prairieking.real_observation import metadata
    from prairieking_training.normalization import MEMBER, encode_stats

    check_model_finite(model)
    stats_data, stats_manifest = encode_stats(normalization, config["gamma"])
    output.mkdir(parents=True, exist_ok=True)
    artifact = output / (name + ".zip")
    staging = output / (name + ".pending.zip")
    if matching_pair(staging):
        commit_checkpoint(artifact)
    model.save(str(staging), exclude=["_last_obs", "_last_original_obs", "_last_episode_starts",
                                    "ep_info_buffer", "ep_success_buffer"])
    with ZipFile(staging, "a") as model_zip:
        model_zip.writestr(MEMBER, stats_data)
    validation = verify_checkpoint(staging, model)
    document = {"schema": CHECKPOINT_SCHEMA, "origin": "stardew-original", "observation": metadata(config.get("schema", 7)),
        "config": config, "training_contract": contract(config), "num_timesteps": model.num_timesteps,
        "ppo_updates": model._n_updates, "normalization": stats_manifest,
        "sha256": hashlib.sha256(staging.read_bytes()).hexdigest(), "evaluation": report,
        "checkpoint_validation": validation, "source_checkpoint": name + ".zip",
        "saved_at": datetime.now(timezone.utc).isoformat(),
        "versions": {package: importlib.metadata.version(package)
                     for package in ("numpy", "gymnasium", "stable-baselines3", "torch", "psutil")}}
    if vars(model).get("lr_cap") is not None:
        document["lr_cap"] = model.lr_cap
        document["optimizer_learning_rate"] = min(g["lr"] for g in model.policy.optimizer.param_groups)
    if "residual_run" in vars(model):
        document["residual_run"] = model.residual_run
    staging.with_suffix(".json").write_text(json.dumps(document, indent=2, allow_nan=False), encoding="utf-8")
    commit_checkpoint(artifact)
    print(f"[RL saved] {artifact} + {name}.json; steps={model.num_timesteps}; PPO_updates={model._n_updates}", flush=True)
    if publish and model.num_timesteps > 0 and model._n_updates > 0:
        try:
            from prairieking_training.export import export_actor
            export_actor(model, output, document, normalization)
        except Exception as error:
            raise RuntimeError(f"PPO checkpoint saved at {artifact}, but desktop export failed: {error}") from error


class TrainingLogStream:
    """Keep the console live while copying Python output to the same run log."""

    def __init__(self, console, log):
        self.console = console
        self.log = log

    def write(self, value):
        self.log.write(value)
        return self.console.write(value)

    def flush(self):
        self.log.flush()
        self.console.flush()

    def __getattr__(self, name):
        return getattr(self.console, name)


def main(argv=None, *, write_log=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="real_game")
    parser.add_argument("--resume", nargs="?", const="latest", default="auto",
                        help="Use best for the verified stage champion, latest for interrupted work, or a ZIP path")
    parser.add_argument("--init-from", type=Path, metavar="CHECKPOINT_ZIP",
                        help="Initialize a fresh stage with a compatible actor and observation statistics, "
                             "including when the worker count changes")
    parser.add_argument("--timesteps", type=int, help="Override the cumulative target for policy transitions")
    parser.add_argument("--lr-cap", type=float, help="Limit the learning rate without raising a restored rate")
    parser.add_argument("--kl-coef", type=float, help="Residual reference KL penalty for this round")
    parser.add_argument("--min-action-std", type=float, help="Residual Gaussian exploration floor")
    parser.add_argument("--phase", choices=("clear", "deathless", "polish"))
    args = parser.parse_args(argv)
    if args.lr_cap is not None and not 0 < args.lr_cap < math.inf:
        parser.error("--lr-cap must be a positive finite number")
    try:
        config, output = load_config(args.config)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    if args.kl_coef is not None and not 0 < args.kl_coef <= 1:
        parser.error("--kl-coef must be in (0, 1]")
    if args.min_action_std is not None and not 0 < args.min_action_std <= 1:
        parser.error("--min-action-std must be in (0, 1]")
    if config.get("schema") != 8 and (args.kl_coef is not None or args.min_action_std is not None or args.phase):
        parser.error("KL, exploration and curriculum overrides require schema 8")
    if not write_log:
        return run_training(args, config, output, parser)

    log_path = output / TRAIN_LOG
    try:
        output.mkdir(parents=True, exist_ok=True)
        log = log_path.open("w", encoding="utf-8", errors="backslashreplace", buffering=1)
    except OSError as error:
        parser.error(f"Cannot write training log {log_path}: {error}")
    with log, redirect_stdout(TrainingLogStream(sys.stdout, log)), redirect_stderr(TrainingLogStream(sys.stderr, log)):
        print(f"[RL log] {datetime.now(timezone.utc).isoformat()} | {log_path}", flush=True)
        try:
            return run_training(args, config, output, parser)
        except KeyboardInterrupt:
            print("[RL stopped] Startup interrupted", file=sys.stderr, flush=True)
            return 130
        except Exception:
            traceback.print_exc()
            return 1


def probe_engines(config):
    from prairieking_training.env import OriginalConnection

    engines = []
    for port in config["environment"]["ports"]:
        connection = OriginalConnection(port, config["environment"]["timeout"])
        try:
            engines.append({key: connection.hello[key]
                            for key in ("instance", "pid", "game_sha256", "game_version")})
        finally:
            connection.close()
    if (len({e["instance"] for e in engines}) != config["n_envs"]
            or len({(e["game_sha256"], e["game_version"]) for e in engines}) != 1):
        raise ValueError("Workers need distinct original-game processes with identical game versions and hashes")
    return engines


def make_vector(config, engines, guard):
    single = config["n_envs"] == 1
    if single:
        from stable_baselines3.common.vec_env import DummyVecEnv
        from prairieking_training.env import OriginalGameEnv as env_class
    else:
        prepend_worker_pythonpath()
        from prairieking_training.workers import RecoverableSubprocVecEnv, TrainingWorkerEnv as env_class
    factories = [partial(env_class, config["environment"], config["rewards"], index,
                         check_resources=guard.check if single else None, gamma=config["gamma"],
                         expected_engine=engine, schema=config.get("schema", 7))
                 for index, engine in enumerate(engines)]
    if single:
        return DummyVecEnv(factories)
    return RecoverableSubprocVecEnv(factories, start_method="spawn")


def training_start(output, requested, init_path):
    """Return either a full resume or an actor-only transfer, never both."""
    if requested == "retry-transfer":
        from prairieking_training.evaluate import CURRICULUM_REFERENCES

        mode, decision = guarded_resume(output)
        if (init_path is not None or output.name not in CURRICULUM_REFERENCES
                or mode != "retry-transfer" or decision["action"] != "rollback"
                or resolve_checkpoint(output, "best_model") is not None):
            raise ValueError("Transfer retry requires an evaluated rejection before the first stage promotion")
        previous = output.parent / CURRICULUM_REFERENCES[output.name][0]
        source = resolve_selected_model(previous)
        if source is None or read_bundle(source)["sha256"] != decision.get("transfer_sha256"):
            raise ValueError("The previous stage champion changed. Recheck the transfer source.")
        return None, source
    if init_path is not None:
        if requested != "auto":
            raise ValueError("--init-from cannot be combined with --resume other than auto")
        if init_path.suffix.lower() != ".zip":
            raise ValueError("--init-from expects a checkpoint ZIP")
        if any(resolve_checkpoint(output, name) is not None for name in ("latest", "best_model")):
            raise ValueError("--init-from requires an output directory without an existing checkpoint")
        return None, (PROJECT / init_path).resolve()

    if requested == "auto" and output.name == "curriculum_stage1_clear_v2":
        # Continue this reward version only. Cross-stage transfers require --init-from.
        requested, _ = guarded_resume(output)
    return resolve_resume(output, requested), None


def run_training(args, config, output, parser):
    if config.get("schema") == 8 and args.init_from is not None:
        parser.error("Residual runs start from the rule baseline or resume their own checkpoint")
    target = config["total_timesteps"] if args.timesteps is None else args.timesteps
    if not MIN_TIMESTEPS <= target <= MAX_TIMESTEPS:
        parser.error(f"--timesteps must be between {MIN_TIMESTEPS} and {MAX_TIMESTEPS}")
    try:
        resume, init_path = training_start(output, args.resume, args.init_from)
    except (ValueError, KeyError) as error:
        parser.error(str(error))

    os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = str(config["torch_threads"])
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.logger import configure
    from prairieking.state import TacticalAction
    from prairieking_training.env import NavigationStalled
    from prairieking_training.memory import MemoryGuard
    from prairieking_training.normalization import make_normalizer, read_stats, set_stats, snapshot

    torch.set_num_threads(config["torch_threads"])
    guard = MemoryGuard(config)
    try:
        guard.check(force=True)
        engines = probe_engines(config)
        config["engine"] = {key: engines[0][key] for key in ("game_sha256", "game_version")}
        resumed = read_bundle(resume, config) if resume else None
        source_bundle = None
        if init_path is not None:
            source_bundle, stats = read_transfer_source(init_path, config)
        else:
            stats = read_stats(resume, resumed) if resumed else None
    except (OSError, ValueError, RuntimeError, KeyError, MemoryError) as error:
        print(f"[RL not started] {error}; check the original game ports and checkpoint", flush=True)
        return 2
    print("[RL memory] " + guard.describe(), flush=True)

    residual = config.get("schema") == 8
    if residual:
        from prairieking_training.guided import GuidedPPO
        anchor_path = resolve_selected_model(output)
        anchor_doc = read_bundle(anchor_path, config) if anchor_path else None
        phase = (anchor_doc or {}).get("evaluation", {}).get("phase", "clear")
        if args.phase and args.phase != phase:
            parser.error("Residual phase does not match the verified champion")
        args.phase = phase
        settings = residual_settings(config, args, resumed)
    start_steps = resumed["num_timesteps"] if resumed else 0
    rollout_size = config["n_steps"] * config["n_envs"]
    if start_steps >= target:
        print(f"[RL complete] checkpoint already at {start_steps} steps; target={target}; checkpoint={resume}", flush=True)
        return 0
    stop_steps = start_steps + ((target - start_steps + rollout_size - 1) // rollout_size) * rollout_size
    output.mkdir(parents=True, exist_ok=True)
    schedule = linear_schedule(config["learning_rate"], config["learning_rate_end"])
    if residual:
        # SB3's remaining fraction uses the current round's cumulative target.
        # Keep one decay horizon across short evaluation rounds.
        fraction = stop_steps / config["total_timesteps"]
        schedule = lambda remaining, decay=schedule: decay(1 - (1 - remaining) * fraction)
    run_dir = output / "runs" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    seed = random.Random(f"{config['seed']}:{run_dir.name}").randrange(2**31)
    print(f"[RL task] original game; envs={config['n_envs']}; rollout={rollout_size}; "
          f"start={start_steps}; target={target}; complete_rollout_target={stop_steps}; seed={seed}", flush=True)

    class Progress(BaseCallback):
        def __init__(self):
            super().__init__()
            self.completed_episodes = self.retries = 0
            self.steps, self.updates = model.num_timesteps, model._n_updates
            self.stats = snapshot(normalizer)
            self.updating = False
            self.next_save = (self.steps // config["save_freq"] + 1) * config["save_freq"]
            self.last_saved = None
            self.rollout_started = time.perf_counter()
            self.last_input_log = 0.0

        def save(self, archive=False):
            if self.steps <= start_steps:
                return
            if self.last_saved != self.steps:
                save_model(model, output, "latest", config, normalization=self.stats)
                self.last_saved = self.steps
            if archive:
                path = run_dir / f"step_{self.steps:06d}.zip"
                if not path.is_file():
                    copy_checkpoint(output / "latest.zip", path)
                    print(f"[RL archived] {path}", flush=True)
                    pruned = prune_archived_checkpoints(output, self.steps)
                    if pruned:
                        print(f"[RL pruned] removed {pruned} archived checkpoint(s) older than {self.steps - ARCHIVE_RETENTION_STEPS} steps",
                              flush=True)

        def commit_update(self):
            if not self.updating:
                return
            if model.num_timesteps - self.steps != rollout_size or model._n_updates <= self.updates:
                raise RuntimeError("PPO update did not consume a complete rollout")
            self.stats = snapshot(normalizer)
            self.steps, self.updates = model.num_timesteps, model._n_updates
            self.updating = False
            self.retries = 0
            throughput = rollout_size / max(1e-9, time.perf_counter() - self.rollout_started)
            diagnostics = {key: round(float(value), 6) for key, value in training_logger.name_to_value.items()
                           if key.startswith("train/action_") or key in (
                               "train/reference_kl", "train/approx_kl", "train/clip_fraction", "train/learning_rate",
                               "train/entropy_loss", "train/explained_variance")}
            print(f"[RL update] steps={self.steps}; steps_per_second={throughput:.1f}; "
                  f"PPO_updates={self.updates}; episodes={self.completed_episodes}; "
                  f"diagnostics={diagnostics}; {guard.describe()}", flush=True)
            periodic = self.steps >= self.next_save
            if periodic or self.last_saved is None:
                self.save(archive=periodic)
            if periodic:
                self.next_save = (self.steps // config["save_freq"] + 1) * config["save_freq"]

        def _on_rollout_start(self):
            # SB3 calls this hook after training the previous complete buffer.
            self.commit_update()
            if residual:
                self.raw_obs = normalizer.get_original_obs()
            self.rollout_started = time.perf_counter()
            guard.check()

        def _on_step(self):
            if residual:
                model.rollout_buffer.record(self.locals["infos"], self.raw_obs, normalizer)
                self.raw_obs = normalizer.get_original_obs()
            now = time.monotonic()
            log_inputs = now - self.last_input_log >= 5
            for worker, info in enumerate(self.locals["infos"]):
                receipt = info.get("input")
                if log_inputs and receipt is not None:
                    print(f"[RL input] worker={worker}; steps={self.num_timesteps}; tactic={info['tactic']}; "
                          f"action={receipt['action']}; native_ticks={receipt['input_ticks']}; "
                          f"position={receipt['before']} -> {receipt['after']}; "
                          f"shots_observed={receipt['shots_observed']}; rule={info['rule_reason']}", flush=True)
                if "episode" not in info:
                    continue
                metrics = info["episode"]
                if metrics["terminal_reason"] not in ("game_over", "before_final_boss_defeat") or metrics["victory"]:
                    raise RuntimeError("Unexpected original-game terminal outcome")
                self.completed_episodes += 1
                progress = episode_progress(metrics)
                entry = record_episode(output, {"run": run_dir.name, "worker": worker, "seed": seed,
                    "episode": self.completed_episodes, "sampled_at_step": self.num_timesteps,
                    "progress": progress, "metrics": metrics})
                print(f"[RL episode] episode={self.completed_episodes}; worker={worker}; "
                      f"step={self.num_timesteps}; progress={progress}; death_cat={entry.get('death_cat')}; "
                      f"metrics={entry['metrics']}", flush=True)
            if log_inputs:
                self.last_input_log = now
            guard.check()
            return True

        def _on_rollout_end(self):
            # No checkpoint may replace the last good pair while PPO mutates parameters.
            self.updating = True

        def discard_rollout(self):
            model.num_timesteps = self.steps
            model._last_obs = None
            set_stats(normalizer, self.stats)

    raw_vector = normalizer = model = callback = None
    status = "failed"
    try:
        sampling_config = config
        if residual and settings["reward_overrides"]:
            sampling_config = {**config, "rewards": {**config["rewards"], **settings["reward_overrides"]}}
        raw_vector = make_vector(sampling_config, engines, guard)
        guard.check(force=True)
        normalizer = make_normalizer(raw_vector, config["gamma"], stats)
        if resumed:
            model = load_verified_model(resume, resumed, env=normalizer, learning_rate=schedule)
            if model.num_timesteps != start_steps or model._n_updates != resumed["ppo_updates"]:
                raise ValueError("Resumed PPO counters differ from the manifest")
            copy_checkpoint(resume, run_dir / "start.zip")
        else:
            trainer = GuidedPPO if residual else PPO
            model = trainer("MlpPolicy", normalizer, n_steps=config["n_steps"], batch_size=config["batch_size"],
                        n_epochs=config["n_epochs"], learning_rate=schedule, gamma=config["gamma"],
                        gae_lambda=config["gae_lambda"], ent_coef=config["ent_coef"],
                        policy_kwargs={"net_arch": config["net_arch"]}, seed=seed, device="cpu", verbose=0)
            if source_bundle is not None:
                source_model = load_verified_model(init_path, source_bundle)
                model.policy.mlp_extractor.policy_net.load_state_dict(
                    source_model.policy.mlp_extractor.policy_net.state_dict())
                model.policy.action_net.load_state_dict(source_model.policy.action_net.state_dict())
                del source_model
                copy_checkpoint(init_path, run_dir / "start.zip")
                print(f"[RL transfer] initialized actor + obs stats from {init_path} "
                      f"(steps={source_bundle['num_timesteps']})", flush=True)
            elif not residual:
                with torch.no_grad():
                    bias = model.policy.action_net.bias
                    bias[TacticalAction.BALANCED] = 0.6
                    for tactic in TacticalAction:
                        if tactic.use_now:
                            bias[tactic] = -0.3
        lr_cap = args.lr_cap
        if residual:
            if resolve_selected_model(output) != anchor_path or (anchor_path and
                    read_bundle(anchor_path, config)["sha256"] != anchor_doc["sha256"]):
                raise ValueError("Champion changed during initialization")
            if anchor_path:
                if lr_cap is None:
                    lr_cap = RESIDUAL_REFINEMENT_LR
                champion = load_verified_model(anchor_path, anchor_doc)
                model.anchor(champion, read_stats(anchor_path, anchor_doc))
                del champion
                print(f"[RL anchor] champion={anchor_doc['sha256']}", flush=True)
            else:
                print("[RL anchor] initial residual actor", flush=True)
            model.kl_coef = settings["kl_coef"]
            model.min_action_std = settings["min_action_std"]
            model.enforce_exploration_floor()
            model.residual_run = {**settings, "seed": seed, "target": target,
                                  "anchor_sha256": anchor_doc["sha256"] if anchor_path else None}
            print(f"[RL residual] {model.residual_run}", flush=True)
        # Loading a second SB3 model for the KL anchor also restores its global RNG seed.
        if resumed or residual:
            model.set_random_seed(seed)
        apply_lr_cap(model, schedule, lr_cap)
        training_logger = configure(str(output), format_strings=[])
        model.set_logger(training_logger)
        callback = Progress()
        while model.num_timesteps < stop_steps:
            try:
                model.learn(stop_steps - model.num_timesteps, callback=callback,
                            reset_num_timesteps=False, progress_bar=False)
            except NavigationStalled as error:
                if callback.updating:
                    raise
                if callback.retries >= MAX_NAVIGATION_RETRIES:
                    status = "navigation_stall"
                    print(f"[RL stopped] Navigation stalled after {callback.retries} retries; {error}", flush=True)
                    break
                callback.retries += 1
                callback.discard_rollout()
                callback.save()
                print(f"[RL recover] {error}; retry={callback.retries}/{MAX_NAVIGATION_RETRIES}", flush=True)
            else:
                callback.commit_update()
        else:
            status = "finished"
    except KeyboardInterrupt:
        status = "stopped"
        print("[RL stopped] User requested stop", flush=True)
    except MemoryError as error:
        status = "memory_limit"
        print(f"[RL stopped] {error}", flush=True)
    except (EOFError, BrokenPipeError) as error:
        raise RuntimeError("An original-game training worker disconnected; check its traceback and endpoint") from error
    finally:
        try:
            if callback is not None:
                if callback.updating:
                    print("[RL preserved] PPO update interrupted; keeping the last complete checkpoint", flush=True)
                else:
                    callback.discard_rollout()
                    callback.save(archive=True)
        except Exception as error:
            if status != "failed":
                status = "checkpoint_failed"
            print(f"[RL save failed] {error}", flush=True)
        finally:
            if raw_vector is not None:
                try:
                    if config["n_envs"] > 1 and (raw_vector.waiting or status not in ("finished", "navigation_stall")):
                        # A broken step can leave replies partly drained. Stop only our Python workers.
                        for process in raw_vector.processes:
                            if process.is_alive():
                                process.terminate()
                        for process, remote in zip(raw_vector.processes, raw_vector.remotes):
                            process.join(timeout=5)
                            remote.close()
                    else:
                        (normalizer if normalizer is not None else raw_vector).close()
                except (OSError, EOFError) as error:
                    if status == "finished":
                        status = "close_failed"
                    print(f"[RL close failed] {error}", flush=True)
        steps = callback.steps if callback is not None else start_steps
        print(f"[RL] {status}; steps={steps}; ORIGINAL GAME ONLY", flush=True)
    if status == "finished":
        print(f"[RL complete] steps={steps}; episodes={callback.completed_episodes}; target={target}", flush=True)
    return 0 if status in ("finished", "stopped") else 2


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(PROJECT / "src"))
    prepend_worker_pythonpath()
    raise SystemExit(main(write_log=True))
