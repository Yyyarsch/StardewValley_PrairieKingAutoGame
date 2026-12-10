"""Explicit original-game PPO training; no simulation, game launch or fake fallback."""

import argparse
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
from functools import partial
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
import time
import traceback

PROJECT = Path(__file__).resolve().parents[2]
TOTAL_STAGES = 13  # The original campaign reports global whichWave values 0 through 12.
TRAIN_LOG = "train.log"
MAX_NAVIGATION_RETRIES = 3


def load_config(value="real_game"):
    path = Path(__file__).parent / "configs/real_game.json" if value == "real_game" else Path(value)
    if not path.is_file():
        raise ValueError("Only original-game training is supported. Old simulated profiles were removed.")
    config = json.loads(path.read_text(encoding="utf-8"))
    if config.get("schema") != 5 or config.get("task") != "original-game":
        raise ValueError("Expected rule-optimization config schema 5; upload the entire latest src directory")
    limits = {"seed": (0, 100000), "session_episodes": (0, 20), "n_envs": (1, 8),
        "n_steps": (16, 2048), "batch_size": (8, 256), "n_epochs": (1, 8),
        "torch_threads": (1, 4), "save_freq": (10000, 1000000),
        "max_tree_rss_mb": (256, 8192), "min_available_mb": (1024, 8192)}
    for key, (low, high) in limits.items():
        if type(config.get(key)) is not int or not low <= config[key] <= high:
            raise ValueError(f"Invalid bounded training setting: {key}")
    rollout = config["n_steps"] * config["n_envs"]
    if rollout > 8192 or rollout % config["batch_size"]:
        raise ValueError("Bound rollout memory and use whole batches")
    for key, low, high in (("learning_rate", 1e-6, .001), ("gamma", .9, .9999), ("ent_coef", 0, .1)):
        if type(config.get(key)) not in (int, float) or not math.isfinite(config[key]) or not low <= config[key] <= high:
            raise ValueError(f"Invalid PPO parameter: {key}")
    if config["device"] != "cpu" or type(config["net_arch"]) is not list or not 1 <= len(config["net_arch"]) <= 2:
        raise ValueError("Use the supported small CPU MLP")
    if any(type(size) is not int or not 8 <= size <= 128 for size in config["net_arch"]):
        raise ValueError("Network exceeds the bounded actor contract")
    startup = config.get("startup")
    if startup != {"resume": "auto"}:
        raise ValueError("Configure automatic matching-checkpoint resume; evaluate separately with evaluate.py")
    env = config["environment"]
    if (type(env) is not dict or set(env) != {"ports", "action_repeat", "max_steps", "timeout",
                                           "time_cost_scale_seconds", "time_cost_max_multiplier"}
            or type(env["ports"]) is not list or len(env["ports"]) != config["n_envs"]
            or len(set(env["ports"])) != len(env["ports"])):
        raise ValueError("Each environment needs a distinct original-game endpoint")
    for key, low, high in (("action_repeat", 1, 8), ("max_steps", 0, 0), ("timeout", 5, 120),
                          ("time_cost_scale_seconds", 10, 600), ("time_cost_max_multiplier", 1, 10)):
        if type(env[key]) is not int or not low <= env[key] <= high:
            raise ValueError(f"Invalid original environment setting: {key}")
    if config["n_envs"] != 1:
        raise ValueError("Whole-game session completion currently requires n_envs=1; parallel end coordination is not yet implemented")
    if any(type(port) is not int or not 1024 <= port <= 65535 for port in env["ports"]):
        raise ValueError("Invalid original training port")
    signs = {"victory": 1, "pre_final_boss": 1, "game_over": -1, "life_lost": -1, "kills": 1, "coin_value": 1,
             "items_picked": 1, "items_used": 1, "missed_coin_value": -1, "missed_items": -1, "seconds": -1}
    if type(config["rewards"]) is not dict or set(config["rewards"]) != set(signs):
        raise ValueError("Incomplete original event rewards")
    for key, value in config["rewards"].items():
        if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value * signs[key] <= 100:
            raise ValueError(f"Invalid event reward: {key}")
    output = (PROJECT / config["output"]).resolve()
    model_root = (PROJECT / "build/rl").resolve()
    if not output.is_relative_to(model_root):
        raise ValueError("Outputs must stay under this project's build/rl")
    return config, output


def matching_pair(archive, document=None):
    document = archive.with_suffix(".json") if document is None else document
    try:
        saved = json.loads(document.read_text(encoding="utf-8"))
        return hashlib.sha256(archive.read_bytes()).hexdigest() == saved.get("sha256")
    except (OSError, ValueError, AttributeError):
        return False


def resolve_resume(output, requested="auto"):
    """Start new sessions from the verified winner; resume interrupted work explicitly."""
    if requested == "auto":
        return resolve_selected_model(output)
    if requested == "latest":
        checkpoint = resolve_checkpoint(output, "latest")
        if checkpoint is None:
            raise ValueError("No latest checkpoint to resume")
        return checkpoint
    path = Path(requested)
    return path.resolve() if path.is_absolute() else (PROJECT / path).resolve()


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


def contract(config):
    return {"origin": "stardew-original", "engine": config["engine"],
        "control": "rule-preferences-v1", "progression": "complete-episode-pre-final-boss-v2",
        **{key: config[key] for key in ("rewards", "n_steps", "n_envs", "batch_size", "n_epochs",
            "learning_rate", "gamma", "ent_coef", "net_arch")},
        "environment": {key: config["environment"][key] for key in
                        ("action_repeat", "max_steps", "time_cost_scale_seconds", "time_cost_max_multiplier")}}


def trim_terminal_padding(buffer, actual_steps):
    """Keep the final terminal reward; remove rows that never stepped the game."""
    capacity = buffer.buffer_size
    if buffer.n_envs != 1 or buffer.generator_ready or not 1 <= actual_steps <= capacity:
        raise ValueError("Invalid final rollout boundary")
    if actual_steps == capacity:
        return 0
    for name in ("observations", "actions", "rewards", "returns", "episode_starts", "values", "log_probs", "advantages"):
        array = getattr(buffer, name)
        if array.shape[:2] != (capacity, 1):
            raise ValueError("Unsupported PPO rollout layout")
        setattr(buffer, name, array[:actual_steps])
    buffer.buffer_size = buffer.pos = actual_steps
    return capacity - actual_steps


def read_bundle(path, config=None):
    from prairieking.real_observation import metadata
    path = Path(path).resolve()
    document = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    if (document.get("schema") != 2 or document.get("origin") != "stardew-original"
            or document.get("observation") != metadata()
            or hashlib.sha256(path.read_bytes()).hexdigest() != document.get("sha256")):
        raise ValueError("Expected a matching original-game rule preference model and JSON")
    if config is not None and document["training_contract"] != contract(config):
        raise ValueError("Original engine or training contract changed; choose a compatible model")
    return document


def parameter_fingerprint(model):
    checksum = hashlib.sha256()
    for name, value in model.policy.state_dict().items():
        checksum.update(name.encode("utf-8"))
        checksum.update(value.detach().cpu().numpy().tobytes())
    return checksum.hexdigest()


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
            restored = PPO.load(str(archive), device="cpu")
            check_model_finite(restored)
            expected, actual = model.policy.state_dict(), restored.policy.state_dict()
            if (restored.num_timesteps != model.num_timesteps or restored._n_updates != model._n_updates
                    or expected.keys() != actual.keys()
                    or any(not torch.equal(value.cpu(), actual[name].cpu()) for name, value in expected.items())):
                raise ValueError("Reloaded checkpoint differs from the saved training state")
    finally:
        random.setstate(python_rng)
        np.random.set_state(numpy_rng)
    return {"reload": True, "parameters_equal": True, "optimizer_finite": True}


def accept_episode(archive, config, model):
    """Accept a completed training round and its artifact, not a win-rate claim."""
    document = read_bundle(archive, config)
    report = document.get("training_episode") or {}
    metrics = report.get("metrics", {})
    reason = metrics.get("terminal_reason")
    event = {"game_over": "game_over", "before_final_boss_defeat": "pre_final_boss"}.get(reason)
    if (report.get("source") != "original-ppo-training" or event is None
            or metrics.get("time_limit") is not False or metrics.get(event) != 1 or metrics.get("victory") != 0
            or report.get("updates_this_episode", 0) <= 0 or report.get("parameters_changed") is not True
            or report.get("num_timesteps") != model.num_timesteps or report.get("ppo_updates") != model._n_updates
            or document.get("num_timesteps") != model.num_timesteps
            or document.get("ppo_updates") != model._n_updates
            or document.get("checkpoint_validation") != {"reload": True, "parameters_equal": True, "optimizer_finite": True}):
        raise ValueError("Episode acceptance failed; preserve the checkpoint and do not restart the game")
    return report


def episode_progress(metrics):
    # 'world' distinguishes themes and does not determine campaign order.
    waves = {wave for _, wave in metrics["levels"] if type(wave) is int and 0 <= wave < TOTAL_STAGES}
    if not waves:
        raise ValueError("Completed episode has no recognized original stage")
    return {"reached_stages": max(waves) + 1, "total_stages": TOTAL_STAGES,
            "final_boss_threshold_reached": metrics["terminal_reason"] == "before_final_boss_defeat"}


def copy_checkpoint(source, archive):
    archive.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".zip", ".json"):
        shutil.copy2(source.with_suffix(suffix), archive.with_suffix(suffix))


def record_episode(output, report):
    # The rolling pair has already passed acceptance. Keep its exact bytes for later evaluation.
    archive = output / report["checkpoint"]
    copy_checkpoint(output / "latest.zip", archive)
    print(f"[RL archived] {archive} + {archive.with_suffix('.json').name}", flush=True)
    entry = {"recorded_at": datetime.now(timezone.utc).isoformat(), **report}
    with (output / "episodes.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(entry, allow_nan=False) + "\n")


def compare_training_episodes(previous, current):
    before, after = previous["metrics"], current["metrics"]
    comparison = {"previous_steps": previous["num_timesteps"],
                  "stage_delta": episode_progress(after)["reached_stages"] - episode_progress(before)["reached_stages"],
                  "return_delta": after["r"] - before["r"]}
    for key in ("life_lost", "item_pickup_rate"):
        old, new = before.get(key), after.get(key)
        comparison[key + "_delta"] = None if old is None or new is None else new - old
    comparison["goal_seconds_delta"] = (
        after["seconds"] - before["seconds"] if before.get("pre_final_boss") and after.get("pre_final_boss") else None)
    return comparison


def save_model(model, output, name, config, report=None, publish=False, training_episode=None):
    from prairieking.real_observation import metadata
    # Validate reload before replacing the last committed model/manifest pair.
    check_model_finite(model)
    output.mkdir(parents=True, exist_ok=True)
    staging = output / (name + ".pending.zip")
    model.save(str(staging), exclude=["_last_obs", "_last_original_obs", "_last_episode_starts",
                                    "ep_info_buffer", "ep_success_buffer"])
    validation = verify_checkpoint(staging, model)
    artifact = output / (name + ".zip")
    document = {"schema": 2, "origin": "stardew-original", "observation": metadata(),
        "config": config, "training_contract": contract(config), "num_timesteps": model.num_timesteps,
        "ppo_updates": model._n_updates,
        "sha256": hashlib.sha256(staging.read_bytes()).hexdigest(), "evaluation": report,
        "training_episode": training_episode, "checkpoint_validation": validation,
        "source_checkpoint": name + ".zip", "saved_at": datetime.now(timezone.utc).isoformat(),
        "versions": {package: importlib.metadata.version(package)
                     for package in ("numpy", "gymnasium", "stable-baselines3", "torch", "psutil")}}
    pending = artifact.with_suffix(".pending.json")
    pending.write_text(json.dumps(document, indent=2), encoding="utf-8")
    recovery = output / (name + ".recovery.zip")
    if matching_pair(artifact):
        shutil.copy2(artifact, recovery)
        shutil.copy2(artifact.with_suffix(".json"), recovery.with_suffix(".json"))
    os.replace(staging, artifact)
    os.replace(pending, artifact.with_suffix(".json"))
    if not matching_pair(artifact):
        raise OSError("Checkpoint verification failed; recovery files were preserved")
    print(f"[RL saved] {artifact} + {name}.json; steps={model.num_timesteps}; PPO_updates={model._n_updates}", flush=True)
    for path in (recovery, recovery.with_suffix(".json")):
        path.unlink(missing_ok=True)
    if publish and model.num_timesteps > 0 and model._n_updates > 0:
        try:
            from prairieking_training.export import export_actor
            export_actor(model, output, document)
        except Exception as error:
            print(f"[RL export failed] {type(error).__name__}: {error}; PPO checkpoint is saved and resumable", flush=True)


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
    parser.add_argument("--resume", nargs="?", const="auto", default="auto",
                        help="Use latest to recover an interrupted session, or pass a checkpoint path")
    parser.add_argument("--timesteps", type=int, help="Retired: sessions now finish complete original episodes")
    args = parser.parse_args(argv)
    try:
        config, output = load_config(args.config)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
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


def run_training(args, config, output, parser):
    try:
        if args.timesteps is not None:
            raise ValueError("Clear --timesteps; configure session_episodes instead. A live original game is never cut by a step budget")
        args.resume = resolve_resume(output, args.resume)
    except (ValueError, KeyError) as error:
        parser.error(str(error))
    os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = str(config["torch_threads"])
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.logger import configure
    from stable_baselines3.common.vec_env import DummyVecEnv
    from prairieking.state import CombatPreference
    from prairieking_training.env import NavigationStalled, OriginalConnection, OriginalGameEnv
    torch.set_num_threads(config["torch_threads"])
    from prairieking_training.memory import MemoryGuard
    guard = MemoryGuard(config)
    try:
        guard.check(force=True)
    except MemoryError as error:
        print("[RL not started] " + str(error), flush=True)
        return 2
    print("[RL memory] " + guard.describe(), flush=True)
    engines = []
    for port in config["environment"]["ports"]:
        try:
            connection = OriginalConnection(port, config["environment"]["timeout"])
            engines.append(connection.hello)
            connection.close()
        except (OSError, ValueError, RuntimeError) as error:
            print(f"[RL not started] Original adapter port {port}: {error}. "
                  "Start pk_train_start in PKTraining, then your SSH tunnel if needed. No simulated fallback.", flush=True)
            return 2
    identities = {(e["instance"], e["pid"]) for e in engines}
    if len(identities) != config["n_envs"] or len({e["game_sha256"] for e in engines}) != 1:
        raise ValueError("Workers must be different original-game processes using the same game version")
    config["engine"] = {"game_sha256": engines[0]["game_sha256"], "game_version": engines[0]["game_version"]}
    try:
        resumed = read_bundle(args.resume, config) if args.resume else None
    except (ValueError, OSError, KeyError) as error:
        print("[RL not started] " + str(error), flush=True)
        return 2
    episode_limit = config["session_episodes"]
    episode_target = episode_limit or "continuous"
    print(f"[RL task] ORIGINAL GAME; envs=1; complete_episodes={episode_target}; output={output}", flush=True)
    print(f"[RL adapter] version={engines[0].get('adapter_version')}; input=native-buttons-v1; "
          "movement, shot, damage and stage receipts appear below; no Windows SendInput is used for training.", flush=True)
    if resumed:
        print(f"[RL startup] resume {args.resume}", flush=True)
    else:
        print("[RL startup] No evaluation-selected model; start PPO near the balanced rules", flush=True)
    print("[RL controllers] rules own all native actions; PPO chooses BALANCED, AIM or LOOT in safe combat", flush=True)
    print("[RL] Original engine owns movement, enemies, pickups, item effects, shops, deaths and all stages. "
          "Each episode pauses for its PPO update and checkpoint before any restart. "
          "Both game over and pre-final-boss goals are accepted before the next round. "
          "Independent evaluation uses evaluate.py separately.", flush=True)

    class Progress(BaseCallback):
        def __init__(self):
            super().__init__()
            self.last_log = 0
            self.stopped = False
            self.completed_episodes = 0
            self.real_steps = self.padding_steps = 0
            self.totals = dict.fromkeys(("kills", "life_lost", "damage_dealt", "stage_cleared", "coin_value",
                                        "items_picked", "items_used", "victory", "game_over", "pre_final_boss"), 0)
            self.last_input_log = 0.0
            self.input_totals = {key: 0 for key in ("input_ticks", "move_ticks", "aim_ticks", "moved_ticks", "shots_observed")}
            self.last_episode = None
            self.update_in_progress = False
            self.padding_accounted = True

        def _on_rollout_start(self):
            self.real_steps = self.padding_steps = 0
            self.boundary_reached = False
            self.padding_accounted = False

        def _on_step(self):
            infos = self.locals.get("infos", ())
            if infos and infos[0].get("session_padding"):
                self.padding_steps += 1
                return True
            self.real_steps += 1
            latest_input = None
            for info in infos:
                for key in self.totals:
                    self.totals[key] += info.get(key, 0)
                if "input" in info:
                    latest_input = info["input"]
                    for key in self.input_totals:
                        self.input_totals[key] += latest_input[key]
                if info.get("navigation_steps"):
                    print(f"[RL navigation] existing exit/transition controller: {info['navigation_steps']} native requests; "
                          "actual time and events included in reward", flush=True)
                if "episode" in info:
                    self.completed_episodes += 1
                    self.last_episode = info["episode"]
                    self.boundary_reached = True
                    print(f"[RL episode] completed={self.completed_episodes}/{episode_target}; "
                          f"end={info['terminal_reason']}; episode={info['episode']}", flush=True)
            if latest_input is not None and time.monotonic() - self.last_input_log >= 5:
                print(f"[RL input] steps={self.num_timesteps}; preference={info['preference']}; "
                      f"rule={info['rule_reason']}; action={latest_input['action']}; "
                      f"native_ticks={latest_input['input_ticks']}; "
                      f"position={latest_input['before']} -> {latest_input['after']}; "
                      f"run={self.input_totals}", flush=True)
                self.last_input_log = time.monotonic()
            try:
                guard.check()
            except MemoryError as error:
                print("[RL stopped] " + str(error), flush=True)
                self.stopped = True
                return False
            return True

        def _on_rollout_end(self):
            if self.boundary_reached:
                self.padding_steps = trim_terminal_padding(self.model.rollout_buffer, self.real_steps)
            self.update_in_progress = True
            if time.monotonic() - self.last_log >= 5:
                print(f"[RL original] steps={self.num_timesteps - self.padding_steps}; {self.totals}; {guard.describe()}", flush=True)
                self.last_log = time.monotonic()

    vector = model = None
    callback = None
    model_ready = False
    status = "finished"
    last_saved = None
    episode_report = None if resumed is None else resumed.get("training_episode")
    run_dir = Path("runs") / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    session_seed = random.Random(f"{config['seed']}:{run_dir.name}").randrange(2**31)
    print(f"[RL seed] {session_seed}", flush=True)

    def checkpoint():
        nonlocal last_saved
        save_model(model, output, "latest", config, training_episode=episode_report)
        last_saved = (model.num_timesteps, model._n_updates)

    try:
        factories = [partial(OriginalGameEnv, config["environment"], config["rewards"], index,
                             check_resources=guard.check)
                     for index in range(config["n_envs"])]
        vector = DummyVecEnv(factories)
        # DummyVecEnv auto-resets inside step(). Park EVERY terminal there;
        # release it only after the corresponding optimizer/checkpoint succeeds.
        vector.env_method("set_episode_limit", 1)
        model = PPO.load(str(args.resume), env=vector, device="cpu") if resumed else PPO(
            "MlpPolicy", vector, n_steps=config["n_steps"], batch_size=config["batch_size"],
            n_epochs=config["n_epochs"], learning_rate=config["learning_rate"], gamma=config["gamma"],
            ent_coef=config["ent_coef"], policy_kwargs={"net_arch": config["net_arch"]},
            seed=session_seed, device="cpu", verbose=0)
        if resumed:
            model.set_random_seed(session_seed)
            start_archive = output / run_dir / "start.zip"
            copy_checkpoint(args.resume, start_archive)
            print(f"[RL starting checkpoint] {start_archive}", flush=True)
            last_saved = (model.num_timesteps, model._n_updates)
        else:
            # Start near the existing rule behavior while exploring the two preferences.
            with torch.no_grad():
                model.policy.action_net.bias[CombatPreference.BALANCED] = 2.0
        model_ready = resumed is not None
        training_logger = configure(str(output), format_strings=[])
        model.set_logger(training_logger)
        callback = Progress()
        next_save = (model.num_timesteps // config["save_freq"] + 1) * config["save_freq"]
        first_update_saved = False
        episode_start_updates = model._n_updates
        episode_start_fingerprint = parameter_fingerprint(model)
        navigation_retries = 0
        while True:
            rollout_started = time.perf_counter()
            try:
                model.learn(config["n_steps"], callback=callback, reset_num_timesteps=False, progress_bar=False)
            except NavigationStalled as error:
                if navigation_retries >= MAX_NAVIGATION_RETRIES:
                    raise
                if model_ready:
                    checkpoint()
                navigation_retries += 1
                # SB3 performs a real reset on its next learn and discards the
                # interrupted rollout. The environment reuses the same slot.
                model._last_obs = None
                episode_start_updates = model._n_updates
                episode_start_fingerprint = parameter_fingerprint(model)
                print(f"[RL recover] {error}; retry={navigation_retries}/{MAX_NAVIGATION_RETRIES}; "
                      f"accepted={callback.completed_episodes}/{episode_target}", flush=True)
                continue
            # PPO optimized only real rows. Remove parked accounting after learn
            # returns, so its internal rollout loop still finishes exactly once.
            model.num_timesteps -= callback.padding_steps
            callback.padding_accounted = True
            model_ready |= callback.update_in_progress
            callback.update_in_progress = False
            # Terminal trimming changes the logical size. Restore capacity for
            # the next collect_rollouts.reset(), which allocates bounded arrays.
            model.rollout_buffer.buffer_size = config["n_steps"]
            diagnostics = {}
            for name in ("entropy_loss", "approx_kl", "clip_fraction"):
                value = training_logger.name_to_value.get(f"train/{name}")
                if value is not None:
                    diagnostics[name] = round(float(value), 6)
            throughput = callback.real_steps / max(1e-9, time.perf_counter() - rollout_started)
            print(f"[RL update] steps={model.num_timesteps}; steps_per_second={throughput:.1f}; PPO_updates={model._n_updates}; "
                  f"completed={callback.completed_episodes}/{episode_target}; diagnostics={diagnostics}", flush=True)
            if callback.boundary_reached and not callback.stopped:
                previous_episode = episode_report
                archive = run_dir / f"episode_{callback.completed_episodes:02d}.zip"
                episode_report = {"source": "original-ppo-training", "completed_in_session": callback.completed_episodes,
                                  "session_seed": session_seed,
                                  "num_timesteps": model.num_timesteps, "ppo_updates": model._n_updates,
                                  "updates_this_episode": model._n_updates - episode_start_updates,
                                  "parameters_changed": parameter_fingerprint(model) != episode_start_fingerprint,
                                  "progress": episode_progress(callback.last_episode),
                                  "checkpoint": archive.as_posix(),
                                  "metrics": callback.last_episode}
                if previous_episode is not None:
                    episode_report["training_comparison"] = compare_training_episodes(previous_episode, episode_report)
            if model_ready and (not first_update_saved or callback.boundary_reached or model.num_timesteps >= next_save):
                checkpoint()
                first_update_saved = True
                next_save = (model.num_timesteps // config["save_freq"] + 1) * config["save_freq"]
            if callback.stopped:
                status = "memory_limit"
                break
            if callback.boundary_reached:
                accepted = accept_episode(output / "latest.zip", config, model)
                record_episode(output, accepted)
                if "training_comparison" in accepted:
                    print(f"[RL compare/training] {accepted['training_comparison']}; different training rounds", flush=True)
                progress = accepted["progress"]
                print(f"[RL accepted] episode={callback.completed_episodes}; "
                      f"stage={progress['reached_stages']}/{progress['total_stages']}; "
                      f"end={accepted['metrics']['terminal_reason']}; "
                      f"updates={accepted['updates_this_episode']}; reload=OK; sha256=OK; "
                      f"parameters_changed=True; progress={progress}; metrics={accepted['metrics']}", flush=True)
                if episode_limit and callback.completed_episodes >= episode_limit:
                    break
                navigation_retries = 0
                episode_start_updates = model._n_updates
                episode_start_fingerprint = parameter_fingerprint(model)
                vector.env_method("allow_next_episode")
                model._last_obs = None  # Next learn resets only the now-released game.
                print(f"[RL retry] {accepted['metrics']['terminal_reason']} accepted and saved; "
                      "next episode uses the updated PPO weights", flush=True)
    except KeyboardInterrupt:
        status = "stopped"
        print("[RL stopped] User requested stop; an unfinished episode is not accepted", flush=True)
    except MemoryError as error:
        status = type(error).__name__
        print(f"[RL stopped] {status}: {error}", flush=True)
    except Exception:
        status = "failed"
        raise
    finally:
        # Persist weights before closing the adapter: close failures must not
        # prevent a checkpoint. Never publish a half-finished optimizer update.
        try:
            if callback is not None and not callback.padding_accounted:
                model.num_timesteps -= callback.padding_steps
                callback.padding_accounted = True
            if model is not None and model_ready:
                if callback is not None and callback.update_in_progress:
                    print("[RL preserved] optimizer interrupted; keep the last complete checkpoint", flush=True)
                elif last_saved != (model.num_timesteps, model._n_updates):
                    checkpoint()
        except Exception as error:
            status = "checkpoint_failed"
            print(f"[RL save failed] {type(error).__name__}: {error}; preserve existing checkpoint/recovery files", flush=True)
        finally:
            if vector is not None:
                try:
                    vector.close()
                except Exception as error:
                    if status == "finished":
                        status = "close_failed"
                    print(f"[RL close failed] {type(error).__name__}: {error}; checkpoint was handled first", flush=True)
        if (status == "finished" and episode_limit and callback is not None
                and callback.completed_episodes == episode_limit):
            print(f"[RL complete] accepted={callback.completed_episodes}/{episode_target}", flush=True)
        print(f"[RL] {status}; steps={0 if model is None else model.num_timesteps}; ORIGINAL GAME ONLY", flush=True)
    return 0 if status in ("finished", "stopped") else 2


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(PROJECT / "src"))
    raise SystemExit(main(write_log=True))
