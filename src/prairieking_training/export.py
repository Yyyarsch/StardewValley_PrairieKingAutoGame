"""Export original-game PPO actor weights only. No environment, paths or credentials."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys


def export_actor(model, output, bundle, normalization):
    import numpy as np
    import torch
    from gymnasium import spaces
    from stable_baselines3.common.torch_layers import FlattenExtractor
    from prairieking.real_observation import metadata
    from prairieking.model_policy import POLICY_FORMAT, RESIDUAL_FORMAT, ModelPolicy
    from prairieking.state import TacticalAction
    from prairieking_training.normalization import make_normalizer
    schema = bundle["config"].get("schema", 7)
    residual = schema == 8
    spec = metadata(schema)
    size = spec["shape"][0]
    space = model.action_space
    valid_actions = (isinstance(space, spaces.Box) and space.shape == (5,) and np.all(space.low == -1)
                     and np.all(space.high == 1) if residual
                     else isinstance(space, spaces.Discrete) and space.n == len(TacticalAction))
    if (bundle.get("origin") != "stardew-original" or bundle.get("observation") != spec
            or model.observation_space.shape != (size,) or not valid_actions
            or type(model.policy.features_extractor) is not FlattenExtractor):
        raise ValueError("Only real original-game actors are exported; simulated checkpoints are rejected")
    sizes = bundle["config"]["net_arch"]["pi"]
    normalizer = make_normalizer(None, bundle["config"]["gamma"], normalization, training=False)
    layers = list(model.policy.mlp_extractor.policy_net.children())
    if (len(layers) != len(sizes) * 2 or type(model.policy.action_net) is not torch.nn.Linear
            or any(type(layers[i*2]) is not torch.nn.Linear or type(layers[i*2+1]) is not torch.nn.Tanh
                   for i in range(len(sizes)))):
        raise ValueError("Unsupported actor architecture")
    precision = np.float64 if residual else np.float32
    arrays = {"obs_mean": normalization["obs_mean"].astype(precision),
              "obs_std": np.sqrt(normalization["obs_var"] + normalizer.epsilon).astype(precision),
              "clip_obs": np.array(normalizer.clip_obs, dtype=np.float32)}
    if (not np.isfinite(arrays["obs_mean"]).all() or not np.isfinite(arrays["obs_std"]).all()
            or np.any(arrays["obs_std"] <= 0)):
        raise ValueError("Invalid float32 observation normalization")
    for index, layer in enumerate([layers[i*2] for i in range(len(sizes))] + [model.policy.action_net]):
        arrays[f"w{index}"] = layer.weight.detach().cpu().numpy().astype(np.float32, copy=True)
        arrays[f"b{index}"] = layer.bias.detach().cpu().numpy().astype(np.float32, copy=True)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    pending = output / ".policy.pending.npz"
    manifest = pending.with_suffix(".json")
    published = output / "policy.npz"
    published_manifest = published.with_suffix(".json")
    if not pending.exists() and manifest.is_file() and published.is_file():
        # A previous export may have moved the verified weights before its manifest.
        staged_document = json.loads(manifest.read_text(encoding="utf-8"))
        if (staged_document.get("export_action_agreement_samples") == 32
                and hashlib.sha256(published.read_bytes()).hexdigest() == staged_document.get("sha256")):
            os.replace(manifest, published_manifest)
    if pending.exists() or manifest.exists():
        raise ValueError("Another export is pending; preserve its files before retrying")
    created = []
    try:
        with pending.open("xb") as stream:
            created.append(pending)
            np.savez_compressed(stream, **arrays)
        env = bundle["config"]["environment"]
        document = {"schema": 4 if residual else 3, "format": RESIDUAL_FORMAT if residual else POLICY_FORMAT,
            "observation": spec, "clip_obs": normalizer.clip_obs,
            "dps_aim": bundle["config"]["rewards"].get("stage_dps_bonus", 0) > 0,
            "layers": sizes, "num_timesteps": bundle["num_timesteps"], "action_repeat": env["action_repeat"],
            "max_steps": env["max_steps"], "exported_at": datetime.now(timezone.utc).isoformat(),
            "sha256": hashlib.sha256(pending.read_bytes()).hexdigest(), "source_sha256": bundle["sha256"],
            "source_checkpoint": bundle["source_checkpoint"], "evaluation": bundle.get("evaluation"),
            "engine": bundle["config"]["engine"]}
        with manifest.open("x", encoding="utf-8") as stream:
            created.append(manifest)
            json.dump(document, stream, indent=2)
        actor = ModelPolicy(manifest)
        observations = np.random.default_rng(60817).uniform(-1, 1, (32, size)).astype(np.float32)
        expected = model.predict(normalizer.normalize_obs(observations), deterministic=True)[0]
        actual = np.stack([actor.predict(o) for o in observations])
        if residual:
            error = float(np.max(np.abs(expected - actual)))
            if expected.shape != (32, 5) or not error < 1e-6:
                raise ValueError(f"Residual actor export error {error}; nothing published")
            document["max_action_error"] = error
        elif not np.array_equal(expected, actual):
            raise ValueError("Actor export differs from PPO; nothing published")
        document["export_action_agreement_samples"] = 32
        manifest.write_text(json.dumps(document, indent=2), encoding="utf-8")
        os.replace(pending, published)
        os.replace(manifest, published_manifest)
        print(f"[RL export] {output / 'policy.npz'} + policy.json; original actor only", flush=True)
    finally:
        for path in created:
            if path.exists():
                path.unlink()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    args = parser.parse_args(argv)
    import torch
    from prairieking import has_survival_selection
    from prairieking_training.train import load_verified_model, read_bundle
    from prairieking_training.memory import MemoryGuard
    from prairieking_training.normalization import read_stats
    document = read_bundle(args.model)
    if not has_survival_selection(document):
        parser.error("Promote a trained model with evaluate.py --promote before exporting it")
    if document["config"].get("schema") == 8:
        from prairieking_training.evaluate import holdout_checks
        from prairieking_training.evaluate import RELEASE_SEEDS
        from prairieking_training.pipeline import HOLDOUT_REPORT, HOLDOUT_SEEDS, RELEASE_REPORT, matches_holdout
        for name, seeds in ((HOLDOUT_REPORT, HOLDOUT_SEEDS), (RELEASE_REPORT, RELEASE_SEEDS)):
            report = json.loads((args.model.resolve().parent / name).read_text(encoding="utf8"))
            if (not matches_holdout(report, document["sha256"], seeds) or not report["holdout"]["passed"]
                    or not all(holdout_checks(report["optimized"], report["baseline"], document).values())):
                parser.error(f"The residual champion needs a matching successful {name} before desktop export")
    torch.set_num_threads(document["config"]["torch_threads"])
    MemoryGuard(document["config"]).check(force=True)
    model = load_verified_model(args.model, document)
    export_actor(model, args.model.resolve().parent, document, read_stats(args.model, document))
    return 0


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    raise SystemExit(main())
