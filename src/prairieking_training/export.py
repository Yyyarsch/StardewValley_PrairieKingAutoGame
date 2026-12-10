"""Export original-game PPO actor weights only. No environment, paths or credentials."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys


def export_actor(model, output, bundle):
    import numpy as np
    import torch
    from gymnasium import spaces
    from stable_baselines3.common.torch_layers import FlattenExtractor
    from prairieking.real_observation import OBSERVATION_SIZE, metadata
    from prairieking.model_policy import POLICY_FORMAT, ModelPolicy
    from prairieking.state import CombatPreference
    if (bundle.get("origin") != "stardew-original" or bundle.get("observation") != metadata()
            or model.observation_space.shape != (OBSERVATION_SIZE,)
            or not isinstance(model.action_space, spaces.Discrete) or model.action_space.n != len(CombatPreference)
            or type(model.policy.features_extractor) is not FlattenExtractor):
        raise ValueError("Only real original-game actors are exported; simulated checkpoints are rejected")
    sizes = bundle["config"]["net_arch"]
    layers = list(model.policy.mlp_extractor.policy_net.children())
    if (len(layers) != len(sizes) * 2 or type(model.policy.action_net) is not torch.nn.Linear
            or any(type(layers[i*2]) is not torch.nn.Linear or type(layers[i*2+1]) is not torch.nn.Tanh
                   for i in range(len(sizes)))):
        raise ValueError("Unsupported actor architecture")
    arrays = {}
    for index, layer in enumerate([layers[i*2] for i in range(len(sizes))] + [model.policy.action_net]):
        arrays[f"w{index}"] = layer.weight.detach().cpu().numpy().astype(np.float32, copy=True)
        arrays[f"b{index}"] = layer.bias.detach().cpu().numpy().astype(np.float32, copy=True)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    pending = output / ".policy.pending.npz"
    manifest = pending.with_suffix(".json")
    if pending.exists() or manifest.exists():
        raise ValueError("Another export is pending; preserve its files before retrying")
    created = []
    try:
        with pending.open("xb") as stream:
            created.append(pending)
            np.savez_compressed(stream, **arrays)
        env = bundle["config"]["environment"]
        document = {"schema": 1, "format": POLICY_FORMAT, "observation": metadata(),
            "layers": sizes, "num_timesteps": bundle["num_timesteps"], "action_repeat": env["action_repeat"],
            "max_steps": env["max_steps"], "exported_at": datetime.now(timezone.utc).isoformat(),
            "sha256": hashlib.sha256(pending.read_bytes()).hexdigest(), "source_sha256": bundle["sha256"],
            "source_checkpoint": bundle["source_checkpoint"], "evaluation": bundle.get("evaluation"),
            "engine": bundle["config"]["engine"]}
        with manifest.open("x", encoding="utf-8") as stream:
            created.append(manifest)
            json.dump(document, stream, indent=2)
        actor = ModelPolicy(manifest)
        observations = np.random.default_rng(60817).uniform(-1, 1, (32, OBSERVATION_SIZE)).astype(np.float32)
        expected = model.predict(observations, deterministic=True)[0]
        actual = np.stack([actor.predict(o) for o in observations])
        if not np.array_equal(expected, actual):
            raise ValueError("Actor export differs from PPO; nothing published")
        document["export_action_agreement_samples"] = 32
        manifest.write_text(json.dumps(document, indent=2), encoding="utf-8")
        os.replace(pending, output / "policy.npz")
        os.replace(manifest, output / "policy.json")
        print(f"[RL export] {output / 'policy.npz'} + policy.json; original actor only", flush=True)
    finally:
        for path in created:
            if path.exists():
                path.unlink()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    args = parser.parse_args(argv)
    from stable_baselines3 import PPO
    import torch
    from prairieking import has_survival_selection
    from prairieking_training.train import read_bundle
    from prairieking_training.memory import MemoryGuard
    document = read_bundle(args.model)
    if not has_survival_selection(document):
        parser.error("Promote a trained model with evaluate.py --promote before exporting it")
    torch.set_num_threads(document["config"]["torch_threads"])
    MemoryGuard(document["config"]).check(force=True)
    model = PPO.load(str(args.model), device="cpu")
    export_actor(model, args.model.resolve().parent, document)
    return 0


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    raise SystemExit(main())
