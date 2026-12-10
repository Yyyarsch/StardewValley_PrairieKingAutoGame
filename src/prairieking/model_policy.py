"""Small NumPy-only inference reader. No training, downloads or keyboard output."""

from datetime import datetime
import hashlib
from io import BytesIO
from itertools import islice
import json
from pathlib import Path
import sys
import zipfile

import numpy as np

from . import has_survival_selection
from .real_observation import OBSERVATION_SIZE, encode_frame, stack_frames, metadata
from .state import CombatPreference, Scene
from .policy import RulePolicy

POLICY_FORMAT = "prairieking.numpy_rule_preferences.v1"


class PolicyUnavailable(ValueError):
    pass


class LegacyDirectActor(PolicyUnavailable):
    pass


def model_root():
    return Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parents[2]


def read_manifest(path):
    path = Path(path)
    if path.stat().st_size > 131072:
        raise PolicyUnavailable("模型清单超过大小限制")
    document = json.loads(path.read_text(encoding="utf-8"))
    if document.get("format") == "prairieking.numpy_actor.original.v1":
        raise LegacyDirectActor("旧模型直接输出按键，与规则优化模型不兼容")
    if (document.get("schema") != 1 or document.get("format") != POLICY_FORMAT
            or document.get("observation") != metadata()):
        raise PolicyUnavailable("模型特征或动作版本不兼容；不能直接使用导航或其他版本模型")
    layers = document.get("layers")
    if (type(layers) is not list or not 1 <= len(layers) <= 2
            or any(type(size) is not int or not 8 <= size <= 128 for size in layers)):
        raise PolicyUnavailable("不支持的模型网络结构")
    if type(document.get("num_timesteps")) is not int or document["num_timesteps"] <= 0:
        raise PolicyUnavailable("模型没有有效训练步数")
    engine = document.get("engine")
    if (type(engine) is not dict or type(engine.get("game_version")) is not str
            or type(engine.get("game_sha256")) is not str or len(engine["game_sha256"]) != 64):
        raise PolicyUnavailable("模型缺少原版游戏来源版本")
    for key, low, high in (("action_repeat", 1, 8), ("max_steps", 0, 200000)):
        if type(document.get(key)) is not int or not low <= document[key] <= high:
            raise PolicyUnavailable("模型缺少有效决策时间契约")
    try:
        created = datetime.fromisoformat(document["exported_at"])
        if created.tzinfo is None:
            raise ValueError("timezone missing")
    except (KeyError, TypeError, ValueError) as error:
        raise PolicyUnavailable("模型缺少有效导出时间") from error
    checksum = document.get("sha256")
    if (type(checksum) is not str or len(checksum) != 64
            or any(char not in "0123456789abcdef" for char in checksum)):
        raise PolicyUnavailable("模型缺少 SHA256")
    return document, created.timestamp()


class ModelPolicy:
    """Pinned actor for this app launch; exports have no pickle or Python objects."""

    def __init__(self, path):
        self.path = Path(path).resolve()
        self.document, _ = read_manifest(self.path)
        artifact = self.path.with_suffix(".npz")
        if artifact.stat().st_size > 2097152:
            raise PolicyUnavailable("模型权重超过大小限制")
        raw = artifact.read_bytes()
        if hashlib.sha256(raw).hexdigest() != self.document["sha256"]:
            raise PolicyUnavailable("模型权重与 JSON 不匹配，请在文件传输结束后再启动")
        count = len(self.document["layers"]) + 1
        keys = {f"{kind}{index}" for index in range(count) for kind in ("w", "b")}
        with zipfile.ZipFile(BytesIO(raw)) as archive:
            entries = archive.infolist()
            if (len(entries) != len(keys) or sum(item.file_size for item in entries) > 2097152
                    or {item.filename for item in entries} != {key + ".npy" for key in keys}):
                raise PolicyUnavailable("模型权重归档结构无效")
        dimensions = [OBSERVATION_SIZE, *self.document["layers"], len(CombatPreference)]
        self.weights = []
        with np.load(BytesIO(raw), allow_pickle=False) as arrays:
            if set(arrays.files) != keys:
                raise PolicyUnavailable("模型参数集合不完整")
            for index, (inputs, outputs) in enumerate(zip(dimensions, dimensions[1:])):
                weight, bias = arrays[f"w{index}"], arrays[f"b{index}"]
                if (weight.shape != (outputs, inputs) or bias.shape != (outputs,)
                        or weight.dtype != np.float32 or bias.dtype != np.float32
                        or not np.isfinite(weight).all() or not np.isfinite(bias).all()):
                    raise PolicyUnavailable("模型参数形状、类型或数值无效")
                weight.setflags(write=False)
                bias.setflags(write=False)
                self.weights.append((weight, bias))
        self.period = self.document["action_repeat"] / 60
        self.previous_frame = None
        self.preference = None
        self.previous_time = None
        self.previous_run = None
        self.progression = RulePolicy()
        self.description = (f"RL 模型 {self.path.parent.name} / {self.document['num_timesteps']} 步"
                            "（规则操作，模型调整战斗取舍）")

    def predict(self, observation):
        values = np.asarray(observation, dtype=np.float32)
        if values.shape != (OBSERVATION_SIZE,) or not np.isfinite(values).all() or np.any(np.abs(values) > 1):
            raise PolicyUnavailable("推理特征不满足训练契约")
        for index, (weight, bias) in enumerate(self.weights):
            # Tiny single-state matrices: avoid a BLAS thread pool in the GUI process.
            values = np.einsum("ij,j->i", weight, values, optimize=False) + bias
            if index + 1 != len(self.weights):
                values = np.tanh(values)
        if not np.isfinite(values).all():
            raise PolicyUnavailable("模型输出含非有限数值")
        return CombatPreference(int(np.argmax(values)))

    def validate_state(self, state):
        if type(state.native) is not dict or state.native.get("origin") != "stardew-original":
            raise PolicyUnavailable("模型需要状态桥 0.4.2 的完整原版状态；已暂停按键")
        if state.native.get("game_version") != self.document["engine"]["game_version"]:
            raise PolicyUnavailable("模型与当前游戏版本不同，已暂停按键")

    def choose(self, state):
        if state.scene is not Scene.BATTLE or state.player is None:
            self.preference = self.previous_time = self.previous_frame = None
            if state.scene is Scene.EXIT and state.player is not None:
                self.validate_state(state)
            return self.progression.choose(state)
        self.validate_state(state)
        gap = None if self.previous_time is None else state.captured_at - self.previous_time
        if (self.previous_run == state.run_key and self.preference is not None
                and gap is not None and 0 <= gap < self.period):
            return self.progression.choose(state, preference=self.preference, command_seconds=self.period)
        try:
            frame = encode_frame(state.native)
        except (ValueError, KeyError, TypeError) as error:
            raise PolicyUnavailable("原版模型状态字段不完整或无效，已暂停按键") from error
        previous = self.previous_frame if self.previous_run == state.run_key and gap is not None and 0 <= gap < .3 else None
        self.preference = self.predict(stack_frames(frame, previous))
        self.previous_frame = frame
        self.previous_run, self.previous_time = state.run_key, state.captured_at
        return self.progression.choose(state, preference=self.preference, command_seconds=self.period)


def load_policy(root=None):
    """Select the newest local actor promoted by the survival evaluation."""
    root = model_root() if root is None else Path(root)
    candidates = list(islice((root / "build" / "rl").glob("*/policy.json"), 65))
    standalone = root / "models" / "policy.json"
    if standalone.is_file():
        candidates.append(standalone)
    if len(candidates) > 64:
        raise PolicyUnavailable("本机模型目录超过 64 份，请归档旧版本")
    ranked = []
    for path in candidates:
        try:
            document, timestamp = read_manifest(path)
        except LegacyDirectActor:
            continue
        if has_survival_selection(document):
            ranked.append((timestamp, path))
    if not ranked:
        return RulePolicy(), "本机没有通过生存评估的模型，当前使用原有规则"
    _, path = max(ranked, key=lambda item: (item[0], str(item[1])))
    policy = ModelPolicy(path)
    return policy, policy.description + "；本次启动固定此模型，更新后重新启动生效"
