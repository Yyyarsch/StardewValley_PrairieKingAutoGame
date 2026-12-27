"""Small NumPy-only inference reader. No training, downloads or keyboard output."""

from datetime import datetime
import hashlib
from io import BytesIO
from itertools import islice
import json
import math
from pathlib import Path
import sys
import zipfile

import numpy as np

from . import has_survival_selection
from .real_observation import WallClock, encode_observation, metadata, pressure_features, validate_native
from .state import Scene, TacticalAction
from .policy import RulePolicy

RESIDUAL_FORMAT = "prairieking.numpy_residual_v1"
POLICY_FORMAT = "prairieking.numpy_tactical_v3"


class PolicyUnavailable(ValueError):
    pass


class LegacyActor(PolicyUnavailable):
    pass


def model_root():
    return Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parents[2]


def read_manifest(path):
    path = Path(path)
    if path.stat().st_size > 131072:
        raise PolicyUnavailable("模型清单超过大小限制")
    document = json.loads(path.read_text(encoding="utf-8"))
    if document.get("format") in ("prairieking.numpy_actor.original.v1", "prairieking.numpy_rule_preferences.v1",
                                  "prairieking.numpy_tactical_v2"):
        raise LegacyActor("旧模型与归一化战术模型不兼容")
    residual = document.get("format") == RESIDUAL_FORMAT
    if (document.get("schema") != (4 if residual else 3) or document.get("format") not in (POLICY_FORMAT, RESIDUAL_FORMAT)
            or document.get("observation") != metadata(8 if residual else 7)):
        raise PolicyUnavailable("模型特征或动作版本不兼容；不能直接使用导航或其他版本模型")
    layers = document.get("layers")
    if (type(layers) is not list or not 1 <= len(layers) <= 2
            or any(type(size) is not int or not 8 <= size <= 256 for size in layers)):
        raise PolicyUnavailable("不支持的模型网络结构")
    clip = document.get("clip_obs")
    if type(clip) not in (int, float) or not math.isfinite(clip) or not 0 < clip <= 100:
        raise PolicyUnavailable("模型缺少有效的归一化裁剪范围")
    if type(document.get("num_timesteps")) is not int or document["num_timesteps"] <= 0:
        raise PolicyUnavailable("模型没有有效训练步数")
    engine = document.get("engine")
    if (type(engine) is not dict or type(engine.get("game_version")) is not str
            or type(engine.get("game_sha256")) is not str or len(engine["game_sha256"]) != 64):
        raise PolicyUnavailable("模型缺少原版游戏来源版本")
    for key, low, high in (("action_repeat", 1, 8), ("max_steps", 0, 0)):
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
        keys = {f"{kind}{index}" for index in range(count) for kind in ("w", "b")} | {
            "obs_mean", "obs_std", "clip_obs"}
        with zipfile.ZipFile(BytesIO(raw)) as archive:
            entries = archive.infolist()
            if (len(entries) != len(keys) or sum(item.file_size for item in entries) > 2097152
                    or {item.filename for item in entries} != {key + ".npy" for key in keys}):
                raise PolicyUnavailable("模型权重归档结构无效")
        self.residual = self.document["format"] == RESIDUAL_FORMAT
        self.wall_clock = WallClock()
        self.size = self.document["observation"]["shape"][0]
        dimensions = [self.size, *self.document["layers"], 5 if self.residual else len(TacticalAction)]
        self.weights = []
        with np.load(BytesIO(raw), allow_pickle=False) as arrays:
            if set(arrays.files) != keys:
                raise PolicyUnavailable("模型参数集合不完整")
            self.obs_mean, self.obs_std = arrays["obs_mean"], arrays["obs_std"]
            clip = arrays["clip_obs"]
            if (any(a.shape != (self.size,) or a.dtype != (np.float64 if self.residual else np.float32) or not np.isfinite(a).all()
                    for a in (self.obs_mean, self.obs_std))
                    or np.any(self.obs_std <= 0) or clip.shape != () or clip.dtype != np.float32
                    or float(clip) != self.document["clip_obs"]):
                raise PolicyUnavailable("模型归一化参数无效")
            self.obs_mean.setflags(write=False)
            self.obs_std.setflags(write=False)
            self.clip_obs = float(clip)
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
        self.tactic = None
        self.previous_time = None
        self.previous_run = None
        self.reported_version = None
        self.progression = RulePolicy()
        self.description = (f"RL 模型 {self.path.parent.name} / {self.document['num_timesteps']} 步"
                            "（规则操作，模型调整战斗取舍）")

    def predict(self, observation):
        values = np.asarray(observation, dtype=np.float32)
        if values.shape != (self.size,) or not np.isfinite(values).all() or np.any(np.abs(values) > 1):
            raise PolicyUnavailable("推理特征不满足训练契约")
        values = np.clip((values - self.obs_mean) / self.obs_std, -self.clip_obs, self.clip_obs).astype(np.float32, copy=False)
        for index, (weight, bias) in enumerate(self.weights):
            # Tiny single-state matrices: avoid a BLAS thread pool in the GUI process.
            values = np.einsum("ij,j->i", weight, values, optimize=False) + bias
            if index + 1 != len(self.weights):
                values = np.tanh(values)
        if not np.isfinite(values).all():
            raise PolicyUnavailable("模型输出含非有限数值")
        return np.clip(values, -1, 1) if self.residual else TacticalAction(int(np.argmax(values)))

    def validate_state(self, state):
        try:
            validate_native(state.native)
        except (ValueError, KeyError, TypeError, OverflowError) as error:
            raise PolicyUnavailable("状态桥模型字段缺失或不兼容") from error
        current = state.native.get("game_version")
        expected = self.document["engine"]["game_version"]
        if current != expected and current != self.reported_version:
            self.reported_version = current
            if sys.stdout is not None:
                print(f"[草原之王] 游戏 {current}，模型来源 {expected}，状态字段已验证")

    def choose(self, state):
        residual = getattr(self, "residual", False)
        if residual:
            wall_ms = self.wall_clock.update(state)
        if state.scene is not Scene.BATTLE or state.player is None:
            self.tactic = self.previous_time = None
            return self.progression.choose(state, command_seconds=self.period, tactic=None if residual else TacticalAction.BALANCED)
        self.validate_state(state)
        try:
            options = {"residual": True} if residual else {}
            decision = self.progression.plan(state, age=0.0, command_seconds=self.period, **options)
            if (decision.residual is None if residual else not decision.rl_effective):
                self.tactic = self.previous_time = None
                return decision.action_for(None if residual else TacticalAction.BALANCED)
            gap = None if self.previous_time is None else state.captured_at - self.previous_time
            if self.previous_run != state.run_key or self.tactic is None or gap is None or not 0 <= gap < self.period:
                features = {"pressure": pressure_features(state, wall_ms)} if residual else {}
                self.tactic = self.predict(encode_observation(state, decision.context, **features))
                self.previous_run, self.previous_time = state.run_key, state.captured_at
            if residual:
                return self.progression.residual_action(state, decision, self.tactic, command_seconds=self.period,
                                                        dps_aim=self.document.get("dps_aim") is True)
            if self.document.get("dps_aim") is True:
                return self.progression.tactical_action(state, decision, self.tactic, command_seconds=self.period)
        except (ValueError, KeyError, TypeError, ArithmeticError, IndexError) as error:
            raise PolicyUnavailable("模型推理失败或状态字段无效") from error
        return decision.action_for(self.tactic)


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
        except LegacyActor:
            continue
        if has_survival_selection(document):
            ranked.append((timestamp, path))
    if not ranked:
        return RulePolicy(), "本机没有通过生存评估的模型，当前使用原有规则"
    _, path = max(ranked, key=lambda item: (item[0], str(item[1])))
    policy = ModelPolicy(path)
    return policy, policy.description + "；本次启动固定此模型，更新后重新启动生效"


def desktop_policy(root=None):
    """Only interactive desktop startup may recover from a broken actor."""
    try:
        return load_policy(root)
    except Exception as error:
        return RulePolicy(), f"模型校验失败，已切换纯规则模式（{str(error)[:100]}）"
