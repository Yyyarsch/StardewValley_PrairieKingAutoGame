"""Checkpoint VecNormalize statistics in a bounded, pickle-free ZIP member."""

from io import BytesIO
import hashlib
from zipfile import BadZipFile, ZipFile

import numpy as np

from prairieking.real_observation import OBSERVATION_SIZE, RESIDUAL_SIZE

MEMBER = "vecnormalize.npz"
CLIP_OBS, CLIP_REWARD, EPSILON = 5.0, 10.0, 1e-8
OBS_SHAPE = (OBSERVATION_SIZE,)
STAT_SHAPES = dict(obs_mean=OBS_SHAPE, obs_var=OBS_SHAPE, obs_count=(),
                   ret_mean=(), ret_var=(), ret_count=(), clip_obs=(), clip_reward=(), epsilon=(), gamma=())


def snapshot(normalizer):
    values = {"obs_mean": normalizer.obs_rms.mean, "obs_var": normalizer.obs_rms.var,
              "obs_count": normalizer.obs_rms.count, "ret_mean": normalizer.ret_rms.mean,
              "ret_var": normalizer.ret_rms.var, "ret_count": normalizer.ret_rms.count,
              **{key: getattr(normalizer, key) for key in ("clip_obs", "clip_reward", "epsilon", "gamma")}}
    return {key: np.array(value, dtype=np.float64, copy=True) for key, value in values.items()}


def set_stats(normalizer, stats):
    for prefix, rms in (("obs", normalizer.obs_rms), ("ret", normalizer.ret_rms)):
        rms.mean = stats[prefix + "_mean"].copy()
        rms.var = stats[prefix + "_var"].copy()
        rms.count = float(stats[prefix + "_count"])


def make_normalizer(vector, gamma, stats=None, *, training=True):
    from stable_baselines3.common.vec_env import VecNormalize
    if vector is None:
        if training or stats is None:
            raise ValueError("Detached normalization requires frozen checkpoint statistics")
        # SB3 normalizes observations without a bound VecEnv. No game or
        # placeholder environment is needed for evaluation and actor export.
        from gymnasium import spaces
        from stable_baselines3.common.running_mean_std import RunningMeanStd
        shape = stats["obs_mean"].shape
        normalizer = VecNormalize.__new__(VecNormalize)
        normalizer.__setstate__({
            "obs_rms": RunningMeanStd(shape=shape), "ret_rms": RunningMeanStd(),
            "observation_space": spaces.Box(-1, 1, shape=shape, dtype=np.float32),
            "norm_obs_keys": None,
            "training": False, "norm_reward": False, "norm_obs": True,
            "clip_obs": CLIP_OBS, "clip_reward": CLIP_REWARD, "epsilon": EPSILON, "gamma": gamma,
        })
    else:
        normalizer = VecNormalize(vector, training=training, norm_obs=True, norm_reward=training,
                                  clip_obs=CLIP_OBS, clip_reward=CLIP_REWARD, epsilon=EPSILON, gamma=gamma)
    if stats is not None:
        validate_stats(stats, gamma, normalizer.observation_space.shape)
        set_stats(normalizer, stats)
    return normalizer


def validate_stats(stats, gamma, obs_shape=OBS_SHAPE):
    if obs_shape not in (OBS_SHAPE, (RESIDUAL_SIZE,)):
        raise ValueError("Invalid observation shape")
    if set(stats) != set(STAT_SHAPES):
        raise ValueError("Incomplete VecNormalize statistics")
    for name, shape in STAT_SHAPES.items():
        if name in ("obs_mean", "obs_var"):
            shape = obs_shape
        value = stats[name]
        if value.dtype != np.float64 or value.shape != shape or not np.isfinite(value).all():
            raise ValueError(f"Invalid VecNormalize statistic: {name}")
    if (np.any(stats["obs_var"] < 0) or stats["ret_var"] < 0
            or any(stats[name] <= 0 for name in ("obs_count", "ret_count"))
            or tuple(float(stats[key]) for key in ("clip_obs", "clip_reward", "epsilon", "gamma"))
            != (CLIP_OBS, CLIP_REWARD, EPSILON, gamma)):
        raise ValueError("Invalid VecNormalize variance, count or configuration")


def encode_stats(stats, gamma):
    shape = stats["obs_mean"].shape
    validate_stats(stats, gamma, shape)
    stream = BytesIO()
    np.savez_compressed(stream, **stats)
    data = stream.getvalue()
    return data, manifest(data, shape)


def manifest(data, shape=OBS_SHAPE):
    return {"format": "vecnormalize-npz-v1", "sha256": hashlib.sha256(data).hexdigest(),
            "obs_shape": list(shape), "clip_obs": CLIP_OBS,
            "clip_reward": CLIP_REWARD, "epsilon": EPSILON, "finite": True}


def read_stats(archive, document):
    """Validate the ZIP member against its own hash and the saved configuration."""
    try:
        with ZipFile(archive) as model:
            if model.namelist().count(MEMBER) != 1 or model.getinfo(MEMBER).file_size > 32768:
                raise ValueError("Missing or oversized VecNormalize member")
            data = model.read(MEMBER)
        shape = (RESIDUAL_SIZE,) if document["config"].get("schema") == 8 else OBS_SHAPE
        if document.get("normalization") != manifest(data, shape):
            raise ValueError("VecNormalize statistics and manifest do not match")
        with ZipFile(BytesIO(data)) as stats_archive:
            entries = stats_archive.infolist()
            expected = {key + ".npy" for key in STAT_SHAPES}
            if (len(entries) != len(expected) or set(stats_archive.namelist()) != expected
                    or sum(e.file_size for e in entries) > 32768):
                raise ValueError("Invalid VecNormalize archive entries")
        with np.load(BytesIO(data), allow_pickle=False) as arrays:
            stats = {name: arrays[name] for name in STAT_SHAPES}
        validate_stats(stats, document["config"]["gamma"], shape)
        return stats
    except (BadZipFile, KeyError, TypeError) as error:
        raise ValueError("Invalid VecNormalize checkpoint data") from error
