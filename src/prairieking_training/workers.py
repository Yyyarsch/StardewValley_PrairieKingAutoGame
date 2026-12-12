"""Relay recoverable original navigation stalls through SB3's worker protocol."""

import numpy as np
from stable_baselines3.common.vec_env import SubprocVecEnv

from prairieking_training.env import NavigationStalled, OriginalGameEnv


STALL_INFO = "original_navigation_stalled"


class TrainingWorkerEnv(OriginalGameEnv):
    def _stall_signal(self, error):
        # SB3's worker protocol needs a shaped observation. The parent rejects
        # this reply before VecNormalize or PPO can consume it.
        return np.zeros(self.observation_space.shape, dtype=self.observation_space.dtype), {STALL_INFO: str(error)}

    def reset(self, *, seed=None, options=None):
        try:
            return super().reset(seed=seed, options=options)
        except NavigationStalled as error:
            return self._stall_signal(error)

    def step(self, tactic):
        try:
            return super().step(tactic)
        except NavigationStalled as error:
            observation, info = self._stall_signal(error)
            return observation, 0.0, False, False, info


class RecoverableSubprocVecEnv(SubprocVecEnv):
    @staticmethod
    def _check_stalls(infos, operation):
        stalls = [f"worker={index}, {operation}: {info[STALL_INFO]}"
                  for index, info in enumerate(infos) if STALL_INFO in info]
        if stalls:
            raise NavigationStalled(" | ".join(stalls))

    def reset(self):
        observations = super().reset()
        self._check_stalls(self.reset_infos, "reset")
        return observations

    def step_wait(self):
        result = super().step_wait()
        self._check_stalls(result[3], "step")
        # SB3 also resets finished workers inside step_wait.
        self._check_stalls(self.reset_infos, "automatic reset")
        return result
