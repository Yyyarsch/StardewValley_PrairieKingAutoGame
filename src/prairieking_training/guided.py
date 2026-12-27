"""On-policy residual training. No replay or dependency on saved evaluation traces."""
from collections import deque
from copy import deepcopy
import math

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.buffers import RolloutBuffer
from stable_baselines3.common.utils import explained_variance

from prairieking_training.normalization import CLIP_OBS, EPSILON


def redistribute(rewards, episode_starts, rows):
    """Move just the loss component within each worker's uncommitted rollout, before GAE."""
    weights = np.ones_like(rewards, dtype=np.float32)
    for worker in range(rewards.shape[1]):
        history = deque()
        stage = None
        for step, batch in enumerate(rows):
            meta = batch[worker]
            now = meta["time_ms"]
            if episode_starts[step, worker] or stage != meta["stage"]:
                history.clear()
            stage = meta["stage"]
            if meta["effective"]:
                weights[step, worker] = 2. if meta["stage_hard"] else (.3 if meta.get("deathless_focus") else .5)
                history.append((step, now, meta["wall_entering"]))
            while history and now - history[0][1] > 3000:
                history.popleft()
            for index, (lost_at, category, penalty, loss_stage) in enumerate(meta["losses"]):
                candidates = [(i, math.exp((at - lost_at) / 1000) *
                               (2 if entering and category == "corner_trap" else 1))
                              for i, at, entering in history if stage == loss_stage and 0 <= lost_at - at <= 3000]
                history.clear()
                if not candidates:
                    # A long rule takeover has no eligible tactical choices. Leave its debit intact.
                    if index == 0:
                        weights[step, worker] = 1.
                    continue
                indices, factors = zip(*candidates)
                weights[list(indices), worker] = 4. if index == 0 and meta.get("first_loss") else 3.
                if indices == (step,):
                    continue
                share = penalty / sum(factors)
                # Keep the remainder on the source, including all unrelated rewards.
                for i, factor in candidates:
                    if i != step:
                        rewards[i, worker] += share * factor
                        rewards[step, worker] -= share * factor
    return weights


class GuidedBuffer(RolloutBuffer):
    def reset(self):
        super().reset()
        self.rows = []
        self.raw_obs = np.empty_like(self.observations)

    def record(self, infos, raw_obs, normalizer):
        self.raw_obs[self.pos] = raw_obs
        batch = []
        raw = normalizer.get_original_reward().astype(np.float64)
        for worker, info in enumerate(infos):
            meta = info["guidance"]
            losses = meta["losses"]
            if losses:
                # VecNormalize has scaled and possibly clipped this particular step. Isolate
                # the marginal debit at its original scale, never subtract raw -16 from it.
                total = sum(loss[2] for loss in losses)
                pair = normalizer.normalize_reward(np.array([raw[worker], raw[worker] - total]))
                scale = float(pair[0] - pair[1]) / total
                meta = dict(meta, losses=[(at, label, amount * scale, stage) for at, label, amount, stage in losses])
            batch.append(meta)
        self.rows.append(batch)

    def compute_returns_and_advantage(self, last_values, dones):
        if len(self.rows) != self.buffer_size:
            raise RuntimeError("Missing residual decision metadata")
        adjusted = self.rewards.astype(np.float64)
        weights = redistribute(adjusted, self.episode_starts, self.rows)
        self.rewards[:] = adjusted
        self.sample_weights = self.swap_and_flatten(weights).reshape(-1)
        self.raw_obs = self.swap_and_flatten(self.raw_obs)
        super().compute_returns_and_advantage(last_values, dones)

    def _get_samples(self, batch_inds, env=None):
        batch = super()._get_samples(batch_inds, env)
        return batch, self.to_torch(self.sample_weights[batch_inds]), self.to_torch(self.raw_obs[batch_inds])


class ReferenceActor(torch.nn.Module):
    """Frozen Gaussian actor including the champion's own observation normalization."""
    def __init__(self, policy):
        super().__init__()
        self.net = torch.nn.Sequential(deepcopy(policy.mlp_extractor.policy_net), deepcopy(policy.action_net))
        self.register_buffer("log_std", policy.log_std.detach().clone())
        self.register_buffer("mean", torch.zeros(policy.observation_space.shape, dtype=torch.float64))
        self.register_buffer("std", torch.ones_like(self.mean))
        self.requires_grad_(False)
        self.eval()

    def forward(self, raw):
        obs = ((raw - self.mean) / self.std).clamp(-CLIP_OBS, CLIP_OBS).float()
        return torch.distributions.Normal(self.net(obs), self.log_std.exp())


def weighted_losses(ratio, advantages, errors, weights, clip):
    weights = weights / weights.mean()
    objective = torch.minimum(ratio * advantages, ratio.clamp(1 - clip, 1 + clip) * advantages)
    return -(weights * objective).mean(), (weights * errors.square()).mean()


class GuidedPPO(PPO):
    """Schema 8 uses the SB3 on-policy collector and a weighted clipped Gaussian update."""
    min_action_std = 0.

    @torch.no_grad()
    def enforce_exploration_floor(self):
        if self.min_action_std:
            self.policy.log_std.clamp_(min=math.log(self.min_action_std))

    def _setup_model(self):
        self.rollout_buffer_class = GuidedBuffer
        super()._setup_model()
        with torch.no_grad():
            # Exact rule actions for deterministic inference, Gaussian exploration during sampling.
            self.policy.action_net.weight.zero_()
            self.policy.action_net.bias.zero_()
            self.policy.log_std.fill_(-1.)
        self.reference = ReferenceActor(self.policy)

    def _get_torch_save_params(self):
        modules, variables = super()._get_torch_save_params()
        return [*modules, "reference"], variables

    def anchor(self, champion, stats):
        self.reference = ReferenceActor(champion.policy)
        self.reference.mean.copy_(torch.as_tensor(stats["obs_mean"]))
        self.reference.std.copy_(torch.as_tensor(np.sqrt(stats["obs_var"] + EPSILON)))

    def train(self):
        self.policy.set_training_mode(True)
        optimizer = self.policy.optimizer
        self._update_learning_rate(optimizer)
        clip = self.clip_range(self._current_progress_remaining)
        diagnostics = []
        for _ in range(self.n_epochs):
            for batch, weights, raw in self.rollout_buffer.get(self.batch_size):
                dist = self.policy.get_distribution(batch.observations)
                values = self.policy.predict_values(batch.observations).flatten()
                log_ratio = dist.log_prob(batch.actions) - batch.old_log_prob
                ratio = log_ratio.exp()
                adv = batch.advantages
                adv = (adv - adv.mean()) / (adv.std() + 1e-8)
                policy, value = weighted_losses(ratio, adv, values - batch.returns, weights, clip)
                entropy = -dist.entropy().mean()
                kl = torch.distributions.kl_divergence(dist.distribution, self.reference(raw)).sum(-1).mean()
                loss = policy + self.vf_coef * value + self.ent_coef * entropy + self.kl_coef * kl
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm, error_if_nonfinite=True)
                optimizer.step()
                self.enforce_exploration_floor()
                with torch.no_grad():
                    diagnostics.append([kl.item(), (ratio - 1 - log_ratio).mean().item(),
                                        ((ratio - 1).abs() > clip).float().mean().item(), entropy.item(),
                                        policy.item(), value.item()])
            self._n_updates += 1
        for name, number in zip(("reference_kl", "approx_kl", "clip_fraction", "entropy_loss",
                                 "policy_gradient_loss", "value_loss"), np.mean(diagnostics, axis=0)):
            self.logger.record("train/" + name, number)
        buffer = self.rollout_buffer
        self.logger.record("train/explained_variance", explained_variance(buffer.values.flatten(), buffer.returns.flatten()))
        applied = np.clip(buffer.actions, -1, 1)
        for i, (mean, std) in enumerate(zip(applied.mean(axis=0), applied.std(axis=0))):
            self.logger.record(f"train/action_mean_{i}", mean)
            self.logger.record(f"train/action_std_{i}", std)
