"""PPO with an optional curiosity hook.

Attaching an :class:`~curiosity_ppo.curiosity.icm.ICMModule` is the *only*
difference between the two arms of the experiment. Everything downstream of the
stored reward -- advantage estimation, the clipped objective, the value loss,
the optimiser -- is byte-for-byte the same code on both paths, so a measured
difference between arms can only come from the intrinsic reward term.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from curiosity_ppo.agents.buffer import RolloutBuffer
from curiosity_ppo.agents.policy import ActorCritic
from curiosity_ppo.envs.mountaincar import OBS_DIM, true_next_observations


class PPOAgent:
    def __init__(
        self,
        env,
        icm=None,
        eta: float = 0.0,
        n_steps: int = 256,
        num_envs: int = 8,
        lr: float = 3e-4,
        clip_eps: float = 0.2,
        c1: float = 0.5,
        c2: float = 0.01,
        k_epochs: int = 10,
        gamma: float = 0.99,
        lam: float = 0.95,
        batch_size: int = 64,
        max_grad_norm: float = 0.5,
        bootstrap_on_timeout: bool = True,
        seed: int | None = None,
        rng: np.random.Generator | None = None,
    ):
        self.env = env
        self.icm = icm
        self.eta = eta
        self.n_steps = n_steps
        self.num_envs = num_envs
        self.clip_eps = clip_eps
        self.c1 = c1
        self.c2 = c2
        self.k_epochs = k_epochs
        self.gamma = gamma
        self.lam = lam
        self.batch_size = batch_size
        self.max_grad_norm = max_grad_norm
        self.bootstrap_on_timeout = bootstrap_on_timeout
        self.rng = rng if rng is not None else np.random.default_rng(seed)

        self.policy = ActorCritic(seed=seed)
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=lr)

        obs, _ = self.env.reset(seed=[seed + i for i in range(num_envs)] if seed is not None else None)
        self.state = np.asarray(obs, dtype=np.float32)

        # Extrinsic return of the episode currently in progress, per environment.
        self._running_return = np.zeros(num_envs, dtype=np.float64)
        self.episode_returns: list[float] = []
        self.total_env_steps = 0

    def collect_rollout(self) -> tuple[RolloutBuffer, dict]:
        buffer = RolloutBuffer(self.n_steps, self.num_envs, OBS_DIM)
        self.episode_returns = []
        intrinsic_rewards: list[np.ndarray] = []
        icm_states, icm_actions, icm_next_states = [], [], []

        for _ in range(self.n_steps):
            state = self.state
            actions, log_probs, values = self.policy.act(state)
            next_obs, extrinsic, terminated, truncated, info = self.env.step(actions)

            # Under SAME_STEP autoreset, next_obs is already the reset state on a
            # terminal step; the real successor is needed for both curiosity and
            # timeout bootstrapping.
            true_next = true_next_observations(np.asarray(next_obs, dtype=np.float32), terminated, truncated, info)
            extrinsic = np.asarray(extrinsic, dtype=np.float32)
            reward = extrinsic.copy()

            if self.icm is not None:
                r_i = self.icm.compute_intrinsic_reward(state, actions, true_next)
                reward = reward + self.eta * r_i
                intrinsic_rewards.append(r_i)
                icm_states.append(state.copy())
                icm_actions.append(actions.copy())
                icm_next_states.append(true_next.copy())

            done = np.logical_or(terminated, truncated)

            # A 200-step timeout is not a real terminal state: the car simply ran
            # out of clock. Cutting the value target there would teach the critic
            # that the world ends at step 200. Bootstrap through the cut instead,
            # while still ending the GAE trace so credit does not leak across the
            # episode boundary.
            if self.bootstrap_on_timeout and np.any(truncated):
                idx = np.flatnonzero(truncated & ~terminated)
                if idx.size:
                    reward[idx] += self.gamma * self.policy.value(true_next[idx])

            buffer.add(state, actions, reward, log_probs, values, done.astype(np.float32))

            self._running_return += extrinsic
            for i in np.flatnonzero(done):
                self.episode_returns.append(float(self._running_return[i]))
                self._running_return[i] = 0.0

            self.state = np.asarray(next_obs, dtype=np.float32)
            self.total_env_steps += self.num_envs

        buffer.compute_gae(self.policy.value(self.state), gamma=self.gamma, lam=self.lam)

        rollout_info = {
            "mean_intrinsic_reward": float(np.mean(intrinsic_rewards)) if intrinsic_rewards else 0.0,
            "icm_states": icm_states,
            "icm_actions": icm_actions,
            "icm_next_states": icm_next_states,
        }
        return buffer, rollout_info

    def update(self, buffer: RolloutBuffer, rollout_info: dict) -> dict:
        policy_losses, value_losses, entropies, clip_fractions = [], [], [], []

        for _ in range(self.k_epochs):
            for states, actions, old_log_probs, advantages, returns in buffer.get_minibatches(
                self.batch_size, self.rng
            ):
                log_probs, entropy, values = self.policy.evaluate_actions(states, actions)

                ratio = torch.exp(log_probs - old_log_probs)
                surr1 = ratio * advantages
                surr2 = torch.clamp(ratio, 1 - self.clip_eps, 1 + self.clip_eps) * advantages
                policy_loss = -torch.min(surr1, surr2).mean()
                value_loss = nn.functional.mse_loss(values, returns)
                entropy_mean = entropy.mean()

                loss = policy_loss + self.c1 * value_loss - self.c2 * entropy_mean

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.optimizer.step()

                policy_losses.append(float(policy_loss.item()))
                value_losses.append(float(value_loss.item()))
                entropies.append(float(entropy_mean.item()))
                with torch.no_grad():
                    clip_fractions.append(float(((ratio - 1.0).abs() > self.clip_eps).float().mean().item()))

        icm_stats = {"icm_loss": 0.0, "forward_loss": 0.0, "inverse_loss": 0.0}
        if self.icm is not None and rollout_info["icm_states"]:
            icm_stats = self.icm.update(
                np.concatenate(rollout_info["icm_states"], axis=0),
                np.concatenate(rollout_info["icm_actions"], axis=0),
                np.concatenate(rollout_info["icm_next_states"], axis=0),
                rng=self.rng,
            )

        return {
            "policy_loss": float(np.mean(policy_losses)),
            "value_loss": float(np.mean(value_losses)),
            "entropy": float(np.mean(entropies)),
            "clip_fraction": float(np.mean(clip_fractions)),
            "mean_intrinsic_reward": rollout_info["mean_intrinsic_reward"],
            **icm_stats,
        }
