"""On-policy rollout storage with GAE, over a ``(T, num_envs)`` time-env grid."""

from __future__ import annotations

import numpy as np
import torch


class RolloutBuffer:
    """Stores one PPO rollout and turns it into advantages and minibatches.

    Everything is stored with an explicit environment axis. ``num_envs == 1`` is
    not a special case, it is just the narrowest grid, which removes the
    sequential-versus-vectorised branch that would otherwise need testing twice.
    """

    def __init__(self, n_steps: int, num_envs: int, obs_dim: int):
        self.n_steps = n_steps
        self.num_envs = num_envs

        self.states = np.zeros((n_steps, num_envs, obs_dim), dtype=np.float32)
        self.actions = np.zeros((n_steps, num_envs), dtype=np.int64)
        self.rewards = np.zeros((n_steps, num_envs), dtype=np.float32)
        self.log_probs = np.zeros((n_steps, num_envs), dtype=np.float32)
        self.values = np.zeros((n_steps, num_envs), dtype=np.float32)
        self.dones = np.zeros((n_steps, num_envs), dtype=np.float32)

        self.advantages: np.ndarray | None = None
        self.returns: np.ndarray | None = None
        self._ptr = 0

    def add(self, states, actions, rewards, log_probs, values, dones) -> None:
        t = self._ptr
        if t >= self.n_steps:
            raise IndexError("rollout buffer is full")
        self.states[t] = states
        self.actions[t] = actions
        self.rewards[t] = rewards
        self.log_probs[t] = log_probs
        self.values[t] = values
        self.dones[t] = dones
        self._ptr += 1

    def compute_gae(self, last_values: np.ndarray, gamma: float = 0.99, lam: float = 0.95) -> None:
        """Backward GAE sweep, vectorised over the environment axis.

        ``delta_t = r_t + gamma * V(s_{t+1}) * (1 - done_t) - V(s_t)`` and
        ``A_t = delta_t + gamma * lam * (1 - done_t) * A_{t+1}``. The recursion
        is elementwise over environments, so the same loop handles any
        ``num_envs`` without a branch.
        """
        n = self._ptr
        advantages = np.zeros((n, self.num_envs), dtype=np.float32)
        gae = np.zeros(self.num_envs, dtype=np.float32)
        next_values = np.asarray(last_values, dtype=np.float32).reshape(self.num_envs)

        for t in reversed(range(n)):
            not_done = 1.0 - self.dones[t]
            delta = self.rewards[t] + gamma * next_values * not_done - self.values[t]
            gae = delta + gamma * lam * not_done * gae
            advantages[t] = gae
            next_values = self.values[t]

        self.advantages = advantages
        self.returns = advantages + self.values[:n]

    def get_minibatches(self, batch_size: int, rng: np.random.Generator):
        """Yield shuffled minibatches with the environment axis flattened away.

        Advantages are normalised once over the whole rollout rather than per
        minibatch, so the normalisation does not depend on ``batch_size``.
        """
        if self.advantages is None:
            raise RuntimeError("call compute_gae() before get_minibatches()")

        n = self._ptr * self.num_envs
        states = torch.as_tensor(self.states[: self._ptr].reshape(n, -1))
        actions = torch.as_tensor(self.actions[: self._ptr].reshape(n))
        old_log_probs = torch.as_tensor(self.log_probs[: self._ptr].reshape(n))
        returns = torch.as_tensor(self.returns.reshape(n))

        advantages = self.advantages.reshape(n)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        advantages = torch.as_tensor(advantages)

        indices = rng.permutation(n)
        for start in range(0, n, batch_size):
            idx = indices[start : start + batch_size]
            yield states[idx], actions[idx], old_log_probs[idx], advantages[idx], returns[idx]
