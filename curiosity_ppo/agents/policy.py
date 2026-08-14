"""Actor-critic network. Identical in both arms of the experiment."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from curiosity_ppo.envs.mountaincar import N_ACTIONS, OBS_DIM

HIDDEN_DIM = 64


class ActorCritic(nn.Module):
    """Two tanh hidden layers of 64 units, shared trunk, separate heads.

    Deliberately the same small network for the baseline and the curiosity
    condition: if the arms differed in capacity, a difference in outcome would
    not be attributable to curiosity.
    """

    def __init__(
        self,
        obs_dim: int = OBS_DIM,
        n_actions: int = N_ACTIONS,
        hidden_dim: int = HIDDEN_DIM,
        seed: int | None = None,
    ):
        super().__init__()
        # Action sampling draws from a generator owned by this network rather
        # than from Torch's global RNG. With the global RNG, two agents built
        # from the same seed still diverge as soon as anything else in the
        # process consumes a random number, which makes a "reproducible" run
        # reproducible only by accident of execution order.
        self.generator = torch.Generator()
        if seed is not None:
            self.generator.manual_seed(seed)

        self.trunk = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
        )
        self.actor_head = nn.Linear(hidden_dim, n_actions)
        self.critic_head = nn.Linear(hidden_dim, 1)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.trunk(obs)
        return self.actor_head(features), self.critic_head(features).squeeze(-1)

    @torch.no_grad()
    def act(self, states: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Sample actions for a batch of ``(num_envs, obs_dim)`` states.

        One batched forward pass per environment step, rather than one pass per
        environment, is what makes vectorised rollout collection cheap enough to
        be worth doing on CPU.
        """
        obs = torch.as_tensor(states, dtype=torch.float32)
        logits, values = self.forward(obs)
        probs = torch.softmax(logits, dim=-1)
        actions = torch.multinomial(probs, num_samples=1, generator=self.generator).squeeze(-1)
        log_probs = Categorical(logits=logits).log_prob(actions)
        return actions.numpy(), log_probs.numpy(), values.numpy()

    @torch.no_grad()
    def greedy_act(self, states: np.ndarray) -> np.ndarray:
        """Argmax actions, used only by the held-out evaluation in eval.py."""
        obs = torch.as_tensor(states, dtype=torch.float32)
        logits, _ = self.forward(obs)
        return logits.argmax(dim=-1).numpy()

    @torch.no_grad()
    def value(self, states: np.ndarray) -> np.ndarray:
        obs = torch.as_tensor(states, dtype=torch.float32)
        _, values = self.forward(obs)
        return values.numpy()

    def evaluate_actions(
        self, obs: torch.Tensor, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits, values = self.forward(obs)
        dist = Categorical(logits=logits)
        return dist.log_prob(actions), dist.entropy(), values
