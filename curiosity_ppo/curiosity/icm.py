"""Intrinsic Curiosity Module (Pathak et al., 2017), adapted to a 2-D state.

Three networks trained together on the agent's own transitions:

* an encoder ``phi(s)`` mapping raw state to a feature space,
* a forward model predicting ``phi(s_{t+1})`` from ``[phi(s_t), a_t]``,
* an inverse model predicting ``a_t`` from ``[phi(s_t), phi(s_{t+1})]``.

The intrinsic reward is the forward model's prediction error, so the agent is
paid for reaching states whose consequences it cannot yet predict. The inverse
model exists to shape ``phi``: features that cannot be used to recover the
action the agent took are, by construction, features the agent does not control,
and the paper's argument is that those should not generate curiosity.

Deviation from the paper: the encoder is an MLP, not a CNN, because
MountainCar's observation is two real numbers rather than an image.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from curiosity_ppo.envs.mountaincar import N_ACTIONS, OBS_DIM

FEATURE_DIM = 32
ENCODER_HIDDEN = 64
FORWARD_HIDDEN = 64
INVERSE_HIDDEN = 32


class ICMModule:
    """Curiosity module owning its own parameters and optimiser.

    The module is deliberately *not* an ``nn.Module`` attached to the policy.
    Keeping a separate optimiser over a disjoint parameter list is what
    guarantees the two learning problems stay decoupled: no gradient of the PPO
    loss can reach the ICM networks, and no gradient of the ICM loss can reach
    the policy. That is enforced structurally here and checked by
    ``tests/test_icm.py::test_icm_update_leaves_policy_untouched``.

    ``compute_intrinsic_reward`` returns the *raw* prediction error and does not
    apply the intrinsic weight ``eta``. The caller scales it. This means one
    module instance produces identical rewards regardless of the eta being
    swept, so an eta sweep varies exactly one thing.
    """

    def __init__(
        self,
        obs_dim: int = OBS_DIM,
        n_actions: int = N_ACTIONS,
        feature_dim: int = FEATURE_DIM,
        lr: float = 1e-3,
        beta: float = 0.2,
        seed: int | None = None,
    ):
        if not 0.0 <= beta <= 1.0:
            raise ValueError(f"beta must be in [0, 1], got {beta}")
        if seed is not None:
            torch.manual_seed(seed)

        self.n_actions = n_actions
        self.feature_dim = feature_dim
        self.beta = beta

        self.encoder = nn.Sequential(
            nn.Linear(obs_dim, ENCODER_HIDDEN),
            nn.ReLU(),
            nn.Linear(ENCODER_HIDDEN, feature_dim),
        )
        self.forward_model = nn.Sequential(
            nn.Linear(feature_dim + n_actions, FORWARD_HIDDEN),
            nn.ReLU(),
            nn.Linear(FORWARD_HIDDEN, feature_dim),
        )
        self.inverse_model = nn.Sequential(
            nn.Linear(2 * feature_dim, INVERSE_HIDDEN),
            nn.ReLU(),
            nn.Linear(INVERSE_HIDDEN, n_actions),
        )

        self.parameters = (
            list(self.encoder.parameters())
            + list(self.forward_model.parameters())
            + list(self.inverse_model.parameters())
        )
        self.optimizer = torch.optim.Adam(self.parameters, lr=lr)
        self.ce_loss = nn.CrossEntropyLoss()

    def _one_hot(self, actions: torch.Tensor) -> torch.Tensor:
        return nn.functional.one_hot(actions, num_classes=self.n_actions).float()

    def _tensors(self, states, actions, next_states):
        return (
            torch.as_tensor(np.asarray(states), dtype=torch.float32),
            torch.as_tensor(np.asarray(actions), dtype=torch.long),
            torch.as_tensor(np.asarray(next_states), dtype=torch.float32),
        )

    @torch.no_grad()
    def compute_intrinsic_reward(self, states, actions, next_states) -> np.ndarray:
        """Raw curiosity reward ``0.5 * ||phi_hat(s') - phi(s')||^2`` per transition.

        Accepts a batch of shape ``(N, obs_dim)`` and returns shape ``(N,)``.
        The eta scaling from the paper is applied by the caller, not here.
        """
        s, a, s_next = self._tensors(states, actions, next_states)
        phi = self.encoder(s)
        phi_next = self.encoder(s_next)
        predicted = self.forward_model(torch.cat([phi, self._one_hot(a)], dim=-1))
        return (0.5 * (predicted - phi_next).pow(2).sum(dim=-1)).numpy()

    def update(self, states, actions, next_states, n_epochs: int = 1, batch_size: int = 256, rng=None) -> dict:
        """Fit the three networks on one rollout's transitions.

        ``L = (1 - beta) * L_inverse + beta * L_forward``. beta=0.2 is the
        paper's default; beta=1.0 removes the inverse model's influence on the
        features entirely and is the ablation arm.
        """
        s, a, s_next = self._tensors(states, actions, next_states)
        n = s.shape[0]
        if n == 0:
            return {"icm_loss": 0.0, "forward_loss": 0.0, "inverse_loss": 0.0}

        forward_losses, inverse_losses, total_losses = [], [], []
        for _ in range(n_epochs):
            order = rng.permutation(n) if rng is not None else np.arange(n)
            for start in range(0, n, batch_size):
                idx = torch.as_tensor(order[start : start + batch_size], dtype=torch.long)
                phi = self.encoder(s[idx])
                phi_next = self.encoder(s_next[idx])
                one_hot = self._one_hot(a[idx])

                predicted_next = self.forward_model(torch.cat([phi, one_hot], dim=-1))
                forward_loss = 0.5 * (predicted_next - phi_next).pow(2).sum(dim=-1).mean()

                action_logits = self.inverse_model(torch.cat([phi, phi_next], dim=-1))
                inverse_loss = self.ce_loss(action_logits, a[idx])

                loss = (1.0 - self.beta) * inverse_loss + self.beta * forward_loss

                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

                forward_losses.append(float(forward_loss.item()))
                inverse_losses.append(float(inverse_loss.item()))
                total_losses.append(float(loss.item()))

        return {
            "icm_loss": float(np.mean(total_losses)),
            "forward_loss": float(np.mean(forward_losses)),
            "inverse_loss": float(np.mean(inverse_losses)),
        }

    def state_dict(self) -> dict:
        return {
            "encoder": self.encoder.state_dict(),
            "forward_model": self.forward_model.state_dict(),
            "inverse_model": self.inverse_model.state_dict(),
        }
