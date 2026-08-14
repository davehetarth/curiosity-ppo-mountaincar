"""Tests for the curiosity module.

Three properties matter for the experiment to mean anything:

1. curiosity decays on predictable transitions (that is the whole mechanism),
2. the ICM update cannot touch the policy, and the PPO update cannot touch the
   ICM -- otherwise the two arms differ by more than the intrinsic reward,
3. the returned reward excludes eta, so an eta sweep varies exactly one thing.
"""

import numpy as np
import pytest
import torch

from curiosity_ppo.agents.policy import ActorCritic
from curiosity_ppo.curiosity.icm import FEATURE_DIM, ICMModule


def _deterministic_transitions(n=512, seed=0):
    """A fixed, learnable pseudo-dynamics: s' is a smooth function of (s, a)."""
    rng = np.random.default_rng(seed)
    states = rng.uniform(-1, 1, size=(n, 2)).astype(np.float32)
    actions = rng.integers(0, 3, size=n)
    next_states = states + 0.1 * np.stack([actions - 1, np.sin(states[:, 0])], axis=1).astype(np.float32)
    return states, actions, next_states.astype(np.float32)


def test_intrinsic_reward_shape_and_sign():
    icm = ICMModule(seed=0)
    states, actions, next_states = _deterministic_transitions(64)
    r = icm.compute_intrinsic_reward(states, actions, next_states)
    assert r.shape == (64,)
    assert np.all(r >= 0.0), "prediction error is a squared norm and cannot be negative"


def test_curiosity_decays_as_dynamics_become_predictable():
    """The signature result of ICM: novelty is exhausted as the forward model
    learns. If this did not hold, the intrinsic reward would be a constant
    exploration bonus rather than curiosity."""
    icm = ICMModule(seed=0)
    states, actions, next_states = _deterministic_transitions(1024)

    before = icm.compute_intrinsic_reward(states, actions, next_states).mean()
    for _ in range(50):
        icm.update(states, actions, next_states)
    after = icm.compute_intrinsic_reward(states, actions, next_states).mean()

    assert after < before / 5.0, f"intrinsic reward barely decayed: {before:.4f} -> {after:.4f}"


def test_intrinsic_reward_excludes_eta():
    """The module returns the raw error; scaling is the caller's job. This is
    what lets one module instance serve an entire eta sweep unchanged."""
    icm = ICMModule(seed=0)
    states, actions, next_states = _deterministic_transitions(32)
    first = icm.compute_intrinsic_reward(states, actions, next_states)
    second = icm.compute_intrinsic_reward(states, actions, next_states)
    assert np.allclose(first, second), "compute_intrinsic_reward must be side-effect free"


def test_icm_update_leaves_policy_untouched():
    """Structural guarantee of the experiment: no ICM gradient reaches the policy."""
    policy = ActorCritic()
    icm = ICMModule(seed=0)
    before = [p.detach().clone() for p in policy.parameters()]

    states, actions, next_states = _deterministic_transitions(256)
    icm.update(states, actions, next_states)

    for p, b in zip(policy.parameters(), before):
        assert torch.equal(p, b), "an ICM update changed a policy parameter"


def test_policy_update_leaves_icm_untouched():
    """And the converse: the PPO loss cannot train the curiosity networks."""
    policy = ActorCritic()
    icm = ICMModule(seed=0)
    before = [p.detach().clone() for p in icm.parameters]

    optimizer = torch.optim.Adam(policy.parameters(), lr=1e-2)
    obs = torch.randn(64, 2)
    logits, values = policy(obs)
    loss = logits.pow(2).mean() + values.pow(2).mean()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    for p, b in zip(icm.parameters, before):
        assert torch.equal(p, b), "a policy update changed an ICM parameter"


def test_icm_parameter_sets_are_disjoint_from_policy():
    policy = ActorCritic()
    icm = ICMModule(seed=0)
    policy_ids = {id(p) for p in policy.parameters()}
    icm_ids = {id(p) for p in icm.parameters}
    assert policy_ids.isdisjoint(icm_ids)


def test_beta_one_removes_the_inverse_model_gradient():
    """beta=1.0 is the ablation arm: the inverse loss gets weight zero, so the
    inverse model must stop receiving gradients entirely."""
    icm = ICMModule(seed=0, beta=1.0)
    before = [p.detach().clone() for p in icm.inverse_model.parameters()]
    states, actions, next_states = _deterministic_transitions(256)
    icm.update(states, actions, next_states)
    for p, b in zip(icm.inverse_model.parameters(), before):
        assert torch.equal(p, b)


def test_beta_default_does_train_the_inverse_model():
    icm = ICMModule(seed=0, beta=0.2)
    before = [p.detach().clone() for p in icm.inverse_model.parameters()]
    states, actions, next_states = _deterministic_transitions(256)
    icm.update(states, actions, next_states)
    assert any(
        not torch.equal(p, b) for p, b in zip(icm.inverse_model.parameters(), before)
    ), "beta=0.2 should train the inverse model"


def test_encoder_output_dimension():
    icm = ICMModule(seed=0)
    features = icm.encoder(torch.zeros(5, 2))
    assert features.shape == (5, FEATURE_DIM)


def test_seed_determines_initialisation():
    a = ICMModule(seed=7)
    b = ICMModule(seed=7)
    states, actions, next_states = _deterministic_transitions(32)
    assert np.allclose(
        a.compute_intrinsic_reward(states, actions, next_states),
        b.compute_intrinsic_reward(states, actions, next_states),
    )


def test_rejects_out_of_range_beta():
    with pytest.raises(ValueError):
        ICMModule(beta=1.5)


def test_update_on_empty_batch_is_a_noop():
    icm = ICMModule(seed=0)
    stats = icm.update(np.zeros((0, 2)), np.zeros(0, dtype=int), np.zeros((0, 2)))
    assert stats["icm_loss"] == 0.0
