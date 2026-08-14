"""Tests for advantage estimation.

GAE is the easiest place in a PPO implementation to be subtly wrong and still
produce plausible-looking learning curves, so it is checked against an
independent scalar reference implementation and against closed-form cases.
"""

import numpy as np
import pytest

from curiosity_ppo.agents.buffer import RolloutBuffer


def reference_gae(rewards, values, dones, last_value, gamma, lam):
    """Deliberately naive single-environment GAE, written from the definition."""
    n = len(rewards)
    advantages = [0.0] * n
    gae = 0.0
    next_value = last_value
    for t in reversed(range(n)):
        not_done = 1.0 - dones[t]
        delta = rewards[t] + gamma * next_value * not_done - values[t]
        gae = delta + gamma * lam * not_done * gae
        advantages[t] = gae
        next_value = values[t]
    return advantages


def _fill(buffer, rewards, values, dones, obs_dim=2):
    n_steps, num_envs = rewards.shape
    for t in range(n_steps):
        buffer.add(
            np.zeros((num_envs, obs_dim), dtype=np.float32),
            np.zeros(num_envs, dtype=np.int64),
            rewards[t],
            np.zeros(num_envs, dtype=np.float32),
            values[t],
            dones[t],
        )


def test_gae_matches_scalar_reference_implementation():
    rng = np.random.default_rng(0)
    n_steps = 32
    rewards = rng.normal(size=(n_steps, 1)).astype(np.float32)
    values = rng.normal(size=(n_steps, 1)).astype(np.float32)
    dones = (rng.random((n_steps, 1)) < 0.1).astype(np.float32)
    last_value = np.array([0.37], dtype=np.float32)

    buffer = RolloutBuffer(n_steps, 1, 2)
    _fill(buffer, rewards, values, dones)
    buffer.compute_gae(last_value, gamma=0.99, lam=0.95)

    expected = reference_gae(
        rewards[:, 0].tolist(), values[:, 0].tolist(), dones[:, 0].tolist(), 0.37, 0.99, 0.95
    )
    assert np.allclose(buffer.advantages[:, 0], expected, atol=1e-5)


def test_gae_environments_are_independent():
    """The vectorised sweep must treat each environment as its own trajectory.
    If the environment axis leaked, column 1 would not match a solo run."""
    rng = np.random.default_rng(1)
    n_steps, num_envs = 24, 4
    rewards = rng.normal(size=(n_steps, num_envs)).astype(np.float32)
    values = rng.normal(size=(n_steps, num_envs)).astype(np.float32)
    dones = (rng.random((n_steps, num_envs)) < 0.15).astype(np.float32)
    last_values = rng.normal(size=num_envs).astype(np.float32)

    vec = RolloutBuffer(n_steps, num_envs, 2)
    _fill(vec, rewards, values, dones)
    vec.compute_gae(last_values, gamma=0.99, lam=0.95)

    for e in range(num_envs):
        solo = RolloutBuffer(n_steps, 1, 2)
        _fill(solo, rewards[:, e : e + 1], values[:, e : e + 1], dones[:, e : e + 1])
        solo.compute_gae(last_values[e : e + 1], gamma=0.99, lam=0.95)
        assert np.allclose(vec.advantages[:, e], solo.advantages[:, 0], atol=1e-5)


def test_done_flag_cuts_the_credit_trace():
    """A reward after a terminal step must not be credited to actions before it."""
    n_steps = 4
    rewards = np.array([[0.0], [0.0], [0.0], [100.0]], dtype=np.float32)
    values = np.zeros((n_steps, 1), dtype=np.float32)
    dones = np.array([[0.0], [1.0], [0.0], [0.0]], dtype=np.float32)

    buffer = RolloutBuffer(n_steps, 1, 2)
    _fill(buffer, rewards, values, dones)
    buffer.compute_gae(np.zeros(1, dtype=np.float32), gamma=0.99, lam=0.95)

    assert buffer.advantages[0, 0] == pytest.approx(0.0, abs=1e-6)
    assert buffer.advantages[1, 0] == pytest.approx(0.0, abs=1e-6)
    assert buffer.advantages[3, 0] == pytest.approx(100.0, abs=1e-4)


def test_returns_equal_advantages_plus_values():
    rng = np.random.default_rng(2)
    n_steps, num_envs = 16, 3
    rewards = rng.normal(size=(n_steps, num_envs)).astype(np.float32)
    values = rng.normal(size=(n_steps, num_envs)).astype(np.float32)
    dones = np.zeros((n_steps, num_envs), dtype=np.float32)

    buffer = RolloutBuffer(n_steps, num_envs, 2)
    _fill(buffer, rewards, values, dones)
    buffer.compute_gae(np.zeros(num_envs, dtype=np.float32))
    assert np.allclose(buffer.returns, buffer.advantages + values, atol=1e-5)


def test_constant_reward_gives_uninformative_advantages():
    """MountainCar's failure mode, in miniature: with a constant reward and a
    converged critic every action looks equally good, so the normalised
    advantages -- which is what PPO actually optimises -- carry no signal."""
    n_steps, num_envs = 20, 2
    rewards = -np.ones((n_steps, num_envs), dtype=np.float32)
    values = np.zeros((n_steps, num_envs), dtype=np.float32)
    dones = np.zeros((n_steps, num_envs), dtype=np.float32)

    buffer = RolloutBuffer(n_steps, num_envs, 2)
    _fill(buffer, rewards, values, dones)
    buffer.compute_gae(np.zeros(num_envs, dtype=np.float32))

    # Every environment sees the identical advantage profile.
    assert np.allclose(buffer.advantages[:, 0], buffer.advantages[:, 1], atol=1e-6)


def test_minibatches_cover_every_sample_exactly_once():
    n_steps, num_envs, batch_size = 8, 4, 5
    buffer = RolloutBuffer(n_steps, num_envs, 2)
    rewards = np.zeros((n_steps, num_envs), dtype=np.float32)
    _fill(buffer, rewards, rewards.copy(), rewards.copy())
    buffer.compute_gae(np.zeros(num_envs, dtype=np.float32))

    seen = 0
    for states, *_ in buffer.get_minibatches(batch_size, np.random.default_rng(0)):
        seen += states.shape[0]
    assert seen == n_steps * num_envs


def test_get_minibatches_requires_gae_first():
    buffer = RolloutBuffer(4, 1, 2)
    with pytest.raises(RuntimeError):
        list(buffer.get_minibatches(2, np.random.default_rng(0)))


def test_buffer_rejects_overfill():
    buffer = RolloutBuffer(1, 1, 2)
    args = (np.zeros((1, 2)), np.zeros(1), np.zeros(1), np.zeros(1), np.zeros(1), np.zeros(1))
    buffer.add(*args)
    with pytest.raises(IndexError):
        buffer.add(*args)
