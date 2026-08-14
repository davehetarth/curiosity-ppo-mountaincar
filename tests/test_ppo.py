"""Tests for the agent and the experiment's control conditions.

The central claim of the study is that the two arms differ *only* by the
intrinsic reward. ``test_arms_are_identical_when_eta_is_zero`` is the test that
actually holds that claim up: with eta=0 the curiosity arm must reproduce the
baseline bit for bit.
"""

import numpy as np
import pytest
import torch

from curiosity_ppo.agents.ppo import PPOAgent
from curiosity_ppo.config import RunConfig
from curiosity_ppo.curiosity.icm import ICMModule
from curiosity_ppo.envs.mountaincar import make_vec_env
from curiosity_ppo.utils.seeding import set_seed


def _agent(num_envs=2, n_steps=16, icm=None, eta=0.0, seed=0, **kwargs):
    rng = set_seed(seed)
    env = make_vec_env(num_envs, seed=seed)
    return PPOAgent(
        env, icm=icm, eta=eta, n_steps=n_steps, num_envs=num_envs, seed=seed, rng=rng, **kwargs
    )


def test_rollout_shapes():
    agent = _agent(num_envs=3, n_steps=8)
    buffer, info = agent.collect_rollout()
    assert buffer.states.shape == (8, 3, 2)
    assert buffer.actions.shape == (8, 3)
    assert buffer.advantages.shape == (8, 3)
    assert info["mean_intrinsic_reward"] == 0.0
    agent.env.close()


def test_update_returns_finite_statistics():
    agent = _agent(num_envs=2, n_steps=32)
    buffer, info = agent.collect_rollout()
    stats = agent.update(buffer, info)
    for key in ("policy_loss", "value_loss", "entropy", "clip_fraction"):
        assert np.isfinite(stats[key]), f"{key} was not finite"
    agent.env.close()


def test_episode_returns_track_extrinsic_reward_only():
    """Curiosity must not inflate the number we report. The intrinsic bonus
    changes what the agent optimises; it must not change the score."""
    icm = ICMModule(seed=0)
    agent = _agent(num_envs=4, n_steps=210, icm=icm, eta=100.0)
    _, info = agent.collect_rollout()

    assert info["mean_intrinsic_reward"] > 0.0, "curiosity arm produced no intrinsic reward"
    assert agent.episode_returns, "no episode completed in 210 steps of a 200-step task"
    for r in agent.episode_returns:
        assert r == pytest.approx(-200.0) or r > -200.0
        assert r <= 0.0, "a MountainCar return can never be positive"
    agent.env.close()


def test_arms_are_identical_when_eta_is_zero():
    """The experiment's control. Attaching a curiosity module with eta=0 must
    leave the learned policy exactly equal to the baseline's -- if it does not,
    the two arms differ by something other than the intrinsic reward and no
    comparison between them is valid."""
    baseline = _agent(num_envs=2, n_steps=32, seed=3)
    b_buffer, b_info = baseline.collect_rollout()
    baseline.update(b_buffer, b_info)

    curious = _agent(num_envs=2, n_steps=32, seed=3, icm=ICMModule(seed=3), eta=0.0)
    c_buffer, c_info = curious.collect_rollout()
    curious.update(c_buffer, c_info)

    assert np.allclose(b_buffer.rewards, c_buffer.rewards)
    for p, q in zip(baseline.policy.parameters(), curious.policy.parameters()):
        assert torch.allclose(p, q, atol=1e-7), "eta=0 curiosity arm diverged from the baseline"

    baseline.env.close()
    curious.env.close()


def test_nonzero_eta_changes_the_stored_reward():
    """The other half of the control: with eta>0 the reward must actually move."""
    baseline = _agent(num_envs=2, n_steps=32, seed=4)
    b_buffer, _ = baseline.collect_rollout()

    curious = _agent(num_envs=2, n_steps=32, seed=4, icm=ICMModule(seed=4), eta=1.0)
    c_buffer, _ = curious.collect_rollout()

    assert not np.allclose(b_buffer.rewards, c_buffer.rewards)
    baseline.env.close()
    curious.env.close()


def test_same_seed_reproduces_the_same_rollout():
    """Two same-seeded agents must agree even though one of them has already
    consumed random numbers, which is why action sampling uses a per-policy
    generator rather than Torch's global RNG."""
    a = _agent(num_envs=2, n_steps=16, seed=11)
    ba, _ = a.collect_rollout()
    b = _agent(num_envs=2, n_steps=16, seed=11)
    bb, _ = b.collect_rollout()
    assert np.array_equal(ba.actions, bb.actions)
    assert np.allclose(ba.states, bb.states)
    a.env.close()
    b.env.close()


def test_different_seeds_diverge():
    a = _agent(num_envs=2, n_steps=16, seed=11)
    b = _agent(num_envs=2, n_steps=16, seed=12)
    ba, _ = a.collect_rollout()
    bb, _ = b.collect_rollout()
    assert not np.array_equal(ba.actions, bb.actions)
    a.env.close()
    b.env.close()


def test_timeout_bootstrapping_only_changes_timeout_steps():
    """With bootstrapping on, the reward on a truncation step picks up a
    gamma*V(s_final) term; every other step must be untouched."""
    plain = _agent(num_envs=2, n_steps=205, seed=5, bootstrap_on_timeout=False)
    p_buffer, _ = plain.collect_rollout()

    boot = _agent(num_envs=2, n_steps=205, seed=5, bootstrap_on_timeout=True)
    b_buffer, _ = boot.collect_rollout()

    differing = ~np.isclose(p_buffer.rewards, b_buffer.rewards)
    assert differing.any(), "no timeout occurred, so the test proved nothing"
    assert np.all(b_buffer.dones[differing] == 1.0), "a non-terminal step was modified"

    plain.env.close()
    boot.env.close()


def test_baseline_config_forces_eta_to_zero():
    """A results file that records a non-zero eta on a baseline run would be a
    lie about what was run, so the config object refuses to hold one."""
    assert RunConfig(condition="ppo", eta=2.0).eta == 0.0
    assert RunConfig(condition="ppo_icm", eta=2.0).eta == 2.0


def test_run_id_is_unique_per_arm():
    a = RunConfig(condition="ppo", seed=0, tag="t").run_id
    b = RunConfig(condition="ppo_icm", seed=0, tag="t", eta=2.0).run_id
    c = RunConfig(condition="ppo_icm", seed=0, tag="t", eta=0.1).run_id
    assert len({a, b, c}) == 3
