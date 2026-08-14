"""Tests for the environment layer.

The point of these is not to re-test Gymnasium. It is to pin the two properties
this study actually depends on: that a failing episode returns exactly -200 (the
flat-reward regime the whole experiment is about), and that the vectorised
autoreset convention hands back real transitions rather than fabricated ones.
"""

import numpy as np
import pytest

from curiosity_ppo.envs.mountaincar import (
    FAILURE_RETURN,
    MAX_EPISODE_STEPS,
    N_ACTIONS,
    OBS_DIM,
    make_env,
    make_vec_env,
    true_next_observations,
)


def test_single_env_shapes_and_reward():
    env = make_env(seed=0)
    obs, _ = env.reset(seed=0)
    assert obs.shape == (OBS_DIM,)
    assert env.action_space.n == N_ACTIONS

    _, reward, _, _, _ = env.step(0)
    assert reward == -1.0, "MountainCar must pay exactly -1 per step; the study assumes it"
    env.close()


def test_failing_episode_returns_exactly_minus_200():
    """The core difficulty: a policy that never reaches the flag gets the same
    return no matter what it does, so the policy gradient carries no signal."""
    env = make_env(seed=0)
    env.reset(seed=0)
    total = 0.0
    for _ in range(MAX_EPISODE_STEPS):
        _, reward, terminated, truncated, _ = env.step(0)  # always push left
        total += reward
        if terminated or truncated:
            break
    assert terminated is False, "pushing left forever cannot reach the goal"
    assert total == FAILURE_RETURN
    env.close()


def test_two_always_left_policies_are_indistinguishable_from_return():
    """Two different constant policies, identical return: the flat-reward trap."""
    returns = []
    for action in (0, 1):
        env = make_env(seed=0)
        env.reset(seed=0)
        total = 0.0
        for _ in range(MAX_EPISODE_STEPS):
            _, reward, terminated, truncated, _ = env.step(action)
            total += reward
            if terminated or truncated:
                break
        returns.append(total)
        env.close()
    assert returns[0] == returns[1] == FAILURE_RETURN


def test_vec_env_uses_same_step_autoreset():
    from gymnasium.vector import AutoresetMode

    env = make_vec_env(4, seed=0)
    assert env.autoreset_mode is AutoresetMode.SAME_STEP
    env.close()


def test_vec_env_sub_envs_are_seeded_differently():
    """Parallel copies must not run in lockstep, or 8 environments would give
    exactly as much exploration diversity as 1."""
    env = make_vec_env(4, seed=0)
    obs, _ = env.reset(seed=[i for i in range(4)])
    assert len({tuple(np.round(o, 8)) for o in obs}) == 4
    env.close()


def test_true_next_observations_recovers_terminal_state():
    """On a terminal step the vector env already returns the *reset* observation.
    Feeding that to the curiosity module as s_{t+1} would invent a transition
    that never happened, so it has to be swapped back out."""
    env = make_vec_env(2, seed=0)
    env.reset(seed=[0, 1])

    for _ in range(MAX_EPISODE_STEPS + 1):
        obs, _, terminated, truncated, info = env.step(np.array([0, 0]))
        done = np.logical_or(terminated, truncated)
        if done.any():
            obs = np.asarray(obs, dtype=np.float32)
            true_next = true_next_observations(obs, terminated, truncated, info)
            idx = int(np.flatnonzero(done)[0])
            assert not np.allclose(true_next[idx], obs[idx]), "terminal obs was not recovered"
            assert np.allclose(true_next[idx], info["final_obs"][idx])
            break
    else:
        pytest.fail("no episode ended within the step limit")
    env.close()


def test_true_next_observations_is_identity_without_dones():
    obs = np.array([[0.1, 0.2], [0.3, 0.4]], dtype=np.float32)
    flags = np.array([False, False])
    out = true_next_observations(obs, flags, flags, {})
    assert np.allclose(out, obs)


def test_make_vec_env_rejects_zero_envs():
    with pytest.raises(ValueError):
        make_vec_env(0)
