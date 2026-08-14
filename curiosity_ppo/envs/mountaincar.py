"""MountainCar-v0 factories shared by every condition in the study.

Both the baseline and the curiosity condition build their environments here so
that episode length, autoreset semantics and seeding are identical across arms.
The only thing an experiment is allowed to vary is ``num_envs``.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium.vector import AutoresetMode

ENV_ID = "MountainCar-v0"
OBS_DIM = 2
N_ACTIONS = 3
MAX_EPISODE_STEPS = 200

#: Return of an episode that never reaches the goal flag. Used by the tests and
#: by the analysis code to detect the "no learning signal at all" regime.
FAILURE_RETURN = -float(MAX_EPISODE_STEPS)

#: Classic MountainCar-v0 solved threshold (mean return over evaluation episodes).
SOLVED_THRESHOLD = -110.0


def make_env(seed: int | None = None) -> gym.Env:
    """A single MountainCar-v0 instance with a fixed 200-step episode limit."""
    env = gym.make(ENV_ID, max_episode_steps=MAX_EPISODE_STEPS)
    if seed is not None:
        env.reset(seed=seed)
        env.action_space.seed(seed)
    return env


def make_vec_env(num_envs: int, seed: int | None = None) -> gym.vector.VectorEnv:
    """``num_envs`` synchronous copies of MountainCar-v0.

    ``AutoresetMode.SAME_STEP`` is required, not incidental. Under the default
    ``NEXT_STEP`` convention the step following a terminal step ignores the
    action the agent chose and returns the reset observation instead, so the
    ``(s_t, a_t, s_{t+1})`` triple recorded on that step is not a real
    transition. The curiosity module in :mod:`curiosity_ppo.curiosity.icm`
    derives its reward from exactly that triple, so a wrong autoreset mode would
    feed it fabricated dynamics. ``SAME_STEP`` instead reports the true terminal
    observation in ``info["final_obs"]`` and resets within the same step.

    Each sub-environment is seeded with ``seed + i`` so the parallel copies
    explore different trajectories rather than running in lockstep.
    """
    if num_envs < 1:
        raise ValueError(f"num_envs must be >= 1, got {num_envs}")

    env = gym.make_vec(
        ENV_ID,
        num_envs=num_envs,
        vectorization_mode="sync",
        max_episode_steps=MAX_EPISODE_STEPS,
        vector_kwargs={"autoreset_mode": AutoresetMode.SAME_STEP},
    )
    if seed is not None:
        env.reset(seed=[seed + i for i in range(num_envs)])
        env.action_space.seed(seed)
    return env


def true_next_observations(
    observations: np.ndarray, terminated: np.ndarray, truncated: np.ndarray, info: dict
) -> np.ndarray:
    """Recover the genuine ``s_{t+1}`` from a ``SAME_STEP`` vector step.

    On a step where an episode ended, ``observations[i]`` is already the first
    observation of the *next* episode; the real successor state lives in
    ``info["final_obs"][i]``. Bootstrapping and curiosity both need the real one.
    """
    done = np.logical_or(terminated, truncated)
    if not done.any() or "final_obs" not in info:
        return observations

    next_obs = observations.copy()
    final_obs = info["final_obs"]
    for i in np.flatnonzero(done):
        if final_obs[i] is not None:
            next_obs[i] = final_obs[i]
    return next_obs
