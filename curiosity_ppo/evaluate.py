"""Held-out evaluation of a trained policy.

Training-time returns are collected while the policy is still changing and are
therefore a moving target. Every headline number in this study is instead
measured here: a fixed number of complete episodes on environments seeded
disjointly from training, with the policy frozen.
"""

from __future__ import annotations

import numpy as np

from curiosity_ppo.envs.mountaincar import SOLVED_THRESHOLD, make_vec_env

#: Evaluation environments are seeded from this offset so they can never
#: coincide with a training seed.
EVAL_SEED_OFFSET = 10_000


def evaluate_policy(
    policy,
    n_episodes: int = 100,
    seed: int = 0,
    num_envs: int = 8,
    greedy: bool = False,
) -> dict:
    """Run ``n_episodes`` complete episodes and summarise the returns.

    ``greedy=False`` samples from the policy, matching how the agent behaved
    during training; ``greedy=True`` takes the argmax action. Both are reported
    because on MountainCar a policy can rely on residual action noise to escape
    a local basin, and the gap between the two says whether it does.
    """
    env = make_vec_env(num_envs, seed=EVAL_SEED_OFFSET + seed)
    obs, _ = env.reset(seed=[EVAL_SEED_OFFSET + seed + i for i in range(num_envs)])
    obs = np.asarray(obs, dtype=np.float32)

    running = np.zeros(num_envs, dtype=np.float64)
    returns: list[float] = []

    while len(returns) < n_episodes:
        actions = policy.greedy_act(obs) if greedy else policy.act(obs)[0]
        obs, reward, terminated, truncated, _ = env.step(actions)
        obs = np.asarray(obs, dtype=np.float32)
        running += np.asarray(reward, dtype=np.float64)

        for i in np.flatnonzero(np.logical_or(terminated, truncated)):
            returns.append(float(running[i]))
            running[i] = 0.0

    env.close()
    returns_arr = np.asarray(returns[:n_episodes], dtype=np.float64)

    return {
        "n_episodes": int(returns_arr.size),
        "mean_return": float(returns_arr.mean()),
        "std_return": float(returns_arr.std()),
        "median_return": float(np.median(returns_arr)),
        "best_return": float(returns_arr.max()),
        "worst_return": float(returns_arr.min()),
        # Fraction of episodes that reached the flag at all, which separates
        # "never solves" from "solves slowly" far more clearly than the mean.
        "success_rate": float((returns_arr > -200.0).mean()),
        "solved": bool(returns_arr.mean() >= SOLVED_THRESHOLD),
    }
