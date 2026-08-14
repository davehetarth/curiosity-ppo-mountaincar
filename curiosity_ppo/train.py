"""Train one agent under one :class:`~curiosity_ppo.config.RunConfig`.

A run produces exactly two artefacts, both under ``results/<run_id>/``:

* ``curve.csv`` -- one row per PPO update (learning curve + diagnostics),
* ``summary.json`` -- the config, the held-out evaluation, and provenance.

Nothing else in the project reads training state directly; the analysis code
only ever reads these two files.
"""

from __future__ import annotations

import json
import os
import subprocess
import time

import numpy as np
import pandas as pd

from curiosity_ppo.agents.ppo import PPOAgent
from curiosity_ppo.config import RunConfig
from curiosity_ppo.curiosity.icm import ICMModule
from curiosity_ppo.envs.mountaincar import SOLVED_THRESHOLD, make_vec_env
from curiosity_ppo.evaluate import evaluate_policy
from curiosity_ppo.utils.seeding import limit_torch_threads, set_seed

CURVE_COLUMNS = [
    "update",
    "env_steps",
    "n_episodes",
    "mean_ep_return",
    "best_ep_return",
    "mean_intrinsic_reward",
    "policy_loss",
    "value_loss",
    "entropy",
    "clip_fraction",
    "icm_loss",
    "forward_loss",
    "inverse_loss",
]


def _git_commit() -> str:
    """Record which revision produced a results file, or 'unknown' outside git."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        return "unknown"


def train(config: RunConfig, results_dir: str = "results", verbose: bool = True) -> dict:
    limit_torch_threads(1)
    rng = set_seed(config.seed)

    env = make_vec_env(config.num_envs, seed=config.seed)
    icm = (
        ICMModule(beta=config.beta, lr=config.icm_lr, seed=config.seed)
        if config.condition == "ppo_icm"
        else None
    )
    agent = PPOAgent(
        env,
        icm=icm,
        eta=config.eta,
        n_steps=config.n_steps,
        num_envs=config.num_envs,
        lr=config.lr,
        clip_eps=config.clip_eps,
        c1=config.c1,
        c2=config.c2,
        k_epochs=config.k_epochs,
        gamma=config.gamma,
        lam=config.lam,
        batch_size=config.batch_size,
        max_grad_norm=config.max_grad_norm,
        bootstrap_on_timeout=config.bootstrap_on_timeout,
        seed=config.seed,
        rng=rng,
    )

    rows = []
    started = time.time()

    for update in range(config.n_updates):
        buffer, rollout_info = agent.collect_rollout()
        stats = agent.update(buffer, rollout_info)

        returns = agent.episode_returns
        rows.append(
            {
                "update": update,
                "env_steps": agent.total_env_steps,
                "n_episodes": len(returns),
                "mean_ep_return": float(np.mean(returns)) if returns else float("nan"),
                "best_ep_return": float(np.max(returns)) if returns else float("nan"),
                "mean_intrinsic_reward": stats["mean_intrinsic_reward"],
                "policy_loss": stats["policy_loss"],
                "value_loss": stats["value_loss"],
                "entropy": stats["entropy"],
                "clip_fraction": stats["clip_fraction"],
                "icm_loss": stats["icm_loss"],
                "forward_loss": stats["forward_loss"],
                "inverse_loss": stats["inverse_loss"],
            }
        )

        if verbose and (update % config.log_every == 0 or update == config.n_updates - 1):
            print(
                f"[{config.run_id}] update {update:4d}/{config.n_updates} "
                f"return={rows[-1]['mean_ep_return']:8.2f} "
                f"r_i={stats['mean_intrinsic_reward']:.5f} "
                f"H={stats['entropy']:.3f} "
                f"({time.time() - started:.0f}s)",
                flush=True,
            )

    curve = pd.DataFrame(rows, columns=CURVE_COLUMNS)

    eval_sampled = evaluate_policy(agent.policy, config.eval_episodes, seed=config.seed, greedy=False)
    eval_greedy = evaluate_policy(agent.policy, config.eval_episodes, seed=config.seed, greedy=True)
    env.close()

    tail = curve["mean_ep_return"].tail(10)
    solved_updates = curve.index[curve["mean_ep_return"] >= SOLVED_THRESHOLD]

    summary = {
        "config": config.to_dict(),
        "git_commit": _git_commit(),
        "wall_clock_seconds": round(time.time() - started, 1),
        "train": {
            "final_10_update_mean_return": float(tail.mean()),
            "best_update_mean_return": float(curve["mean_ep_return"].max()),
            "first_update_at_solved_threshold": (int(solved_updates[0]) if len(solved_updates) else None),
            "final_mean_intrinsic_reward": float(curve["mean_intrinsic_reward"].iloc[-1]),
            "initial_mean_intrinsic_reward": float(curve["mean_intrinsic_reward"].iloc[0]),
        },
        "eval_sampled": eval_sampled,
        "eval_greedy": eval_greedy,
    }

    run_dir = os.path.join(results_dir, config.run_id)
    os.makedirs(run_dir, exist_ok=True)
    curve.to_csv(os.path.join(run_dir, "curve.csv"), index=False)
    with open(os.path.join(run_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    if verbose:
        print(
            f"[{config.run_id}] done in {summary['wall_clock_seconds']:.0f}s | "
            f"eval(sampled) {eval_sampled['mean_return']:.1f} "
            f"success={eval_sampled['success_rate']:.2f} solved={eval_sampled['solved']}",
            flush=True,
        )

    return summary


def train_from_kwargs(**kwargs) -> dict:
    """Convenience entry point used by the grid runner's worker processes."""
    results_dir = kwargs.pop("results_dir", "results")
    verbose = kwargs.pop("verbose", True)
    return train(RunConfig(**kwargs), results_dir=results_dir, verbose=verbose)
