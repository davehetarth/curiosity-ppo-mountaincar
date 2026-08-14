"""End-to-end demonstration (~8 minutes on an unloaded laptop CPU).

Runs one seed of each arm at the study's configuration, evaluates both on
held-out episodes, and prints a comparison. This is not the experiment -- the reported
results come from `run_grid.py` over 90 runs and 10 seeds per arm -- it exists so
that a reader can confirm the pipeline works end to end before committing an
hour of CPU to the full grid.

    python -m experiments.demo
    python -m experiments.demo --updates 300 --seed 3   # faster, may not solve
"""

from __future__ import annotations

import argparse
import time

from curiosity_ppo.config import RunConfig
from curiosity_ppo.envs.mountaincar import SOLVED_THRESHOLD
from curiosity_ppo.train import train

TUNED = dict(num_envs=8, n_steps=256, c2=0.05)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--updates", type=int, default=600, help="PPO updates per arm; 600 matches the study")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eta", type=float, default=2.0)
    parser.add_argument("--results-dir", default="results/scratch")
    args = parser.parse_args()

    print(
        f"Demo: 1 seed per arm, {args.updates} updates, "
        f"{8 * 256 * args.updates / 1e6:.1f}M env steps per arm.\n"
        f"Writing to {args.results_dir}/ (not part of the reported results).\n"
    )

    summaries = {}
    started = time.time()
    for condition in ("ppo", "ppo_icm"):
        config = RunConfig(
            condition=condition,
            seed=args.seed,
            tag="demo",
            n_updates=args.updates,
            eta=args.eta,
            log_every=max(1, args.updates // 6),
            **TUNED,
        )
        summaries[condition] = train(config, results_dir=args.results_dir)
        print()

    print("=" * 72)
    print(f"{'arm':<14} {'held-out return':>16} {'reached goal':>14} {'solved':>8}")
    print("-" * 72)
    for condition, label in (("ppo", "PPO"), ("ppo_icm", f"PPO+ICM (eta={args.eta:g})")):
        ev = summaries[condition]["eval_sampled"]
        print(
            f"{label:<14} {ev['mean_return']:>16.1f} {ev['success_rate']:>13.0%} "
            f"{('yes' if ev['solved'] else 'no'):>8}"
        )
    print("=" * 72)
    print(f"solved threshold: {SOLVED_THRESHOLD:g}   total wall clock: {(time.time() - started) / 60:.1f} min")
    print(
        "\nOne seed is not evidence. The reported comparison uses 10 seeds per arm "
        "and a permutation test -- see docs/RESULTS.md."
    )


if __name__ == "__main__":
    main()
