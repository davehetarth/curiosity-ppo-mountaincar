"""Turn a directory of per-run artefacts into the tables reported in the README.

Nothing here re-derives anything from training state; it reads only the
``summary.json`` and ``curve.csv`` files that :mod:`curiosity_ppo.train` wrote,
so the tables cannot silently disagree with the runs that produced them.
"""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from curiosity_ppo.analysis.stats import bootstrap_ci, permutation_test, proportion_ci
from curiosity_ppo.envs.mountaincar import SOLVED_THRESHOLD

#: The headline metric. Held-out, policy frozen, sampled actions -- the same
#: behaviour policy the agent actually trained under.
PRIMARY_METRIC = "eval_sampled_mean_return"


def load_summaries(results_dir: str = "results") -> pd.DataFrame:
    """One row per completed run, flattening the nested summary.json."""
    rows = []
    for name in sorted(os.listdir(results_dir)):
        path = os.path.join(results_dir, name, "summary.json")
        if not os.path.exists(path):
            continue
        with open(path) as f:
            summary = json.load(f)

        row = {**summary["config"]}
        row["wall_clock_seconds"] = summary["wall_clock_seconds"]
        row["git_commit"] = summary["git_commit"]
        for key, value in summary["train"].items():
            row[f"train_{key}"] = value
        for prefix in ("eval_sampled", "eval_greedy"):
            for key, value in summary[prefix].items():
                row[f"{prefix}_{key}"] = value
        rows.append(row)

    if not rows:
        raise FileNotFoundError(f"no completed runs found under {results_dir!r}")
    return pd.DataFrame(rows)


def load_curves(results_dir: str = "results") -> pd.DataFrame:
    """All learning curves concatenated, with run identity attached."""
    frames = []
    for name in sorted(os.listdir(results_dir)):
        curve_path = os.path.join(results_dir, name, "curve.csv")
        summary_path = os.path.join(results_dir, name, "summary.json")
        if not (os.path.exists(curve_path) and os.path.exists(summary_path)):
            continue
        with open(summary_path) as f:
            config = json.load(f)["config"]
        curve = pd.read_csv(curve_path)
        for key in ("tag", "condition", "seed", "eta", "beta", "c2", "num_envs"):
            curve[key] = config[key]
        curve["run_id"] = config["run_id"]
        frames.append(curve)

    if not frames:
        raise FileNotFoundError(f"no curves found under {results_dir!r}")
    return pd.concat(frames, ignore_index=True)


def _arm_label(row) -> str:
    if row["condition"] == "ppo":
        return "PPO"
    label = f"PPO+ICM (eta={row['eta']:g}"
    if row["beta"] != 0.2:
        label += f", beta={row['beta']:g}"
    return label + ")"


def summarise_arms(df: pd.DataFrame, group_cols=("tag", "condition", "eta", "beta")) -> pd.DataFrame:
    """Aggregate seeds within each arm into the numbers that get reported."""
    records = []
    for keys, group in df.groupby(list(group_cols), dropna=False):
        returns = group[PRIMARY_METRIC].to_numpy()
        solved = int(group["eval_sampled_solved"].sum())
        lo, hi = bootstrap_ci(returns) if returns.size > 1 else (float("nan"), float("nan"))
        p_lo, p_hi = proportion_ci(solved, len(group))

        record = dict(zip(group_cols, keys))
        record.update(
            {
                "arm": _arm_label(group.iloc[0]),
                "n_seeds": len(group),
                "mean_return": returns.mean(),
                "std_return": returns.std(ddof=1) if returns.size > 1 else 0.0,
                "ci_low": lo,
                "ci_high": hi,
                "worst_seed_return": returns.min(),
                "best_seed_return": returns.max(),
                "seeds_solved": solved,
                "solve_rate": solved / len(group),
                "solve_rate_ci_low": p_lo,
                "solve_rate_ci_high": p_hi,
                "mean_success_rate": group["eval_sampled_success_rate"].mean(),
                "mean_greedy_return": group["eval_greedy_mean_return"].mean(),
                "final_intrinsic_reward": group["train_final_mean_intrinsic_reward"].mean(),
                "initial_intrinsic_reward": group["train_initial_mean_intrinsic_reward"].mean(),
            }
        )
        records.append(record)

    out = pd.DataFrame(records)
    return out.sort_values(["tag", "condition", "eta", "beta"]).reset_index(drop=True)


def compare_arms(df: pd.DataFrame, tag: str, eta: float = 2.0) -> dict:
    """Head-to-head comparison of PPO+ICM against PPO within one grid."""
    grid = df[df["tag"] == tag]
    baseline = grid[grid["condition"] == "ppo"]
    curious = grid[(grid["condition"] == "ppo_icm") & (np.isclose(grid["eta"], eta))]
    if baseline.empty or curious.empty:
        raise ValueError(f"tag {tag!r} does not contain both arms at eta={eta}")

    test = permutation_test(
        curious[PRIMARY_METRIC].to_numpy(), baseline[PRIMARY_METRIC].to_numpy()
    )
    return {
        "tag": tag,
        "eta": eta,
        **test,
        "ppo_solved": int(baseline["eval_sampled_solved"].sum()),
        "ppo_n": len(baseline),
        "icm_solved": int(curious["eval_sampled_solved"].sum()),
        "icm_n": len(curious),
        "ppo_success_rate": float(baseline["eval_sampled_success_rate"].mean()),
        "icm_success_rate": float(curious["eval_sampled_success_rate"].mean()),
    }


def per_seed_table(df: pd.DataFrame, tag: str, eta: float = 2.0) -> pd.DataFrame:
    """Side-by-side per-seed returns for the two arms of one grid."""
    grid = df[df["tag"] == tag]
    baseline = grid[grid["condition"] == "ppo"].set_index("seed")
    curious = grid[(grid["condition"] == "ppo_icm") & (np.isclose(grid["eta"], eta))].set_index("seed")

    table = pd.DataFrame(
        {
            "PPO": baseline[PRIMARY_METRIC],
            "PPO_solved": baseline["eval_sampled_solved"],
            "PPO+ICM": curious[PRIMARY_METRIC],
            "PPO+ICM_solved": curious["eval_sampled_solved"],
        }
    )
    table["delta"] = table["PPO+ICM"] - table["PPO"]
    return table.sort_index()


def solved_threshold_note() -> str:
    return f"'solved' = held-out mean return over 100 episodes >= {SOLVED_THRESHOLD:g}"
