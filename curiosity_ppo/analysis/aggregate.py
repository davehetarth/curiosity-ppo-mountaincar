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


def compare_across_grids(df: pd.DataFrame, condition: str, tag_a: str, tag_b: str, eta: float = 2.0) -> dict:
    """Compare one arm against itself across two grids.

    The within-grid comparison answers "does curiosity help here"; this answers
    "does this configuration choice change what this arm can do", which is the
    question the timeout and low-entropy controls actually pose.
    """
    def _select(tag):
        sub = df[(df["tag"] == tag) & (df["condition"] == condition)]
        if condition == "ppo_icm":
            sub = sub[np.isclose(sub["eta"], eta)]
        return sub

    a, b = _select(tag_a), _select(tag_b)
    if a.empty or b.empty:
        raise ValueError(f"condition {condition!r} missing from {tag_a!r} or {tag_b!r}")

    test = permutation_test(a[PRIMARY_METRIC].to_numpy(), b[PRIMARY_METRIC].to_numpy())
    return {
        "condition": condition,
        "tag_a": tag_a,
        "tag_b": tag_b,
        **test,
        "a_solved": int(a["eval_sampled_solved"].sum()),
        "a_n": len(a),
        "b_solved": int(b["eval_sampled_solved"].sum()),
        "b_n": len(b),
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


#: Each entry is (tag, beta, what one thing was changed relative to `tuned`).
#: `beta_ablation` has no baseline arm because switching off the inverse model
#: is a change to the curiosity method, not to the environment or to PPO.
KNOCKOUTS = [
    ("tuned", 0.2, "nothing (the tuned configuration)"),
    ("low_entropy", 0.2, "entropy coefficient 0.05 -> 0.01"),
    ("timeout", 0.2, "time-limit bootstrapping off"),
    ("beta_ablation", 1.0, "inverse-dynamics head off (beta 0.2 -> 1.0)"),
]


def knockout_table(df: pd.DataFrame, eta: float = 2.0) -> pd.DataFrame:
    """One row per single-change variant of the tuned configuration.

    The headline comparison says curiosity helps. This says how much has to stay
    exactly right for that to remain true, which is the more useful number if
    anyone intends to rely on the method rather than cite it.
    """
    rows = []
    for tag, beta, description in KNOCKOUTS:
        grid = df[(df["tag"] == tag) & np.isclose(df["beta"], beta)]
        if grid.empty:
            continue

        baseline = grid[grid["condition"] == "ppo"]
        curious = grid[(grid["condition"] == "ppo_icm") & np.isclose(grid["eta"], eta)]
        if curious.empty:
            continue

        row = {
            "changed": description,
            "PPO": f"{int(baseline['eval_sampled_solved'].sum())}/{len(baseline)}" if not baseline.empty else "-",
            "PPO+ICM": f"{int(curious['eval_sampled_solved'].sum())}/{len(curious)}",
            "PPO return": baseline[PRIMARY_METRIC].mean() if not baseline.empty else float("nan"),
            "PPO+ICM return": curious[PRIMARY_METRIC].mean(),
        }
        if not baseline.empty and len(baseline) > 1 and len(curious) > 1:
            test = permutation_test(curious[PRIMARY_METRIC].to_numpy(), baseline[PRIMARY_METRIC].to_numpy())
            # Rounding a p of 1e-05 to three decimals prints "0.000", which reads
            # as a suspiciously exact zero rather than as a small number.
            row["p"] = f"{test['p_value']:.3f}" if test["p_value"] >= 0.001 else f"{test['p_value']:.1e}"
        else:
            row["p"] = "-"
        rows.append(row)

    return pd.DataFrame(rows)


def diagnostics_table(curves: pd.DataFrame, tags: list[str], last_n: int = 50) -> pd.DataFrame:
    """Late-training optimisation diagnostics, averaged over each arm's seeds.

    These separate "the baseline is broken" from "the baseline correctly found
    that there is nothing to learn". A critic whose loss goes to zero on a task
    the agent never solves has fit a constant return exactly -- which means the
    advantage it produces is identically zero and the policy gradient has no
    direction to move in. A critic with a large residual on the same task is
    fitting something it structurally cannot fit, and that residual leaks into
    the advantages as noise.
    """
    rows = []
    for tag in tags:
        grid = curves[curves["tag"] == tag]
        for condition in ("ppo", "ppo_icm"):
            arm = grid[grid["condition"] == condition]
            if arm.empty:
                continue
            tail = arm.groupby("seed").tail(last_n)
            rows.append(
                {
                    "grid": tag,
                    "arm": "PPO" if condition == "ppo" else "PPO+ICM",
                    "value_loss": tail["value_loss"].mean(),
                    "policy_entropy": tail["entropy"].mean(),
                    "clip_fraction": tail["clip_fraction"].mean(),
                    "mean_ep_return": tail["mean_ep_return"].mean(),
                }
            )
    return pd.DataFrame(rows)


def solved_threshold_note() -> str:
    return f"'solved' = held-out mean return over 100 episodes >= {SOLVED_THRESHOLD:g}"
