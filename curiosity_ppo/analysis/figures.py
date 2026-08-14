"""Figures for the report.

Every figure is generated from ``results/`` and nothing is drawn by hand, so a
re-run of the grid regenerates figures that match the new numbers instead of
quietly disagreeing with them.
"""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from curiosity_ppo.analysis import style
from curiosity_ppo.analysis.aggregate import PRIMARY_METRIC
from curiosity_ppo.envs.mountaincar import FAILURE_RETURN, SOLVED_THRESHOLD

SMOOTH_WINDOW = 20


def _smooth(series: pd.Series, window: int = SMOOTH_WINDOW) -> pd.Series:
    return series.rolling(window, min_periods=1).mean()


def _curve_band(curves: pd.DataFrame, value_col: str = "mean_ep_return"):
    """Mean across seeds and a standard-error band, indexed by update.

    Standard error rather than standard deviation: the question is how well the
    *mean* over seeds is pinned down, and s.d. bands on 10 seeds invite readers
    to over-read the spread of individual runs as uncertainty about the arm.
    """
    wide = curves.pivot_table(index="update", columns="seed", values=value_col)
    wide = wide.apply(_smooth)
    mean = wide.mean(axis=1)
    stderr = wide.std(axis=1, ddof=1) / np.sqrt(wide.shape[1])
    return mean.index.to_numpy(), mean.to_numpy(), stderr.to_numpy(), wide.shape[1]


def _plot_arm(ax, curves, condition, color, label, value_col="mean_ep_return"):
    x, mean, stderr, n = _curve_band(curves[curves["condition"] == condition], value_col)
    ax.fill_between(x, mean - stderr, mean + stderr, color=color, alpha=style.BAND_ALPHA, linewidth=0)
    ax.plot(x, mean, color=color, label=f"{label} (n={n})", zorder=3)
    return x, mean


def _direct_label(ax, x, y, text, color, dy=0):
    ax.annotate(
        text,
        xy=(x[-1], y[-1]),
        xytext=(6, dy),
        textcoords="offset points",
        color=color,
        fontsize=9,
        fontweight="bold",
        va="center",
        clip_on=False,
    )


def fig_reference_failure(curves: pd.DataFrame, path: str) -> None:
    """The documented null result: at the suggested defaults, nothing learns."""
    ref = curves[curves["tag"] == "reference"]
    fig, ax = plt.subplots(figsize=(7.2, 3.8))

    # The two arms coincide exactly here, so the baseline is drawn thicker and
    # underneath: a single visible line would read as one arm being missing.
    x, mean, stderr, n = _curve_band(ref[ref["condition"] == "ppo"])
    ax.plot(x, mean, color=style.SERIES[0], linewidth=5.0, alpha=0.55, label=f"PPO (n={n})", zorder=2)
    _direct_label(ax, x, mean, "PPO", style.SERIES[0], dy=-8)

    icm = ref[ref["condition"] == "ppo_icm"]
    x2, mean2, stderr2, n2 = _curve_band(icm)
    ax.fill_between(x2, mean2 - stderr2, mean2 + stderr2, color=style.SERIES[1], alpha=style.BAND_ALPHA, linewidth=0)
    ax.plot(x2, mean2, color=style.SERIES[1], label=f"PPO + ICM, all eta (n={n2})", zorder=3)
    _direct_label(ax, x2, mean2, "PPO + ICM", style.SERIES[1], dy=7)

    ax.set_ylim(FAILURE_RETURN - 4, -90)
    ax.set_xlabel("PPO update")
    ax.set_ylabel("mean episode return")
    ax.set_title("At the suggested defaults, neither arm ever reaches the goal")
    style.annotate_threshold(ax, SOLVED_THRESHOLD)
    ax.annotate(
        f"every episode returns exactly {FAILURE_RETURN:g}\nso the policy gradient carries no signal",
        xy=(0.03, 0.12),
        xycoords="axes fraction",
        fontsize=8.5,
        color=style.INK_MUTED,
    )
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.98))
    fig.savefig(path)
    plt.close(fig)


def fig_learning_curves(curves: pd.DataFrame, tag: str, title: str, path: str) -> None:
    """Head-to-head learning curves for one grid."""
    grid = curves[curves["tag"] == tag]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))

    for condition in ("ppo", "ppo_icm"):
        color = style.CONDITION_COLOR[condition]
        x, mean = _plot_arm(ax, grid, condition, color, style.CONDITION_LABEL[condition])
        _direct_label(ax, x, mean, style.CONDITION_LABEL[condition], color)

    ax.set_xlabel("PPO update")
    ax.set_ylabel("mean episode return")
    ax.set_title(title)
    style.annotate_threshold(ax, SOLVED_THRESHOLD)
    # Upper left: the curves occupy the lower left early and the right-hand edge
    # late, and the right edge is where the direct labels sit.
    ax.legend(loc="upper left", bbox_to_anchor=(0.02, 0.96))
    fig.savefig(path)
    plt.close(fig)


def fig_intrinsic_decay(curves: pd.DataFrame, path: str) -> None:
    """Curiosity fading as the forward model learns -- ICM's signature behaviour."""
    fig, ax = plt.subplots(figsize=(7.2, 4.0))

    arms = [
        (curves[(curves["tag"] == "tuned") & (curves["condition"] == "ppo_icm")], style.SERIES[1], "beta = 0.2 (with inverse model)"),
        (curves[curves["tag"] == "beta_ablation"], style.SERIES[2], "beta = 1.0 (inverse model off)"),
    ]

    for data, color, label in arms:
        if data.empty:
            continue
        x, mean, stderr, n = _curve_band(data, "mean_intrinsic_reward")
        mean = np.clip(mean, 1e-6, None)
        ax.fill_between(
            x, np.clip(mean - stderr, 1e-6, None), mean + stderr, color=color, alpha=style.BAND_ALPHA, linewidth=0
        )
        ax.plot(x, mean, color=color, label=f"{label} (n={n})", zorder=3)
        _direct_label(ax, x, mean, label.split(" (")[0], color)

    ax.set_yscale("log")
    ax.set_xlabel("PPO update")
    ax.set_ylabel("mean intrinsic reward (log scale)")
    ax.set_title("Curiosity decays as the forward model learns the dynamics")
    ax.legend(loc="upper right")
    fig.savefig(path)
    plt.close(fig)


def fig_eta_sensitivity(summary: pd.DataFrame, path: str) -> None:
    """Held-out return as a function of the intrinsic weight.

    eta is an ordered quantity, so it gets a single-hue ramp rather than
    categorical colours, and the baseline is drawn as a reference line rather
    than as another category.
    """
    sweep = summary[
        ((summary["tag"] == "eta_sweep") | ((summary["tag"] == "tuned") & (summary["condition"] == "ppo_icm")))
    ].sort_values("eta")
    baseline = summary[(summary["tag"] == "tuned") & (summary["condition"] == "ppo")]

    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    positions = np.arange(len(sweep))
    colors = [style.SEQUENTIAL[min(i, len(style.SEQUENTIAL) - 1)] for i in range(len(sweep))]

    ax.bar(positions, sweep["mean_return"], width=0.62, color=colors, zorder=3)
    ax.errorbar(
        positions,
        sweep["mean_return"],
        yerr=[sweep["mean_return"] - sweep["ci_low"], sweep["ci_high"] - sweep["mean_return"]],
        fmt="none",
        ecolor=style.INK_SECONDARY,
        elinewidth=1.2,
        capsize=3,
        zorder=4,
    )

    for pos, (_, row) in zip(positions, sweep.iterrows()):
        ax.annotate(
            f"{row['seeds_solved']:.0f}/{row['n_seeds']:.0f}",
            xy=(pos, row["mean_return"]),
            xytext=(0, 6),
            textcoords="offset points",
            ha="center",
            fontsize=8.5,
            color=style.INK_SECONDARY,
        )

    if not baseline.empty:
        ref = float(baseline["mean_return"].iloc[0])
        ax.axhline(ref, color=style.SERIES[0], linewidth=1.6, linestyle=(0, (5, 3)), zorder=2)
        ax.annotate(
            f"PPO baseline ({ref:.0f})",
            xy=(0.01, ref),
            xycoords=("axes fraction", "data"),
            xytext=(0, 5),
            textcoords="offset points",
            fontsize=8.5,
            color=style.SERIES[0],
            fontweight="bold",
        )

    ax.set_xticks(positions)
    ax.set_xticklabels([f"{e:g}" for e in sweep["eta"]])
    ax.set_xlabel("intrinsic weight eta")
    ax.set_ylabel("held-out mean return")
    ax.set_title("Curiosity helps only in a narrow band of eta")
    ax.annotate(
        "labels show seeds solved; bars show 95% bootstrap CI",
        xy=(0.0, 1.02),
        xycoords="axes fraction",
        fontsize=8,
        color=style.INK_MUTED,
    )
    style.annotate_threshold(ax, SOLVED_THRESHOLD)
    fig.savefig(path)
    plt.close(fig)


def fig_grid_comparison(runs: pd.DataFrame, grids: list[tuple[str, str]], title: str, path: str) -> None:
    """Both arms side by side across two or more grids.

    Per-seed points are drawn on top of the arm means, not instead of them:
    these are the comparisons where a mean alone would hide whether an arm is
    consistently mediocre or bimodal across seeds.
    """
    fig, ax = plt.subplots(figsize=(7.2, 4.2))

    rng = np.random.default_rng(0)
    width = 0.34
    for g, (tag, label) in enumerate(grids):
        for c, condition in enumerate(("ppo", "ppo_icm")):
            arm = runs[(runs["tag"] == tag) & (runs["condition"] == condition)]
            if arm.empty:
                continue
            centre = g + (c - 0.5) * width * 1.25
            values = arm[PRIMARY_METRIC].to_numpy()
            color = style.CONDITION_COLOR[condition]

            ax.bar(centre, values.mean(), width=width, color=color, alpha=0.85, zorder=2)
            ax.scatter(
                centre + rng.uniform(-0.06, 0.06, values.size),
                values,
                s=22,
                facecolor=style.SURFACE,
                edgecolor=color,
                linewidth=1.3,
                zorder=4,
            )
            solved = int(arm["eval_sampled_solved"].sum())
            ax.annotate(
                f"{solved}/{len(arm)} solved",
                xy=(centre, -202),
                ha="center",
                va="bottom",
                fontsize=8.5,
                color=style.INK_SECONDARY,
            )

    handles = [
        plt.Line2D([], [], color=style.CONDITION_COLOR[c], linewidth=6, label=style.CONDITION_LABEL[c])
        for c in ("ppo", "ppo_icm")
    ]
    ax.legend(handles=handles, loc="upper right")
    ax.set_xticks(range(len(grids)))
    ax.set_xticklabels([label for _, label in grids])
    ax.set_ylabel("held-out mean return")
    ax.set_ylim(-205, -80)
    ax.set_title(title)
    style.annotate_threshold(ax, SOLVED_THRESHOLD)
    fig.savefig(path)
    plt.close(fig)


def generate_all(summary: pd.DataFrame, runs: pd.DataFrame, curves: pd.DataFrame, out_dir: str = "figures") -> list[str]:
    style.apply()
    os.makedirs(out_dir, exist_ok=True)
    written = []

    def _emit(name, fn, *args):
        path = os.path.join(out_dir, name)
        try:
            fn(*args, path)
            written.append(path)
        except (ValueError, KeyError, IndexError) as exc:
            print(f"  skipped {name}: {exc}")

    _emit("fig1_reference_failure.png", fig_reference_failure, curves)
    _emit(
        "fig2_learning_curves_tuned.png",
        fig_learning_curves,
        curves,
        "tuned",
        "Matched configuration: PPO vs PPO + ICM (10 seeds per arm)",
    )
    _emit("fig3_intrinsic_decay.png", fig_intrinsic_decay, curves)
    _emit("fig4_eta_sensitivity.png", fig_eta_sensitivity, summary)
    _emit(
        "fig5_entropy_confound.png",
        fig_grid_comparison,
        runs,
        [("tuned", "entropy 0.05\n(tuned)"), ("low_entropy", "entropy 0.01\n(reference value)")],
        "Is it curiosity, or is it just more exploration pressure?",
    )
    _emit(
        "fig6_learning_curves_low_entropy.png",
        fig_learning_curves,
        curves,
        "low_entropy",
        "Low entropy (0.01), vectorised: PPO vs PPO + ICM (10 seeds per arm)",
    )
    _emit(
        "fig7_timeout_handling.png",
        fig_grid_comparison,
        runs,
        [
            ("tuned", "bootstrap through\ntimeout (default)"),
            ("timeout", "cut value target\nat timeout"),
        ],
        "How much of the baseline's result is one implementation choice?",
    )
    return written
