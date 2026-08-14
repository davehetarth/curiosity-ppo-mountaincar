"""Shared figure styling.

Colours come from a fixed categorical order that was checked for colour-vision
separation rather than picked by eye, and series are direct-labelled as well as
legended so identity never rests on colour alone. Ordered quantities (the eta
sweep) use a single-hue ramp instead of categorical hues, because eta has a
magnitude and categorical colours would hide that.
"""

from __future__ import annotations

import matplotlib as mpl

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#8a8981"

#: Categorical slots, in fixed order. Never cycled, never reordered per chart.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]

#: Single-hue ordinal ramp for the intrinsic-weight sweep (light -> dark = small -> large eta).
SEQUENTIAL = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281"]

CONDITION_COLOR = {"ppo": SERIES[0], "ppo_icm": SERIES[1]}
CONDITION_LABEL = {"ppo": "PPO", "ppo_icm": "PPO + ICM"}

THRESHOLD_COLOR = "#8a8981"
LINE_WIDTH = 2.0
BAND_ALPHA = 0.18


def apply() -> None:
    """Install the house style. Grid and axes stay recessive; data does not."""
    mpl.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "figure.dpi": 140,
            "savefig.dpi": 140,
            "savefig.bbox": "tight",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.labelcolor": INK_SECONDARY,
            "axes.edgecolor": "#d8d7d2",
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": "#e8e7e2",
            "grid.linewidth": 0.7,
            "xtick.color": INK_SECONDARY,
            "ytick.color": INK_SECONDARY,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.frameon": False,
            "legend.fontsize": 9,
            "lines.linewidth": LINE_WIDTH,
            "lines.solid_capstyle": "round",
            "text.color": INK,
        }
    )


def annotate_threshold(ax, threshold: float, label: str = "solved") -> None:
    """Draw the solved line as reference furniture, not as a data series."""
    ax.axhline(threshold, color=THRESHOLD_COLOR, linestyle=(0, (4, 3)), linewidth=1.0, zorder=1)
    ax.annotate(
        f"{label} ({threshold:g})",
        xy=(0.995, threshold),
        xycoords=("axes fraction", "data"),
        xytext=(0, 4),
        textcoords="offset points",
        ha="right",
        va="bottom",
        fontsize=8,
        color=INK_MUTED,
    )
