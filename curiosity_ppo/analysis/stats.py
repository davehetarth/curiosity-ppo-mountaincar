"""Small-sample statistics for seed-level comparisons.

With ten seeds per arm, a t-test's normality assumption is not something we can
check, and the quantity being compared (mean return over a fixed evaluation) has
a hard ceiling and a hard floor. An exact permutation test makes no distributional
assumption at all and, at these sample sizes, can enumerate every relabelling
rather than sample them -- so the p-value is exact, not estimated.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np

#: Above this many total observations, exhaustive enumeration stops being cheap
#: and we fall back to Monte-Carlo sampling of relabellings.
EXACT_ENUMERATION_LIMIT = 24


def permutation_test(
    a: np.ndarray, b: np.ndarray, n_resamples: int = 100_000, seed: int = 0
) -> dict:
    """Two-sided permutation test on the difference in means, ``mean(a) - mean(b)``.

    Returns the observed difference, the p-value, and whether it was computed by
    exhaustive enumeration or by sampling.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    n_a, n_b = a.size, b.size
    if n_a == 0 or n_b == 0:
        raise ValueError("both samples must be non-empty")

    pooled = np.concatenate([a, b])
    observed = a.mean() - b.mean()
    total = n_a + n_b

    if total <= EXACT_ENUMERATION_LIMIT:
        diffs = []
        pooled_sum = pooled.sum()
        for idx in combinations(range(total), n_a):
            group_sum = pooled[list(idx)].sum()
            diffs.append(group_sum / n_a - (pooled_sum - group_sum) / n_b)
        diffs = np.asarray(diffs)
        exact = True
    else:
        rng = np.random.default_rng(seed)
        diffs = np.empty(n_resamples)
        for i in range(n_resamples):
            shuffled = rng.permutation(pooled)
            diffs[i] = shuffled[:n_a].mean() - shuffled[n_a:].mean()
        exact = False

    # +1 in numerator and denominator so a sampled p-value can never be exactly 0.
    p = (np.sum(np.abs(diffs) >= abs(observed) - 1e-12) + (0 if exact else 1)) / (
        diffs.size + (0 if exact else 1)
    )

    return {
        "mean_a": float(a.mean()),
        "mean_b": float(b.mean()),
        "difference": float(observed),
        "p_value": float(p),
        "method": "exact permutation" if exact else f"permutation ({n_resamples} resamples)",
        "n_a": int(n_a),
        "n_b": int(n_b),
    }


def bootstrap_ci(x: np.ndarray, n_resamples: int = 20_000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap interval for the mean of ``x``."""
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n_resamples, x.size), replace=True).mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def proportion_ci(successes: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Wilson score interval for a solve rate.

    The normal approximation is useless at the proportions we actually observe
    (0/10, 10/10), where it produces a zero-width interval; Wilson does not.
    """
    if n == 0:
        return (0.0, 0.0)
    z = 1.959963984540054  # two-sided 95%
    p = successes / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (float(max(0.0, centre - half)), float(min(1.0, centre + half)))
