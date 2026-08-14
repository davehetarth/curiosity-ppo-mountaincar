"""The experiment grid.

Every number reported in the README and the technical note comes from one of
the five groups below. They are listed in the order they were run, because the
order is part of the argument: the reference grid establishes a *documented*
failure rather than an assumed one, and the low-entropy grid exists only because
the tuned grid raised a confound that had to be separated out.

Group          | Question it answers
---------------|--------------------------------------------------------------
reference      | Do the suggested defaults work at all? (No, for either arm.)
tuned          | Under a configuration where learning happens, does curiosity help?
eta_sweep      | How sensitive is that answer to the intrinsic weight?
beta_ablation  | Does the inverse-dynamics regulariser earn its place here?
low_entropy    | Is curiosity's benefit distinguishable from cheap entropy?
timeout        | Is the baseline being weakened by one implementation choice?
"""

from __future__ import annotations

from curiosity_ppo.config import RunConfig

# Seed counts are a compute-budget decision, made explicitly rather than by
# default, and they differ by what each grid has to establish.
#
#: The headline comparison, where a solve-rate difference has to be defensible.
COMPARISON_SEEDS = list(range(10))
#: The two control grids. Six seeds still supports an exact permutation test
#: (924 relabellings, so p can reach 0.002) and still distinguishes "never
#: solves" from "sometimes solves", which is all these grids are asked to do.
CONTROL_SEEDS = list(range(6))
#: Ablations and sweeps locate a regime rather than establish a difference, so
#: they get the fewest. Thin rows produce wide intervals, which is the honest
#: way to show that they are thin.
ABLATION_SEEDS = list(range(3))
SWEEP_SEEDS = list(range(3))
#: The reference grid is cheap (150 updates, one environment), so it keeps five.
REFERENCE_SEEDS = list(range(5))

#: Settings our course reference material proposed as a starting point.
REFERENCE = dict(num_envs=1, n_steps=1024, n_updates=150, c2=0.01)

#: Settings arrived at after diagnosing the reference failure.
TUNED = dict(num_envs=8, n_steps=256, n_updates=600, c2=0.05)

#: The tuned budget with the reference entropy coefficient. The one knob that
#: separates "curiosity helped" from "more entropy helped".
LOW_ENTROPY = dict(num_envs=8, n_steps=256, n_updates=600, c2=0.01)


def reference_grid() -> list[RunConfig]:
    """Baseline and curiosity at the originally suggested hyperparameters."""
    runs = [RunConfig(condition="ppo", seed=s, tag="reference", **REFERENCE) for s in REFERENCE_SEEDS]
    for eta in (0.01, 0.1, 1.0):
        runs += [
            RunConfig(condition="ppo_icm", seed=s, tag="reference", eta=eta, **REFERENCE)
            for s in REFERENCE_SEEDS
        ]
    return runs


def tuned_grid() -> list[RunConfig]:
    """The headline comparison: matched configuration, 10 seeds per arm."""
    runs = [RunConfig(condition="ppo", seed=s, tag="tuned", **TUNED) for s in COMPARISON_SEEDS]
    runs += [
        RunConfig(condition="ppo_icm", seed=s, tag="tuned", eta=2.0, **TUNED) for s in COMPARISON_SEEDS
    ]
    return runs


def eta_sweep_grid() -> list[RunConfig]:
    """Intrinsic-weight sensitivity at the tuned configuration.

    eta=2.0 is absent here on purpose: those runs already exist in the tuned
    grid and re-running them under a second tag would double the compute to
    produce identical numbers.
    """
    return [
        RunConfig(condition="ppo_icm", seed=s, tag="eta_sweep", eta=eta, **TUNED)
        for eta in (0.01, 0.1, 1.0, 5.0)
        for s in SWEEP_SEEDS
    ]


def beta_ablation_grid() -> list[RunConfig]:
    """beta=1.0 switches the inverse-dynamics loss off; beta=0.2 lives in `tuned`."""
    return [
        RunConfig(condition="ppo_icm", seed=s, tag="beta_ablation", eta=2.0, beta=1.0, **TUNED)
        for s in ABLATION_SEEDS
    ]


def low_entropy_grid() -> list[RunConfig]:
    """The confound check the tuned comparison cannot make on its own.

    The tuned configuration changed two things at once relative to the
    reference: it raised the entropy bonus and it parallelised exploration. If
    curiosity's contribution is really just "extra exploration pressure", then
    removing the entropy increase should hurt the baseline much more than it
    hurts the curiosity arm. This grid is what makes that testable.
    """
    runs = [RunConfig(condition="ppo", seed=s, tag="low_entropy", **LOW_ENTROPY) for s in CONTROL_SEEDS]
    runs += [
        RunConfig(condition="ppo_icm", seed=s, tag="low_entropy", eta=2.0, **LOW_ENTROPY)
        for s in CONTROL_SEEDS
    ]
    return runs


def timeout_grid() -> list[RunConfig]:
    """Both arms with partial-episode bootstrapping switched off.

    MountainCar ends every unsuccessful episode by timeout, not by termination.
    This code bootstraps through that cut (``bootstrap_on_timeout=True``), which
    is the principled treatment when the clock is not part of the observation --
    the agent sees position and velocity, never the step counter, so a value
    function that encodes "the world ends at step 200" is fitting something the
    policy cannot condition on.

    Many PPO implementations do not do this. That matters here for a reason that
    only became visible after running the tuned grid: without bootstrapping, the
    value target shrinks in magnitude as an episode nears its 200-step limit, and
    because the state carries no clock, the critic can only express that as noise
    across states. This grid measures whether the baseline's result is being set
    by that implementation choice rather than by the absence of curiosity. It is
    the fairness check on the headline comparison, and it was added *because* the
    headline comparison came out lopsided.
    """
    runs = [
        RunConfig(condition="ppo", seed=s, tag="timeout", bootstrap_on_timeout=False, **TUNED)
        for s in CONTROL_SEEDS
    ]
    runs += [
        RunConfig(
            condition="ppo_icm", seed=s, tag="timeout", eta=2.0, bootstrap_on_timeout=False, **TUNED
        )
        for s in CONTROL_SEEDS
    ]
    return runs


GRIDS = {
    "reference": reference_grid,
    "tuned": tuned_grid,
    "eta_sweep": eta_sweep_grid,
    "beta_ablation": beta_ablation_grid,
    "low_entropy": low_entropy_grid,
    "timeout": timeout_grid,
}

#: Run order matters for reading the results, not for correctness.
GRID_ORDER = ["reference", "tuned", "eta_sweep", "beta_ablation", "low_entropy", "timeout"]


def build(names: list[str]) -> list[RunConfig]:
    runs: list[RunConfig] = []
    for name in names:
        if name not in GRIDS:
            raise KeyError(f"unknown grid {name!r}; choose from {sorted(GRIDS)}")
        runs.extend(GRIDS[name]())
    return runs
