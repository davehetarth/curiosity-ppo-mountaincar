"""Run configuration.

One dataclass holds every knob a run can turn. Each run writes its own config
to disk next to its results, so a results file is never ambiguous about the
settings that produced it.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class RunConfig:
    # --- identity -----------------------------------------------------------
    condition: str = "ppo"  # "ppo" or "ppo_icm"
    seed: int = 0
    tag: str = "default"  # experiment group this run belongs to

    # --- budget -------------------------------------------------------------
    num_envs: int = 8
    n_steps: int = 256
    n_updates: int = 600

    # --- PPO ----------------------------------------------------------------
    lr: float = 3e-4
    gamma: float = 0.99
    lam: float = 0.95
    clip_eps: float = 0.2
    c1: float = 0.5  # value loss coefficient
    c2: float = 0.05  # entropy coefficient
    k_epochs: int = 10
    batch_size: int = 64
    max_grad_norm: float = 0.5
    bootstrap_on_timeout: bool = True

    # --- curiosity ----------------------------------------------------------
    eta: float = 2.0  # intrinsic reward weight; ignored when condition == "ppo"
    beta: float = 0.2  # ICM forward/inverse loss mix
    icm_lr: float = 1e-3

    # --- evaluation ---------------------------------------------------------
    eval_episodes: int = 100
    log_every: int = 25

    def __post_init__(self):
        if self.condition not in ("ppo", "ppo_icm"):
            raise ValueError(f"unknown condition {self.condition!r}")
        if self.condition == "ppo":
            # Vanilla PPO has no intrinsic reward; recording a non-zero eta on a
            # baseline run would make the results file misleading.
            self.eta = 0.0

    @property
    def total_env_steps(self) -> int:
        return self.num_envs * self.n_steps * self.n_updates

    @property
    def run_id(self) -> str:
        parts = [self.tag, self.condition, f"seed{self.seed}"]
        if self.condition == "ppo_icm":
            parts.append(f"eta{self.eta:g}")
            parts.append(f"beta{self.beta:g}")
        return "__".join(parts)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["total_env_steps"] = self.total_env_steps
        d["run_id"] = self.run_id
        return d


#: The configuration our reference material proposed as a starting point. It is
#: kept here as a first-class object rather than a footnote because "the
#: suggested defaults fail for both arms" is itself one of the results.
REFERENCE_CONFIG = dict(num_envs=1, n_steps=1024, n_updates=150, c2=0.01, eta=0.1)

#: The configuration arrived at after diagnosing that failure (see docs/TECHNICAL_NOTE.md).
TUNED_CONFIG = dict(num_envs=8, n_steps=256, n_updates=600, c2=0.05, eta=2.0)
