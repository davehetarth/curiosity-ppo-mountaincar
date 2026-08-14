# Does curiosity actually solve hard exploration, or does tuning?

A controlled study of the Intrinsic Curiosity Module (Pathak et al., 2017) paired
with PPO on MountainCar-v0, run to the point where the result survives its own
control conditions.

**Hetarth Dave** · Khoury College of Computer Sciences, Northeastern University

Take-home submission for **Problem Statement 4 — Agent / RL research experiment**.

---

## The question

MountainCar-v0 is the cleanest small instance of a hard-exploration problem.
Every step pays exactly `-1`, and an episode that never reaches the flag returns
exactly `-200` no matter what the agent did. Two completely different policies
receive identical returns, so the policy gradient carries no information at all
until some trajectory succeeds by accident.

The Intrinsic Curiosity Module proposes a fix that needs no human reward
engineering: let the agent pay itself for reaching states whose consequences its
own forward model cannot yet predict. The original paper demonstrates this on
pixel-based Atari and VizDoom with A3C.

This project asks a narrower question that the original paper does not answer,
and that is easy to answer badly:

> **When a curiosity bonus appears to rescue a hard-exploration task, how much of
> that rescue is curiosity, and how much is the tuning that accompanied it?**

This framing matters because the literature's usual comparison — curiosity agent
versus baseline — is confounded whenever the curiosity arm was tuned into working
and the baseline was not. The experiment here is designed so that confound can be
measured rather than assumed away.

## Headline result

At a matched configuration, over **10 seeds per arm**, evaluated on 100 held-out
episodes with the policy frozen:

| Arm | Held-out return | Seeds solved | Episodes reaching the goal |
|---|---|---|---|
| PPO | −200.0 | 0 / 10 | 0% |
| PPO + ICM (η = 2.0) | −110.8 | 7 / 10 | 100% |

Exact permutation test, p < 0.001. Vanilla PPO does not reach the goal *once* in
1,000 evaluation episodes; with curiosity attached, every seed reaches it.

![learning curves](figures/fig2_learning_curves_tuned.png)

That is a large effect, and a large effect is exactly when a result most deserves
to be attacked. So the study spends most of its compute attacking it:

- **The suggested defaults fail for both arms.** At the hyperparameters this
  project started from, neither arm ever reaches the goal, in any seed. The
  comparison above only exists inside a configuration that had to be found.
- **η has to be right.** Curiosity is not free improvement: across the swept
  values, most settings leave the agent no better than the baseline.
- **The inverse-dynamics head barely matters here** — and the reason it does not
  is visible in the intrinsic-reward decay curve, not just in the score.
- **Is it curiosity or the entropy bonus?** The tuned configuration raised the
  entropy coefficient at the same time it added curiosity. A separate grid holds
  curiosity fixed and puts entropy back to its original value.
- **Is the baseline being sandbagged?** One implementation choice about how to
  handle the 200-step time limit turns out to matter for what plain PPO can do,
  so both arms are re-run with that choice inverted.

Full numbers, tables and figures: **[`docs/RESULTS.md`](docs/RESULTS.md)** (generated,
not transcribed). Reasoning and interpretation:
**[`docs/TECHNICAL_NOTE.md`](docs/TECHNICAL_NOTE.md)**.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Run the tests (fast, no training):

```bash
python -m pytest
```

Run the end-to-end demonstration — one seed per arm, ~4 minutes on a laptop CPU:

```bash
python -m experiments.demo
```

Reproduce the full study (CPU only; several hours on a laptop, resumable):

```bash
python -m experiments.run_grid --grids all --workers 4
python -m experiments.make_report
```

`run_grid` skips runs that already have results, so it can be interrupted and
restarted. `make_report` regenerates every figure and table in `docs/RESULTS.md`
from `results/`.

## What is in here

```
curiosity_ppo/
  envs/mountaincar.py     environment factories, autoreset correction
  agents/policy.py        actor-critic network (shared by both arms)
  agents/buffer.py        rollout storage, GAE over a (time, env) grid
  agents/ppo.py           PPO; the one branch point for curiosity
  curiosity/icm.py        encoder + forward + inverse models, own optimiser
  evaluate.py             held-out evaluation, the primary metric
  config.py               every knob a run can turn, in one dataclass
  analysis/               aggregation, permutation tests, figures
experiments/
  grids.py                the five experiment groups and why each exists
  run_grid.py             parallel, resumable grid runner
  make_report.py          regenerates docs/RESULTS.md and figures/
  demo.py                 short end-to-end demonstration
tests/                    38 tests, including the experiment's control
docs/
  RESULTS.md              generated results
  TECHNICAL_NOTE.md       why this problem, what I traded off, what I'd do next
  DESIGN.md               why the code is shaped this way
results/                  one directory per run: curve.csv + summary.json
figures/                  generated figures
```

## How the comparison is kept honest

The claim "these two arms differ only by the intrinsic reward" is worth exactly
as much as the mechanism enforcing it. Here that mechanism is:

- **One agent class, one network, one training loop.** `PPOAgent(env, icm=None)`
  is the baseline; passing an `ICMModule` is the curiosity arm. The only
  difference in the code path is two lines that add `eta * r_i` to the stored
  reward.
- **A test that fails if that stops being true.** Attaching a curiosity module
  with `eta=0` must reproduce the baseline's parameters bitwise
  (`tests/test_ppo.py::test_arms_are_identical_when_eta_is_zero`). Any leak of a
  second RNG draw, an extra optimiser step, or a different data ordering into the
  curiosity path breaks it.
- **Separate optimisers over disjoint parameters.** No ICM gradient can reach the
  policy and no policy gradient can reach the ICM; both directions are tested.
- **Held-out evaluation.** Every headline number comes from 100 frozen-policy
  episodes on environments seeded disjointly from training, not from training
  curves.
- **Generated reporting.** `docs/RESULTS.md` is produced from the run artefacts,
  so a stale claim shows up as a diff rather than going unnoticed.

`docs/DESIGN.md` explains the choices that are load-bearing, including two — the
vector autoreset convention and time-limit bootstrapping — that would quietly
corrupt the experiment if got wrong.

## Reproducibility

- CPU only; no GPU is used or needed.
- A seed fixes network initialisation, action sampling, environment resets and
  minibatch order. Action sampling uses a generator owned by the policy rather
  than PyTorch's global RNG, so reproducibility does not depend on execution
  order.
- Every run records its full config, the git commit, and wall-clock time in
  `summary.json`.
- Tested on Python 3.14, PyTorch 2.13, Gymnasium 1.3, macOS/arm64.

## Provenance and prior work

The research question, the PPO and ICM implementations, the experiment design,
the analysis and the writing in this repository are mine. It grew out of a
reproduction study I did as a course project at Northeastern; that project is
where I first implemented PPO for this environment and first hit the failure
documented in §1 of the results. Everything here was rebuilt from scratch around
a different question, with a different evaluation protocol, additional control
conditions, and a re-run of every experiment — no number in this repository is
carried over from that work.

Dependencies: PyTorch, Gymnasium (Farama Foundation), NumPy, pandas, matplotlib —
all used under their own licences. This repository is MIT-licensed.

## References

1. Pathak, D., Agrawal, P., Efros, A. A., & Darrell, T. (2017). *Curiosity-driven
   exploration by self-supervised prediction.* ICML.
2. Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017).
   *Proximal policy optimization algorithms.* arXiv:1707.06347.
3. Schulman, J., Moritz, P., Levine, S., Jordan, M., & Abbeel, P. (2016).
   *High-dimensional continuous control using generalized advantage estimation.* ICLR.
4. Pardo, F., Tavakoli, A., Levdik, V., & Kormushev, P. (2018). *Time limits in
   reinforcement learning.* ICML.
5. Burda, Y., Edwards, H., Storkey, A., & Klimov, O. (2019). *Exploration by
   random network distillation.* ICLR.
6. Towers, M., et al. (2023). *Gymnasium.* Farama Foundation.
