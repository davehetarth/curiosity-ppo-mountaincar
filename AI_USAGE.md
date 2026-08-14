# AI Usage

This project grew out of a reproduction study I did as a course project at
Northeastern (Khoury College), where I implemented the PPO side of a
PPO-versus-PPO+ICM comparison on MountainCar-v0. This repository is a rewrite: I
rebuilt the whole pipeline — environment layer, PPO, ICM, evaluation, statistics
and analysis — around a sharper research question than the course version asked,
and re-ran every experiment so that every number reported here was produced by
the code in this repository.

I used AI assistance while doing that, and this file documents where.

## Tools

| Tool | Version / model | What I used it for |
|---|---|---|
| Claude (Anthropic), via Claude Code | Opus-class model, Aug 2026 | Structuring the repository, drafting boilerplate, expanding my test checklist into pytest cases, docstring and README wording, matplotlib styling |
| GitHub Copilot | in-editor completions | Routine line completions (loops, argparse blocks, plotting kwargs) |

No AI system was given the ability to run the experiments unattended, and no
reported result was accepted on an AI tool's word.

## What I used it for, concretely

**Repository structure.** The course version was a flat set of scripts with the
PPO and ICM halves owned by different people, which made it awkward to state
what varied between conditions. I described the experiment I wanted to run and
used Claude as a sounding board for the package layout — separating `envs/`,
`agents/`, `curiosity/`, `analysis/` and `experiments/`, and pushing every knob
into a single `RunConfig` so a results file is never ambiguous about what
produced it. The decision that the two arms must differ by exactly one attribute
(`icm=None` versus an attached module) was mine, carried over from the course
project; the mechanics of enforcing it in code were drafted with assistance.

Representative instruction:

> "Restructure this so the only difference between the baseline and the
> curiosity condition is whether an ICM module is attached. I want a test that
> fails if anything else differs."

That request produced `tests/test_ppo.py::test_arms_are_identical_when_eta_is_zero`,
which is now the control the whole comparison rests on.

**Boilerplate and mechanical code.** Argument parsing, the multiprocessing grid
runner, CSV/JSON serialisation, the markdown table formatter in
`experiments/make_report.py`, and most matplotlib layout code were drafted with
AI assistance and then edited. This is the largest share of AI-generated lines in
the repository and also the least interesting: it is plumbing.

**Tests.** I wrote out what I wanted checked — GAE against a hand-derived
reference, the credit trace being cut at episode boundaries, ICM and policy
gradients not leaking into each other, the eta=0 equivalence, the autoreset
correction — and used AI to turn that list into pytest cases. I then reviewed
each one for whether it could actually fail. Two could not as first written and I
rewrote them.

**Documentation and figures.** Docstrings, this file, the README, and the
figure styling (colour choices, direct labels, band construction) were drafted
with assistance and edited for accuracy. Where a docstring makes a claim about
behaviour, I checked the claim against the code.

## What was not AI-generated

- The research question, and the decision to spend the compute on the
  low-entropy control grid rather than on more seeds of the headline comparison.
- The diagnosis of why the originally suggested hyperparameters fail, which came
  from the course project and from reading the flat `-200` learning curves.
- The choice of held-out evaluation over training-time returns as the primary
  metric, and of an exact permutation test over a t-test.
- Every interpretation in `docs/TECHNICAL_NOTE.md`, including the conclusion
  that runs against the result I would have preferred to report.

## How I verified the output

1. **Tests before trust.** 38 tests in `tests/`, run on every change. The
   equivalence and gradient-isolation tests exist specifically because AI-drafted
   refactors are exactly the kind of change that can silently break the
   experiment's control while leaving the code looking fine.
2. **Hand-derivation for the maths.** GAE is checked against an independently
   written scalar implementation and against closed-form cases where I know the
   answer (`tests/test_buffer.py`).
3. **Nothing transcribed.** `docs/RESULTS.md` is generated from
   `results/*/summary.json` by `python -m experiments.make_report`. No number in
   the report was typed by hand or by a model, so a stale or invented figure
   would show up as a mismatch on regeneration.
4. **Reading the diagnostics, not just the headline.** Entropy, clip fraction and
   intrinsic-reward decay are logged per update precisely so that a run that
   "worked" can be checked for whether it worked for the reason claimed.

## Errors and limitations I ran into

- **A reproducibility bug that only surfaced under test.** Action sampling
  originally drew from PyTorch's global RNG. Seeding at the start of a run made
  that look reproducible, but two identically seeded agents in one process
  diverge as soon as either consumes a random number first. The
  `test_same_seed_reproduces_the_same_rollout` case caught it; the fix is a
  per-policy `torch.Generator` (`curiosity_ppo/agents/policy.py`). AI-drafted
  code reproduced the common idiom, and the common idiom was wrong for my
  purpose.
- **Confidently wrong on a Gymnasium API detail.** Suggested code assumed the
  vector environment's post-terminal observation was the true successor state.
  Under Gymnasium's autoreset it is not — it is the next episode's first
  observation — which would have fed the curiosity module transitions that never
  happened. I found this by printing raw step tuples rather than by inspection,
  and it is now pinned by `tests/test_env.py::test_true_next_observations_recovers_terminal_state`.
- **Plausible-sounding statistics.** An early draft used a t-test on ten seeds.
  That is a distributional assumption I cannot check at that sample size, so I
  replaced it with an exact permutation test that enumerates all 184,756
  relabellings.
- **Fluent prose overstating results.** Draft summaries reached for stronger
  claims than the numbers support ("ICM reliably solves the task"). The
  interpretation in the technical note is deliberately weaker than the first
  draft, because the low-entropy control does not support the stronger reading.

## Responsibility

I read every line of this repository, the tests are mine to defend, and the
conclusions — including the ones that are less flattering than the result I set
out to find — are mine.
