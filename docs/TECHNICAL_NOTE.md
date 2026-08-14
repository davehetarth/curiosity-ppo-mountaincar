# Technical note

## Why this problem

I chose the research-experiment track to test a claim I already half-believed
rather than to build something new: that curiosity-driven intrinsic reward
(Pathak et al., 2017) rescues agents on hard-exploration tasks. MountainCar-v0 is
the smallest honest instance of that setting — every step pays −1, and an episode
that never reaches the flag returns exactly −200 whatever the agent did, so two
entirely different policies receive identical returns and the policy gradient
carries no information until something succeeds by accident.

What interested me was not "does ICM help" — the literature says yes — but a
methodological question the standard comparison cannot answer. When you add
curiosity to an agent that was not learning, you almost always change other
things to get it working: more entropy, more parallel environments, a longer
budget. Any of those helps a plain policy-gradient method too. So the experiment
I wanted was: **how much of the improvement survives once you control for
everything that changed alongside the intrinsic reward?**

## What I built, and the decisions that mattered

One PPO implementation, one ICM, one evaluation path, a grid runner. The design
effort went into making the comparison hard to fake. The two arms are *the same
code*: `PPOAgent(env, icm=None)` is the baseline, passing an `ICMModule` is the
curiosity arm, and the only difference in the execution path is two lines adding
`eta * r_i` to the stored reward. That is enforced by a test, not by intent —
attaching a curiosity module with `eta=0` must reproduce the baseline's
parameters bitwise. The ICM owns a separate optimiser over a disjoint parameter
set, and tests assert gradients cannot cross either way.

Two smaller decisions turned out to be load-bearing. Gymnasium's vectorised
environments default to an autoreset convention where the observation returned on
a terminal step is the *next* episode's first observation; since ICM's reward is
a function of `(s, a, s')`, that default would have fabricated one transition per
episode and paid the agent handsomely for failing to predict it. The other was
time-limit handling: every unsuccessful episode ends by timeout and the
observation has no clock, so cutting the value target there asks the critic to
fit a return that depends on how many steps remain from an input that cannot
express it. I bootstrap through the cut instead. I expected this to be a detail.

The main tradeoff was seeds versus breadth: ten seeds per arm on the headline,
six on the controls, three on the sweeps, ~72 runs and 100M environment steps on
a laptop CPU. A defensible headline with thin sweeps beats uniformly weak
coverage, and the thin rows carry visibly wide intervals.

## What the result actually is

The headline favours curiosity strongly: vanilla PPO solves 0 of 10 seeds and
never reaches the goal in 1,000 held-out episodes; PPO+ICM solves 7 of 10 (exact
permutation test, p = 1.1e-05).

A 0/10 baseline usually means a broken baseline. This one is not broken. Its
critic's value loss converges to **0.000** while return sits at −200: the critic
has fit the constant return perfectly, so every advantage is identically zero and
the gradient has no direction to move in. That is a correct optimiser reporting
truthfully that the signal contains nothing — the exact vacuum an intrinsic
reward is meant to fill.

Then the controls took the result apart. Changing one thing at a time:

| Change | PPO | PPO+ICM | p |
|---|---|---|---|
| nothing | 0/10 | 7/10 | 1.1e-05 |
| entropy 0.05 → 0.01 | 0/6 | 1/6 | 1.000 |
| time-limit bootstrapping off | 1/6 | 2/6 | 1.000 |
| inverse-dynamics head off (β = 1.0) | — | 0/3 | — |

**The effect survives exactly one of these.** That is the finding I would defend,
and it is not the one I set out to produce. On this task ICM is not an additive
improvement; it is conjunctive with the entropy setting it was tuned alongside,
with a convention in the *baseline's* value-target computation, and with its own
auxiliary head.

Each knock-out has a legible mechanism, which is what convinced me they were real
rather than noise. Restore the reference entropy and the curiosity arm fails too:
curiosity supplies a reason to prefer novel states, not the action-distribution
width to reach them. Switch off timeout bootstrapping and the critic stops
converging (value loss ≈ 170, fitting a time-dependent return from a time-free
state) while the intrinsic reward has decayed to ~1e-4 as ICM predicts it should;
1e-4 cannot steer against an error of 170, so curiosity drowns. Note the
direction — I assumed the baseline was being sandbagged and would improve, but it
barely does (p = 0.375); it is the curiosity arm that collapses (p = 0.008).

The inverse-dynamics ablation surprised me most. Pathak et al. motivate that head
as a filter for uncontrollable state components, and MountainCar has none, so I
expected removing it to cost nothing. It costs everything: 0 of 3 seeds, with the
intrinsic reward decaying ~13,000× further (final r_i 3e-7 versus 4e-3). Without
an objective tying features to actions the encoder collapses into something the
forward model predicts trivially, and the bonus evaporates before it can be
spent. The head earns its place here for a different reason than it was proposed
for.

What did not work: the hyperparameters I started from. At those settings neither
arm reaches the goal in any of 20 runs — reported as §1 of the results rather
than a footnote, because the comparison lives inside a configuration that had to
be searched for.

## How I evaluated it

Every headline number is held-out: 100 complete episodes, policy frozen, on
environments seeded disjointly from training. Training curves are plotted but
never used for a claim. Solve rates get Wilson intervals, which stay sensible at
0/10. Comparisons use an exact permutation test — at ten versus ten it enumerates
all 184,756 relabellings, so nothing distributional is assumed at a sample size
where nothing could be checked. `docs/RESULTS.md` is generated from run
artefacts, so no number in it was transcribed by hand.

## Limitations and what I would test next

One environment, one base algorithm, one curiosity method, and a CPU budget that
capped tuning at targeted iteration rather than a search. Sweeps are three seeds
deep and locate a regime rather than measure one. Because the tuned configuration
was found by iterating against the same task it is evaluated on, some of the
curiosity arm's advantage may be tuning that happens to suit it; the controls
narrow that, they do not eliminate it.

The next experiment is the one this result demands: sweep the *baseline's*
implementation choices — time-limit convention, advantage-normalisation scope,
reward and observation scaling — with the rigour normally reserved for the
method's hyperparameters, and report effect size across that space rather than at
one point in it. Here a single such choice moved the measured effect from
p = 1e-05 to p = 1.000. If that survives on two more environments and one more
method (RND is the obvious second, needing no forward model), it is a result
about how the field measures exploration, not about MountainCar. It costs a few
CPU-hours.

## If I joined Iacon Autonomics

I would build the thing this project kept needing and did not have: infrastructure
that makes a control condition as cheap to run as a headline condition. Every
honest finding here came from a control grid, and every control grid was a manual
decision to spend compute on something that could only make my result look worse.
That asymmetry is a tooling problem, not a discipline problem — and an autonomous
training gym is the right place to fix it. Concretely: when you register an
experiment, the system proposes the confounds worth eliminating, runs the matched
baselines and implementation-variant controls alongside your method, and reports
effect size net of them, so that "my method wins" and "my method wins for the
reason I think" are not separate amounts of work.

Beyond that, I would want to work on evaluation where reward is sparse or
contested — LLM agents especially, where "did it succeed" is itself a learned
judgement, and where the failure I hit here has an exact analogue: a metric that
looks like signal, is fit perfectly, and contains nothing. The most useful thing
this project produced was not the effect I measured but the diagnostic that
explained why the baseline could not move. I would like to build systems that
surface that kind of diagnostic by default.
