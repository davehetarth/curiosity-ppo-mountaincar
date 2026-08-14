# Design notes

Why the code is shaped the way it is. This is the file to read before changing
anything, because several choices that look arbitrary are load-bearing for the
experiment's validity.

## The experiment has exactly one independent variable

The comparison this repository makes is only meaningful if the two arms differ
by the intrinsic reward and nothing else. That is enforced in three places:

1. **One agent class.** `PPOAgent` takes `icm=None` or an `ICMModule`. There is
   no second training loop, no `if curiosity:` branch around the update, and no
   separate script for the curiosity arm. The only branch is the two lines in
   `collect_rollout` that add `eta * r_i` to the stored reward.
2. **One network.** Both arms use the same `ActorCritic` with the same
   initialisation given a seed.
3. **A test that fails if this stops being true.**
   `test_arms_are_identical_when_eta_is_zero` attaches a curiosity module with
   `eta=0` and asserts the resulting policy parameters are bitwise equal to the
   baseline's. Any refactor that leaks a second source of randomness, an extra
   optimiser step, or a different data ordering into the curiosity path will
   fail it.

`RunConfig.__post_init__` additionally forces `eta = 0` on baseline runs, so a
results file cannot record a curiosity weight for a run that had no curiosity.

## Autoreset mode is not a detail

Gymnasium's vector environments offer two autoreset conventions. Under the
default (`NEXT_STEP`), the step after a terminal step discards the agent's
action and returns a reset observation. Under `SAME_STEP`, the reset happens
within the terminal step and the true final observation is returned in
`info["final_obs"]`.

ICM's reward is a function of `(s_t, a_t, s_{t+1})`. Under the wrong convention,
roughly one transition per episode is a fabrication — a jump from somewhere near
the goal to a fresh start state — and the forward model is asked to predict a
transition that the environment's dynamics never produced. The intrinsic reward
on those steps would be large and meaningless, which is exactly the kind of bug
that produces a working-looking learning curve for the wrong reason.

`make_vec_env` therefore pins `SAME_STEP`, `true_next_observations` recovers the
real successor, and two tests hold both in place.

## Time limits are handled as time limits, not as terminations

Every unsuccessful MountainCar episode ends by hitting the 200-step limit. The
observation is `(position, velocity)` — there is no clock in it. If the value
target is cut at the limit, the critic is asked to fit a return that depends on
how many steps remain, using an input that cannot express how many steps remain.

`bootstrap_on_timeout=True` (the default) instead adds `gamma * V(s_final)` to
the reward on a truncation step while still ending the GAE trace there, which is
the standard partial-episode-bootstrapping treatment.

This choice turned out to matter a great deal for what the baseline can do, so
it is not left as an assumption: the `timeout` grid runs both arms with it
switched off, and the result is reported in `docs/RESULTS.md` alongside the
headline comparison rather than buried.

## Held-out evaluation, not training curves

Training-time episode returns are collected while the policy is still moving,
are averaged over however many episodes happened to finish inside a rollout, and
on a hard-exploration task are dominated by whichever seeds got lucky recently.
They are fine for plotting a trajectory and bad for ranking two methods.

Every headline number comes from `evaluate_policy`: a fixed 100 episodes, policy
frozen, on environments seeded from `EVAL_SEED_OFFSET` so they cannot coincide
with training seeds. Both sampled and greedy action selection are recorded,
because a policy that relies on residual action noise to escape a basin will
show a gap between them.

## Statistics sized for the sample we actually have

Ten seeds per arm is a small sample, and the metric has hard floors and
ceilings. Rather than assume normality, `analysis/stats.py` runs an exact
permutation test: with 10 versus 10 it enumerates all 184,756 relabellings, so
the p-value is exact rather than estimated. Solve rates get Wilson intervals,
which stay sensible at 0/10 and 10/10 where the normal approximation collapses
to zero width.

## Randomness is owned, not ambient

`set_seed` seeds Python, NumPy and Torch and returns a dedicated `Generator`
used for minibatch shuffling. Action sampling uses a `torch.Generator` owned by
the policy rather than Torch's global RNG.

That last point was a bug: with the global RNG, two agents constructed from the
same seed diverge as soon as either one draws first, so reproducibility held
only by accident of execution order. It passed every eyeball check and failed a
test. `test_same_seed_reproduces_the_same_rollout` deliberately runs one agent's
rollout *before* constructing the second, so it would catch a regression.

## Results are artefacts, prose is not

A run writes `curve.csv` and `summary.json` and nothing else. The analysis layer
reads only those files, and `docs/RESULTS.md` is generated. Numbers in the README
and technical note are copied from the generated report, so re-running the grid
and regenerating surfaces any claim that has gone stale, instead of leaving it to
be noticed by a reader.
