"""Run an experiment grid across CPU cores.

Each run is a separate OS process pinned to one Torch thread. These networks are
tiny, so a single run cannot use a whole core's worth of parallelism anyway;
running many independent runs side by side is the only parallelism that pays.

Completed runs are skipped, so an interrupted grid can be resumed with the same
command.

    python -m experiments.run_grid --grids all --workers 8
    python -m experiments.run_grid --grids tuned low_entropy
    python -m experiments.run_grid --grids tuned --force
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import time

from curiosity_ppo.config import RunConfig
from curiosity_ppo.train import train
from experiments.grids import GRID_ORDER, build


def _run_one(payload: tuple[dict, str, bool]) -> tuple[str, str]:
    """Worker entry point. Returns (run_id, status) and never raises.

    A single diverging run should not take down a grid that has already spent
    twenty minutes of CPU on its siblings, so failures are reported rather than
    propagated.
    """
    config_kwargs, results_dir, verbose = payload
    fields = {f for f in RunConfig.__dataclass_fields__}
    config = RunConfig(**{k: v for k, v in config_kwargs.items() if k in fields})
    try:
        train(config, results_dir=results_dir, verbose=verbose)
        return config.run_id, "ok"
    except Exception as exc:  # noqa: BLE001 - report, don't abort the grid
        return config.run_id, f"FAILED: {type(exc).__name__}: {exc}"


def _is_complete(config: RunConfig, results_dir: str) -> bool:
    run_dir = os.path.join(results_dir, config.run_id)
    return os.path.exists(os.path.join(run_dir, "summary.json")) and os.path.exists(
        os.path.join(run_dir, "curve.csv")
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--grids", nargs="+", default=["all"], help=f"any of {GRID_ORDER}, or 'all'")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4)))
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--force", action="store_true", help="re-run runs that already have results")
    parser.add_argument("--quiet", action="store_true", help="suppress per-update logging")
    args = parser.parse_args()

    names = GRID_ORDER if args.grids == ["all"] else args.grids
    runs = build(names)

    if not args.force:
        pending = [r for r in runs if not _is_complete(r, args.results_dir)]
        skipped = len(runs) - len(pending)
        if skipped:
            print(f"skipping {skipped} already-complete run(s); pass --force to redo them")
        runs = pending

    if not runs:
        print("nothing to do")
        return

    total_steps = sum(r.total_env_steps for r in runs)
    print(
        f"running {len(runs)} run(s) from grid(s) {names} "
        f"on {args.workers} worker(s) -- {total_steps / 1e6:.1f}M env steps total",
        flush=True,
    )

    payloads = [(r.to_dict(), args.results_dir, not args.quiet) for r in runs]
    started = time.time()

    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=args.workers) as pool:
        results = []
        for run_id, status in pool.imap_unordered(_run_one, payloads):
            results.append((run_id, status))
            done = len(results)
            print(f"  [{done}/{len(runs)}] {run_id}: {status}", flush=True)

    failures = [r for r in results if r[1] != "ok"]
    print(f"\nfinished {len(results)} run(s) in {(time.time() - started) / 60:.1f} min")
    if failures:
        print(f"{len(failures)} run(s) failed:")
        for run_id, status in failures:
            print(f"  {run_id}: {status}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
