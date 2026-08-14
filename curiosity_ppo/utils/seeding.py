"""Seeding for reproducible runs.

Every stochastic component in a run -- weight initialisation, action sampling,
environment resets and minibatch shuffling -- is derived from one integer so a
seed fully determines a run's trajectory on a given machine and library version.
"""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def set_seed(seed: int) -> np.random.Generator:
    """Seed Python, NumPy and Torch, and return a dedicated shuffling RNG.

    The returned :class:`numpy.random.Generator` is handed to the rollout buffer
    for minibatch permutations. Keeping it separate from the global NumPy state
    means adding or removing a call to ``np.random`` anywhere else in the code
    cannot silently change the minibatch order of an existing experiment.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    return np.random.default_rng(seed)


def limit_torch_threads(n: int = 1) -> None:
    """Pin Torch to ``n`` intra-op threads.

    The grid runner launches one OS process per run, so letting each process
    grab every core oversubscribes an 8-core machine badly. These networks are
    small enough that per-op overhead dominates anyway.
    """
    os.environ.setdefault("OMP_NUM_THREADS", str(n))
    torch.set_num_threads(n)
