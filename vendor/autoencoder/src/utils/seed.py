"""Reproducibility helpers.

Call :func:`set_seed` once per process, before building models or
``DataLoader`` objects, and pass :func:`make_generator` /
:func:`seed_worker` to ``DataLoader`` so shuffling and worker RNGs are
reproducible.

Determinism is deliberately not enforced here: ``torch.use_deterministic_algorithms``
and the cuDNN deterministic flags are left off, since several CUDA kernels used by
convolutional autoencoders have no deterministic implementation and would abort a
training run mid-epoch.
"""

from __future__ import annotations

import random

import numpy as np
import torch

__all__ = ["make_generator", "seed_worker", "set_seed"]


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and torch (CPU and every CUDA device)."""
    seed = int(seed)
    random.seed(seed)
    # NumPy only accepts a 32-bit seed; torch accepts the full 64-bit value.
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_generator(seed: int) -> torch.Generator:
    """Return a CPU generator to pass as ``DataLoader(generator=...)``."""
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    return generator


def seed_worker(worker_id: int) -> None:
    """``DataLoader(worker_init_fn=...)`` hook.

    torch already derives a distinct seed per worker; NumPy and ``random``
    used inside ``Dataset.__getitem__`` need to be reseeded from it.
    """
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)
