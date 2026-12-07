"""Seeding utilities for reproducible experiments.

Exposes a single global ``SEED`` and helpers to seed every relevant RNG
(Python ``random``, NumPy legacy + Generator, and PyTorch CPU/CUDA), plus a
best-effort switch to deterministic algorithms.
"""
from __future__ import annotations

import os
import random
from typing import Optional

import numpy as np

SEED: int = 42
"""Global seed used everywhere in the project."""


def set_all_seeds(seed: int = SEED, *, deterministic: bool = True) -> None:
    """Seed Python, NumPy and PyTorch RNGs.

    Parameters
    ----------
    seed:
        The seed value. Defaults to the global :data:`SEED`.
    deterministic:
        If ``True`` (default) make a best-effort attempt to enable
        deterministic algorithms in PyTorch. This is wrapped in try/except
        because some kernels do not have deterministic implementations and
        would otherwise raise at call time.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if deterministic:
            # cuBLAS determinism for matmul on CUDA >= 10.2
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
            try:
                torch.use_deterministic_algorithms(True, warn_only=True)
            except Exception:
                # Older torch without warn_only, or unsupported op set.
                try:
                    torch.use_deterministic_algorithms(True)
                except Exception:
                    pass
            try:
                torch.backends.cudnn.deterministic = True
                torch.backends.cudnn.benchmark = False
            except Exception:
                pass
    except ImportError:
        # torch not importable in this context; that's fine.
        pass


def get_rng(seed: Optional[int] = None) -> np.random.Generator:
    """Return a fresh seeded NumPy :class:`~numpy.random.Generator`.

    Using an explicit ``Generator`` (rather than the legacy global state)
    keeps corruption / sampling streams independent and reproducible.
    """
    return np.random.default_rng(SEED if seed is None else seed)
