"""Global seeding + deterministic flags for reproducible, honest evaluation.

Every entry point (baseline training, GNN training, Optuna study, graph build)
must call ``seed_everything`` first so that augmentation, samplers, dropout and
fold assignment are reproducible. Single, unseeded numbers are meaningless for
this benchmark (observed best_f1 spanned 0.0017-0.2609 across identical configs).
"""
import os
import random

import numpy as np

try:
    import torch
    _HAS_TORCH = True
except Exception:  # torch is optional for pure-pandas utilities (e.g. splits)
    _HAS_TORCH = False


def seed_everything(seed: int = 42, deterministic: bool = False) -> int:
    """Seed python / numpy / torch / cuda and (optionally) force determinism."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    if _HAS_TORCH:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if deterministic:
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            try:
                torch.use_deterministic_algorithms(True, warn_only=True)
            except Exception:
                pass
    return seed


def seed_worker(worker_id: int) -> None:
    """DataLoader worker init fn (keeps per-worker RNG reproducible)."""
    if not _HAS_TORCH:
        return
    s = torch.initial_seed() % 2 ** 32
    np.random.seed(s)
    random.seed(s)


def make_generator(seed: int = 42):
    """torch.Generator for DataLoader/sampler reproducibility."""
    if not _HAS_TORCH:
        raise RuntimeError("torch not available")
    g = torch.Generator()
    g.manual_seed(seed)
    return g
