"""
Reproducible, leakage-safe train/val/test splitting done at load time.

No split is ever written to disk as a separate copy of the data: this module
only returns index arrays into the single cached (spikes, labels) file, so
storage stays at one dataset per (session, region). The seed fully determines
the split, so re-running with the same seed reproduces identical indices --
that seed is what should be logged in the run config, not the indices
themselves.

Splitting is stratified by class and, for now, done at the trial level within
one session. Once multiple sessions/subjects are combined, extend this to
split at the session (or subject) level instead so no trial from a held-out
session leaks into training via a shared session embedding.
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class Splits:
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray


def stratified_trial_split(labels: np.ndarray, seed: int, val_frac: float = 0.15, test_frac: float = 0.15) -> Splits:
    rng = np.random.default_rng(seed)
    train_idx, val_idx, test_idx = [], [], []

    for cls in np.unique(labels):
        cls_idx = np.where(labels == cls)[0]
        rng.shuffle(cls_idx)

        n = len(cls_idx)
        n_test = max(1, int(round(n * test_frac)))
        n_val = max(1, int(round(n * val_frac)))
        n_train = n - n_val - n_test
        if n_train < 1:
            raise ValueError(f"class {cls} has only {n} trials, too few to split with val_frac={val_frac}, test_frac={test_frac}")

        train_idx.append(cls_idx[:n_train])
        val_idx.append(cls_idx[n_train:n_train + n_val])
        test_idx.append(cls_idx[n_train + n_val:])

    train_idx = np.sort(np.concatenate(train_idx))
    val_idx = np.sort(np.concatenate(val_idx))
    test_idx = np.sort(np.concatenate(test_idx))

    assert len(set(train_idx) & set(val_idx) & set(test_idx)) == 0
    return Splits(train=train_idx, val=val_idx, test=test_idx)
