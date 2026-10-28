"""Data loading for EMBER partitions.

Each client/test directory is self-contained:
    X.npy        float32 [n, 2381]   raw EMBER feature vectors
    y.npy        float32 [n]         0 = benign, 1 = malicious
    scaler.npz   mean/std used for standardisation

Directory resolution (so the same code runs in simulation and in Docker):
    1. env EMBERFL_PARTITION_DIR / EMBERFL_TEST_DIR   (set in docker-compose.yml)
    2. run-config  partitions-dir/client_<partition-id>  and  test-dir
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

EMBER_DIM = 2381  # EMBER 2018 == feature_version 2
CLIP = 10.0       # tame EMBER's heavy-tailed features after standardisation
SPLIT_SEED = 0    # fixed so a client's train/val split is stable across rounds


def partition_dir(context) -> Path:
    env = os.environ.get("EMBERFL_PARTITION_DIR")
    if env:
        return Path(env)
    pid = context.node_config.get("partition-id")
    if pid is None:
        raise RuntimeError("No partition-id in node-config and EMBERFL_PARTITION_DIR unset")
    return Path(context.run_config["partitions-dir"]) / f"client_{int(pid)}"


def test_dir(context) -> Path:
    env = os.environ.get("EMBERFL_TEST_DIR")
    return Path(env) if env else Path(context.run_config["test-dir"])


def load_split(d: str | Path, max_samples: int = 0, seed: int = 0):
    """Load + standardise one directory into float32 tensors."""
    d = Path(d)
    X = np.load(d / "X.npy", mmap_mode="r")
    y = np.load(d / "y.npy")
    if max_samples and max_samples < len(y):
        idx = np.sort(np.random.default_rng(seed).choice(len(y), max_samples, replace=False))
        X, y = X[idx], y[idx]
    else:
        X = np.array(X)
    sc = np.load(d / "scaler.npz")
    X = np.clip((X - sc["mean"]) / sc["std"], -CLIP, CLIP).astype(np.float32)
    return torch.from_numpy(X), torch.from_numpy(y.astype(np.float32))


@lru_cache(maxsize=2)
def _cached_split(d: str, max_samples: int):
    return load_split(d, max_samples)


class BatchLoader:
    """Minimal fast loader over in-memory tensors (avoids per-sample DataLoader overhead)."""

    def __init__(self, X, y, idx, batch_size: int, shuffle: bool):
        self.X, self.y = X, y
        self.idx = torch.as_tensor(idx, dtype=torch.long)
        self.batch_size, self.shuffle = batch_size, shuffle

    @property
    def num_examples(self) -> int:
        return len(self.idx)

    def __len__(self) -> int:
        return (self.num_examples + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        order = self.idx[torch.randperm(len(self.idx))] if self.shuffle else self.idx
        for i in range(0, len(order), self.batch_size):
            b = order[i : i + self.batch_size]
            yield self.X[b], self.y[b]


def load_client_data(context, batch_size: int):
    """Return (train_loader, val_loader) for this client's local partition."""
    cfg = context.run_config
    X, y = _cached_split(str(partition_dir(context)), int(cfg["max-train-samples"]))
    perm = np.random.default_rng(SPLIT_SEED).permutation(len(y))
    n_val = int(len(y) * float(cfg["val-fraction"]))
    return (
        BatchLoader(X, y, perm[n_val:], batch_size, shuffle=True),
        BatchLoader(X, y, perm[:n_val], batch_size * 4, shuffle=False),
    )


def load_test_loader(context, batch_size: int = 4096):
    """Global held-out test set (server side). Returns None if it is not present."""
    d = test_dir(context)
    if not (d / "X.npy").exists():
        return None
    X, y = _cached_split(str(d), int(context.run_config["max-test-samples"]))
    return BatchLoader(X, y, np.arange(len(y)), batch_size, shuffle=False)
