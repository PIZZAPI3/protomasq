#!/usr/bin/env python
"""Split vectorised EMBER data into per-client folders (+ a global test folder).

Input : a folder with X_train.dat / y_train.dat / X_test.dat / y_test.dat
        (produced by `ember.create_vectorized_features(...)`).
Output: <out>/partitions/client_<i>/{X.npy,y.npy,scaler.npz}  and  <out>/test/{...}

Every output folder is self-contained, so each Docker client only needs ITS folder mounted.

Usage:
  python scripts/partition_data.py --ember-dir D:/ember2018 --out data \
      --num-clients 3 --partition dirichlet --alpha 0.5
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

EMBER_DIM = 2381
CHUNK = 50_000


def read_ember(ember_dir: Path, subset: str, dim: int):
    y = np.memmap(ember_dir / f"y_{subset}.dat", dtype=np.float32, mode="r")
    X = np.memmap(ember_dir / f"X_{subset}.dat", dtype=np.float32, mode="r", shape=(len(y), dim))
    return X, y


def compute_scaler(X, idx):
    s = np.zeros(X.shape[1], np.float64)
    ss = np.zeros_like(s)
    for i in range(0, len(idx), CHUNK):
        blk = np.asarray(X[idx[i : i + CHUNK]], dtype=np.float64)
        s += blk.sum(0)
        ss += (blk ** 2).sum(0)
    mean = s / len(idx)
    std = np.sqrt(np.maximum(ss / len(idx) - mean ** 2, 0.0))
    std[std < 1e-6] = 1.0
    return mean.astype(np.float32), std.astype(np.float32)


def iid_partition(idx, k, rng):
    idx = rng.permutation(idx)
    return [np.sort(p) for p in np.array_split(idx, k)]


def dirichlet_partition(y, idx, k, alpha, rng, min_size=100, max_tries=1000):
    """Label-skew (and implicitly quantity-skew) split. Smaller alpha => more heterogeneous."""
    labels = y[idx]
    for _ in range(max_tries):
        parts = [[] for _ in range(k)]
        for c in (0.0, 1.0):
            cls = rng.permutation(idx[labels == c])
            p = rng.dirichlet([alpha] * k)
            cuts = (np.cumsum(p) * len(cls)).astype(int)[:-1]
            for i, chunk in enumerate(np.split(cls, cuts)):
                parts[i].append(chunk)
        parts = [np.sort(np.concatenate(p)) for p in parts]
        if min(len(p) for p in parts) >= min_size:
            return parts
    raise RuntimeError("Could not produce a valid Dirichlet partition; increase --alpha")


def write_split(X, y, idx, out: Path, mean, std):
    out.mkdir(parents=True, exist_ok=True)
    Xo = np.lib.format.open_memmap(out / "X.npy", mode="w+", dtype=np.float32,
                                   shape=(len(idx), X.shape[1]))
    for i in range(0, len(idx), CHUNK):
        Xo[i : i + CHUNK] = X[idx[i : i + CHUNK]]
    Xo.flush()
    del Xo
    np.save(out / "y.npy", np.asarray(y[idx], dtype=np.float32))
    np.savez(out / "scaler.npz", mean=mean, std=std)


def subsample(idx, n, rng):
    return np.sort(rng.choice(idx, n, replace=False)) if n and n < len(idx) else idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ember-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("data"))
    ap.add_argument("--num-clients", type=int, default=3)
    ap.add_argument("--partition", choices=["iid", "dirichlet"], default="dirichlet")
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--max-per-client", type=int, default=0, help="0 = keep all (dev: e.g. 20000)")
    ap.add_argument("--max-test", type=int, default=0)
    ap.add_argument("--dim", type=int, default=EMBER_DIM)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    X, y = read_ember(a.ember_dir, "train", a.dim)
    labeled = np.flatnonzero(y >= 0)  # EMBER marks the unlabeled samples with -1
    print(f"train: {len(y):,} rows, {len(labeled):,} labeled")

    print("computing scaler ...")
    mean, std = compute_scaler(X, labeled)

    parts = (iid_partition(labeled, a.num_clients, rng) if a.partition == "iid"
             else dirichlet_partition(y, labeled, a.num_clients, a.alpha, rng))

    summary = {}
    for i, idx in enumerate(parts):
        idx = subsample(idx, a.max_per_client, rng)
        write_split(X, y, idx, a.out / "partitions" / f"client_{i}", mean, std)
        summary[f"client_{i}"] = {"n": int(len(idx)), "malware_frac": float(y[idx].mean())}
        print(f"client_{i}: n={len(idx):,}  malware={summary[f'client_{i}']['malware_frac']:.2%}")

    Xt, yt = read_ember(a.ember_dir, "test", a.dim)
    tidx = subsample(np.flatnonzero(yt >= 0), a.max_test, rng)
    write_split(Xt, yt, tidx, a.out / "test", mean, std)
    summary["test"] = {"n": int(len(tidx)), "malware_frac": float(yt[tidx].mean())}
    print(f"test: n={len(tidx):,}")

    (a.out / "partitions").mkdir(parents=True, exist_ok=True)
    (a.out / "partitions" / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
