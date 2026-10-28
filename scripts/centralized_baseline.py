#!/usr/bin/env python
"""Centralised baseline: train one model on the union of all client partitions.

Gives an upper-bound reference for the federated runs (same model, same preprocessing).
Usage: python scripts/centralized_baseline.py --epochs 10 --max-per-client 50000
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from emberfl.data import BatchLoader, load_split
from emberfl.task import MalwareMLP, evaluate, get_device, train


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--partitions-dir", type=Path, default=Path("data/partitions"))
    ap.add_argument("--test-dir", type=Path, default=Path("data/test"))
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--max-per-client", type=int, default=0)
    a = ap.parse_args()

    parts = [load_split(d, a.max_per_client) for d in sorted(a.partitions_dir.glob("client_*"))]
    X = torch.cat([p[0] for p in parts])
    y = torch.cat([p[1] for p in parts])
    Xt, yt = load_split(a.test_dir)
    train_loader = BatchLoader(X, y, np.arange(len(y)), a.batch_size, shuffle=True)
    test_loader = BatchLoader(Xt, yt, np.arange(len(yt)), 4096, shuffle=False)

    dev, model = get_device(), MalwareMLP()
    for ep in range(1, a.epochs + 1):
        loss = train(model, train_loader, 1, a.lr, dev)
        _, m = evaluate(model, test_loader, dev)
        print(f"epoch {ep:02d}  train_loss={loss:.4f}  " + "  ".join(f"{k}={v:.4f}" for k, v in m.items()))


if __name__ == "__main__":
    main()
