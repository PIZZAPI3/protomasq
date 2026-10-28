"""Metrics relevant to malware detection (EMBER-style)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


def tpr_at_fpr(y_true: np.ndarray, scores: np.ndarray, target_fpr: float) -> float:
    fpr, tpr, _ = roc_curve(y_true, scores)
    return float(np.interp(target_fpr, fpr, tpr))


def binary_metrics(y_true: np.ndarray, logits: np.ndarray) -> dict[str, float]:
    """Accuracy, ROC-AUC and detection rate at fixed false-positive rates.

    Metric names avoid special characters so they are safe as MetricRecord keys.
    If a split contains a single class, AUC/TPR are undefined; we return
    chance-level values so server-side weighted averaging does not break.
    TODO: consider excluding such clients from the aggregate instead.
    """
    y_true = np.asarray(y_true)
    probs = 1.0 / (1.0 + np.exp(-np.asarray(logits, dtype=np.float64)))
    out = {"accuracy": float(((probs >= 0.5) == (y_true >= 0.5)).mean())}
    if len(np.unique(y_true)) == 2:
        out["auc"] = float(roc_auc_score(y_true, probs))
        out["tpr_fpr_0p1pct"] = tpr_at_fpr(y_true, probs, 1e-3)
        out["tpr_fpr_1pct"] = tpr_at_fpr(y_true, probs, 1e-2)
    else:
        out.update(auc=0.5, tpr_fpr_0p1pct=0.0, tpr_fpr_1pct=0.0)
    return out
