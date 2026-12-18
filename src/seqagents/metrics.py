"""Scores computed from saved predictions, so every number is reproducible from the cache."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, roc_auc_score


def binary_metrics(y: np.ndarray, scores: np.ndarray) -> dict:
    """Accuracy at Keras' threshold (score > 0.5) and ROC AUC.

    ``scores`` need not be probabilities: the lab's linear-output RNN produces raw values,
    which AUC ranks just the same.
    """
    y = np.asarray(y).ravel()
    s = np.asarray(scores, dtype=float).ravel()
    return {
        "accuracy": float(((s > 0.5).astype(int) == y).mean()),
        "auc": float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else None,
    }


def regression_metrics(y: np.ndarray, pred: np.ndarray) -> dict:
    y = np.asarray(y, dtype=float).ravel()
    p = np.asarray(pred, dtype=float).ravel()
    mse = float(mean_squared_error(y, p))
    return {
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "mae": float(mean_absolute_error(y, p)),
        "r2": float(r2_score(y, p)),
    }


def summarize(values: list[float | None]) -> dict:
    """Mean and sample standard deviation (ddof=1) of seed scores; None values are skipped."""
    arr = np.asarray([v for v in values if v is not None], dtype=float)
    if not len(arr):
        return {"values": [], "mean": None, "std": None, "min": None, "max": None}
    std = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    return {
        "values": arr.tolist(),
        "mean": float(arr.mean()),
        "std": std,
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


def paired_difference(a: list[float], b: list[float]) -> dict:
    """Seed-paired a - b: mean, SD and how many seeds favour a."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    return {**summarize(d.tolist()), "a_wins": int((d > 0).sum()), "n": int(len(d))}
