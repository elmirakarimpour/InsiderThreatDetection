from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def binary_detection_metrics(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, float]:
    """Evaluate scores against labels. This module must never be imported by model training."""
    labels = np.asarray(y_true).astype(int)
    values = np.asarray(scores, dtype=float)
    if labels.ndim != 1 or values.ndim != 1 or len(labels) != len(values):
        raise ValueError("y_true and scores must be 1D arrays with equal lengths.")
    if not set(np.unique(labels)).issubset({0, 1}):
        raise ValueError("y_true must contain only binary labels 0 and 1.")
    predictions = (values >= threshold).astype(int)
    result = {
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
    }
    if len(np.unique(labels)) == 2:
        result["roc_auc"] = float(roc_auc_score(labels, values))
        result["average_precision"] = float(average_precision_score(labels, values))
    else:
        result["roc_auc"] = float("nan")
        result["average_precision"] = float("nan")
    return result
