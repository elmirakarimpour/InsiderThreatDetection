from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


DEFAULT_INCIDENT_LABELS_PATH = Path("data/raw/answers/insiders.csv")
DEFAULT_DATASET = "5.2"
DEFAULT_TEST_SCORES_PATH = Path(
    "data/processed/anomaly_scores/bilstm_idec/anomaly_scores_test.csv.gz"
)
DEFAULT_QUANTILE_NAMES = ("q90", "q95", "q97.5")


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


def binary_counts(
    y_true: np.ndarray,
    predictions: np.ndarray,
) -> dict[str, int]:
    """Return TP/FP/FN/TN counts for binary arrays without using labels in training."""
    labels = np.asarray(y_true).astype(int)
    pred = np.asarray(predictions).astype(int)
    if labels.ndim != 1 or pred.ndim != 1 or len(labels) != len(pred):
        raise ValueError("y_true and predictions must be 1D arrays with equal lengths.")
    if not set(np.unique(labels)).issubset({0, 1}):
        raise ValueError("y_true must contain only binary labels 0 and 1.")
    if not set(np.unique(pred)).issubset({0, 1}):
        raise ValueError("predictions must contain only binary values 0 and 1.")
    return {
        "tp": int(((labels == 1) & (pred == 1)).sum()),
        "fp": int(((labels == 0) & (pred == 1)).sum()),
        "fn": int(((labels == 1) & (pred == 0)).sum()),
        "tn": int(((labels == 0) & (pred == 0)).sum()),
    }


def load_incidents(
    labels_path: str | Path = DEFAULT_INCIDENT_LABELS_PATH,
    *,
    dataset: str = DEFAULT_DATASET,
) -> pd.DataFrame:
    """Load CERT incident intervals for one dataset version."""
    path = Path(labels_path)
    if not path.is_file():
        raise FileNotFoundError(f"Incident label file not found: {path}")
    incidents = pd.read_csv(path)
    required = {"dataset", "user", "start", "end"}
    missing = required.difference(incidents.columns)
    if missing:
        raise ValueError(
            f"Incident label file missing columns: {sorted(missing)}"
        )
    dataset_mask = (
        incidents["dataset"]
        .astype(str)
        .str.strip()
        .eq(str(dataset).strip())
    )
    selected = incidents.loc[dataset_mask].copy()
    if selected.empty:
        raise ValueError(f"No incidents found for dataset {dataset!r}.")
    selected["user"] = (
        selected["user"].astype(str).str.strip().str.upper()
    )
    selected["incident_start"] = pd.to_datetime(
        selected["start"], errors="coerce"
    ).dt.normalize()
    selected["incident_end"] = pd.to_datetime(
        selected["end"], errors="coerce"
    ).dt.normalize()
    if (
        selected["incident_start"].isna().any()
        or selected["incident_end"].isna().any()
    ):
        raise ValueError("Incident start/end values contain invalid dates.")
    if (selected["incident_end"] < selected["incident_start"]).any():
        raise ValueError("Incident end precedes start in incident labels.")
    return selected[["user", "incident_start", "incident_end"]].reset_index(
        drop=True
    )


def label_windows_by_incident_overlap(
    windows: pd.DataFrame,
    incidents: pd.DataFrame,
) -> np.ndarray:
    """Return a user-specific inclusive window/incident overlap label per row.

    A 7-calendar-day window is positive when its inclusive date range overlaps
    an incident date interval belonging to the same canonicalized user.
    """
    required_window = {"user_id", "window_start_date", "window_end_date"}
    missing = required_window.difference(windows.columns)
    if missing:
        raise ValueError(f"Windows missing columns: {sorted(missing)}")
    required_incident = {"user", "incident_start", "incident_end"}
    missing = required_incident.difference(incidents.columns)
    if missing:
        raise ValueError(f"Incidents missing columns: {sorted(missing)}")

    users = (
        windows["user_id"].astype(str).str.strip().str.upper().to_numpy()
    )
    window_start = pd.to_datetime(
        windows["window_start_date"], errors="coerce"
    ).dt.normalize()
    window_end = pd.to_datetime(
        windows["window_end_date"], errors="coerce"
    ).dt.normalize()
    if window_start.isna().any() or window_end.isna().any():
        raise ValueError("Window start/end values contain invalid dates.")
    if (window_end < window_start).any():
        raise ValueError("Window end precedes start in windows.")
    start_values = window_start.to_numpy()
    end_values = window_end.to_numpy()

    incident_user = (
        incidents["user"].astype(str).str.strip().str.upper().to_numpy()
    )
    incident_start = pd.to_datetime(
        incidents["incident_start"], errors="coerce"
    ).dt.normalize().to_numpy()
    incident_end = pd.to_datetime(
        incidents["incident_end"], errors="coerce"
    ).dt.normalize().to_numpy()
    if (
        pd.isna(incident_start).any()
        or pd.isna(incident_end).any()
    ):
        raise ValueError("Incident intervals contain invalid dates.")

    labels = np.zeros(len(windows), dtype=bool)
    for user in np.unique(incident_user):
        user_windows = users == user
        if not user_windows.any():
            continue
        user_incidents = incident_user == user
        starts = incident_start[user_incidents]
        ends = incident_end[user_incidents]
        overlap = (
            start_values[user_windows, None] <= ends[None, :]
        ) & (
            end_values[user_windows, None] >= starts[None, :]
        )
        labels[user_windows] = overlap.any(axis=1)
    return labels


def count_incidents_overlapping_windows(
    windows: pd.DataFrame,
    incidents: pd.DataFrame,
) -> int:
    """Count incidents overlapping the overall inclusive date range of windows."""
    if windows.empty:
        return 0
    window_start = pd.to_datetime(
        windows["window_start_date"], errors="coerce"
    ).dt.normalize()
    window_end = pd.to_datetime(
        windows["window_end_date"], errors="coerce"
    ).dt.normalize()
    if window_start.isna().any() or window_end.isna().any():
        raise ValueError("Window start/end values contain invalid dates.")
    start = window_start.min()
    end = window_end.max()
    incident_start = pd.to_datetime(
        incidents["incident_start"], errors="coerce"
    ).dt.normalize()
    incident_end = pd.to_datetime(
        incidents["incident_end"], errors="coerce"
    ).dt.normalize()
    overlap = (incident_start <= end) & (incident_end >= start)
    return int(overlap.sum())


def evaluate_complete_model_scores(
    scores: pd.DataFrame,
    incidents: pd.DataFrame,
    *,
    score_column: str = "combined_score",
    alert_columns: tuple[str, ...] | list[str] | None = None,
) -> dict[str, Any]:
    """Evaluate only the final fused score / Validation threshold system.

    Incident labels are consumed here, after model training, scoring, fusion
    and threshold calibration have been frozen.
    """
    required = {"user_id", "window_start_date", "window_end_date", score_column}
    missing = required.difference(scores.columns)
    if missing:
        raise ValueError(f"Test score table missing columns: {sorted(missing)}")
    values = pd.to_numeric(scores[score_column], errors="coerce").to_numpy(
        dtype=float
    )
    if not np.isfinite(values).all():
        raise FloatingPointError(
            "Final fused score contains NaN or infinity on Test."
        )

    if alert_columns is None:
        alert_columns = [
            f"hybrid_alert_{name}" for name in DEFAULT_QUANTILE_NAMES
        ]
    alert_columns = list(alert_columns)
    if not alert_columns:
        raise ValueError(
            "No Validation-calibrated fused alert columns were found."
        )
    missing_alerts = [c for c in alert_columns if c not in scores.columns]
    if missing_alerts:
        raise ValueError(
            f"Alert columns not found in score table: {missing_alerts}"
        )

    labels = label_windows_by_incident_overlap(scores, incidents)
    metrics_by_quantile: dict[str, dict[str, Any]] = {}
    for column in alert_columns:
        predictions = scores[column].to_numpy()
        if predictions.dtype != bool:
            predictions = predictions.astype(bool)
        counts = binary_counts(labels, predictions.astype(int))
        tp = counts["tp"]
        fp = counts["fp"]
        fn = counts["fn"]
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (
            2.0 * tp / (2.0 * tp + fp + fn)
            if (2 * tp + fp + fn)
            else 0.0
        )
        name = column.removeprefix("hybrid_alert_")
        metrics_by_quantile[name] = {
            "alert_column": column,
            **counts,
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
        }

    best_name = max(
        metrics_by_quantile,
        key=lambda key: metrics_by_quantile[key]["f1"],
    )
    positive_mask = labels
    positive_users = (
        scores.loc[positive_mask, "user_id"]
        .astype(str)
        .str.strip()
        .str.upper()
        .nunique()
    )
    window_start = pd.to_datetime(
        scores["window_start_date"], errors="coerce"
    ).dt.normalize()
    window_end = pd.to_datetime(
        scores["window_end_date"], errors="coerce"
    ).dt.normalize()
    return {
        "evaluation_stage": "final_complete_model",
        "labels_used_only_after_freeze": True,
        "score_column": score_column,
        "threshold_system": (
            "Validation-only fused-score quantile threshold system"
        ),
        "test_windows": int(len(scores)),
        "positive_windows": int(labels.sum()),
        "negative_windows": int((~labels).sum()),
        "positive_users": int(positive_users),
        "test_date_start": str(window_start.min().date()),
        "test_date_end": str(window_end.max().date()),
        "total_dataset_incidents": int(len(incidents)),
        "incidents_overlapping_test": int(
            count_incidents_overlapping_windows(scores, incidents)
        ),
        "metrics_by_quantile": metrics_by_quantile,
        "best_f1": {
            "quantile": best_name,
            "f1": float(metrics_by_quantile[best_name]["f1"]),
        },
    }


def evaluate_complete_model(
    scores_path: str | Path = DEFAULT_TEST_SCORES_PATH,
    labels_path: str | Path = DEFAULT_INCIDENT_LABELS_PATH,
    *,
    dataset: str = DEFAULT_DATASET,
    score_column: str = "combined_score",
    alert_columns: tuple[str, ...] | list[str] | None = None,
) -> dict[str, Any]:
    """Load frozen Test scores and incident labels, then evaluate the final model."""
    score_path = Path(scores_path)
    if not score_path.is_file():
        raise FileNotFoundError(f"Test score file not found: {score_path}")
    scores = pd.read_csv(score_path, compression="infer", low_memory=False)
    incidents = load_incidents(labels_path, dataset=dataset)
    return evaluate_complete_model_scores(
        scores,
        incidents,
        score_column=score_column,
        alert_columns=alert_columns,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate the final frozen complete-model Test predictions using "
            "CERT r5.2 user-specific incident-overlap labels."
        )
    )
    parser.add_argument(
        "--scores",
        type=Path,
        default=DEFAULT_TEST_SCORES_PATH,
    )
    parser.add_argument(
        "--labels",
        type=Path,
        default=DEFAULT_INCIDENT_LABELS_PATH,
    )
    parser.add_argument("--dataset", type=str, default=DEFAULT_DATASET)
    parser.add_argument("--score-column", type=str, default="combined_score")
    parser.add_argument(
        "--alert-columns",
        nargs="+",
        default=None,
        help="Optional list of fused alert columns to evaluate.",
    )
    args = parser.parse_args()
    result = evaluate_complete_model(
        scores_path=args.scores,
        labels_path=args.labels,
        dataset=args.dataset,
        score_column=args.score_column,
        alert_columns=args.alert_columns,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
