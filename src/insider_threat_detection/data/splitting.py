from __future__ import annotations

import pandas as pd


def chronological_split(
    frame: pd.DataFrame,
    timestamp_column: str,
    train_ratio: float = 0.60,
    validation_ratio: float = 0.20,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split by unique timestamps so a timestamp is never assigned to two splits."""
    if not 0 < train_ratio < 1 or not 0 < validation_ratio < 1:
        raise ValueError("Split ratios must be between 0 and 1.")
    if train_ratio + validation_ratio >= 1:
        raise ValueError("train_ratio + validation_ratio must be less than 1.")
    if timestamp_column not in frame:
        raise ValueError(f"Missing timestamp column: {timestamp_column}")

    result = frame.copy()
    result[timestamp_column] = pd.to_datetime(result[timestamp_column], errors="raise")
    unique_times = pd.Index(result[timestamp_column].drop_duplicates().sort_values())
    if len(unique_times) < 3:
        raise ValueError("At least three unique timestamps are required.")

    train_end = max(1, int(len(unique_times) * train_ratio))
    validation_end = max(train_end + 1, int(len(unique_times) * (train_ratio + validation_ratio)))
    validation_end = min(validation_end, len(unique_times) - 1)

    train_times = set(unique_times[:train_end])
    validation_times = set(unique_times[train_end:validation_end])
    test_times = set(unique_times[validation_end:])

    return (
        result[result[timestamp_column].isin(train_times)].copy(),
        result[result[timestamp_column].isin(validation_times)].copy(),
        result[result[timestamp_column].isin(test_times)].copy(),
    )
