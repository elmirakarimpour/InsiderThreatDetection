from __future__ import annotations

import numpy as np
import pandas as pd


def build_user_sequences(
    frame: pd.DataFrame,
    feature_columns: list[str],
    user_column: str,
    timestamp_column: str,
    sequence_length: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build rolling sequences per user; returns sequences, user IDs, and window end times."""
    if sequence_length < 1:
        raise ValueError("sequence_length must be at least 1.")
    required = [*feature_columns, user_column, timestamp_column]
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    sequences, users, end_times = [], [], []
    ordered = frame.sort_values([user_column, timestamp_column])
    for user_id, group in ordered.groupby(user_column, sort=False):
        values = group[feature_columns].to_numpy(dtype=np.float32)
        times = pd.to_datetime(group[timestamp_column]).to_numpy()
        if len(values) < sequence_length:
            continue
        for end in range(sequence_length - 1, len(values)):
            start = end - sequence_length + 1
            sequences.append(values[start : end + 1])
            users.append(user_id)
            end_times.append(times[end])

    if not sequences:
        return (
            np.empty((0, sequence_length, len(feature_columns)), dtype=np.float32),
            np.asarray([], dtype=object),
            np.asarray([], dtype="datetime64[ns]"),
        )
    return (
        np.stack(sequences).astype(np.float32),
        np.asarray(users),
        np.asarray(end_times, dtype="datetime64[ns]"),
    )
