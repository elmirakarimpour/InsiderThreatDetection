from __future__ import annotations

import pandas as pd


def add_calendar_features(
    frame: pd.DataFrame,
    timestamp_column: str,
) -> pd.DataFrame:
    """Add generic calendar features; dataset-specific features belong in separate functions."""
    if timestamp_column not in frame:
        raise ValueError(f"Missing timestamp column: {timestamp_column}")
    result = frame.copy()
    timestamps = pd.to_datetime(result[timestamp_column], errors="raise")
    result["hour"] = timestamps.dt.hour
    result["day_of_week"] = timestamps.dt.dayofweek
    result["is_weekend"] = (timestamps.dt.dayofweek >= 5).astype("int8")
    return result
