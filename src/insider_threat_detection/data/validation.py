from __future__ import annotations

import pandas as pd


def validate_required_columns(
    frame: pd.DataFrame,
    required_columns: list[str],
    *,
    source_name: str = "dataframe",
) -> None:
    """Raise a clear error when required columns are missing."""
    missing = sorted(set(required_columns) - set(frame.columns))
    if missing:
        raise ValueError(f"{source_name} is missing required columns: {missing}")


def validate_user_time_data(
    frame: pd.DataFrame,
    user_column: str,
    timestamp_column: str,
) -> pd.DataFrame:
    """Validate user/time fields and return a sorted copy."""
    validate_required_columns(frame, [user_column, timestamp_column])
    result = frame.copy()
    result[timestamp_column] = pd.to_datetime(result[timestamp_column], errors="raise")
    if result[user_column].isna().any():
        raise ValueError(f"'{user_column}' contains missing values.")
    if result[timestamp_column].isna().any():
        raise ValueError(f"'{timestamp_column}' contains missing values.")
    return result.sort_values([user_column, timestamp_column]).reset_index(drop=True)
