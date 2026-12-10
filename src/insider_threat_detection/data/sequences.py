from __future__ import annotations

import argparse
import gzip
import json
from collections import deque
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd


def _read_date_column(values: pd.Series, *, source: str) -> pd.Series:
    dates = pd.to_datetime(values, errors="coerce").dt.normalize()
    if dates.isna().any():
        bad_count = int(dates.isna().sum())
        raise ValueError(f"{source} contains {bad_count} invalid dates.")
    return dates


def _iter_sorted_daily_frames(
    path: Path,
    *,
    chunksize: int,
    user_column: str,
    date_column: str,
) -> Iterator[tuple[pd.Timestamp, pd.DataFrame]]:
    """Yield complete date groups while safely handling CSV chunk boundaries."""
    carry_day: pd.Timestamp | None = None
    carry_frame: pd.DataFrame | None = None
    previous_date: pd.Timestamp | None = None

    for chunk in pd.read_csv(path, chunksize=chunksize):
        if user_column not in chunk or date_column not in chunk:
            raise ValueError(
                f"Input must contain {user_column!r} and {date_column!r}."
            )

        chunk[date_column] = _read_date_column(
            chunk[date_column], source=str(path)
        )

        if not chunk[date_column].is_monotonic_increasing:
            raise ValueError(
                "Input daily feature table is not sorted by date. "
                "Sort it by date before calendar completion."
            )

        first_date = chunk[date_column].iloc[0]
        if previous_date is not None and first_date < previous_date:
            raise ValueError("Dates decrease across CSV chunk boundaries.")
        previous_date = chunk[date_column].iloc[-1]

        if carry_frame is not None:
            if first_date == carry_day:
                same_day_mask = chunk[date_column].eq(carry_day)
                if same_day_mask.any():
                    carry_frame = pd.concat(
                        [carry_frame, chunk.loc[same_day_mask]],
                        ignore_index=True,
                    )
                    chunk = chunk.loc[~same_day_mask].copy()

            if not chunk.empty:
                assert carry_day is not None
                yield carry_day, carry_frame
                carry_day = None
                carry_frame = None

        if chunk.empty:
            continue

        grouped = list(chunk.groupby(date_column, sort=False))
        for day, day_frame in grouped[:-1]:
            yield pd.Timestamp(day), day_frame.copy()

        last_day, last_frame = grouped[-1]
        carry_day = pd.Timestamp(last_day)
        carry_frame = last_frame.copy()

    if carry_frame is not None and carry_day is not None:
        yield carry_day, carry_frame


def complete_daily_user_panel_file(
    input_path: str | Path,
    output_path: str | Path,
    *,
    chunksize: int = 50_000,
    user_column: str = "user_id",
    date_column: str = "date",
    observed_column: str = "has_observed_events",
    weekend_days: tuple[int, ...] = (5, 6),
    overwrite: bool = False,
) -> dict[str, int | float | str]:
    """Fill internal no-event calendar days per user and write a compressed panel.

    Each user's calendar is limited to their first and last observed event dates.
    Missing internal user-days receive zero for event-derived features and
    ``has_observed_events=0``. Original active user-days receive 1.

    This records absence of events in the five source logs; it does not assert
    that the person had no real-world activity. No leading or trailing days
    outside each user's observed event interval are invented.

    The input is read twice in chunks: once to determine user date bounds, and
    once to write date-complete daily rows. Peak memory is bounded by the CSV
    chunk plus the users active/in-scope on one calendar day.
    """
    source = Path(input_path)
    destination = Path(output_path)
    partial = destination.with_name(destination.name + ".partial")

    if not source.is_file():
        raise FileNotFoundError(f"Input feature table not found: {source}")
    if chunksize < 1:
        raise ValueError("chunksize must be at least 1.")
    if not set(weekend_days).issubset(set(range(7))) or not weekend_days:
        raise ValueError("weekend_days must contain weekday numbers from 0 to 6.")
    if destination.exists() and not overwrite:
        raise FileExistsError(
            f"Output already exists: {destination}. Refusing to overwrite."
        )
    if partial.exists():
        raise FileExistsError(
            f"Partial output already exists: {partial}. Inspect it first."
        )

    header = list(pd.read_csv(source, nrows=0).columns)
    required = {user_column, date_column}
    if not required.issubset(header):
        raise ValueError(f"Input is missing required columns: {sorted(required - set(header))}")
    if observed_column in header:
        raise ValueError(f"Input already contains reserved column {observed_column!r}.")

    feature_columns = [c for c in header if c not in {user_column, date_column}]
    if not feature_columns:
        raise ValueError("No feature columns found in input table.")

    # Pass 1: determine each user's first and last observed dates.
    bounds: dict[str, tuple[pd.Timestamp, pd.Timestamp]] = {}
    previous_date: pd.Timestamp | None = None
    input_rows = 0

    for chunk in pd.read_csv(
        source,
        usecols=[user_column, date_column],
        chunksize=chunksize,
    ):
        chunk[date_column] = _read_date_column(
            chunk[date_column], source=str(source)
        )
        if not chunk[date_column].is_monotonic_increasing:
            raise ValueError("Input table must be globally sorted by date.")
        if previous_date is not None and chunk[date_column].iloc[0] < previous_date:
            raise ValueError("Input dates decrease across chunks.")
        previous_date = chunk[date_column].iloc[-1]

        if chunk[user_column].isna().any() or chunk[user_column].astype(str).str.strip().eq("").any():
            raise ValueError("Input contains missing or empty user IDs.")

        chunk[user_column] = chunk[user_column].astype(str)
        grouped_bounds = chunk.groupby(user_column, sort=False)[date_column].agg(["min", "max"])
        for user, row in grouped_bounds.iterrows():
            day_min = pd.Timestamp(row["min"])
            day_max = pd.Timestamp(row["max"])
            if user in bounds:
                old_min, old_max = bounds[user]
                bounds[user] = (min(old_min, day_min), max(old_max, day_max))
            else:
                bounds[user] = (day_min, day_max)

        input_rows += len(chunk)

    if not bounds:
        raise ValueError("Input feature table is empty.")

    expected_panel_rows = sum(
        (last_day - first_day).days + 1
        for first_day, last_day in bounds.values()
    )

    # Pass 2: write completed date groups in chronological order.
    active_rows = 0
    inserted_zero_rows = 0
    output_rows = 0
    processed_dates = 0
    previous_day: pd.Timestamp | None = None

    in_scope_users_by_date: dict[pd.Timestamp, list[str]] = {}

    def in_scope_users(day: pd.Timestamp) -> list[str]:
        # Cache the daily roster; there are only 517 calendar dates here.
        cached = in_scope_users_by_date.get(day)
        if cached is not None:
            return cached
        users = [
            user
            for user, (first_day, last_day) in bounds.items()
            if first_day <= day <= last_day
        ]
        users.sort()
        in_scope_users_by_date[day] = users
        return users

    destination.parent.mkdir(parents=True, exist_ok=True)

    try:
        with gzip.open(
            partial,
            mode="wt",
            encoding="utf-8",
            newline="",
            compresslevel=5,
        ) as output:
            output_columns = [*header, observed_column]
            wrote_header = False

            for day, active_frame in _iter_sorted_daily_frames(
                source,
                chunksize=chunksize,
                user_column=user_column,
                date_column=date_column,
            ):
                if previous_day is not None and day <= previous_day:
                    raise ValueError(f"Date group order is invalid at {day.date()}.")
                previous_day = day

                active_frame[user_column] = active_frame[user_column].astype(str)
                if active_frame[user_column].duplicated().any():
                    raise ValueError(
                        f"Duplicate active user-day rows found on {day.date()}."
                    )

                numeric = active_frame[feature_columns].apply(
                    pd.to_numeric, errors="coerce"
                )
                values = numeric.to_numpy(dtype=np.float64)
                if not np.isfinite(values).all():
                    raise ValueError(
                        f"Non-finite or non-numeric features found on {day.date()}."
                    )
                active_frame[feature_columns] = numeric
                active_frame[observed_column] = np.int8(1)

                scoped = in_scope_users(day)
                active_users = set(active_frame[user_column])
                unexpected = active_users.difference(scoped)
                if unexpected:
                    raise ValueError(
                        f"Users outside their observed date bounds on {day.date()}: "
                        f"{sorted(unexpected)[:5]}"
                    )

                missing_users = [user for user in scoped if user not in active_users]
                if missing_users:
                    zero_frame = pd.DataFrame(0, index=range(len(missing_users)), columns=feature_columns)
                    zero_frame.insert(0, date_column, day)
                    zero_frame.insert(0, user_column, missing_users)
                    zero_frame[observed_column] = np.int8(0)

                    weekday = day.dayofweek
                    if "is_weekend" in zero_frame.columns:
                        zero_frame["is_weekend"] = int(weekday in weekend_days)
                    if "day_of_week" in zero_frame.columns:
                        zero_frame["day_of_week"] = weekday
                    if "day_of_week_sin" in zero_frame.columns:
                        zero_frame["day_of_week_sin"] = np.sin(2 * np.pi * weekday / 7)
                    if "day_of_week_cos" in zero_frame.columns:
                        zero_frame["day_of_week_cos"] = np.cos(2 * np.pi * weekday / 7)

                    day_panel = pd.concat([active_frame, zero_frame], ignore_index=True)
                    inserted_zero_rows += len(zero_frame)
                else:
                    day_panel = active_frame

                day_panel = day_panel.sort_values(user_column, kind="stable")
                day_panel = day_panel[output_columns]
                day_panel.to_csv(
                    output,
                    index=False,
                    header=not wrote_header,
                )
                wrote_header = True

                active_rows += len(active_frame)
                output_rows += len(day_panel)
                processed_dates += 1

                if output_rows > expected_panel_rows:
                    raise RuntimeError("Output row count exceeded expected calendar panel size.")

                if processed_dates % 30 == 0:
                    print(
                        f"Calendarized through {day.date()} | "
                        f"rows={output_rows:,} | inserted_zero_days={inserted_zero_rows:,}"
                    )

        if output_rows != expected_panel_rows:
            raise RuntimeError(
                f"Calendar panel row mismatch: expected={expected_panel_rows:,}, "
                f"observed={output_rows:,}."
            )
        if active_rows != input_rows:
            raise RuntimeError(
                f"Active row count mismatch: input={input_rows:,}, output={active_rows:,}."
            )

        partial.replace(destination)

    except Exception:
        if partial.exists():
            partial.unlink()
        raise

    return {
        "users": len(bounds),
        "calendar_days_processed": processed_dates,
        "active_user_day_rows": active_rows,
        "inserted_zero_activity_days": inserted_zero_rows,
        "total_calendar_user_day_rows": output_rows,
        "expected_calendar_user_day_rows": expected_panel_rows,
        "output_size_mb": round(destination.stat().st_size / (1024**2), 2),
        "output_path": str(destination),
    }


def build_user_sequences(
    frame: pd.DataFrame,
    feature_columns: list[str],
    user_column: str,
    timestamp_column: str,
    sequence_length: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build rolling windows only within strictly consecutive calendar-day runs.

    This in-memory helper is intended for small datasets and tests. Do not use it
    to materialize all overlapping CERT windows: use a lazy Dataset or batched
    window iterator for full-scale model training.
    """
    if sequence_length < 1:
        raise ValueError("sequence_length must be at least 1.")
    required = [*feature_columns, user_column, timestamp_column]
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    ordered = frame.copy()
    ordered[timestamp_column] = pd.to_datetime(ordered[timestamp_column], errors="raise").dt.normalize()
    ordered = ordered.sort_values([user_column, timestamp_column])

    sequences: list[np.ndarray] = []
    users: list[str] = []
    end_times: list[np.datetime64] = []

    for user_id, group in ordered.groupby(user_column, sort=False):
        if group[timestamp_column].duplicated().any():
            raise ValueError(
                f"Duplicate user-day rows found for user {user_id}."
            )

        values = group[feature_columns].to_numpy(dtype=np.float32)
        times = group[timestamp_column].to_numpy(dtype="datetime64[D]")
        if not np.isfinite(values).all():
            raise ValueError(f"Features contain NaN or infinite values for user {user_id}.")

        # Split at missing calendar days; never bridge an unobserved gap.
        day_differences = np.diff(times).astype("timedelta64[D]").astype(np.int64)
        run_starts = np.r_[0, np.flatnonzero(day_differences != 1) + 1]
        run_ends = np.r_[run_starts[1:], len(values)]

        for run_start, run_end in zip(run_starts, run_ends):
            run_values = values[run_start:run_end]
            run_times = times[run_start:run_end]
            if len(run_values) < sequence_length:
                continue
            for end in range(sequence_length - 1, len(run_values)):
                start = end - sequence_length + 1
                sequences.append(run_values[start:end + 1])
                users.append(str(user_id))
                end_times.append(run_times[end])

    if not sequences:
        return (
            np.empty((0, sequence_length, len(feature_columns)), dtype=np.float32),
            np.asarray([], dtype=object),
            np.asarray([], dtype="datetime64[ns]"),
        )

    return (
        np.stack(sequences).astype(np.float32),
        np.asarray(users, dtype=object),
        np.asarray(end_times, dtype="datetime64[ns]"),
    )



# ============================================================
# Split-wise sequence generation configuration
# ============================================================

SEQUENCE_INPUT_FILES = {
    "train": Path("data/interim/cert_r52_train_scaled.csv.gz"),
    "validation": Path("data/interim/cert_r52_validation_scaled.csv.gz"),
    "test": Path("data/interim/cert_r52_test_scaled.csv.gz"),
}

SEQUENCE_OUTPUT_DIR = Path("data/processed/sequences")
SEQUENCE_LENGTH = 7
SEQUENCE_CHUNK_SIZE = 50_000

SEQUENCE_USER_COLUMN = "user_id"
SEQUENCE_DATE_COLUMN = "date"
SEQUENCE_OBSERVED_COLUMN = "has_observed_events"
SEQUENCE_METADATA_COLUMNS = {
    SEQUENCE_USER_COLUMN,
    SEQUENCE_DATE_COLUMN,
    SEQUENCE_OBSERVED_COLUMN,
}

EXPECTED_SCALED_SPLIT_PROFILE = {
    "train": {
        "rows": 599_722,
        "users": 2_000,
        "active_rows": 431_172,
        "start": "2010-01-02",
        "end": "2010-11-07",
    },
    "validation": {
        "rows": 189_455,
        "users": 1_869,
        "active_rows": 132_239,
        "start": "2010-11-08",
        "end": "2011-02-18",
    },
    "test": {
        "rows": 184_090,
        "users": 1_812,
        "active_rows": 130_238,
        "start": "2011-02-19",
        "end": "2011-06-02",
    },
}

FORBIDDEN_SEQUENCE_COLUMNS = {
    "label",
    "labels",
    "scenario",
    "insider",
    "is_insider",
    "is_anomaly",
    "anomaly_label",
    "attack_label",
    "ground_truth",
}


def _sequence_output_paths(split_name: str) -> dict[str, Path]:
    split_dir = SEQUENCE_OUTPUT_DIR / split_name
    return {
        "features": split_dir / "features.npy",
        "window_indices": split_dir / "window_indices.npy",
        "metadata": split_dir / "metadata.csv.gz",
    }


def _sequence_partial_paths(split_name: str) -> dict[str, Path]:
    final_paths = _sequence_output_paths(split_name)
    return {
        name: path.with_name(path.name + ".partial")
        for name, path in final_paths.items()
    }


def _read_sequence_feature_schema() -> list[str]:
    """Validate the three scaled split schemas and return ordered features."""

    reference_columns: list[str] | None = None

    for split_name, path in SEQUENCE_INPUT_FILES.items():
        if not path.is_file():
            raise FileNotFoundError(
                f"Scaled {split_name} file not found: {path}"
            )

        columns = pd.read_csv(path, nrows=0).columns.tolist()

        if len(columns) != len(set(columns)):
            raise ValueError(
                f"Duplicate column names found in {path}."
            )

        missing = SEQUENCE_METADATA_COLUMNS - set(columns)
        if missing:
            raise ValueError(
                f"{split_name} is missing metadata columns: {sorted(missing)}"
            )

        lower_columns = {column.strip().lower() for column in columns}
        forbidden = lower_columns & FORBIDDEN_SEQUENCE_COLUMNS
        if forbidden:
            raise ValueError(
                f"Label-related columns found in {split_name}: {sorted(forbidden)}"
            )

        features = [
            column
            for column in columns
            if column not in SEQUENCE_METADATA_COLUMNS
        ]
        if not features:
            raise ValueError(
                f"No numeric model features found in {path}."
            )

        if reference_columns is None:
            reference_columns = columns
        elif columns != reference_columns:
            raise ValueError(
                f"Column schema/order differs in {split_name}."
            )

    assert reference_columns is not None
    return [
        column
        for column in reference_columns
        if column not in SEQUENCE_METADATA_COLUMNS
    ]


def _parse_observed_flags(series: pd.Series) -> np.ndarray:
    """Convert observed-day metadata to a validated boolean array."""

    if pd.api.types.is_bool_dtype(series):
        return series.to_numpy(dtype=bool)

    normalized = (
        series.astype("string")
        .str.strip()
        .str.lower()
    )
    mapping = {
        "true": True,
        "false": False,
        "1": True,
        "0": False,
    }
    parsed = normalized.map(mapping)

    if parsed.isna().any():
        raise ValueError(
            f"Invalid values in {SEQUENCE_OBSERVED_COLUMN}."
        )

    return parsed.to_numpy(dtype=bool)


def _validate_sequence_day(
    day: pd.Timestamp,
    frame: pd.DataFrame,
    feature_columns: list[str],
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Validate one complete date group and return IDs, features, activity flags."""

    if frame.empty:
        raise ValueError(f"Empty daily group encountered for {day.date()}.")

    if not frame[SEQUENCE_DATE_COLUMN].eq(day).all():
        raise ValueError(
            f"Date-group mismatch while processing {day.date()}."
        )

    user_ids = frame[SEQUENCE_USER_COLUMN].astype("string")
    if user_ids.isna().any() or user_ids.str.strip().eq("").any():
        raise ValueError(
            f"Missing or empty user IDs on {day.date()}."
        )

    if user_ids.duplicated().any():
        raise ValueError(
            f"Duplicate user-day rows found on {day.date()}."
        )

    numeric = frame[feature_columns].apply(
        pd.to_numeric,
        errors="coerce",
    )
    if numeric.isna().any().any():
        invalid = numeric.columns[numeric.isna().any()].tolist()
        raise ValueError(
            f"Missing or non-numeric features on {day.date()}: {invalid}"
        )

    values = numeric.to_numpy(dtype=np.float32, copy=False)
    if not np.isfinite(values).all():
        raise ValueError(
            f"NaN or infinite scaled values found on {day.date()}."
        )

    observed = _parse_observed_flags(frame[SEQUENCE_OBSERVED_COLUMN])

    return user_ids.astype(str).tolist(), values, observed


def _count_split_windows(
    split_name: str,
    feature_columns: list[str],
    *,
    sequence_length: int,
    chunksize: int,
) -> dict[str, int | str]:
    """First streaming pass: validate a split and count its rolling windows."""

    input_path = SEQUENCE_INPUT_FILES[split_name]
    last_state: dict[str, tuple[pd.Timestamp, int]] = {}
    user_ids_seen: set[str] = set()

    row_count = 0
    active_rows = 0
    window_count = 0
    first_date: pd.Timestamp | None = None
    last_date: pd.Timestamp | None = None

    print(f"\nInspecting {split_name.upper()} for valid windows...")

    for day, day_frame in _iter_sorted_daily_frames(
        input_path,
        chunksize=chunksize,
        user_column=SEQUENCE_USER_COLUMN,
        date_column=SEQUENCE_DATE_COLUMN,
    ):
        ids, _, observed = _validate_sequence_day(
            day,
            day_frame,
            feature_columns,
        )

        if first_date is None:
            first_date = day
        last_date = day

        active_rows += int(observed.sum())
        row_count += len(ids)
        user_ids_seen.update(ids)

        for user_id in ids:
            previous = last_state.get(user_id)

            if (
                previous is not None
                and previous[0] == day - pd.Timedelta(days=1)
            ):
                run_length = min(previous[1] + 1, sequence_length)
            else:
                run_length = 1

            if run_length >= sequence_length:
                window_count += 1

            last_state[user_id] = (day, run_length)

    if first_date is None or last_date is None:
        raise ValueError(f"Scaled {split_name} split is empty.")

    expected = EXPECTED_SCALED_SPLIT_PROFILE[split_name]
    actual_checks = {
        "rows": row_count,
        "users": len(user_ids_seen),
        "active_rows": active_rows,
        "start": first_date.strftime("%Y-%m-%d"),
        "end": last_date.strftime("%Y-%m-%d"),
    }

    for key, expected_value in expected.items():
        if actual_checks[key] != expected_value:
            raise ValueError(
                f"{split_name} {key} mismatch: expected {expected_value}, "
                f"found {actual_checks[key]}."
            )

    if window_count == 0:
        raise ValueError(
            f"No {sequence_length}-day windows could be built for {split_name}."
        )

    print(
        f"{split_name.upper()}: rows={row_count:,}, "
        f"users={len(user_ids_seen):,}, windows={window_count:,}"
    )

    return {
        "rows": row_count,
        "unique_users": len(user_ids_seen),
        "active_rows": active_rows,
        "zero_activity_rows": row_count - active_rows,
        "window_count": window_count,
        "start_date": actual_checks["start"],
        "end_date": actual_checks["end"],
    }


def _write_split_sequence_arrays(
    split_name: str,
    feature_columns: list[str],
    split_stats: dict[str, int | str],
    *,
    sequence_length: int,
    chunksize: int,
) -> dict[str, int | float | str]:
    """Second streaming pass: write one feature matrix and window row indices."""

    input_path = SEQUENCE_INPUT_FILES[split_name]
    output_paths = _sequence_output_paths(split_name)
    partial_paths = _sequence_partial_paths(split_name)

    rows_expected = int(split_stats["rows"])
    windows_expected = int(split_stats["window_count"])
    feature_count = len(feature_columns)

    output_paths["features"].parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    feature_matrix = np.lib.format.open_memmap(
        partial_paths["features"],
        mode="w+",
        dtype=np.float32,
        shape=(rows_expected, feature_count),
    )
    window_indices = np.lib.format.open_memmap(
        partial_paths["window_indices"],
        mode="w+",
        dtype=np.int64,
        shape=(windows_expected, sequence_length),
    )

    buffers: dict[str, deque[int]] = {}
    last_dates: dict[str, pd.Timestamp] = {}

    row_cursor = 0
    window_cursor = 0
    users_with_windows: set[str] = set()
    first_window_end: pd.Timestamp | None = None
    last_window_end: pd.Timestamp | None = None

    metadata_columns = [
        "sequence_index",
        "user_id",
        "window_start_date",
        "window_end_date",
        "end_day_has_observed_events",
    ]

    try:
        with gzip.open(
            partial_paths["metadata"],
            mode="wt",
            encoding="utf-8",
            newline="",
            compresslevel=5,
        ) as metadata_output:
            metadata_header_written = False

            for day, day_frame in _iter_sorted_daily_frames(
                input_path,
                chunksize=chunksize,
                user_column=SEQUENCE_USER_COLUMN,
                date_column=SEQUENCE_DATE_COLUMN,
            ):
                ids, values, observed = _validate_sequence_day(
                    day,
                    day_frame,
                    feature_columns,
                )

                next_row_cursor = row_cursor + len(values)
                if next_row_cursor > rows_expected:
                    raise RuntimeError(
                        f"{split_name}: feature row count exceeded expected size."
                    )

                feature_matrix[row_cursor:next_row_cursor] = values

                metadata_rows: list[dict[str, object]] = []
                previous_day = day - pd.Timedelta(days=1)

                for local_index, user_id in enumerate(ids):
                    if last_dates.get(user_id) != previous_day:
                        buffers[user_id] = deque(maxlen=sequence_length)

                    user_buffer = buffers[user_id]
                    user_buffer.append(row_cursor + local_index)
                    last_dates[user_id] = day

                    if len(user_buffer) == sequence_length:
                        if window_cursor >= windows_expected:
                            raise RuntimeError(
                                f"{split_name}: generated more windows than expected."
                            )

                        window_indices[window_cursor] = list(user_buffer)
                        window_start = day - pd.Timedelta(
                            days=sequence_length - 1
                        )

                        metadata_rows.append(
                            {
                                "sequence_index": window_cursor,
                                "user_id": user_id,
                                "window_start_date": window_start.strftime("%Y-%m-%d"),
                                "window_end_date": day.strftime("%Y-%m-%d"),
                                "end_day_has_observed_events": bool(observed[local_index]),
                            }
                        )

                        users_with_windows.add(user_id)
                        if first_window_end is None:
                            first_window_end = day
                        last_window_end = day
                        window_cursor += 1

                if metadata_rows:
                    pd.DataFrame(
                        metadata_rows,
                        columns=metadata_columns,
                    ).to_csv(
                        metadata_output,
                        index=False,
                        header=not metadata_header_written,
                    )
                    metadata_header_written = True

                row_cursor = next_row_cursor

        if row_cursor != rows_expected:
            raise RuntimeError(
                f"{split_name}: expected {rows_expected:,} feature rows, "
                f"wrote {row_cursor:,}."
            )

        if window_cursor != windows_expected:
            raise RuntimeError(
                f"{split_name}: expected {windows_expected:,} windows, "
                f"wrote {window_cursor:,}."
            )

        if first_window_end is None or last_window_end is None:
            raise RuntimeError(f"{split_name}: no windows were written.")

        feature_matrix.flush()
        window_indices.flush()
        del feature_matrix
        del window_indices

    except Exception:
        # Release mapped files before cleanup, especially on Windows.
        try:
            del feature_matrix
        except UnboundLocalError:
            pass
        try:
            del window_indices
        except UnboundLocalError:
            pass
        for partial_path in partial_paths.values():
            partial_path.unlink(missing_ok=True)
        raise

    return {
        **split_stats,
        "window_count": window_cursor,
        "users_with_windows": len(users_with_windows),
        "first_window_end_date": first_window_end.strftime("%Y-%m-%d"),
        "last_window_end_date": last_window_end.strftime("%Y-%m-%d"),
        "feature_matrix_shape": [rows_expected, feature_count],
        "window_indices_shape": [windows_expected, sequence_length],
        "features_file": str(output_paths["features"]),
        "window_indices_file": str(output_paths["window_indices"]),
        "metadata_file": str(output_paths["metadata"]),
        "feature_matrix_size_mb": round(
            partial_paths["features"].stat().st_size / (1024 ** 2), 2
        ),
        "window_indices_size_mb": round(
            partial_paths["window_indices"].stat().st_size / (1024 ** 2), 2
        ),
    }


def build_split_sequences(
    *,
    sequence_length: int = SEQUENCE_LENGTH,
    chunksize: int = SEQUENCE_CHUNK_SIZE,
) -> dict[str, object]:
    """Build rolling, consecutive-day windows separately for each split.

    Feature rows are stored once in a float32 NumPy memory-mapped matrix.
    Each sequence is represented by seven row indices into that matrix,
    avoiding a seven-fold duplication of the feature data.
    """

    if sequence_length < 2:
        raise ValueError("sequence_length must be at least 2.")
    if chunksize < 1:
        raise ValueError("chunksize must be at least 1.")

    print("=" * 70)
    print("SPLIT-WISE SEQUENCE GENERATION")
    print("=" * 70)
    print(f"Sequence length: {sequence_length} calendar days")
    print("Window step: 1 day")
    print("Windows crossing split boundaries: disabled")

    feature_columns = _read_sequence_feature_schema()
    print(f"Model features: {len(feature_columns)}")

    all_final_paths: list[Path] = []
    all_partial_paths: list[Path] = []
    for split_name in SEQUENCE_INPUT_FILES:
        final_paths = _sequence_output_paths(split_name)
        partial_paths = _sequence_partial_paths(split_name)
        all_final_paths.extend(final_paths.values())
        all_partial_paths.extend(partial_paths.values())

    report_path = SEQUENCE_OUTPUT_DIR / "phase2_sequence_report.json"
    report_partial = report_path.with_name(report_path.name + ".partial")
    all_final_paths.append(report_path)
    all_partial_paths.append(report_partial)

    existing = [
        path
        for path in [*all_final_paths, *all_partial_paths]
        if path.exists()
    ]
    if existing:
        formatted = "\n".join(f" - {path}" for path in existing)
        raise FileExistsError(
            "Sequence outputs already exist; refusing to overwrite:\n"
            f"{formatted}\nInspect or manually remove them before rerunning."
        )

    SEQUENCE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Pass 1 for each split: count exact windows and validate source profiles.
    split_counts: dict[str, dict[str, int | str]] = {}
    for split_name in SEQUENCE_INPUT_FILES:
        split_counts[split_name] = _count_split_windows(
            split_name,
            feature_columns,
            sequence_length=sequence_length,
            chunksize=chunksize,
        )

    bytes_for_feature_matrices = sum(
        int(stats["rows"]) * len(feature_columns) * np.dtype(np.float32).itemsize
        for stats in split_counts.values()
    )
    bytes_for_indices = sum(
        int(stats["window_count"]) * sequence_length * np.dtype(np.int64).itemsize
        for stats in split_counts.values()
    )

    print("\nEstimated storage for NumPy arrays:")
    print(
        f"Feature matrices: {bytes_for_feature_matrices / (1024 ** 3):.2f} GiB"
    )
    print(
        f"Window indices: {bytes_for_indices / (1024 ** 3):.2f} GiB"
    )

    split_reports: dict[str, dict[str, int | float | str | list[int]]] = {}
    committed_paths: list[Path] = []

    try:
        # Pass 2: write feature matrices, index arrays, and window metadata.
        for split_name in SEQUENCE_INPUT_FILES:
            print(f"\nWriting {split_name.upper()} sequences...")
            split_reports[split_name] = _write_split_sequence_arrays(
                split_name,
                feature_columns,
                split_counts[split_name],
                sequence_length=sequence_length,
                chunksize=chunksize,
            )

        report = {
            "project": "InsiderThreatDetection",
            "dataset": "CERT r5.2",
            "method": "Rolling per-user windows of consecutive calendar days",
            "sequence_length_days": sequence_length,
            "window_step_days": 1,
            "window_overlap": True,
            "windows_cross_split_boundaries": False,
            "windows_bridge_missing_calendar_days": False,
            "feature_count": len(feature_columns),
            "feature_columns": feature_columns,
            "input_files": {
                split_name: str(path)
                for split_name, path in SEQUENCE_INPUT_FILES.items()
            },
            "storage_format": {
                "features": "float32 NumPy array, one row per user-day",
                "window_indices": "int64 NumPy array, each row references seven feature rows",
                "metadata": "CSV.GZ, one row per window, aligned by sequence_index",
                "batch_loading_example": (
                    "features[window_indices[start:stop]] produces "
                    "a float32 batch with shape (batch, sequence_length, features)."
                ),
            },
            "split_statistics": split_reports,
            "labels_used": False,
            "test_set_status": (
                "Sequence windows were constructed from the scaled Test split only; "
                "no labels or Test statistics were used to fit preprocessing or select features."
            ),
            "validation_passed": True,
        }

        with report_partial.open("w", encoding="utf-8") as report_file:
            json.dump(report, report_file, indent=4, ensure_ascii=False)

        # Commit all outputs only after every split has passed validation.
        rename_pairs: list[tuple[Path, Path]] = []
        for split_name in SEQUENCE_INPUT_FILES:
            partial_paths = _sequence_partial_paths(split_name)
            final_paths = _sequence_output_paths(split_name)
            for key in ("features", "window_indices", "metadata"):
                rename_pairs.append((partial_paths[key], final_paths[key]))
        rename_pairs.append((report_partial, report_path))

        for partial_path, final_path in rename_pairs:
            partial_path.replace(final_path)
            committed_paths.append(final_path)

    except Exception:
        for path in all_partial_paths:
            path.unlink(missing_ok=True)
        for path in committed_paths:
            path.unlink(missing_ok=True)
        raise

    print("\n" + "=" * 70)
    print("SEQUENCE GENERATION COMPLETED")
    print("=" * 70)

    for split_name, stats in split_reports.items():
        print(f"\n{split_name.upper()}")
        print(f"User-day rows: {stats['rows']:,}")
        print(f"Users: {stats['unique_users']:,}")
        print(f"Seven-day windows: {stats['window_count']:,}")
        print(f"Users with windows: {stats['users_with_windows']:,}")
        print(
            f"Window end-date range: {stats['first_window_end_date']} "
            f"-> {stats['last_window_end_date']}"
        )
        print(f"Feature matrix: {stats['features_file']}")
        print(f"Window indices: {stats['window_indices_file']}")
        print(f"Window metadata: {stats['metadata_file']}")

    print(f"\nJSON report: {report_path}")
    print("SEQUENCE VALIDATION: PASSED")
    return report


def load_sequence_batch(
    features_path: str | Path,
    indices_path: str | Path,
    start: int,
    stop: int,
) -> np.ndarray:
    """Load a sequence batch from the memory-mapped sequence representation."""

    features = np.load(features_path, mmap_mode="r")
    indices = np.load(indices_path, mmap_mode="r")

    if start < 0 or stop < start or stop > len(indices):
        raise IndexError(
            f"Invalid sequence batch range: start={start}, stop={stop}, "
            f"available={len(indices)}."
        )

    batch_indices = indices[start:stop]
    batch = np.asarray(features[batch_indices], dtype=np.float32)

    if batch.ndim != 3:
        raise RuntimeError(
            f"Expected a 3D sequence batch, received shape {batch.shape}."
        )

    if not np.isfinite(batch).all():
        raise ValueError("Loaded sequence batch contains invalid values.")

    return batch


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Complete the daily user panel or build split-wise "
            "consecutive-day sequences."
        )
    )
    parser.add_argument(
        "--input",
        default="data/interim/cert_r52_daily_user_features.csv.gz",
        help="Active user-day feature table used for panel completion.",
    )
    parser.add_argument(
        "--output",
        default="data/interim/cert_r52_daily_user_panel.csv.gz",
        help="Date-complete user-day panel output.",
    )
    parser.add_argument("--chunksize", type=int, default=50_000)
    parser.add_argument(
        "--build-sequences",
        action="store_true",
        help="Build rolling seven-day sequences from the scaled splits.",
    )
    parser.add_argument(
        "--sequence-length",
        type=int,
        default=SEQUENCE_LENGTH,
        help="Number of consecutive calendar days in each sequence.",
    )
    args = parser.parse_args()

    if args.build_sequences:
        build_split_sequences(
            sequence_length=args.sequence_length,
            chunksize=args.chunksize,
        )
        return

    summary = complete_daily_user_panel_file(
        args.input,
        args.output,
        chunksize=args.chunksize,
    )

    print("\n" + "=" * 70)
    print("DAILY USER PANEL COMPLETED")
    print("=" * 70)
    for key, value in summary.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
