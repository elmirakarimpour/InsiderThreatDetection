from __future__ import annotations

import argparse
import gzip
import json
from collections import deque
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd

from insider_threat_detection.data.feature_engineering import (
    CausalUserHistory,
    DAILY_METADATA_COLUMNS,
    HISTORY_DEVIATION_COLUMNS,
    MIN_PERSONAL_HISTORY_DAYS,
    SOURCE_ORDER,
    load_source_availability_from_report,
    source_availability_for_day,
)
from insider_threat_detection.data.preprocessing import (
    DAY_MASK_CODES,
    LAYER2_INPUT_DATASET_VERSION,
    LAYER2_TRANSFORM_IMPLEMENTATION_VERSION,
)

DAY_STATUS_UNAVAILABLE = DAY_MASK_CODES["invalid_or_unavailable_position"]
DAY_STATUS_ZERO_ACTIVITY = DAY_MASK_CODES["observed_zero_activity_day"]
DAY_STATUS_ACTIVE = DAY_MASK_CODES["observed_active_day"]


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
    source_availability: dict[str, set[pd.Timestamp]] | None = None,
    overwrite: bool = False,
) -> dict[str, int | float | str]:
    """Causally complete active user-day features into a calendar-day panel.

    At the end of each calendar day t, every user observed on or before t has a
    row: active rows keep their event-derived values, and previously observed
    users without events on t receive a zero-activity row with explicit metadata
    (``has_observed_events=0``, source availability, history support, and causal
    count deviations). Users never observed on or before t have no row, keeping
    not-yet-observed users distinct from zero-activity days.

    No future observation is used to decide past row membership: trailing
    zero-activity days are emitted through the last calendar day of the full
    panel just as each day would have been at the time. No row is invented
    before a user's first observed date. The input is read twice in chunks with
    bounded memory: first for global date coverage, then for daily emission.
    """
    source = Path(input_path)
    destination = Path(output_path)
    partial = destination.with_name(destination.name + ".partial")

    if not source.is_file():
        raise FileNotFoundError(f"Input feature table not found: {source}")
    if chunksize < 1:
        raise ValueError("chunksize must be at least 1.")
    if source_availability is None:
        raise ValueError(
            "Authoritative source_availability metadata is required for panel "
            "completion; refusing to assume all sources are available."
        )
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
    if len(header) != len(set(header)):
        raise ValueError("Input feature table has duplicate column names.")
    required = {user_column, date_column}
    if not required.issubset(header):
        raise ValueError(
            f"Input is missing required columns: {sorted(required - set(header))}"
        )

    metadata_set = set(DAILY_METADATA_COLUMNS)
    feature_columns = [c for c in header if c not in metadata_set]
    if not feature_columns:
        raise ValueError("No feature columns found in input table.")
    input_has_observed = observed_column in header
    output_columns = list(header)
    if not input_has_observed:
        output_columns.append(observed_column)

    required_history_counts = [
        *(f"{name}_event_count" for name in SOURCE_ORDER),
        "total_event_count",
    ]
    has_history_counts = all(
        c in feature_columns for c in required_history_counts
    )
    deviation_columns = [
        c for c in HISTORY_DEVIATION_COLUMNS if c in feature_columns
    ]
    if deviation_columns and not has_history_counts:
        raise ValueError(
            "Input has causal deviation features but lacks source event counts."
        )
    binary_metadata_present = [
        c
        for c in (
            *(f"has_{name}_events" for name in SOURCE_ORDER),
            *(f"{name}_source_available" for name in SOURCE_ORDER),
            "has_prior_active_history",
            "has_sufficient_personal_history",
        )
        if c in output_columns
    ]

    # Pass 1: validate global chronological order and find the visible horizon.
    previous_date: pd.Timestamp | None = None
    input_rows = 0
    global_min: pd.Timestamp | None = None
    global_max: pd.Timestamp | None = None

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

        chunk_min = chunk[date_column].iloc[0]
        chunk_max = chunk[date_column].iloc[-1]
        if global_min is None or chunk_min < global_min:
            global_min = chunk_min
        if global_max is None or chunk_max > global_max:
            global_max = chunk_max
        input_rows += len(chunk)

    if input_rows == 0 or global_min is None or global_max is None:
        raise ValueError("Input feature table is empty.")

    destination.parent.mkdir(parents=True, exist_ok=True)
    histories: dict[str, CausalUserHistory] = {}
    seen_users: set[str] = set()

    active_rows = 0
    inserted_zero_rows = 0
    output_rows = 0
    expected_output_rows = 0
    processed_dates = 0

    day_iterator = iter(
        _iter_sorted_daily_frames(
            source,
            chunksize=chunksize,
            user_column=user_column,
            date_column=date_column,
        )
    )
    try:
        next_day, next_frame = next(day_iterator)
    except StopIteration:
        next_day, next_frame = None, None

    try:
        with gzip.open(
            partial,
            mode="wt",
            encoding="utf-8",
            newline="",
            compresslevel=5,
        ) as output:
            wrote_header = False
            current_day = pd.Timestamp(global_min).normalize()
            last_day = pd.Timestamp(global_max).normalize()

            while current_day <= last_day:
                if next_day is not None and next_day == current_day:
                    active_frame = next_frame
                    try:
                        next_day, next_frame = next(day_iterator)
                    except StopIteration:
                        next_day, next_frame = None, None
                elif next_day is not None and next_day < current_day:
                    raise ValueError(
                        f"Input date group order is invalid at {next_day.date()}."
                    )
                else:
                    active_frame = None

                availability = source_availability_for_day(
                    current_day, source_availability
                )
                if active_frame is not None and not any(availability.values()):
                    raise ValueError(
                        f"Active rows on {current_day.date()} require at least one "
                        "available source in authoritative availability metadata."
                    )

                day_label = current_day.strftime("%Y-%m-%d")
                active_binary_arrays: dict[str, np.ndarray] = {}
                active_user_set: set[str] = set()
                if active_frame is not None and not active_frame.empty:
                    active_frame = active_frame.copy()
                    active_frame[user_column] = (
                        active_frame[user_column].astype(str)
                    )
                    if active_frame[user_column].duplicated().any():
                        raise ValueError(
                            f"Duplicate active user-day rows found on {current_day.date()}."
                        )
                    numeric = active_frame[feature_columns].apply(
                        pd.to_numeric, errors="coerce"
                    )
                    values = numeric.to_numpy(dtype=np.float64)
                    if not np.isfinite(values).all():
                        raise ValueError(
                            f"Non-finite or non-numeric features found on {current_day.date()}."
                        )
                    for count_column in (
                        *(f"{name}_event_count" for name in SOURCE_ORDER),
                        "total_event_count",
                    ):
                        if count_column in numeric.columns and (
                            numeric[count_column] < 0
                        ).any():
                            raise ValueError(
                                f"Negative {count_column} on {current_day.date()}."
                            )
                    active_frame[feature_columns] = numeric
                    active_frame[date_column] = day_label
                    if input_has_observed:
                        observed_values = _parse_observed_flags(
                            active_frame[observed_column]
                        )
                        if not observed_values.all():
                            raise ValueError(
                                f"Inactive row in active feature input on {current_day.date()}."
                            )
                    active_frame[observed_column] = np.ones(
                        len(active_frame), dtype=np.int8
                    )

                    for column in binary_metadata_present:
                        if column not in active_frame.columns:
                            raise ValueError(
                                f"Missing metadata column {column!r} on "
                                f"{current_day.date()}."
                            )
                        parsed_flags = _parse_observed_flags(
                            active_frame[column], column
                        )
                        active_binary_arrays[column] = parsed_flags
                        active_frame[column] = parsed_flags.astype(np.int8)

                    active_users = list(active_frame[user_column])
                    active_prior = np.array(
                        [
                            histories[user].total_active_days
                            if user in histories
                            else 0
                            for user in active_users
                        ],
                        dtype=np.int64,
                    )
                    if "prior_active_days" in active_frame.columns:
                        metadata_prior = pd.to_numeric(
                            active_frame["prior_active_days"], errors="coerce"
                        )
                        if (
                            metadata_prior.isna().any()
                            or (metadata_prior < 0).any()
                            or not np.array_equal(
                                metadata_prior.to_numpy(dtype=np.float64),
                                active_prior.astype(np.float64),
                            )
                        ):
                            raise ValueError(
                                "Active row prior_active_days is inconsistent with "
                                f"causal history order on {current_day.date()}."
                            )
                        active_frame["prior_active_days"] = metadata_prior.astype(
                            np.int64
                        )
                    if "has_prior_active_history" in active_binary_arrays:
                        if not np.array_equal(
                            active_binary_arrays["has_prior_active_history"],
                            active_prior > 0,
                        ):
                            raise ValueError(
                                "Active row has_prior_active_history is "
                                f"inconsistent on {current_day.date()}."
                            )
                    if "has_sufficient_personal_history" in active_binary_arrays:
                        if not np.array_equal(
                            active_binary_arrays[
                                "has_sufficient_personal_history"
                            ],
                            active_prior >= MIN_PERSONAL_HISTORY_DAYS,
                        ):
                            raise ValueError(
                                "Active row has_sufficient_personal_history is "
                                f"inconsistent on {current_day.date()}."
                            )
                    for name in SOURCE_ORDER:
                        activity_column = f"has_{name}_events"
                        count_column = f"{name}_event_count"
                        if (
                            activity_column in active_binary_arrays
                            and count_column in numeric.columns
                        ):
                            if not np.array_equal(
                                active_binary_arrays[activity_column],
                                numeric[count_column].to_numpy(dtype=np.float64)
                                > 0,
                            ):
                                raise ValueError(
                                    f"Active row {activity_column} does not match "
                                    f"{count_column} on {current_day.date()}."
                                )
                    if (
                        "total_event_count" in numeric.columns
                        and "has_observed_events" in binary_metadata_present
                    ):
                        if not (numeric["total_event_count"] > 0).all():
                            raise ValueError(
                                f"Active row has zero total_event_count on "
                                f"{current_day.date()}."
                            )
                    active_user_set = set(active_users)
                else:
                    active_frame = None

                if active_frame is not None:
                    for name in SOURCE_ORDER:
                        column = f"{name}_source_available"
                        if column not in active_frame.columns:
                            continue
                        parsed_flags = active_binary_arrays.get(column)
                        if parsed_flags is None:
                            parsed_flags = _parse_observed_flags(
                                active_frame[column], column
                            )
                            active_binary_arrays[column] = parsed_flags
                            active_frame[column] = parsed_flags.astype(np.int8)
                        if not np.array_equal(
                            parsed_flags,
                            np.full(len(parsed_flags), bool(availability[name])),
                        ):
                            raise ValueError(
                                f"Active row {column} disagrees with the raw "
                                f"availability calendar on {current_day.date()}."
                            )

                missing_users = sorted(seen_users - active_user_set)
                zero_frame: pd.DataFrame | None = None
                if missing_users:
                    weekday = current_day.day_of_week
                    zero_data: dict[str, object] = {
                        column: np.zeros(len(missing_users), dtype=np.float64)
                        for column in feature_columns
                    }
                    for column in DAILY_METADATA_COLUMNS:
                        if column in output_columns and column not in {
                            user_column,
                            date_column,
                        }:
                            zero_data[column] = np.zeros(
                                len(missing_users), dtype=np.float64
                            )
                    zero_data[user_column] = missing_users
                    zero_data[date_column] = day_label
                    if "is_weekend" in feature_columns:
                        zero_data["is_weekend"] = np.full(
                            len(missing_users),
                            int(weekday in weekend_days),
                            dtype=np.float64,
                        )
                    if "day_of_week_sin" in feature_columns:
                        zero_data["day_of_week_sin"] = np.full(
                            len(missing_users),
                            np.sin(2 * np.pi * weekday / 7.0),
                            dtype=np.float64,
                        )
                    if "day_of_week_cos" in feature_columns:
                        zero_data["day_of_week_cos"] = np.full(
                            len(missing_users),
                            np.cos(2 * np.pi * weekday / 7.0),
                            dtype=np.float64,
                        )

                    zero_prior = np.array(
                        [
                            histories[user].total_active_days
                            if user in histories
                            else 0
                            for user in missing_users
                        ],
                        dtype=np.int64,
                    )
                    if "prior_active_days" in zero_data:
                        zero_data["prior_active_days"] = zero_prior
                    if "has_prior_active_history" in zero_data:
                        zero_data["has_prior_active_history"] = (
                            zero_prior > 0
                        ).astype(np.int8)
                    if "has_sufficient_personal_history" in zero_data:
                        zero_data["has_sufficient_personal_history"] = (
                            zero_prior >= MIN_PERSONAL_HISTORY_DAYS
                        ).astype(np.int8)
                    if observed_column in zero_data:
                        zero_data[observed_column] = np.zeros(
                            len(missing_users), dtype=np.int8
                        )
                    for name in SOURCE_ORDER:
                        activity_column = f"has_{name}_events"
                        if activity_column in zero_data:
                            zero_data[activity_column] = np.zeros(
                                len(missing_users), dtype=np.int8
                            )
                        availability_column = f"{name}_source_available"
                        if availability_column in zero_data:
                            zero_data[availability_column] = np.full(
                                len(missing_users),
                                availability[name],
                                dtype=np.int8,
                            )

                    if has_history_counts and deviation_columns:
                        zero_log_counts = np.zeros(6, dtype=np.float64)
                        computed_deviations = {}
                        for user in missing_users:
                            state = histories.get(user)
                            computed_deviations[user] = (
                                state.deviation(zero_log_counts)
                                if state is not None
                                else np.zeros(6, dtype=np.float64)
                            )
                        ordered_deviation_names = (
                            *(f"{name}_event_count_deviation" for name in SOURCE_ORDER),
                            "total_event_count_deviation",
                        )
                        for position, column in enumerate(ordered_deviation_names):
                            if column in zero_data:
                                zero_data[column] = np.array(
                                    [
                                        computed_deviations[user][position]
                                        for user in missing_users
                                    ],
                                    dtype=np.float64,
                                )

                    zero_frame = pd.DataFrame(zero_data)
                    zero_frame = zero_frame.reindex(columns=output_columns)

                frames = []
                if active_frame is not None:
                    frames.append(active_frame.reindex(columns=output_columns))
                if zero_frame is not None:
                    frames.append(zero_frame)
                if not frames:
                    day_panel = pd.DataFrame(columns=output_columns)
                else:
                    day_panel = pd.concat(frames, ignore_index=True)

                day_panel = day_panel.sort_values(user_column, kind="stable")
                day_panel = day_panel[output_columns]
                day_panel.to_csv(
                    output,
                    index=False,
                    header=not wrote_header,
                )
                wrote_header = True

                active_count = len(active_user_set)
                active_rows += active_count
                inserted_zero_rows += len(missing_users)
                output_rows += len(day_panel)
                processed_dates += 1
                seen_users.update(active_user_set)
                expected_output_rows += len(seen_users)
                if output_rows > expected_output_rows:
                    raise RuntimeError(
                        "Output row count exceeded causal calendar panel size."
                    )

                # History updates happen after all rows for the current day are
                # emitted, so zero-activity rows only see strictly prior days.
                if active_frame is not None:
                    if has_history_counts:
                        for row in active_frame[
                            [user_column, *required_history_counts]
                        ].itertuples(index=False, name=None):
                            user = str(row[0])
                            counts = np.asarray(row[1:], dtype=np.float64)
                            log_counts = np.log1p(np.maximum(counts, 0.0))
                            state = histories.setdefault(
                                user, CausalUserHistory()
                            )
                            state.add_day(log_counts, token_id_sets=None)
                    else:
                        for user in active_user_set:
                            histories.setdefault(
                                user, CausalUserHistory()
                            ).add_day(
                                np.zeros(6, dtype=np.float64),
                                token_id_sets=None,
                            )

                if processed_dates % 30 == 0:
                    print(
                        f"Calendarized through {current_day.date()} | "
                        f"rows={output_rows:,} | inserted_zero_days={inserted_zero_rows:,}"
                    )

                current_day = current_day + pd.Timedelta(days=1)

            if next_day is not None:
                raise ValueError(
                    f"Unexpected input date group after horizon: {next_day.date()}"
                )

        if output_rows != expected_output_rows:
            raise RuntimeError(
                f"Calendar panel row mismatch: expected={expected_output_rows:,}, "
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
        "users": len(seen_users),
        "calendar_days_processed": processed_dates,
        "active_user_day_rows": active_rows,
        "inserted_zero_activity_days": inserted_zero_rows,
        "total_calendar_user_day_rows": output_rows,
        "expected_calendar_user_day_rows": expected_output_rows,
        "output_size_mb": round(destination.stat().st_size / (1024**2), 2),
        "output_path": str(destination),
    }


def encode_day_status_mask(
    observed: np.ndarray,
    available: np.ndarray,
    *,
    valid_positions: np.ndarray | None = None,
) -> np.ndarray:
    """Encode day status with 0=unavailable, 1=zero-activity, 2=active.

    ``available`` is the authoritative source-availability mask and is required.
    ``valid_positions`` optionally marks positions with valid calendar alignment.
    Missing, unavailable, temporally invalid, or out-of-calendar positions always
    remain code 0 and are never converted into observed zero-activity days.
    """
    observed_array = np.asarray(observed, dtype=bool)
    available_array = np.asarray(available, dtype=bool)
    if available_array.shape != observed_array.shape:
        raise ValueError("available mask must have the same shape as observed.")
    effective_available = available_array
    if valid_positions is not None:
        valid_array = np.asarray(valid_positions, dtype=bool)
        if valid_array.shape != observed_array.shape:
            raise ValueError(
                "valid_positions mask must have the same shape as observed."
            )
        effective_available = available_array & valid_array
    mask = np.zeros(observed_array.shape, dtype=np.uint8)
    mask[effective_available & ~observed_array] = DAY_STATUS_ZERO_ACTIVITY
    mask[effective_available & observed_array] = DAY_STATUS_ACTIVE
    return mask


def build_user_sequences(
    frame: pd.DataFrame,
    feature_columns: list[str],
    user_column: str,
    timestamp_column: str,
    sequence_length: int,
    *,
    observed_column: str | None = None,
    availability_columns: tuple[str, ...] | None = None,
    return_day_mask: bool = False,
) -> tuple[np.ndarray, ...]:
    """Build rolling windows only within strictly consecutive calendar-day runs.

    This in-memory helper is intended for small datasets and tests. Do not use it
    to materialize all overlapping CERT windows: use a lazy Dataset or batched
    window iterator for full-scale model training.

    When ``return_day_mask=True``, ``observed_column`` and authoritative
    per-source availability metadata are required. A day is considered available
    when at least one source availability flag is true.
    """
    if sequence_length < 1:
        raise ValueError("sequence_length must be at least 1.")
    required = [*feature_columns, user_column, timestamp_column]
    availability_names: tuple[str, ...] = ()
    if return_day_mask:
        if observed_column is None:
            raise ValueError(
                "observed_column is required when return_day_mask=True."
            )
        if availability_columns is None:
            availability_columns = tuple(
                f"{source}_source_available" for source in SOURCE_ORDER
            )
        if not availability_columns:
            raise ValueError(
                "availability_columns must be non-empty when return_day_mask=True."
            )
        availability_names = tuple(availability_columns)
        required.append(observed_column)
        required.extend(availability_names)
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    ordered = frame.copy()
    ordered[timestamp_column] = pd.to_datetime(ordered[timestamp_column], errors="raise").dt.normalize()
    ordered = ordered.sort_values([user_column, timestamp_column])

    sequences: list[np.ndarray] = []
    users: list[str] = []
    end_times: list[np.datetime64] = []
    day_masks: list[np.ndarray] = []

    for user_id, group in ordered.groupby(user_column, sort=False):
        if group[timestamp_column].duplicated().any():
            raise ValueError(
                f"Duplicate user-day rows found for user {user_id}."
            )

        values = group[feature_columns].to_numpy(dtype=np.float32)
        times = group[timestamp_column].to_numpy(dtype="datetime64[D]")
        if not np.isfinite(values).all():
            raise ValueError(f"Features contain NaN or infinite values for user {user_id}.")
        observed_values = None
        available_values = None
        if return_day_mask:
            assert observed_column is not None
            observed_values = _parse_observed_flags(
                group[observed_column], observed_column
            )
            source_availability_matrix = np.column_stack(
                [
                    _parse_observed_flags(group[column], column)
                    for column in availability_names
                ]
            )
            available_values = source_availability_matrix.any(axis=1)
            if np.any(observed_values & ~available_values):
                raise ValueError(
                    f"Observed events on a day without available source metadata "
                    f"for user {user_id}."
                )

        # Split at missing calendar days; never bridge an unobserved gap.
        day_differences = np.diff(times).astype("timedelta64[D]").astype(np.int64)
        run_starts = np.r_[0, np.flatnonzero(day_differences != 1) + 1]
        run_ends = np.r_[run_starts[1:], len(values)]

        for run_start, run_end in zip(run_starts, run_ends):
            run_values = values[run_start:run_end]
            run_times = times[run_start:run_end]
            run_observed = (
                observed_values[run_start:run_end]
                if observed_values is not None
                else None
            )
            run_available = (
                available_values[run_start:run_end]
                if available_values is not None
                else None
            )
            if len(run_values) < sequence_length:
                continue
            for end in range(sequence_length - 1, len(run_values)):
                start = end - sequence_length + 1
                sequences.append(run_values[start:end + 1])
                users.append(str(user_id))
                end_times.append(run_times[end])
                if return_day_mask:
                    assert run_observed is not None
                    assert run_available is not None
                    day_masks.append(
                        encode_day_status_mask(
                            run_observed[start:end + 1],
                            run_available[start:end + 1],
                        )
                    )

    if not sequences:
        result: tuple[np.ndarray, ...] = (
            np.empty((0, sequence_length, len(feature_columns)), dtype=np.float32),
            np.asarray([], dtype=object),
            np.asarray([], dtype="datetime64[ns]"),
        )
        if return_day_mask:
            result = (*result, np.empty((0, sequence_length), dtype=np.uint8))
        return result

    result = (
        np.stack(sequences).astype(np.float32),
        np.asarray(users, dtype=object),
        np.asarray(end_times, dtype="datetime64[ns]"),
    )
    if return_day_mask:
        result = (*result, np.stack(day_masks).astype(np.uint8))
    return result



# ============================================================
# Split-wise sequence generation configuration
# ============================================================

SEQUENCE_INPUT_FILES = {
    "train": Path("data/interim/cert_r52_train_scaled.csv.gz"),
    "validation": Path("data/interim/cert_r52_validation_scaled.csv.gz"),
    "test": Path("data/interim/cert_r52_test_scaled.csv.gz"),
}

SEQUENCE_OUTPUT_DIR = Path("data/processed/sequences")
LAYER2_SEQUENCE_INPUT_FILES = {
    "train": Path("data/interim/cert_r52_train_scaled_v2.csv.gz"),
    "validation": Path("data/interim/cert_r52_validation_scaled_v2.csv.gz"),
    "test": Path("data/interim/cert_r52_test_scaled_v2.csv.gz"),
}
LAYER2_SEQUENCE_OUTPUT_DIR = Path("data/processed/sequences_v2")
SEQUENCE_LENGTH = 7
SEQUENCE_CHUNK_SIZE = 50_000

SEQUENCE_USER_COLUMN = "user_id"
SEQUENCE_DATE_COLUMN = "date"
SEQUENCE_OBSERVED_COLUMN = "has_observed_events"
SEQUENCE_METADATA_COLUMNS = set(DAILY_METADATA_COLUMNS)
SEQUENCE_OUTPUT_METADATA_COLUMNS = [
    "sequence_index",
    "user_id",
    "window_start_date",
    "window_end_date",
    "end_day_has_observed_events",
    "window_observed_days",
    *[f"end_day_has_{name}_events" for name in SOURCE_ORDER],
    *[f"end_day_{name}_source_available" for name in SOURCE_ORDER],
    "end_day_prior_active_days",
    "end_day_has_prior_active_history",
    "end_day_has_sufficient_personal_history",
]

EXPECTED_SCALED_SPLIT_PROFILE = {
    "train": {
        "rows": 616_268,
        "users": 2_000,
        "active_rows": 431_172,
        "start": "2010-01-02",
        "end": "2010-11-07",
    },
    "validation": {
        "rows": 206_000,
        "users": 2_000,
        "active_rows": 132_239,
        "start": "2010-11-08",
        "end": "2011-02-18",
    },
    "test": {
        "rows": 208_000,
        "users": 2_000,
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


def _sequence_output_paths(
    split_name: str,
    *,
    output_dir: Path = SEQUENCE_OUTPUT_DIR,
    include_day_mask: bool = False,
) -> dict[str, Path]:
    split_dir = output_dir / split_name
    paths = {
        "features": split_dir / "features.npy",
        "window_indices": split_dir / "window_indices.npy",
        "metadata": split_dir / "metadata.csv.gz",
    }
    if include_day_mask:
        paths["day_mask"] = split_dir / "day_mask.npy"
    return paths


def _sequence_partial_paths(
    split_name: str,
    *,
    output_dir: Path = SEQUENCE_OUTPUT_DIR,
    include_day_mask: bool = False,
) -> dict[str, Path]:
    final_paths = _sequence_output_paths(
        split_name,
        output_dir=output_dir,
        include_day_mask=include_day_mask,
    )
    return {
        name: path.with_name(path.name + ".partial")
        for name, path in final_paths.items()
    }


def _read_sequence_feature_schema(
    input_files: dict[str, Path] | None = None,
) -> list[str]:
    """Validate the three scaled split schemas and return ordered features."""

    if input_files is None:
        input_files = SEQUENCE_INPUT_FILES
    reference_columns: list[str] | None = None

    for split_name, path in input_files.items():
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


def _parse_observed_flags(
    series: pd.Series,
    column_name: str = SEQUENCE_OBSERVED_COLUMN,
) -> np.ndarray:
    """Convert boolean-like metadata to a validated boolean array."""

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
            f"Invalid values in {column_name}."
        )

    return parsed.to_numpy(dtype=bool)


def _validate_sequence_day(
    day: pd.Timestamp,
    frame: pd.DataFrame,
    feature_columns: list[str],
) -> tuple[list[str], np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Validate one date group and return IDs, features, activity and metadata."""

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
    metadata: dict[str, np.ndarray] = {
        SEQUENCE_OBSERVED_COLUMN: observed,
    }
    binary_metadata_columns = [
        *(f"has_{name}_events" for name in SOURCE_ORDER),
        *(f"{name}_source_available" for name in SOURCE_ORDER),
        "has_prior_active_history",
        "has_sufficient_personal_history",
    ]
    for column in binary_metadata_columns:
        if column not in frame.columns:
            raise ValueError(
                f"Missing Layer 1 metadata column {column!r} on {day.date()}."
            )
        metadata[column] = _parse_observed_flags(frame[column], column)
    prior = pd.to_numeric(
        frame["prior_active_days"],
        errors="coerce",
    )
    if prior.isna().any() or (prior < 0).any():
        raise ValueError(
            f"Invalid prior_active_days on {day.date()}."
        )
    prior_values = prior.to_numpy(dtype=np.int64)
    metadata["prior_active_days"] = prior_values

    source_activity = np.column_stack(
        [metadata[f"has_{name}_events"] for name in SOURCE_ORDER]
    )
    if not np.array_equal(observed, source_activity.any(axis=1)):
        raise ValueError(
            f"has_observed_events disagrees with source activity flags on {day.date()}."
        )
    if not np.array_equal(
        metadata["has_prior_active_history"], prior_values > 0
    ):
        raise ValueError(
            f"has_prior_active_history disagrees with prior_active_days on {day.date()}."
        )
    if not np.array_equal(
        metadata["has_sufficient_personal_history"],
        prior_values >= MIN_PERSONAL_HISTORY_DAYS,
    ):
        raise ValueError(
            "has_sufficient_personal_history disagrees with prior_active_days "
            f"on {day.date()}."
        )
    source_availability = np.column_stack(
        [metadata[f"{name}_source_available"] for name in SOURCE_ORDER]
    )
    any_source_available = source_availability.any(axis=1)
    if np.any(observed & ~any_source_available):
        raise ValueError(
            f"Observed events on a day with no available source on {day.date()}."
        )
    for source in SOURCE_ORDER:
        if np.any(
            metadata[f"has_{source}_events"]
            & ~metadata[f"{source}_source_available"]
        ):
            raise ValueError(
                f"{source} activity is marked on a day when {source} is "
                f"unavailable on {day.date()}."
            )

    return (
        user_ids.astype(str).tolist(),
        values,
        observed,
        metadata,
    )


def _count_split_windows(
    split_name: str,
    feature_columns: list[str],
    *,
    sequence_length: int,
    chunksize: int,
    input_files: dict[str, Path] | None = None,
) -> dict[str, int | str]:
    """First streaming pass: validate a split and count its rolling windows."""

    if input_files is None:
        input_files = SEQUENCE_INPUT_FILES
    input_path = input_files[split_name]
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
        ids, _, observed, _ = _validate_sequence_day(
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
    input_files: dict[str, Path] | None = None,
    output_dir: Path = SEQUENCE_OUTPUT_DIR,
    include_day_mask: bool = False,
) -> dict[str, int | float | str]:
    """Second streaming pass: write one feature matrix and window row indices."""

    if input_files is None:
        input_files = SEQUENCE_INPUT_FILES
    input_path = input_files[split_name]
    output_paths = _sequence_output_paths(
        split_name,
        output_dir=output_dir,
        include_day_mask=include_day_mask,
    )
    partial_paths = _sequence_partial_paths(
        split_name,
        output_dir=output_dir,
        include_day_mask=include_day_mask,
    )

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
    day_mask = None
    if include_day_mask:
        day_mask = np.lib.format.open_memmap(
            partial_paths["day_mask"],
            mode="w+",
            dtype=np.uint8,
            shape=(windows_expected, sequence_length),
        )

    buffers: dict[str, deque[int]] = {}
    observed_buffers: dict[str, deque[bool]] = {}
    availability_buffers: dict[str, deque[bool]] = {}
    date_buffers: dict[str, deque[pd.Timestamp]] = {}
    last_dates: dict[str, pd.Timestamp] = {}

    row_cursor = 0
    window_cursor = 0
    users_with_windows: set[str] = set()
    first_window_end: pd.Timestamp | None = None
    last_window_end: pd.Timestamp | None = None
    mask_counts = np.zeros(3, dtype=np.int64)
    observed_days_total = 0
    metadata_columns = SEQUENCE_OUTPUT_METADATA_COLUMNS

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
                ids, values, observed, metadata_arrays = _validate_sequence_day(
                    day,
                    day_frame,
                    feature_columns,
                )
                day_source_available = np.column_stack(
                    [
                        metadata_arrays[f"{name}_source_available"]
                        for name in SOURCE_ORDER
                    ]
                ).any(axis=1)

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
                        observed_buffers[user_id] = deque(maxlen=sequence_length)
                        availability_buffers[user_id] = deque(
                            maxlen=sequence_length
                        )
                        date_buffers[user_id] = deque(maxlen=sequence_length)

                    user_buffer = buffers[user_id]
                    user_buffer.append(row_cursor + local_index)
                    observed_buffers[user_id].append(bool(observed[local_index]))
                    availability_buffers[user_id].append(
                        bool(day_source_available[local_index])
                    )
                    date_buffers[user_id].append(day)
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
                        if include_day_mask:
                            expected_window_dates = [
                                window_start + pd.Timedelta(days=offset)
                                for offset in range(sequence_length)
                            ]
                            valid_positions = np.array(
                                [
                                    actual == expected
                                    for actual, expected in zip(
                                        date_buffers[user_id],
                                        expected_window_dates,
                                    )
                                ],
                                dtype=bool,
                            )
                            if len(valid_positions) != sequence_length:
                                raise RuntimeError(
                                    f"{split_name}: window calendar alignment failed."
                                )
                            window_mask = encode_day_status_mask(
                                np.asarray(observed_buffers[user_id], dtype=bool),
                                np.asarray(
                                    availability_buffers[user_id], dtype=bool
                                ),
                                valid_positions=valid_positions,
                            )
                            assert day_mask is not None
                            day_mask[window_cursor] = window_mask
                            mask_counts += np.bincount(
                                window_mask.ravel(), minlength=3
                            ).astype(np.int64)
                            observed_days_total += int(
                                sum(observed_buffers[user_id])
                            )
                        metadata_row: dict[str, object] = {
                            "sequence_index": window_cursor,
                            "user_id": user_id,
                            "window_start_date": window_start.strftime("%Y-%m-%d"),
                            "window_end_date": day.strftime("%Y-%m-%d"),
                            "end_day_has_observed_events": bool(observed[local_index]),
                            "window_observed_days": int(
                                sum(observed_buffers[user_id])
                            ),
                        }
                        for name in SOURCE_ORDER:
                            metadata_row[f"end_day_has_{name}_events"] = bool(
                                metadata_arrays[f"has_{name}_events"][local_index]
                            )
                            metadata_row[f"end_day_{name}_source_available"] = bool(
                                metadata_arrays[f"{name}_source_available"][local_index]
                            )
                        metadata_row["end_day_prior_active_days"] = int(
                            metadata_arrays["prior_active_days"][local_index]
                        )
                        metadata_row["end_day_has_prior_active_history"] = bool(
                            metadata_arrays["has_prior_active_history"][local_index]
                        )
                        metadata_row["end_day_has_sufficient_personal_history"] = bool(
                            metadata_arrays["has_sufficient_personal_history"][local_index]
                        )
                        metadata_rows.append(metadata_row)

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

        if include_day_mask:
            if int(mask_counts[DAY_STATUS_ACTIVE]) != observed_days_total:
                raise RuntimeError(
                    f"{split_name}: day-mask active cells disagree with observed days."
                )
            if int(mask_counts.sum()) != windows_expected * sequence_length:
                raise RuntimeError(
                    f"{split_name}: day-mask cell count mismatch."
                )

        feature_matrix.flush()
        window_indices.flush()
        if day_mask is not None:
            day_mask.flush()
        del feature_matrix
        del window_indices
        if day_mask is not None:
            del day_mask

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
        try:
            del day_mask
        except (UnboundLocalError, TypeError):
            pass
        for partial_path in partial_paths.values():
            partial_path.unlink(missing_ok=True)
        raise

    result = {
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
    if include_day_mask:
        result.update(
            {
                "day_mask_file": str(output_paths["day_mask"]),
                "day_mask_shape": [windows_expected, sequence_length],
                "day_mask_dtype": "uint8",
                "day_mask_codes": dict(DAY_MASK_CODES),
                "day_mask_counts": {
                    "invalid_or_unavailable_position": int(mask_counts[0]),
                    "observed_zero_activity_day": int(mask_counts[1]),
                    "observed_active_day": int(mask_counts[2]),
                },
                "day_mask_size_mb": round(
                    partial_paths["day_mask"].stat().st_size / (1024 ** 2), 2
                ),
            }
        )
    return result


def build_split_sequences(
    *,
    sequence_length: int = SEQUENCE_LENGTH,
    chunksize: int = SEQUENCE_CHUNK_SIZE,
    overwrite: bool = False,
    input_files: dict[str, Path] | None = None,
    output_dir: Path | None = None,
    include_day_mask: bool = False,
    report_metadata: dict[str, object] | None = None,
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
    if input_files is None:
        input_files = SEQUENCE_INPUT_FILES
    if output_dir is None:
        output_dir = SEQUENCE_OUTPUT_DIR
    output_dir = Path(output_dir)

    print("=" * 70)
    print("SPLIT-WISE SEQUENCE GENERATION")
    print("=" * 70)
    print(f"Sequence length: {sequence_length} calendar days")
    print("Window step: 1 day")
    print("Windows crossing split boundaries: disabled")

    feature_columns = _read_sequence_feature_schema(input_files)
    if len(feature_columns) != 115:
        raise ValueError(
            f"Expected 115 model input features, found {len(feature_columns)}."
        )
    print(f"Model features: {len(feature_columns)}")

    all_final_paths: list[Path] = []
    all_partial_paths: list[Path] = []
    for split_name in input_files:
        final_paths = _sequence_output_paths(
            split_name,
            output_dir=output_dir,
            include_day_mask=include_day_mask,
        )
        partial_paths = _sequence_partial_paths(
            split_name,
            output_dir=output_dir,
            include_day_mask=include_day_mask,
        )
        all_final_paths.extend(final_paths.values())
        all_partial_paths.extend(partial_paths.values())

    report_path = output_dir / "phase2_sequence_report.json"
    report_partial = report_path.with_name(report_path.name + ".partial")
    all_final_paths.append(report_path)
    all_partial_paths.append(report_partial)

    existing_partials = [path for path in all_partial_paths if path.exists()]
    if existing_partials:
        formatted = "\n".join(f" - {path}" for path in existing_partials)
        raise FileExistsError(
            "Staging sequence outputs already exist; inspect them first:\n"
            f"{formatted}"
        )
    existing_finals = [path for path in all_final_paths if path.exists()]
    if existing_finals and not overwrite:
        formatted = "\n".join(f" - {path}" for path in existing_finals)
        raise FileExistsError(
            "Sequence outputs already exist; refusing to overwrite:\n"
            f"{formatted}\nPass overwrite=True only after validation."
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    # Pass 1 for each split: count exact windows and validate source profiles.
    split_counts: dict[str, dict[str, int | str]] = {}
    for split_name in input_files:
        split_counts[split_name] = _count_split_windows(
            split_name,
            feature_columns,
            sequence_length=sequence_length,
            chunksize=chunksize,
            input_files=input_files,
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

    split_reports: dict[str, dict[str, object]] = {}
    committed_paths: list[Path] = []

    try:
        # Pass 2: write feature matrices, index arrays, and window metadata.
        for split_name in input_files:
            print(f"\nWriting {split_name.upper()} sequences...")
            split_reports[split_name] = _write_split_sequence_arrays(
                split_name,
                feature_columns,
                split_counts[split_name],
                sequence_length=sequence_length,
                chunksize=chunksize,
                input_files=input_files,
                output_dir=output_dir,
                include_day_mask=include_day_mask,
            )

        report: dict[str, object] = {
            "project": "InsiderThreatDetection",
            "dataset": "CERT r5.2",
            "method": "Rolling per-user windows of consecutive calendar days",
            "sequence_length_days": sequence_length,
            "window_step_days": 1,
            "window_overlap": True,
            "windows_cross_split_boundaries": False,
            "windows_bridge_missing_calendar_days": False,
            "calendar_completion_policy": (
                "Causal emission: starting at each user's first observed date, "
                "every calendar day through the global horizon has a row; "
                "not-yet-observed user-days have no row; previously observed "
                "users without events receive explicit zero-activity rows with "
                "source availability and history support metadata."
            ),
            "metadata_semantics": {
                "end_day_has_observed_events": "Whether the window end day has at least one logged event from any source.",
                "window_observed_days": "Count of active calendar days within the seven-day window.",
                "end_day_has_source_events": "Per-source active indicator on the window end day.",
                "end_day_source_available": "Per-source log availability on the window end day derived from the label-free raw quality calendar.",
                "end_day_prior_active_days": "Cumulative active days strictly before the window end day for that user.",
                "end_day_has_prior_active_history": "Whether any strictly prior active observation exists.",
                "end_day_has_sufficient_personal_history": "Whether prior active days meet the five-day personal-history minimum.",
            },
            "feature_count": len(feature_columns),
            "feature_columns": feature_columns,
            "metadata_columns": SEQUENCE_OUTPUT_METADATA_COLUMNS,
            "input_files": {
                split_name: str(path)
                for split_name, path in input_files.items()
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
            "day_mask": (
                {
                    "enabled": True,
                    "shape": ["N", sequence_length],
                    "dtype": "uint8",
                    "codes": dict(DAY_MASK_CODES),
                    "semantics": (
                        "0=invalid/unavailable position, 1=observed zero-activity day, "
                        "2=observed active day; unavailable positions are never "
                        "converted to zero-activity days."
                    ),
                    "alignment": "Row i aligns with window_indices[i] and metadata sequence_index=i.",
                }
                if include_day_mask
                else {"enabled": False}
            ),
            "split_statistics": split_reports,
            "labels_used": False,
            "answers_directory_accessed": False,
            "test_set_status": (
                "Sequence windows were constructed from the frozen scaled Test split only; "
                "no labels or Test statistics were used to fit preprocessing or select features."
            ),
            "validation_passed": True,
        }
        if report_metadata:
            report.update(report_metadata)

        with report_partial.open("w", encoding="utf-8") as report_file:
            json.dump(report, report_file, indent=4, ensure_ascii=False)

        # Commit all outputs only after every split has passed validation.
        rename_pairs: list[tuple[Path, Path]] = []
        for split_name in input_files:
            partial_paths = _sequence_partial_paths(
                split_name,
                output_dir=output_dir,
                include_day_mask=include_day_mask,
            )
            final_paths = _sequence_output_paths(
                split_name,
                output_dir=output_dir,
                include_day_mask=include_day_mask,
            )
            keys = ["features", "window_indices", "metadata"]
            if include_day_mask:
                keys.append("day_mask")
            for key in keys:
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


def build_layer2_split_sequences(
    *,
    sequence_length: int = SEQUENCE_LENGTH,
    chunksize: int = SEQUENCE_CHUNK_SIZE,
    overwrite: bool = False,
) -> dict[str, object]:
    """Build versioned Layer 2 sequences with recoverable seven-day masks."""
    return build_split_sequences(
        sequence_length=sequence_length,
        chunksize=chunksize,
        overwrite=overwrite,
        input_files=LAYER2_SEQUENCE_INPUT_FILES,
        output_dir=LAYER2_SEQUENCE_OUTPUT_DIR,
        include_day_mask=True,
        report_metadata={
            "input_dataset_version": LAYER2_INPUT_DATASET_VERSION,
            "transform_implementation_version": (
                LAYER2_TRANSFORM_IMPLEMENTATION_VERSION
            ),
            "materialized_sequence_shape": ["N", sequence_length, 115],
        },
    )


def verify_sequence_day_mask_alignment(
    features_path: str | Path,
    indices_path: str | Path,
    mask_path: str | Path,
    metadata_path: str | Path,
    *,
    chunksize: int = 100_000,
) -> dict:
    """Verify (N,7,115) materialization and mask/metadata/calendar alignment."""
    features = np.load(features_path, mmap_mode="r")
    indices = np.load(indices_path, mmap_mode="r")
    mask = np.load(mask_path, mmap_mode="r")
    if features.ndim != 2 or features.shape[1] != 115:
        raise ValueError(f"Unexpected feature matrix shape: {features.shape}")
    if indices.ndim != 2 or indices.shape[1] != 7:
        raise ValueError(f"Unexpected window_indices shape: {indices.shape}")
    if mask.shape != indices.shape or mask.dtype != np.uint8:
        raise ValueError(
            f"Day mask shape/dtype mismatch: shape={mask.shape}, dtype={mask.dtype}"
        )
    if indices.size and (indices.min() < 0 or indices.max() >= features.shape[0]):
        raise ValueError("window_indices contain out-of-range feature rows.")
    if not np.isin(mask, (0, 1, 2)).all():
        raise ValueError("Day mask contains invalid status codes.")

    metadata_reader = pd.read_csv(
        metadata_path,
        chunksize=chunksize,
        dtype={"user_id": "string"},
    )
    row_cursor = 0
    verified_windows = 0
    for metadata_chunk in metadata_reader:
        chunk_rows = len(metadata_chunk)
        expected_indices = np.arange(row_cursor, row_cursor + chunk_rows)
        if not np.array_equal(
            metadata_chunk["sequence_index"].to_numpy(),
            expected_indices,
        ):
            raise ValueError("Metadata sequence_index is not aligned with mask rows.")
        mask_chunk = np.asarray(mask[row_cursor:row_cursor + chunk_rows])
        if not np.array_equal(
            metadata_chunk["end_day_has_observed_events"].to_numpy(dtype=bool),
            mask_chunk[:, -1] == DAY_STATUS_ACTIVE,
        ):
            raise ValueError("End-day activity disagrees with day mask.")
        if not np.array_equal(
            metadata_chunk["window_observed_days"].to_numpy(dtype=np.int64),
            (mask_chunk == DAY_STATUS_ACTIVE).sum(axis=1),
        ):
            raise ValueError("window_observed_days disagrees with day mask.")
        # Materialize a bounded batch to verify the (N,7,115) tensor contract.
        batch = np.asarray(
            features[np.asarray(indices[row_cursor:row_cursor + chunk_rows])],
            dtype=np.float32,
        )
        if batch.shape != (chunk_rows, 7, 115):
            raise ValueError(f"Materialized batch shape mismatch: {batch.shape}")
        if not np.isfinite(batch).all():
            raise ValueError("Materialized sequence batch contains non-finite values.")
        row_cursor += chunk_rows
        verified_windows += chunk_rows

    if row_cursor != len(indices):
        raise ValueError("Metadata row count disagrees with window_indices length.")
    return {
        "window_count": verified_windows,
        "sequence_shape": [verified_windows, 7, 115],
        "day_mask_shape": list(mask.shape),
        "day_mask_counts": {
            "invalid_or_unavailable_position": int((mask == 0).sum()),
            "observed_zero_activity_day": int((mask == 1).sum()),
            "observed_active_day": int((mask == 2).sum()),
        },
    }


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
        "--layer2-sequences",
        action="store_true",
        help="Build versioned Layer 2 seven-day sequences with day masks.",
    )
    parser.add_argument(
        "--sequence-length",
        type=int,
        default=SEQUENCE_LENGTH,
        help="Number of consecutive calendar days in each sequence.",
    )
    parser.add_argument(
        "--raw-quality-report",
        default="data/interim/phase1_raw_quality_report.json",
        help="Canonical raw audit used for per-source availability metadata.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace canonical outputs only after validation passes.",
    )
    args = parser.parse_args()

    if args.layer2_sequences:
        build_layer2_split_sequences(
            sequence_length=args.sequence_length,
            chunksize=args.chunksize,
            overwrite=args.overwrite,
        )
        return

    if args.build_sequences:
        build_split_sequences(
            sequence_length=args.sequence_length,
            chunksize=args.chunksize,
            overwrite=args.overwrite,
        )
        return

    summary = complete_daily_user_panel_file(
        args.input,
        args.output,
        chunksize=args.chunksize,
        source_availability=load_source_availability_from_report(
            args.raw_quality_report
        ),
        overwrite=args.overwrite,
    )

    print("\n" + "=" * 70)
    print("DAILY USER PANEL COMPLETED")
    print("=" * 70)
    for key, value in summary.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
