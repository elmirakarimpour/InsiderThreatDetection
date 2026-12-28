from __future__ import annotations

import gzip
import json
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# Configuration
# ============================================================

INPUT_PATH = Path("data/interim/cert_r52_daily_user_panel.csv.gz")
OUTPUT_DIR = Path("data/interim")

DATE_COLUMN = "date"
USER_COLUMN = "user_id"
ACTIVE_COLUMN = "has_observed_events"
TOTAL_EVENTS_COLUMN = "total_event_count"

TRAIN_RATIO = 0.60
VALIDATION_RATIO = 0.20

CHUNK_SIZE = 50_000

EXPECTED_TOTAL_ROWS = 1_030_268
EXPECTED_TOTAL_USERS = 2_000
EXPECTED_TOTAL_DAYS = 517
EXPECTED_TOTAL_EVENTS = 79_856_699

EXPECTED_SPLIT_PROFILE = {
    "train": {
        "start": "2010-01-02",
        "end": "2010-11-07",
        "days": 310,
        "rows": 616_268,
        "users": 2_000,
        "active_rows": 431_172,
        "zero_rows": 185_096,
    },
    "validation": {
        "start": "2010-11-08",
        "end": "2011-02-18",
        "days": 103,
        "rows": 206_000,
        "users": 2_000,
        "active_rows": 132_239,
        "zero_rows": 73_761,
    },
    "test": {
        "start": "2011-02-19",
        "end": "2011-06-02",
        "days": 104,
        "rows": 208_000,
        "users": 2_000,
        "active_rows": 130_238,
        "zero_rows": 77_762,
    },
}


OUTPUT_FILES = {
    "train": OUTPUT_DIR / "cert_r52_train_panel.csv.gz",
    "validation": OUTPUT_DIR / "cert_r52_validation_panel.csv.gz",
    "test": OUTPUT_DIR / "cert_r52_test_panel.csv.gz",
}

REPORT_PATH = OUTPUT_DIR / "phase2_temporal_split_report.json"


# ============================================================
# Existing in-memory chronological split
# ============================================================

def chronological_split(
    frame: pd.DataFrame,
    timestamp_column: str,
    train_ratio: float = TRAIN_RATIO,
    validation_ratio: float = VALIDATION_RATIO,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split a DataFrame chronologically using unique timestamps.

    The same timestamp is never assigned to multiple splits.
    """

    if not 0 < train_ratio < 1:
        raise ValueError("train_ratio must be between 0 and 1.")

    if not 0 < validation_ratio < 1:
        raise ValueError("validation_ratio must be between 0 and 1.")

    if train_ratio + validation_ratio >= 1:
        raise ValueError(
            "train_ratio + validation_ratio must be less than 1."
        )

    if timestamp_column not in frame.columns:
        raise ValueError(
            f"Missing timestamp column: {timestamp_column}"
        )

    if frame.empty:
        raise ValueError("Cannot split an empty DataFrame.")

    result = frame.copy()

    result[timestamp_column] = pd.to_datetime(
        result[timestamp_column],
        errors="raise",
    )

    unique_times = pd.Index(
        result[timestamp_column]
        .drop_duplicates()
        .sort_values()
    )

    if len(unique_times) < 3:
        raise ValueError(
            "At least three unique timestamps are required."
        )

    train_end = max(
        1,
        int(len(unique_times) * train_ratio),
    )

    validation_end = max(
        train_end + 1,
        int(len(unique_times) * (
            train_ratio + validation_ratio
        )),
    )

    validation_end = min(
        validation_end,
        len(unique_times) - 1,
    )

    train_times = set(unique_times[:train_end])
    validation_times = set(
        unique_times[train_end:validation_end]
    )
    test_times = set(unique_times[validation_end:])

    train = result[
        result[timestamp_column].isin(train_times)
    ].copy()

    validation = result[
        result[timestamp_column].isin(validation_times)
    ].copy()

    test = result[
        result[timestamp_column].isin(test_times)
    ].copy()

    return train, validation, test


# ============================================================
# Helper functions
# ============================================================

def _parse_boolean_column(series: pd.Series) -> pd.Series:
    """
    Convert a column containing boolean values into bool dtype.
    """

    if pd.api.types.is_bool_dtype(series):
        return series.astype(bool)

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

    converted = normalized.map(mapping)

    if converted.isna().any():
        raise ValueError(
            f"Invalid boolean values in column '{series.name}'."
        )

    return converted.astype(bool)


def _get_unique_dates(input_path: Path) -> pd.DatetimeIndex:
    """
    Read only the date column and identify all calendar dates.
    """

    print("Reading unique calendar dates...")

    date_frame = pd.read_csv(
        input_path,
        usecols=[DATE_COLUMN],
        compression="infer",
    )

    dates = pd.to_datetime(
        date_frame[DATE_COLUMN],
        errors="coerce",
    )

    if dates.isna().any():
        raise ValueError(
            "Input panel contains missing or invalid dates."
        )

    dates = dates.dt.normalize()

    unique_dates = pd.DatetimeIndex(
        dates.drop_duplicates().sort_values()
    )

    if len(unique_dates) != EXPECTED_TOTAL_DAYS:
        raise ValueError(
            f"Expected {EXPECTED_TOTAL_DAYS} calendar days, "
            f"but found {len(unique_dates)}."
        )

    expected_calendar = pd.date_range(
        start=unique_dates[0],
        end=unique_dates[-1],
        freq="D",
    )

    if not unique_dates.equals(expected_calendar):
        raise ValueError(
            "Calendar dates are not continuous."
        )

    return unique_dates


def _calculate_split_boundaries(
    unique_dates: pd.DatetimeIndex,
) -> dict[str, dict[str, pd.Timestamp]]:
    """
    Calculate chronological split boundaries from unique dates.
    """

    total_days = len(unique_dates)

    train_end_index = int(
        total_days * TRAIN_RATIO
    )

    validation_end_index = int(
        total_days * (
            TRAIN_RATIO + VALIDATION_RATIO
        )
    )

    if not (
        0 < train_end_index
        < validation_end_index
        < total_days
    ):
        raise ValueError(
            "Invalid chronological split boundaries."
        )

    boundaries = {
        "train": {
            "start": unique_dates[0],
            "end": unique_dates[train_end_index - 1],
        },
        "validation": {
            "start": unique_dates[train_end_index],
            "end": unique_dates[validation_end_index - 1],
        },
        "test": {
            "start": unique_dates[validation_end_index],
            "end": unique_dates[-1],
        },
    }

    # Verify the calculated boundaries against the
    # previously validated chronological split profile.
    for split_name, expected in EXPECTED_SPLIT_PROFILE.items():
        actual_start = boundaries[split_name]["start"].strftime(
            "%Y-%m-%d"
        )
        actual_end = boundaries[split_name]["end"].strftime(
            "%Y-%m-%d"
        )

        if actual_start != expected["start"]:
            raise ValueError(
                f"{split_name}: unexpected start date. "
                f"Expected {expected['start']}, "
                f"found {actual_start}."
            )

        if actual_end != expected["end"]:
            raise ValueError(
                f"{split_name}: unexpected end date. "
                f"Expected {expected['end']}, "
                f"found {actual_end}."
            )

    return boundaries


def _check_output_paths(*, overwrite: bool = False) -> list[Path]:
    """
    Prepare staging paths and prevent unauthorized overwriting.
    """

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    final_paths = [
        *OUTPUT_FILES.values(),
        REPORT_PATH,
    ]

    temporary_paths = [
        Path(f"{path}.tmp")
        for path in final_paths
    ]

    existing_temporaries = [
        path for path in temporary_paths if path.exists()
    ]
    if existing_temporaries:
        existing_list = "\n".join(
            f" - {path}" for path in existing_temporaries
        )
        raise FileExistsError(
            "Split staging files already exist; inspect them first:\n"
            f"{existing_list}"
        )

    existing_finals = [
        path for path in final_paths if path.exists()
    ]
    if existing_finals and not overwrite:
        existing_list = "\n".join(
            f" - {path}" for path in existing_finals
        )
        raise FileExistsError(
            "Output files already exist. "
            "No files were overwritten.\n"
            f"{existing_list}\n"
            "Pass overwrite=True only after validation has confirmed "
            "replacement is intended."
        )

    return temporary_paths


def _get_user_overlap(
    users_by_split: dict[str, set[str]],
    active_users_by_split: dict[str, set[str]],
) -> dict:
    """
    Calculate user overlap across chronological splits.
    """

    train_users = users_by_split["train"]
    validation_users = users_by_split["validation"]
    test_users = users_by_split["test"]

    train_active_users = active_users_by_split["train"]
    validation_active_users = active_users_by_split["validation"]
    test_active_users = active_users_by_split["test"]

    return {
        "all_users": {
            "train_unique_users": len(train_users),
            "validation_unique_users": len(validation_users),
            "test_unique_users": len(test_users),

            "validation_users_seen_in_train": len(
                validation_users & train_users
            ),
            "validation_users_not_seen_in_train": len(
                validation_users - train_users
            ),

            "test_users_seen_in_train": len(
                test_users & train_users
            ),
            "test_users_not_seen_in_train": len(
                test_users - train_users
            ),

            "train_validation_overlap": len(
                train_users & validation_users
            ),
            "train_test_overlap": len(
                train_users & test_users
            ),
            "validation_test_overlap": len(
                validation_users & test_users
            ),

            "total_distinct_users_across_splits": len(
                train_users
                | validation_users
                | test_users
            ),
        },

        "users_with_active_days": {
            "train_active_users": len(train_active_users),
            "validation_active_users": len(
                validation_active_users
            ),
            "test_active_users": len(test_active_users),

            "validation_active_users_seen_in_train": len(
                validation_active_users & train_active_users
            ),
            "validation_active_users_not_seen_in_train": len(
                validation_active_users - train_active_users
            ),

            "test_active_users_seen_in_train": len(
                test_active_users & train_active_users
            ),
            "test_active_users_not_seen_in_train": len(
                test_active_users - train_active_users
            ),

            "train_validation_overlap": len(
                train_active_users & validation_active_users
            ),
            "train_test_overlap": len(
                train_active_users & test_active_users
            ),
            "validation_test_overlap": len(
                validation_active_users & test_active_users
            ),
        },
    }


# ============================================================
# Main chronological splitting pipeline
# ============================================================

def run_chronological_split(*, overwrite: bool = False) -> dict:
    """
    Create train, validation, and test files using a
    chronological, date-based split.

    The input panel is processed in chunks to avoid loading
    the complete dataset into memory.

    Labels are not loaded or used.
    """

    print("=" * 65)
    print("CHRONOLOGICAL SPLIT PIPELINE")
    print("=" * 65)

    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Input panel not found: {INPUT_PATH}"
        )

    # --------------------------------------------------------
    # 1. Identify calendar dates and split boundaries
    # --------------------------------------------------------

    unique_dates = _get_unique_dates(INPUT_PATH)

    boundaries = _calculate_split_boundaries(
        unique_dates
    )

    print("\nSplit boundaries:")

    for split_name, boundary in boundaries.items():
        print(
            f"{split_name.upper():12s} "
            f"{boundary['start'].date()} -> "
            f"{boundary['end'].date()}"
        )

    # --------------------------------------------------------
    # 2. Prepare output paths
    # --------------------------------------------------------

    temporary_paths = _check_output_paths(overwrite=overwrite)

    temporary_outputs = {
        "train": Path(f"{OUTPUT_FILES['train']}.tmp"),
        "validation": Path(
            f"{OUTPUT_FILES['validation']}.tmp"
        ),
        "test": Path(f"{OUTPUT_FILES['test']}.tmp"),
    }

    temporary_report = Path(
        f"{REPORT_PATH}.tmp"
    )

    temporary_paths = [
        *temporary_outputs.values(),
        temporary_report,
    ]

    # --------------------------------------------------------
    # 3. Initialize counters and user tracking
    # --------------------------------------------------------

    statistics = {
        split_name: {
            "rows": 0,
            "active_rows": 0,
            "zero_rows": 0,
            "total_events": 0,
            "calendar_days": EXPECTED_SPLIT_PROFILE[
                split_name
            ]["days"],
        }
        for split_name in OUTPUT_FILES
    }

    users_by_split = {
        split_name: set()
        for split_name in OUTPUT_FILES
    }

    active_users_by_split = {
        split_name: set()
        for split_name in OUTPUT_FILES
    }

    total_rows_processed = 0
    total_events_processed = 0
    previous_chunk_last_date: pd.Timestamp | None = None
    seen_user_day_hashes: set[int] = set()

    required_columns = {
        DATE_COLUMN,
        USER_COLUMN,
        ACTIVE_COLUMN,
        TOTAL_EVENTS_COLUMN,
    }

    # --------------------------------------------------------
    # 4. Stream the panel and write split files
    # --------------------------------------------------------

    try:
        with ExitStack() as stack:

            output_handles = {
                split_name: stack.enter_context(
                    gzip.open(
                        temporary_outputs[split_name],
                        mode="wt",
                        encoding="utf-8",
                        newline="",
                    )
                )
                for split_name in OUTPUT_FILES
            }

            headers_written = {
                split_name: False
                for split_name in OUTPUT_FILES
            }

            reader = pd.read_csv(
                INPUT_PATH,
                compression="infer",
                chunksize=CHUNK_SIZE,
                dtype={
                    USER_COLUMN: "string",
                },
            )

            for chunk_number, chunk in enumerate(
                reader,
                start=1,
            ):
                missing_columns = (
                    required_columns - set(chunk.columns)
                )

                if missing_columns:
                    raise ValueError(
                        "Missing required columns: "
                        f"{sorted(missing_columns)}"
                    )

                # Parse and validate dates.
                dates = pd.to_datetime(
                    chunk[DATE_COLUMN],
                    errors="coerce",
                )

                if dates.isna().any():
                    raise ValueError(
                        f"Invalid dates found in chunk "
                        f"{chunk_number}."
                    )

                dates = dates.dt.normalize()

                if not dates.is_monotonic_increasing:
                    raise ValueError(
                        f"Panel dates are not sorted in chunk {chunk_number}."
                    )
                if (
                    previous_chunk_last_date is not None
                    and dates.iloc[0] < previous_chunk_last_date
                ):
                    raise ValueError(
                        "Panel dates decrease across chunk boundaries."
                    )
                previous_chunk_last_date = dates.iloc[-1]

                # Validate user identifiers.
                user_ids = chunk[USER_COLUMN].astype("string")

                if user_ids.isna().any():
                    raise ValueError(
                        f"Missing user IDs in chunk "
                        f"{chunk_number}."
                    )

                if user_ids.str.strip().eq("").any():
                    raise ValueError(
                        f"Empty user IDs in chunk "
                        f"{chunk_number}."
                    )

                day_user_hashes = pd.util.hash_pandas_object(
                    pd.DataFrame(
                        {
                            USER_COLUMN: user_ids.astype(str).to_numpy(),
                            DATE_COLUMN: dates.astype("int64").to_numpy(),
                        }
                    ),
                    index=False,
                ).to_numpy(dtype=np.uint64)
                if pd.Series(day_user_hashes).duplicated().any():
                    raise ValueError(
                        f"Duplicate user-day rows found in chunk {chunk_number}."
                    )
                hash_ints = {int(value) for value in day_user_hashes}
                if seen_user_day_hashes.intersection(hash_ints):
                    raise ValueError(
                        f"Duplicate user-day rows found in chunk {chunk_number}."
                    )
                seen_user_day_hashes.update(hash_ints)

                # Parse activity indicators.
                active_flags = _parse_boolean_column(
                    chunk[ACTIVE_COLUMN]
                )

                # Validate event counts.
                total_events = pd.to_numeric(
                    chunk[TOTAL_EVENTS_COLUMN],
                    errors="coerce",
                )

                if total_events.isna().any():
                    raise ValueError(
                        f"Invalid total event counts in chunk "
                        f"{chunk_number}."
                    )

                if (total_events < 0).any():
                    raise ValueError(
                        f"Negative event counts in chunk "
                        f"{chunk_number}."
                    )

                # Cross-check activity flags against event counts.
                actual_activity = total_events.gt(0)

                if not active_flags.equals(actual_activity):
                    raise ValueError(
                        "Activity flag and total_events "
                        f"are inconsistent in chunk {chunk_number}."
                    )

                # Create masks based on calendar dates.
                masks = {
                    "train": (
                        dates <= boundaries["train"]["end"]
                    ),

                    "validation": (
                        (dates >= boundaries["validation"]["start"])
                        &
                        (dates <= boundaries["validation"]["end"])
                    ),

                    "test": (
                        dates >= boundaries["test"]["start"]
                    ),
                }

                # Every row must belong to exactly one split.
                assignment_count = sum(
                    mask.astype(int)
                    for mask in masks.values()
                )

                if not assignment_count.eq(1).all():
                    raise ValueError(
                        "Some rows were not assigned to "
                        "exactly one split."
                    )

                # Write each split and update statistics.
                for split_name, mask in masks.items():

                    selected = chunk.loc[mask]

                    if selected.empty:
                        continue

                    selected_active = active_flags.loc[mask]

                    selected_users = user_ids.loc[mask]

                    active_selected_users = (
                        selected_users.loc[selected_active]
                    )

                    statistics[split_name]["rows"] += len(
                        selected
                    )

                    statistics[split_name]["active_rows"] += int(
                        selected_active.sum()
                    )

                    statistics[split_name]["zero_rows"] += int(
                        (~selected_active).sum()
                    )

                    statistics[split_name]["total_events"] += int(
                        total_events.loc[mask].sum()
                    )

                    users_by_split[split_name].update(
                        selected_users.unique().tolist()
                    )

                    active_users_by_split[split_name].update(
                        active_selected_users.unique().tolist()
                    )

                    selected.to_csv(
                        output_handles[split_name],
                        index=False,
                        header=not headers_written[split_name],
                    )

                    headers_written[split_name] = True

                total_rows_processed += len(chunk)
                total_events_processed += int(
                    total_events.sum()
                )

                if chunk_number % 10 == 0:
                    print(
                        f"Processed chunks: {chunk_number} | "
                        f"Rows: {total_rows_processed:,}"
                    )

        # ----------------------------------------------------
        # 5. Validate complete split statistics
        # ----------------------------------------------------

        print("\nValidating split outputs...")

        if total_rows_processed != EXPECTED_TOTAL_ROWS:
            raise ValueError(
                f"Unexpected total rows: "
                f"{total_rows_processed:,}"
            )

        if total_events_processed != EXPECTED_TOTAL_EVENTS:
            raise ValueError(
                f"Unexpected total events: "
                f"{total_events_processed:,}"
            )

        all_users = (
            users_by_split["train"]
            | users_by_split["validation"]
            | users_by_split["test"]
        )

        if len(all_users) != EXPECTED_TOTAL_USERS:
            raise ValueError(
                f"Expected {EXPECTED_TOTAL_USERS} unique users, "
                f"found {len(all_users)}."
            )

        for split_name, expected in EXPECTED_SPLIT_PROFILE.items():

            actual = statistics[split_name]

            checks = {
                "rows": expected["rows"],
                "active_rows": expected["active_rows"],
                "zero_rows": expected["zero_rows"],
                "total_events": actual["total_events"],
            }

            if actual["rows"] != expected["rows"]:
                raise ValueError(
                    f"{split_name}: expected "
                    f"{expected['rows']:,} rows, "
                    f"found {actual['rows']:,}."
                )

            if actual["active_rows"] != expected["active_rows"]:
                raise ValueError(
                    f"{split_name}: unexpected active row count."
                )

            if actual["zero_rows"] != expected["zero_rows"]:
                raise ValueError(
                    f"{split_name}: unexpected zero-activity row count."
                )

            actual_users = len(
                users_by_split[split_name]
            )

            if actual_users != expected["users"]:
                raise ValueError(
                    f"{split_name}: expected "
                    f"{expected['users']} users, "
                    f"found {actual_users}."
                )

            if (
                actual["active_rows"] + actual["zero_rows"]
                != actual["rows"]
            ):
                raise ValueError(
                    f"{split_name}: row count decomposition failed."
                )

            if actual["total_events"] < 0:
                raise ValueError(
                    f"{split_name}: invalid event total."
                )

        # Validate total event conservation.
        split_event_total = sum(
            item["total_events"]
            for item in statistics.values()
        )

        if split_event_total != EXPECTED_TOTAL_EVENTS:
            raise ValueError(
                "Event totals do not match across splits."
            )

        # ----------------------------------------------------
        # 6. Calculate user overlap
        # ----------------------------------------------------

        user_overlap = _get_user_overlap(
            users_by_split,
            active_users_by_split,
        )

        # ----------------------------------------------------
        # 7. Build JSON audit report
        # ----------------------------------------------------

        split_report = {}

        for split_name, boundary in boundaries.items():

            split_report[split_name] = {
                "start_date": boundary["start"].strftime(
                    "%Y-%m-%d"
                ),

                "end_date": boundary["end"].strftime(
                    "%Y-%m-%d"
                ),

                "calendar_days": statistics[
                    split_name
                ]["calendar_days"],

                "user_day_rows": statistics[
                    split_name
                ]["rows"],

                "unique_users": len(
                    users_by_split[split_name]
                ),

                "active_rows": statistics[
                    split_name
                ]["active_rows"],

                "zero_activity_rows": statistics[
                    split_name
                ]["zero_rows"],

                "total_events": statistics[
                    split_name
                ]["total_events"],
            }

        report = {
            "project": "InsiderThreatDetection",
            "dataset": "CERT r5.2",

            "method": "Chronological split by unique calendar dates",

            "input_file": str(INPUT_PATH),

            "split_ratios": {
                "train": TRAIN_RATIO,
                "validation": VALIDATION_RATIO,
                "test": round(
                    1 - TRAIN_RATIO - VALIDATION_RATIO,
                    2,
                ),
            },

            "total_calendar_days": len(unique_dates),
            "total_user_day_rows": total_rows_processed,
            "total_unique_users": len(all_users),
            "total_events": total_events_processed,

            "splits": split_report,

            "user_overlap": user_overlap,

            "validation_passed": True,

            "labels_used_for_splitting": False,

            "answers_directory_accessed": False,

            "test_set_status": (
                "Chronologically isolated; "
                "must remain untouched during model selection "
                "and threshold calibration."
            ),

            "output_files": {
                split_name: str(path)
                for split_name, path in OUTPUT_FILES.items()
            },
        }

        with temporary_report.open(
            mode="w",
            encoding="utf-8",
        ) as file:
            json.dump(
                report,
                file,
                indent=4,
                ensure_ascii=False,
            )

        # ----------------------------------------------------
        # 8. Move validated temporary files to final paths
        # ----------------------------------------------------

        for split_name in OUTPUT_FILES:
            temporary_outputs[split_name].replace(
                OUTPUT_FILES[split_name]
            )

        temporary_report.replace(REPORT_PATH)

        # ----------------------------------------------------
        # 9. Print final summary
        # ----------------------------------------------------

        print("\n" + "=" * 65)
        print("CHRONOLOGICAL SPLIT COMPLETED")
        print("=" * 65)

        for split_name, item in split_report.items():

            print(f"\n{split_name.upper()}")

            print(
                f"Date range: {item['start_date']} "
                f"-> {item['end_date']}"
            )

            print(
                f"Calendar days: {item['calendar_days']:,}"
            )

            print(
                f"User-day rows: {item['user_day_rows']:,}"
            )

            print(
                f"Unique users: {item['unique_users']:,}"
            )

            print(
                f"Active rows: {item['active_rows']:,}"
            )

            print(
                f"Zero-activity rows: "
                f"{item['zero_activity_rows']:,}"
            )

            print(
                f"Total events: {item['total_events']:,}"
            )

        print("\n" + "-" * 65)
        print("USER OVERLAP")
        print("-" * 65)

        all_user_stats = user_overlap["all_users"]
        active_user_stats = user_overlap[
            "users_with_active_days"
        ]

        print(
            "Validation users already seen in Train: "
            f"{all_user_stats['validation_users_seen_in_train']:,}"
        )

        print(
            "Validation users not seen in Train: "
            f"{all_user_stats['validation_users_not_seen_in_train']:,}"
        )

        print(
            "Test users already seen in Train: "
            f"{all_user_stats['test_users_seen_in_train']:,}"
        )

        print(
            "Test users not seen in Train: "
            f"{all_user_stats['test_users_not_seen_in_train']:,}"
        )

        print("\nUsers with active days:")

        print(
            "Validation active users seen in Train: "
            f"{active_user_stats['validation_active_users_seen_in_train']:,}"
        )

        print(
            "Validation active users not seen in Train: "
            f"{active_user_stats['validation_active_users_not_seen_in_train']:,}"
        )

        print(
            "Test active users seen in Train: "
            f"{active_user_stats['test_active_users_seen_in_train']:,}"
        )

        print(
            "Test active users not seen in Train: "
            f"{active_user_stats['test_active_users_not_seen_in_train']:,}"
        )

        print("\n" + "-" * 65)
        print("OUTPUT FILES")
        print("-" * 65)

        for split_name, path in OUTPUT_FILES.items():
            print(f"{split_name}: {path}")

        print(f"JSON report: {REPORT_PATH}")

        print("\nSPLIT VALIDATION: PASSED")
        print(f"Total rows: {total_rows_processed:,}")
        print(f"Total users: {len(all_users):,}")
        print(f"Total events: {total_events_processed:,}")

        return report

    except Exception:
        # Remove incomplete temporary files.
        for path in temporary_paths:
            path.unlink(missing_ok=True)

        raise


# ============================================================
# Entry point
# ============================================================

def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="Split the causal daily user panel chronologically."
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace canonical outputs only after validation passes.",
    )
    args = parser.parse_args()
    run_chronological_split(overwrite=args.overwrite)


if __name__ == "__main__":
    main()