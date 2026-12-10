"""Build label-free personal behavioral profiles from the Train split.

Run from the project root:
    python -m insider_threat_detection.training.personal_profile --overwrite

For every user-feature pair, this module stores two complementary views:
1. Statistics over all calendar days in the user's Train history. These retain
   how often the feature is absent across the full observed calendar.
2. Statistics conditional on days with observed activity. These describe the
   feature distribution when the user was active, without mixing inactive-day
   zeros into the active-behavior distribution.

Only the Train panel and the preprocessing feature manifest are loaded.
Validation, Test, and incident labels are never accessed.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


LOGGER = logging.getLogger("personal_profile")

TRAIN_PANEL_PATH = Path("data/interim/cert_r52_train_panel.csv.gz")
PREPROCESSING_REPORT_PATH = Path("data/interim/phase2_preprocessing_report.json")
OUTPUT_DIR = Path("data/processed/personal_baseline")
PROFILE_OUTPUT_PATH = OUTPUT_DIR / "train_user_feature_profiles.csv.gz"
REPORT_OUTPUT_PATH = OUTPUT_DIR / "personal_profile_report.json"

EXPECTED_MIN_DATE = pd.Timestamp("2010-01-02")
EXPECTED_MAX_DATE = pd.Timestamp("2010-11-07")
QUANTILES = (0.05, 0.25, 0.50, 0.75, 0.95)
METADATA_COLUMNS = {"user_id", "date", "has_observed_events"}


def _load_feature_manifest(path: Path) -> list[str]:
    """Load and validate the exact retained feature order."""
    if not path.is_file():
        raise FileNotFoundError(f"Preprocessing report not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        report = json.load(file)

    features = report.get("retained_features")
    if not isinstance(features, list) or not features:
        raise ValueError("The preprocessing report has no retained_features list.")
    if not all(isinstance(name, str) and name for name in features):
        raise ValueError("retained_features contains an invalid feature name.")
    if len(features) != len(set(features)):
        raise ValueError("retained_features contains duplicate feature names.")
    if METADATA_COLUMNS.intersection(features):
        raise ValueError("Metadata columns must not be used as model features.")

    return features


def _load_train_panel(path: Path, features: list[str]) -> pd.DataFrame:
    """Load and validate only the Train daily user panel."""
    if not path.is_file():
        raise FileNotFoundError(
            f"Train panel not found: {path}\n"
            "Expected data/interim/cert_r52_train_panel.csv.gz."
        )

    required_columns = ["user_id", "date", "has_observed_events", *features]
    panel = pd.read_csv(path, usecols=required_columns)

    missing = set(required_columns).difference(panel.columns)
    if missing:
        raise ValueError(f"Train panel is missing columns: {sorted(missing)}")
    if panel.empty:
        raise ValueError("Train panel is empty.")

    panel["user_id"] = panel["user_id"].astype("string").str.strip()
    if panel["user_id"].isna().any() or panel["user_id"].eq("").any():
        raise ValueError("Train panel contains missing or blank user IDs.")

    panel["date"] = pd.to_datetime(panel["date"], errors="raise").dt.normalize()
    observed = panel["has_observed_events"]
    if not observed.isin([True, False, 0, 1]).all():
        raise ValueError("has_observed_events must contain only boolean values.")
    panel["has_observed_events"] = observed.astype(bool)

    if panel.duplicated(["user_id", "date"]).any():
        raise ValueError("Duplicate (user_id, date) rows found in Train panel.")

    min_date = panel["date"].min()
    max_date = panel["date"].max()
    if min_date < EXPECTED_MIN_DATE or max_date > EXPECTED_MAX_DATE:
        raise ValueError(
            "Train panel contains dates outside the expected Train period: "
            f"{min_date.date()} through {max_date.date()}."
        )

    for feature in features:
        panel[feature] = pd.to_numeric(panel[feature], errors="raise")

    values = panel[features].to_numpy(dtype=np.float64, copy=False)
    if not np.isfinite(values).all():
        raise ValueError("Train panel contains NaN or infinite feature values.")

    # All source-derived event counts must be zero on explicitly inactive days.
    # Calendar descriptors (e.g. is_weekend and day-of-week encodings) are
    # intentionally not constrained by this check.
    event_activity_columns = [
        name
        for name in features
        if name.endswith("_count") or name in {
            "total_event_count",
            "active_hours_count",
            "unique_pc_count",
            "first_event_hour",
            "last_event_hour",
            "active_source_count",
        }
    ]
    inactive = ~panel["has_observed_events"]
    if event_activity_columns and inactive.any():
        inactive_values = panel.loc[inactive, event_activity_columns].to_numpy(
            dtype=np.float64,
            copy=False,
        )
        if np.any(inactive_values != 0):
            raise ValueError(
                "Found non-zero event-activity features on rows marked as inactive. "
                "Inspect panel construction before fitting personal profiles."
            )

    return panel


def _profile_one_user(
    user_id: str,
    user_frame: pd.DataFrame,
    features: list[str],
) -> pd.DataFrame:
    """Build all-calendar and active-day statistics for one user."""
    all_values = user_frame[features].to_numpy(dtype=np.float64, copy=False)
    active_frame = user_frame.loc[user_frame["has_observed_events"]]
    active_values = active_frame[features].to_numpy(dtype=np.float64, copy=False)

    history_days = int(len(user_frame))
    active_days = int(len(active_frame))
    if history_days == 0 or active_days == 0:
        raise ValueError(f"User {user_id} has no usable Train history.")

    all_q = np.quantile(all_values, QUANTILES, axis=0)
    active_q = np.quantile(active_values, QUANTILES, axis=0)

    return pd.DataFrame(
        {
            "user_id": user_id,
            "feature": features,
            "history_days": history_days,
            "active_days": active_days,
            "inactive_days": history_days - active_days,
            "active_day_rate": active_days / history_days,
            "all_q05": all_q[0],
            "all_q25": all_q[1],
            "all_median": all_q[2],
            "all_q75": all_q[3],
            "all_q95": all_q[4],
            "all_zero_rate": np.mean(all_values == 0, axis=0),
            "all_nonzero_rate": np.mean(all_values != 0, axis=0),
            "active_q05": active_q[0],
            "active_q25": active_q[1],
            "active_median": active_q[2],
            "active_q75": active_q[3],
            "active_q95": active_q[4],
            "active_zero_rate": np.mean(active_values == 0, axis=0),
            "active_nonzero_rate": np.mean(active_values != 0, axis=0),
        }
    )


def _build_profiles(panel: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Compute user-feature profiles using Train rows only."""
    records: list[pd.DataFrame] = []
    grouped = panel.groupby("user_id", sort=True, observed=True)
    total_users = int(panel["user_id"].nunique())

    for user_number, (user_id, user_frame) in enumerate(grouped, start=1):
        records.append(_profile_one_user(user_id, user_frame, features))

        if user_number % 250 == 0 or user_number == total_users:
            LOGGER.info("Processed user profiles: %d/%d", user_number, total_users)

    profiles = pd.concat(records, ignore_index=True)
    expected_rows = total_users * len(features)

    if len(profiles) != expected_rows:
        raise RuntimeError(
            f"Expected {expected_rows} profile rows, got {len(profiles)}."
        )
    if profiles.duplicated(["user_id", "feature"]).any():
        raise RuntimeError("Duplicate user-feature profile records found.")

    numeric_columns = profiles.select_dtypes(include=[np.number]).columns
    if not np.isfinite(profiles[numeric_columns].to_numpy(dtype=np.float64)).all():
        raise ValueError("Generated profile contains non-finite statistics.")

    return profiles


def _write_outputs(
    profiles: pd.DataFrame,
    panel: pd.DataFrame,
    features: list[str],
    overwrite: bool,
) -> dict[str, Any]:
    """Write the profile and report atomically without silent overwrites."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_paths = (PROFILE_OUTPUT_PATH, REPORT_OUTPUT_PATH)
    existing = [path for path in output_paths if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            "Personal profile outputs already exist. To replace them deliberately, "
            "rerun with --overwrite. Existing files: "
            + ", ".join(str(path) for path in existing)
        )

    profile_partial = PROFILE_OUTPUT_PATH.with_name(PROFILE_OUTPUT_PATH.name + ".partial")
    report_partial = REPORT_OUTPUT_PATH.with_name(REPORT_OUTPUT_PATH.name + ".partial")
    if profile_partial.exists() or report_partial.exists():
        raise FileExistsError(
            "A partial output already exists. Inspect and remove it manually before retrying."
        )

    report: dict[str, Any] = {
        "project": "InsiderThreatDetection",
        "dataset": "CERT r5.2",
        "method": "Train-only per-user feature distribution profiles",
        "profile_schema_version": 2,
        "input_panel": str(TRAIN_PANEL_PATH),
        "preprocessing_report": str(PREPROCESSING_REPORT_PATH),
        "date_range": {
            "start": panel["date"].min().date().isoformat(),
            "end": panel["date"].max().date().isoformat(),
        },
        "user_count": int(panel["user_id"].nunique()),
        "train_user_day_rows": int(len(panel)),
        "feature_count": int(len(features)),
        "profile_rows": int(len(profiles)),
        "quantiles": list(QUANTILES),
        "all_calendar_days_include_inactive_days": True,
        "active_day_statistics_conditioned_on_has_observed_events": True,
        "profile_columns": list(profiles.columns),
        "labels_loaded": False,
        "validation_loaded": False,
        "test_loaded": False,
        "output_file": str(PROFILE_OUTPUT_PATH),
    }

    try:
        profiles.to_csv(
            profile_partial,
            index=False,
            compression="gzip",
            float_format="%.10g",
        )
        with report_partial.open("w", encoding="utf-8") as file:
            json.dump(report, file, indent=2, ensure_ascii=False)

        profile_partial.replace(PROFILE_OUTPUT_PATH)
        report_partial.replace(REPORT_OUTPUT_PATH)
    except Exception:
        profile_partial.unlink(missing_ok=True)
        report_partial.unlink(missing_ok=True)
        raise

    return report


def run(overwrite: bool = False) -> dict[str, Any]:
    """Build personal profiles and return a reproducibility report."""
    features = _load_feature_manifest(PREPROCESSING_REPORT_PATH)
    LOGGER.info("Retained features: %d", len(features))

    panel = _load_train_panel(TRAIN_PANEL_PATH, features)
    LOGGER.info(
        "Loaded Train panel: %d rows, %d users, dates %s to %s",
        len(panel),
        panel["user_id"].nunique(),
        panel["date"].min().date(),
        panel["date"].max().date(),
    )

    profiles = _build_profiles(panel, features)
    report = _write_outputs(profiles, panel, features, overwrite)

    print("\n" + "=" * 68)
    print("PERSONAL BEHAVIORAL PROFILE BUILD COMPLETED")
    print("=" * 68)
    print(f"Users: {report['user_count']:,}")
    print(f"Features per user: {report['feature_count']:,}")
    print(f"Profile records: {report['profile_rows']:,}")
    print(f"Train date range: {report['date_range']['start']} -> {report['date_range']['end']}")
    print("All-calendar and active-day statistics: saved")
    print("Labels loaded: no")
    print("Validation loaded: no")
    print("Test loaded: no")
    print(f"Profiles: {PROFILE_OUTPUT_PATH}")
    print(f"Report: {REPORT_OUTPUT_PATH}")

    example = profiles.loc[profiles["feature"].eq("hour_04_count")].head(10)
    if not example.empty:
        print("\nExample personal profiles: hour_04_count")
        print(example.to_string(index=False))

    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build label-free personal behavioral profiles from Train data."
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace previously generated personal profile outputs.",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s: %(message)s",
    )
    run(overwrite=args.overwrite)


if __name__ == "__main__":
    main()
