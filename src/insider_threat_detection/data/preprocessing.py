
from __future__ import annotations

import gzip
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from insider_threat_detection.data.feature_engineering import (
    DAILY_METADATA_COLUMNS,
    MIN_PERSONAL_HISTORY_DAYS,
    SOURCE_ORDER,
)


# ============================================================
# Configuration
# ============================================================

INPUT_FILES = {
    "train": Path("data/interim/cert_r52_train_panel.csv.gz"),
    "validation": Path("data/interim/cert_r52_validation_panel.csv.gz"),
    "test": Path("data/interim/cert_r52_test_panel.csv.gz"),
}

OUTPUT_DIR = Path("data/interim")

OUTPUT_FILES = {
    "train": OUTPUT_DIR / "cert_r52_train_scaled.csv.gz",
    "validation": OUTPUT_DIR / "cert_r52_validation_scaled.csv.gz",
    "test": OUTPUT_DIR / "cert_r52_test_scaled.csv.gz",
}

SCALER_PATH = OUTPUT_DIR / "cert_r52_standard_scaler.joblib"
REPORT_PATH = OUTPUT_DIR / "phase2_preprocessing_report.json"

USER_COLUMN = "user_id"
DATE_COLUMN = "date"
OBSERVED_COLUMN = "has_observed_events"
TOTAL_EVENTS_COLUMN = "total_event_count"

METADATA_COLUMNS = list(DAILY_METADATA_COLUMNS)
PRIOR_ACTIVE_DAYS_COLUMN = "prior_active_days"
BINARY_METADATA_COLUMNS = [
    column
    for column in METADATA_COLUMNS
    if column not in {USER_COLUMN, DATE_COLUMN, PRIOR_ACTIVE_DAYS_COLUMN}
]

CHUNK_SIZE = 50_000

EXPECTED_SPLIT_PROFILE = {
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

FORBIDDEN_LABEL_COLUMNS = {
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


# ============================================================
# Feature Preprocessor
# ============================================================

class FeaturePreprocessor:
    """
    Numeric feature scaler.

    Fit only on training data.
    Supports batch-wise partial fitting for large datasets.
    """

    def __init__(self) -> None:
        self._scaler = StandardScaler()
        self._is_fitted = False
        self.n_features_in_: int | None = None

    def fit(
        self,
        train_features: np.ndarray,
    ) -> FeaturePreprocessor:
        """Fit the scaler using the complete supplied training array."""

        self._scaler = StandardScaler()
        self._is_fitted = False
        self.n_features_in_ = None

        return self.partial_fit(train_features)

    def partial_fit(
        self,
        train_features: np.ndarray,
    ) -> FeaturePreprocessor:
        """Update the scaler using one training batch."""

        values = self._validate(train_features)

        if (
            self._is_fitted
            and values.shape[1] != self.n_features_in_
        ):
            raise ValueError(
                "Feature count differs from previous training batches."
            )

        self._scaler.partial_fit(values)
        self.n_features_in_ = values.shape[1]
        self._is_fitted = True

        return self

    def transform(
        self,
        features: np.ndarray,
    ) -> np.ndarray:
        """Transform features using the fitted training scaler."""

        if not self._is_fitted:
            raise RuntimeError(
                "Preprocessor must be fitted on training data first."
            )

        values = self._validate(features)

        if values.shape[1] != self.n_features_in_:
            raise ValueError(
                "Feature count differs from fitted training data."
            )

        transformed = self._scaler.transform(values)

        if not np.isfinite(transformed).all():
            raise ValueError(
                "Transformed features contain NaN or infinite values."
            )

        return transformed.astype(np.float32)

    def fit_transform(
        self,
        train_features: np.ndarray,
    ) -> np.ndarray:
        return self.fit(train_features).transform(train_features)

    @property
    def variance_(self) -> np.ndarray:
        if not self._is_fitted:
            raise RuntimeError("Preprocessor has not been fitted.")

        return self._scaler.var_.copy()

    @property
    def mean_(self) -> np.ndarray:
        if not self._is_fitted:
            raise RuntimeError("Preprocessor has not been fitted.")

        return self._scaler.mean_.copy()

    @property
    def scale_(self) -> np.ndarray:
        if not self._is_fitted:
            raise RuntimeError("Preprocessor has not been fitted.")

        return self._scaler.scale_.copy()

    @property
    def scaler_(self) -> StandardScaler:
        if not self._is_fitted:
            raise RuntimeError("Preprocessor has not been fitted.")

        return self._scaler

    @staticmethod
    def _validate(features: np.ndarray) -> np.ndarray:
        try:
            values = np.asarray(features, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "Features must contain numeric values."
            ) from exc

        if values.ndim != 2:
            raise ValueError(
                "Features must be a 2D array."
            )

        if values.shape[0] == 0 or values.shape[1] == 0:
            raise ValueError(
                "Features must have at least one row and one column."
            )

        if not np.isfinite(values).all():
            raise ValueError(
                "Features contain NaN or infinite values."
            )

        return values


# ============================================================
# Schema and Input Validation
# ============================================================

def _read_schema(
    input_path: Path,
) -> tuple[list[str], list[str]]:
    """Read column names and identify numeric model features."""

    if not input_path.exists():
        raise FileNotFoundError(
            f"Input file not found: {input_path}"
        )

    columns = pd.read_csv(
        input_path,
        nrows=0,
        compression="infer",
    ).columns.tolist()

    if len(columns) != len(set(columns)):
        raise ValueError(
            f"Duplicate column names found in {input_path}."
        )

    missing_metadata = (
        set(METADATA_COLUMNS) - set(columns)
    )

    if missing_metadata:
        raise ValueError(
            f"Missing metadata columns: {sorted(missing_metadata)}"
        )

    lower_columns = {
        column.strip().lower()
        for column in columns
    }

    forbidden = (
        lower_columns & FORBIDDEN_LABEL_COLUMNS
    )

    if forbidden:
        raise ValueError(
            "Label-related columns detected in model input: "
            f"{sorted(forbidden)}"
        )

    feature_columns = [
        column
        for column in columns
        if column not in METADATA_COLUMNS
    ]

    if TOTAL_EVENTS_COLUMN not in feature_columns:
        raise ValueError(
            f"Missing required feature: {TOTAL_EVENTS_COLUMN}"
        )

    if not feature_columns:
        raise ValueError(
            "No numeric feature columns were found."
        )

    return columns, feature_columns


def _parse_boolean_series(
    series: pd.Series,
) -> pd.Series:
    """Parse boolean metadata safely."""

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

    result = normalized.map(mapping)

    if result.isna().any():
        raise ValueError(
            f"Invalid boolean values in {series.name}."
        )

    return result.astype(bool)


def _validate_chunk(
    chunk: pd.DataFrame,
    feature_columns: list[str],
) -> tuple[np.ndarray, pd.Series, pd.Series, pd.DataFrame]:
    """
    Validate one input batch and return:

    - numeric feature matrix
    - observed-activity metadata
    - parsed calendar dates
    - canonical metadata frame (all Layer 1 metadata preserved unscaled)
    """

    if chunk.empty:
        raise ValueError("An empty input chunk was encountered.")

    missing_metadata = set(METADATA_COLUMNS) - set(chunk.columns)
    if missing_metadata:
        raise ValueError(
            f"Missing metadata columns: {sorted(missing_metadata)}"
        )

    user_ids = chunk[USER_COLUMN].astype("string")

    if user_ids.isna().any():
        raise ValueError("Missing user IDs detected.")

    if user_ids.str.strip().eq("").any():
        raise ValueError("Empty user IDs detected.")

    dates = pd.to_datetime(
        chunk[DATE_COLUMN],
        errors="coerce",
    ).dt.normalize()

    if dates.isna().any():
        raise ValueError("Invalid dates detected.")

    active_flags = _parse_boolean_series(
        chunk[OBSERVED_COLUMN]
    )

    numeric_frame = chunk[feature_columns].apply(
        pd.to_numeric,
        errors="coerce",
    )

    invalid_columns = numeric_frame.columns[
        numeric_frame.isna().any()
    ].tolist()

    if invalid_columns:
        raise ValueError(
            "Missing or non-numeric feature values detected: "
            f"{invalid_columns}"
        )

    values = numeric_frame.to_numpy(
        dtype=np.float64,
        copy=False,
    )

    if not np.isfinite(values).all():
        raise ValueError(
            "Infinite feature values detected."
        )

    event_counts = numeric_frame[
        TOTAL_EVENTS_COLUMN
    ].to_numpy(dtype=np.float64)

    if (event_counts < 0).any():
        raise ValueError(
            "Negative total event counts detected."
        )

    expected_activity = event_counts > 0

    if not np.array_equal(
        active_flags.to_numpy(dtype=bool),
        expected_activity,
    ):
        raise ValueError(
            "has_observed_events is inconsistent "
            "with total_event_count."
        )

    metadata = pd.DataFrame(
        {
            USER_COLUMN: user_ids.astype(str).to_numpy(),
            DATE_COLUMN: dates.dt.strftime("%Y-%m-%d").to_numpy(),
        }
    )
    for column in BINARY_METADATA_COLUMNS:
        metadata[column] = _parse_boolean_series(
            chunk[column]
        ).to_numpy(dtype=bool)

    prior = pd.to_numeric(
        chunk[PRIOR_ACTIVE_DAYS_COLUMN],
        errors="coerce",
    )
    if (
        prior.isna().any()
        or (prior < 0).any()
        or not np.equal(prior.to_numpy(), np.floor(prior.to_numpy())).all()
    ):
        raise ValueError("Invalid prior_active_days values detected.")
    prior_values = prior.to_numpy(dtype=np.int64)
    metadata[PRIOR_ACTIVE_DAYS_COLUMN] = prior_values

    if not np.array_equal(
        metadata["has_prior_active_history"].to_numpy(dtype=bool),
        prior_values > 0,
    ):
        raise ValueError(
            "has_prior_active_history is inconsistent with prior_active_days."
        )
    if not np.array_equal(
        metadata["has_sufficient_personal_history"].to_numpy(dtype=bool),
        prior_values >= MIN_PERSONAL_HISTORY_DAYS,
    ):
        raise ValueError(
            "has_sufficient_personal_history is inconsistent with "
            "prior_active_days."
        )
    for source in SOURCE_ORDER:
        activity_column = f"has_{source}_events"
        count_column = f"{source}_event_count"
        expected_source_activity = (
            numeric_frame[count_column].to_numpy(dtype=np.float64) > 0
        )
        if not np.array_equal(
            metadata[activity_column].to_numpy(dtype=bool),
            expected_source_activity,
        ):
            raise ValueError(
                f"{activity_column} is inconsistent with {count_column}."
            )

    metadata = metadata.loc[:, METADATA_COLUMNS]
    return values, active_flags, dates, metadata


# ============================================================
# Output Protection
# ============================================================

def _prepare_output_paths(*, overwrite: bool = False) -> dict[str, Path]:
    """Prepare temporary paths and prevent unauthorized overwriting."""

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    final_paths = [
        *OUTPUT_FILES.values(),
        SCALER_PATH,
        REPORT_PATH,
    ]

    temporary_paths = {
        split_name: Path(f"{path}.tmp")
        for split_name, path in OUTPUT_FILES.items()
    }

    temporary_scaler = Path(
        f"{SCALER_PATH}.tmp"
    )

    temporary_report = Path(
        f"{REPORT_PATH}.tmp"
    )

    all_temporary_paths = [
        *temporary_paths.values(),
        temporary_scaler,
        temporary_report,
    ]

    existing_temporaries = [
        path for path in all_temporary_paths if path.exists()
    ]
    if existing_temporaries:
        existing_list = "\n".join(
            f" - {path}" for path in existing_temporaries
        )
        raise FileExistsError(
            "Preprocessing staging outputs already exist; inspect them first:\n"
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
            "Preprocessing outputs already exist. "
            "No files were overwritten.\n"
            f"{existing_list}\n"
            "Pass overwrite=True only after validation has confirmed "
            "replacement is intended."
        )

    temporary_paths["scaler"] = temporary_scaler
    temporary_paths["report"] = temporary_report

    return temporary_paths


# ============================================================
# Training-Only Scaler Fitting
# ============================================================

def _fit_scaler_on_train(
    feature_columns: list[str],
) -> tuple[FeaturePreprocessor, int]:
    """
    Fit StandardScaler using Train only.

    partial_fit allows the training file to be processed
    without loading all rows into memory.
    """

    print("\nFitting scaler on TRAIN only...")

    preprocessor = FeaturePreprocessor()
    train_rows = 0

    reader = pd.read_csv(
        INPUT_FILES["train"],
        compression="infer",
        chunksize=CHUNK_SIZE,
        dtype={USER_COLUMN: "string"},
    )

    for chunk_number, chunk in enumerate(
        reader,
        start=1,
    ):
        values, _, _, _ = _validate_chunk(
            chunk,
            feature_columns,
        )

        preprocessor.partial_fit(values)

        train_rows += len(chunk)

        if chunk_number % 5 == 0:
            print(
                f"Training chunks: {chunk_number} | "
                f"Rows: {train_rows:,}"
            )

    expected_rows = EXPECTED_SPLIT_PROFILE[
        "train"
    ]["rows"]

    if train_rows != expected_rows:
        raise ValueError(
            f"Unexpected Train row count: "
            f"{train_rows:,}; expected {expected_rows:,}."
        )

    print(
        f"Scaler fitted using {train_rows:,} Train rows."
    )

    return preprocessor, train_rows


# ============================================================
# Transform Split Files
# ============================================================

def _transform_split(
    split_name: str,
    feature_columns: list[str],
    kept_indices: np.ndarray,
    kept_features: list[str],
    preprocessor: FeaturePreprocessor,
    temporary_output: Path,
) -> dict:
    """
    Transform one split using the already fitted scaler.

    Metadata is preserved but excluded from model features.
    """

    input_path = INPUT_FILES[split_name]

    print(
        f"\nTransforming {split_name.upper()}..."
    )

    total_rows = 0
    active_rows = 0
    users: set[str] = set()

    minimum_date = None
    maximum_date = None

    reader = pd.read_csv(
        input_path,
        compression="infer",
        chunksize=CHUNK_SIZE,
        dtype={USER_COLUMN: "string"},
    )

    headers_written = False

    with gzip.open(
        temporary_output,
        mode="wt",
        encoding="utf-8",
        newline="",
    ) as output_handle:

        for chunk_number, chunk in enumerate(
            reader,
            start=1,
        ):
            values, active_flags, dates, metadata = _validate_chunk(
                chunk,
                feature_columns,
            )

            # Apply the scaler fitted on Train.
            transformed = preprocessor.transform(values)

            # Remove features that were constant in Train.
            transformed = transformed[:, kept_indices]

            if not np.isfinite(transformed).all():
                raise ValueError(
                    f"Invalid scaled values in {split_name}."
                )

            scaled_frame = pd.DataFrame(
                transformed,
                columns=kept_features,
            )

            output_frame = pd.concat(
                [metadata, scaled_frame],
                axis=1,
            )

            output_frame.to_csv(
                output_handle,
                index=False,
                header=not headers_written,
            )

            headers_written = True

            total_rows += len(chunk)
            active_rows += int(active_flags.sum())

            users.update(
                chunk[USER_COLUMN].unique().tolist()
            )

            chunk_min = dates.min()
            chunk_max = dates.max()

            if minimum_date is None or chunk_min < minimum_date:
                minimum_date = chunk_min

            if maximum_date is None or chunk_max > maximum_date:
                maximum_date = chunk_max

            if chunk_number % 5 == 0:
                print(
                    f"{split_name.upper()} chunks: "
                    f"{chunk_number} | "
                    f"Rows: {total_rows:,}"
                )

    expected = EXPECTED_SPLIT_PROFILE[split_name]

    if total_rows != expected["rows"]:
        raise ValueError(
            f"{split_name}: expected {expected['rows']:,} rows, "
            f"found {total_rows:,}."
        )

    if len(users) != expected["users"]:
        raise ValueError(
            f"{split_name}: unexpected unique user count."
        )

    if active_rows != expected["active_rows"]:
        raise ValueError(
            f"{split_name}: unexpected active row count."
        )

    if minimum_date.strftime("%Y-%m-%d") != expected["start"]:
        raise ValueError(
            f"{split_name}: unexpected start date."
        )

    if maximum_date.strftime("%Y-%m-%d") != expected["end"]:
        raise ValueError(
            f"{split_name}: unexpected end date."
        )

    result = {
        "rows": total_rows,
        "unique_users": len(users),
        "active_rows": active_rows,
        "zero_activity_rows": total_rows - active_rows,
        "start_date": minimum_date.strftime("%Y-%m-%d"),
        "end_date": maximum_date.strftime("%Y-%m-%d"),
        "output_file": str(OUTPUT_FILES[split_name]),
    }

    print(
        f"{split_name.upper()} transformed: "
        f"{total_rows:,} rows."
    )

    return result


# ============================================================
# Main Pipeline
# ============================================================

def run_preprocessing(*, overwrite: bool = False) -> dict:
    """
    Run the complete preprocessing pipeline.

    1. Validate input schemas.
    2. Fit StandardScaler on Train only.
    3. Detect constant features using Train only.
    4. Transform Train, Validation, and Test.
    5. Save scaler and audit report.
    """

    print("=" * 65)
    print("PREPROCESSING PIPELINE")
    print("=" * 65)

    # --------------------------------------------------------
    # 1. Validate input files and schemas
    # --------------------------------------------------------

    reference_columns, feature_columns = _read_schema(
        INPUT_FILES["train"]
    )

    for split_name, input_path in INPUT_FILES.items():
        columns, _ = _read_schema(input_path)

        if columns != reference_columns:
            raise ValueError(
                f"Column schema mismatch in {split_name}."
            )

    print(
        f"\nNumeric candidate features: {len(feature_columns)}"
    )

    print(
        f"Metadata columns excluded from scaling: "
        f"{METADATA_COLUMNS}"
    )

    # --------------------------------------------------------
    # 2. Protect existing outputs
    # --------------------------------------------------------

    temporary_paths = _prepare_output_paths(overwrite=overwrite)

    temporary_outputs = {
        split_name: temporary_paths[split_name]
        for split_name in OUTPUT_FILES
    }

    try:
        # ----------------------------------------------------
        # 3. Fit scaler on Train only
        # ----------------------------------------------------

        preprocessor, train_fit_rows = _fit_scaler_on_train(
            feature_columns
        )

        # ----------------------------------------------------
        # 4. Identify constant features from Train only
        # ----------------------------------------------------

        variances = preprocessor.variance_

        constant_indices = np.flatnonzero(
            variances == 0.0
        )

        kept_indices = np.flatnonzero(
            variances > 0.0
        )

        dropped_features = [
            feature_columns[index]
            for index in constant_indices
        ]

        kept_features = [
            feature_columns[index]
            for index in kept_indices
        ]

        if not kept_features:
            raise ValueError(
                "All features are constant in Train."
            )

        print("\nFeature variance analysis:")
        print(
            f"Candidate features: {len(feature_columns)}"
        )
        print(
            f"Constant features removed: {len(dropped_features)}"
        )
        print(
            f"Features retained: {len(kept_features)}"
        )

        if dropped_features:
            print(
                "\nRemoved constant features:"
            )

            for feature in dropped_features:
                print(f" - {feature}")

        # ----------------------------------------------------
        # 5. Transform all splits using the same scaler
        # ----------------------------------------------------

        split_statistics = {}

        for split_name in INPUT_FILES:

            split_statistics[split_name] = _transform_split(
                split_name=split_name,
                feature_columns=feature_columns,
                kept_indices=kept_indices,
                kept_features=kept_features,
                preprocessor=preprocessor,
                temporary_output=temporary_outputs[split_name],
            )

        # ----------------------------------------------------
        # 6. Save fitted scaler
        # ----------------------------------------------------

        joblib.dump(
            preprocessor.scaler_,
            temporary_paths["scaler"],
        )

        # ----------------------------------------------------
        # 7. Build preprocessing report
        # ----------------------------------------------------

        scaler_parameters = {}

        for index, feature in enumerate(feature_columns):
            scaler_parameters[feature] = {
                "mean": float(preprocessor.mean_[index]),
                "variance": float(preprocessor.variance_[index]),
                "scale": float(preprocessor.scale_[index]),
            }

        report = {
            "project": "InsiderThreatDetection",
            "dataset": "CERT r5.2",

            "method": "StandardScaler",

            "fit_split": "train",
            "fit_rows": train_fit_rows,

            "metadata_columns_not_scaled": METADATA_COLUMNS,

            "numeric_candidate_feature_count": len(
                feature_columns
            ),

            "retained_feature_count": len(
                kept_features
            ),

            "dropped_constant_features": dropped_features,

            "retained_features": kept_features,

            "scaler_parameters": scaler_parameters,

            "split_statistics": split_statistics,

            "labels_used": False,

            "answers_directory_accessed": False,

            "validation_passed": True,

            "test_set_status": (
                "Transformed using the scaler fitted on Train only. "
                "Not used for fitting or feature selection."
            ),

            "output_files": {
                **{
                    split_name: str(path)
                    for split_name, path in OUTPUT_FILES.items()
                },
                "scaler": str(SCALER_PATH),
            },
        }

        with temporary_paths["report"].open(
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
        # 8. Commit validated outputs
        # ----------------------------------------------------

        for split_name in OUTPUT_FILES:
            temporary_outputs[split_name].replace(
                OUTPUT_FILES[split_name]
            )

        temporary_paths["scaler"].replace(
            SCALER_PATH
        )

        temporary_paths["report"].replace(
            REPORT_PATH
        )

        # ----------------------------------------------------
        # 9. Print final summary
        # ----------------------------------------------------

        print("\n" + "=" * 65)
        print("PREPROCESSING COMPLETED")
        print("=" * 65)

        print(
            f"Training rows used for scaler fitting: "
            f"{train_fit_rows:,}"
        )

        print(
            f"Candidate features: {len(feature_columns)}"
        )

        print(
            f"Removed constant features: {len(dropped_features)}"
        )

        print(
            f"Final model features: {len(kept_features)}"
        )

        for split_name, stats in split_statistics.items():

            print(f"\n{split_name.upper()}")

            print(
                f"Rows: {stats['rows']:,}"
            )

            print(
                f"Users: {stats['unique_users']:,}"
            )

            print(
                f"Active rows: {stats['active_rows']:,}"
            )

            print(
                f"Zero-activity rows: "
                f"{stats['zero_activity_rows']:,}"
            )

        print("\nOutput files:")

        for path in OUTPUT_FILES.values():
            print(f" - {path}")

        print(f" - {SCALER_PATH}")
        print(f" - {REPORT_PATH}")

        print("\nPREPROCESSING VALIDATION: PASSED")

        return report

    except Exception:
        # Remove incomplete temporary outputs.
        for path in temporary_paths.values():
            path.unlink(missing_ok=True)

        raise


# ============================================================
# Entry Point
# ============================================================

def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="Fit Train-only scaler and transform Layer 1 splits."
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace canonical outputs only after validation passes.",
    )
    args = parser.parse_args()
    run_preprocessing(overwrite=args.overwrite)


if __name__ == "__main__":
    main()
