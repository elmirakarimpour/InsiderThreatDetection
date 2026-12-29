
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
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
# Layer 2 input preprocessing (explicit log1p + Train-only scaler)
# ============================================================

LAYER2_TRANSFORM_IMPLEMENTATION_VERSION = (
    "layer2_input_preprocessing_log1p_train_scaler_v1"
)
LAYER2_INPUT_DATASET_VERSION = "cert_r52_daily_115_log1p_v2"
LAYER2_CONTRACT_PATH = Path("configs/experiment_contract.yaml")

CONTEXT_FEATURES = (
    "is_weekend",
    "day_of_week_sin",
    "day_of_week_cos",
)

# Explicit name-by-name list. Never derive this list by substring matching.
LOG1P_FEATURES = (
    "total_event_count",
    "active_hours_count",
    "weekend_event_count",
    "active_source_count",
    "logon_event_count",
    "logon_active_hours_count",
    "logon_weekend_event_count",
    "logon_unique_pc_count",
    "logon_new_pc_count",
    "logon_count",
    "logoff_count",
    "device_event_count",
    "device_active_hours_count",
    "device_weekend_event_count",
    "device_unique_pc_count",
    "device_new_pc_count",
    "device_connect_count",
    "device_disconnect_count",
    "device_file_tree_nonempty_count",
    "device_file_tree_entry_count",
    "device_file_tree_max_entries",
    "device_file_tree_max_depth",
    "device_unique_drive_count",
    "file_event_count",
    "file_active_hours_count",
    "file_weekend_event_count",
    "file_unique_pc_count",
    "file_new_pc_count",
    "file_open_count",
    "file_write_count",
    "file_to_removable_count",
    "file_from_removable_count",
    "file_removable_activity_count",
    "file_unique_file_count",
    "file_unique_extension_count",
    "file_document_count",
    "file_pdf_count",
    "file_image_count",
    "file_text_count",
    "file_archive_count",
    "file_executable_count",
    "file_new_extension_count",
    "file_new_category_count",
    "email_event_count",
    "email_active_hours_count",
    "email_weekend_event_count",
    "email_unique_pc_count",
    "email_new_pc_count",
    "email_send_count",
    "email_receive_count",
    "email_to_recipient_count",
    "email_cc_recipient_count",
    "email_bcc_recipient_count",
    "email_unique_recipient_count",
    "email_unique_sender_count",
    "emails_with_attachments_count",
    "total_attachment_count",
    "multi_recipient_email_count",
    "email_new_recipient_count",
    "http_event_count",
    "http_active_hours_count",
    "http_weekend_event_count",
    "http_unique_pc_count",
    "http_new_pc_count",
    "http_unique_host_count",
    "http_new_host_count",
)

ALREADY_LOG_TRANSFORMED_FEATURES = (
    "email_sent_size_total_log1p",
    "email_sent_size_mean_log1p",
    "email_received_size_total_log1p",
    "email_received_size_mean_log1p",
)

DAY_MASK_CODES = {
    "invalid_or_unavailable_position": 0,
    "observed_zero_activity_day": 1,
    "observed_active_day": 2,
}

LAYER2_SOURCE_FILES = {
    "daily_features": Path("data/interim/cert_r52_daily_user_features.csv.gz"),
    "panel": Path("data/interim/cert_r52_daily_user_panel.csv.gz"),
}

LAYER2_OUTPUT_FILES = {
    "daily_features": Path("data/interim/cert_r52_daily_user_features_v2.csv.gz"),
    "panel": Path("data/interim/cert_r52_daily_user_panel_v2.csv.gz"),
    "train_panel": Path("data/interim/cert_r52_train_panel_v2.csv.gz"),
    "validation_panel": Path("data/interim/cert_r52_validation_panel_v2.csv.gz"),
    "test_panel": Path("data/interim/cert_r52_test_panel_v2.csv.gz"),
    "train_scaled": Path("data/interim/cert_r52_train_scaled_v2.csv.gz"),
    "validation_scaled": Path("data/interim/cert_r52_validation_scaled_v2.csv.gz"),
    "test_scaled": Path("data/interim/cert_r52_test_scaled_v2.csv.gz"),
    "scaler": Path("data/interim/cert_r52_standard_scaler_v2.joblib"),
    "preprocessing_report": Path("data/interim/phase2_preprocessing_report_v2.json"),
}


def load_layer2_contract(
    contract_path: str | Path = LAYER2_CONTRACT_PATH,
) -> dict:
    path = Path(contract_path)
    if not path.is_file():
        raise FileNotFoundError(f"Experiment contract not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        contract = yaml.safe_load(handle)
    if not isinstance(contract, dict) or "layer2" not in contract:
        raise ValueError("Experiment contract does not contain a layer2 section.")
    return contract


def layer1_retained_features_from_contract(
    contract_path: str | Path = LAYER2_CONTRACT_PATH,
) -> list[str]:
    contract = load_layer2_contract(contract_path)
    features = list(
        contract["layer1_representation"]["retained_feature_columns"]
    )
    if len(features) != 115 or len(set(features)) != 115:
        raise ValueError(
            "Canonical Layer 1 contract must contain exactly 115 unique features."
        )
    return features


def compute_layer2_schema_hash(
    retained_features: list[str] | tuple[str, ...],
    log1p_features: list[str] | tuple[str, ...] = LOG1P_FEATURES,
    *,
    implementation_version: str = LAYER2_TRANSFORM_IMPLEMENTATION_VERSION,
    dataset_version: str = LAYER2_INPUT_DATASET_VERSION,
) -> str:
    payload = {
        "dataset_version": dataset_version,
        "implementation_version": implementation_version,
        "feature_columns": list(retained_features),
        "log1p_features": list(log1p_features),
        "already_log_transformed_features_excluded": list(
            ALREADY_LOG_TRANSFORMED_FEATURES
        ),
        "transform_order": [
            "validate_explicit_log1p_list",
            "apply_log1p_to_explicit_listed_columns_only",
            "fit_standard_scaler_on_train_only",
            "apply_frozen_train_scaler_unchanged",
        ],
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def validate_explicit_log1p_features(
    feature_columns: list[str] | tuple[str, ...],
    log1p_features: list[str] | tuple[str, ...] = LOG1P_FEATURES,
    *,
    already_log_transformed: list[str] | tuple[str, ...] = (
        ALREADY_LOG_TRANSFORMED_FEATURES
    ),
) -> None:
    """Validate the explicit log1p list against the canonical feature schema."""
    if len(log1p_features) != len(set(log1p_features)):
        raise ValueError("Log1p feature list contains duplicates.")
    if not log1p_features:
        raise ValueError("Log1p feature list must not be empty.")

    schema = set(feature_columns)
    missing = [name for name in log1p_features if name not in schema]
    if missing:
        raise ValueError(
            f"Log1p features are absent from the canonical schema: {missing}"
        )

    already = set(already_log_transformed)
    overlap = [name for name in log1p_features if name in already]
    if overlap:
        raise ValueError(
            "Already log-transformed features must never be transformed again: "
            f"{overlap}"
        )

    forbidden_suffixes = (
        "_log1p",
        "_deviation",
        "_share",
        "_sin",
        "_cos",
        "_ratio",
    )
    forbidden_names = set(CONTEXT_FEATURES) | {
        "event_hour_concentration",
        "source_activity_entropy",
        "http_host_entropy",
        "http_top_host_share",
    }
    for name in log1p_features:
        lowered = name.lower()
        if name in forbidden_names or lowered.endswith(forbidden_suffixes):
            raise ValueError(
                "Log1p list must contain raw network-count features only; "
                f"ineligible feature: {name}"
            )


def _reject_label_columns(columns: list[str]) -> None:
    forbidden = {
        column.strip().lower()
        for column in columns
    } & FORBIDDEN_LABEL_COLUMNS
    if forbidden:
        raise ValueError(
            f"Label-related columns detected in model input: {sorted(forbidden)}"
        )


def _validate_panel_header(
    header: list[str],
    *,
    expected_retained_features: list[str],
    log1p_features: list[str] | tuple[str, ...] = LOG1P_FEATURES,
) -> list[str]:
    if len(header) != len(set(header)):
        raise ValueError("Duplicate column names found in panel input.")
    _reject_label_columns(header)
    missing_metadata = set(METADATA_COLUMNS) - set(header)
    if missing_metadata:
        raise ValueError(f"Missing metadata columns: {sorted(missing_metadata)}")
    feature_columns = [column for column in header if column not in METADATA_COLUMNS]
    missing_retained = [
        column for column in expected_retained_features
        if column not in feature_columns
    ]
    if missing_retained:
        raise ValueError(
            "Canonical manifest disagrees with empirical schema; missing retained "
            f"features: {missing_retained}"
        )
    extras = [
        column for column in feature_columns
        if column not in expected_retained_features
    ]
    if extras not in ([], ["file_other_count"]):
        raise ValueError(
            f"Unexpected non-retained feature columns: {extras}"
        )
    validate_explicit_log1p_features(
        expected_retained_features,
        log1p_features,
    )
    missing_log = [
        name for name in log1p_features if name not in header
    ]
    if missing_log:
        raise ValueError(f"Missing log1p columns in input: {missing_log}")
    return feature_columns


def _check_no_double_log_transform(
    frame: pd.DataFrame,
    log1p_features: list[str] | tuple[str, ...],
) -> None:
    previous = frame.attrs.get("log1p_applied_features")
    if previous:
        overlap = set(previous) & set(log1p_features)
        if overlap:
            raise ValueError(
                "Double log1p transform detected from prior transform evidence: "
                f"{sorted(overlap)}"
            )
    if frame.attrs.get("log1p_transform_version"):
        raise ValueError(
            "Input frame already carries a log1p transform version; "
            "double log transform is refused."
        )
    already = set(ALREADY_LOG_TRANSFORMED_FEATURES)
    for name in log1p_features:
        if name in already or name.strip().lower().endswith("_log1p"):
            raise ValueError(
                f"Column {name!r} is already log-transformed; refusing double transform."
            )


def apply_log1p_transform(
    frame: pd.DataFrame,
    log1p_features: list[str] | tuple[str, ...] = LOG1P_FEATURES,
    *,
    canonical_feature_columns: list[str] | tuple[str, ...] | None = None,
    already_log_transformed: list[str] | tuple[str, ...] = (
        ALREADY_LOG_TRANSFORMED_FEATURES
    ),
) -> pd.DataFrame:
    """Apply log1p only to explicitly listed nonnegative finite columns."""
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("frame must be a pandas DataFrame.")
    if len(frame.columns) != len(set(frame.columns)):
        raise ValueError("Input frame contains duplicate column names.")

    if canonical_feature_columns is None:
        canonical_feature_columns = [
            column for column in frame.columns
            if column not in METADATA_COLUMNS
        ]
    validate_explicit_log1p_features(
        canonical_feature_columns,
        log1p_features,
        already_log_transformed=already_log_transformed,
    )
    missing_in_frame = [
        name for name in log1p_features if name not in frame.columns
    ]
    if missing_in_frame:
        raise ValueError(
            f"Log1p columns are absent from frame: {missing_in_frame}"
        )
    _check_no_double_log_transform(frame, log1p_features)

    numeric_values: dict[str, np.ndarray] = {}
    for name in log1p_features:
        numeric = pd.to_numeric(frame[name], errors="coerce")
        values = numeric.to_numpy(dtype=np.float64)
        if not np.isfinite(values).all():
            raise ValueError(
                f"Log1p feature {name!r} contains non-finite or non-numeric values."
            )
        if (values < 0).any():
            raise ValueError(
                f"Log1p feature {name!r} contains negative values."
            )
        numeric_values[name] = values

    result = frame.copy(deep=True)
    for name, values in numeric_values.items():
        result[name] = np.log1p(values)

    result.attrs = dict(frame.attrs)
    result.attrs["log1p_applied_features"] = tuple(log1p_features)
    result.attrs["log1p_transform_version"] = (
        LAYER2_TRANSFORM_IMPLEMENTATION_VERSION
    )
    return result


# Convenient public alias.
apply_log1p = apply_log1p_transform


def _atomic_partial_paths(final_paths: list[Path], *, overwrite: bool = False) -> dict[Path, Path]:
    partials: dict[Path, Path] = {}
    existing_finals = []
    for final_path in final_paths:
        partial = final_path.with_name(final_path.name + ".partial")
        if partial.exists():
            raise FileExistsError(
                f"Staging output already exists: {partial}. Inspect it first."
            )
        if final_path.exists() and not overwrite:
            existing_finals.append(final_path)
        final_path.parent.mkdir(parents=True, exist_ok=True)
        partials[final_path] = partial
    if existing_finals and not overwrite:
        formatted = "\n".join(f" - {path}" for path in existing_finals)
        raise FileExistsError(
            "Versioned preprocessing outputs already exist; refusing to overwrite:\n"
            f"{formatted}"
        )
    return partials


def _commit_partials(partials: dict[Path, Path]) -> None:
    for final_path, partial in partials.items():
        partial.replace(final_path)


def _cleanup_partials(partials: dict[Path, Path]) -> None:
    for partial in partials.values():
        partial.unlink(missing_ok=True)


def _log1p_file_to_output(
    input_path: Path,
    partial_path: Path,
    *,
    expected_retained_features: list[str],
    log1p_features: tuple[str, ...] | list[str],
) -> dict:
    header = pd.read_csv(input_path, nrows=0, compression="infer").columns.tolist()
    _validate_panel_header(
        header,
        expected_retained_features=expected_retained_features,
        log1p_features=log1p_features,
    )
    feature_columns = [c for c in header if c not in METADATA_COLUMNS]
    rows = 0
    active_rows = 0
    first_written = False
    with gzip.open(
        partial_path,
        mode="wt",
        encoding="utf-8",
        newline="",
        compresslevel=1,
    ) as output:
        reader = pd.read_csv(
            input_path,
            compression="infer",
            chunksize=CHUNK_SIZE,
            dtype={USER_COLUMN: "string"},
        )
        for chunk in reader:
            transformed = apply_log1p_transform(
                chunk,
                log1p_features,
                canonical_feature_columns=feature_columns,
            )
            transformed.to_csv(
                output,
                index=False,
                header=not first_written,
                float_format="%.15g",
            )
            first_written = True
            rows += len(chunk)
            active_rows += int(
                _parse_boolean_series(chunk[OBSERVED_COLUMN]).sum()
            )
    return {
        "input_file": str(input_path),
        "output_file": str(LAYER2_OUTPUT_FILES["daily_features"]),
        "rows": rows,
        "active_rows": active_rows,
        "zero_activity_rows": rows - active_rows,
    }


def _transform_panel_and_split_files(
    *,
    expected_retained_features: list[str],
    log1p_features: tuple[str, ...] | list[str],
    partial_paths: dict[Path, Path],
) -> tuple[dict, dict[str, dict]]:
    input_path = LAYER2_SOURCE_FILES["panel"]
    header = pd.read_csv(input_path, nrows=0, compression="infer").columns.tolist()
    _validate_panel_header(
        header,
        expected_retained_features=expected_retained_features,
        log1p_features=log1p_features,
    )
    feature_columns = [c for c in header if c not in METADATA_COLUMNS]

    split_key_by_name = {
        "train": ("train_panel", "2010-01-02", "2010-11-07"),
        "validation": ("validation_panel", "2010-11-08", "2011-02-18"),
        "test": ("test_panel", "2011-02-19", "2011-06-02"),
    }
    split_states = {
        name: {
            "rows": 0,
            "active_rows": 0,
            "users": set(),
            "min_date": None,
            "max_date": None,
            "header_written": False,
        }
        for name in split_key_by_name
    }
    full_rows = 0
    full_min_date = None
    full_max_date = None
    previous_date = None

    full_output = gzip.open(
        partial_paths[LAYER2_OUTPUT_FILES["panel"]],
        mode="wt",
        encoding="utf-8",
        newline="",
        compresslevel=1,
    )
    split_outputs = {
        name: gzip.open(
            partial_paths[LAYER2_OUTPUT_FILES[key]],
            mode="wt",
            encoding="utf-8",
            newline="",
            compresslevel=1,
        )
        for name, (key, _, _) in split_key_by_name.items()
    }
    try:
        full_header_written = False
        reader = pd.read_csv(
            input_path,
            compression="infer",
            chunksize=CHUNK_SIZE,
            dtype={USER_COLUMN: "string"},
        )
        for chunk in reader:
            dates = pd.to_datetime(chunk[DATE_COLUMN], errors="coerce").dt.normalize()
            if dates.isna().any():
                raise ValueError("Invalid dates detected in canonical panel.")
            if previous_date is not None and dates.iloc[0] < previous_date:
                raise ValueError("Canonical panel is not globally sorted by date.")
            previous_date = dates.iloc[-1]

            transformed = apply_log1p_transform(
                chunk,
                log1p_features,
                canonical_feature_columns=feature_columns,
            )
            transformed.to_csv(
                full_output,
                index=False,
                header=not full_header_written,
                float_format="%.15g",
            )
            full_header_written = True
            full_rows += len(transformed)
            chunk_min = dates.min()
            chunk_max = dates.max()
            if full_min_date is None or chunk_min < full_min_date:
                full_min_date = chunk_min
            if full_max_date is None or chunk_max > full_max_date:
                full_max_date = chunk_max

            active_flags = _parse_boolean_series(chunk[OBSERVED_COLUMN]).to_numpy()
            for name, (key, start_str, end_str) in split_key_by_name.items():
                start = pd.Timestamp(start_str)
                end = pd.Timestamp(end_str)
                mask = dates.between(start, end).to_numpy()
                if not mask.any():
                    continue
                sub = transformed.loc[mask]
                sub_dates = dates.loc[mask]
                state = split_states[name]
                sub.to_csv(
                    split_outputs[name],
                    index=False,
                    header=not state["header_written"],
                    float_format="%.15g",
                )
                state["header_written"] = True
                state["rows"] += len(sub)
                state["active_rows"] += int(active_flags[mask].sum())
                state["users"].update(chunk.loc[mask, USER_COLUMN].astype(str).tolist())
                sub_min = sub_dates.min()
                sub_max = sub_dates.max()
                if state["min_date"] is None or sub_min < state["min_date"]:
                    state["min_date"] = sub_min
                if state["max_date"] is None or sub_max > state["max_date"]:
                    state["max_date"] = sub_max

            assigned_mask = np.zeros(len(chunk), dtype=bool)
            for _, start_str, end_str in split_key_by_name.values():
                assigned_mask |= dates.between(
                    pd.Timestamp(start_str), pd.Timestamp(end_str)
                ).to_numpy()
            if not assigned_mask.all():
                raise ValueError("Panel rows fall outside frozen split boundaries.")
    finally:
        full_output.close()
        for handle in split_outputs.values():
            handle.close()

    expected_total_rows = sum(
        EXPECTED_SPLIT_PROFILE[name]["rows"] for name in split_key_by_name
    )
    if full_rows != expected_total_rows:
        raise ValueError(
            f"Panel row count {full_rows} does not match expected {expected_total_rows}."
        )
    if full_min_date.strftime("%Y-%m-%d") != "2010-01-02":
        raise ValueError("Unexpected panel start date.")
    if full_max_date.strftime("%Y-%m-%d") != "2011-06-02":
        raise ValueError("Unexpected panel end date.")

    split_stats: dict[str, dict] = {}
    for name, (_key, _start, _end) in split_key_by_name.items():
        state = split_states[name]
        expected = EXPECTED_SPLIT_PROFILE[name]
        if state["rows"] != expected["rows"]:
            raise ValueError(
                f"{name}: expected {expected['rows']:,} rows, found {state['rows']:,}."
            )
        if len(state["users"]) != expected["users"]:
            raise ValueError(f"{name}: unexpected unique user count.")
        if state["active_rows"] != expected["active_rows"]:
            raise ValueError(f"{name}: unexpected active row count.")
        if state["min_date"].strftime("%Y-%m-%d") != expected["start"]:
            raise ValueError(f"{name}: unexpected start date.")
        if state["max_date"].strftime("%Y-%m-%d") != expected["end"]:
            raise ValueError(f"{name}: unexpected end date.")
        split_stats[name] = {
            "rows": state["rows"],
            "unique_users": len(state["users"]),
            "active_rows": state["active_rows"],
            "zero_activity_rows": state["rows"] - state["active_rows"],
            "start_date": state["min_date"].strftime("%Y-%m-%d"),
            "end_date": state["max_date"].strftime("%Y-%m-%d"),
            "output_file": str(LAYER2_OUTPUT_FILES[f"{name}_panel"]),
        }
    full_stats = {
        "rows": full_rows,
        "start_date": full_min_date.strftime("%Y-%m-%d"),
        "end_date": full_max_date.strftime("%Y-%m-%d"),
        "output_file": str(LAYER2_OUTPUT_FILES["panel"]),
    }
    return full_stats, split_stats


def _fit_scaler_on_v2_train_and_transform(
    *,
    expected_retained_features: list[str],
    partial_paths: dict[Path, Path],
) -> tuple[dict, dict]:
    split_panel_paths = {
        "train": LAYER2_OUTPUT_FILES["train_panel"],
        "validation": LAYER2_OUTPUT_FILES["validation_panel"],
        "test": LAYER2_OUTPUT_FILES["test_panel"],
    }
    # The train panel is read from its committed v2 path because the earlier
    # stage committed all panels after validation.
    reference_columns, feature_columns = _read_schema(split_panel_paths["train"])
    for split_name, path in split_panel_paths.items():
        columns, _ = _read_schema(path)
        if columns != reference_columns:
            raise ValueError(f"Column schema mismatch in {split_name} panel.")

    if set(expected_retained_features) - set(feature_columns):
        raise ValueError("Canonical retained feature list disagrees with panel schema.")
    extras = [c for c in feature_columns if c not in expected_retained_features]
    if extras != ["file_other_count"]:
        raise ValueError(
            f"Unexpected candidate features beyond canonical retained list: {extras}"
        )

    preprocessor = FeaturePreprocessor()
    train_rows = 0
    reader = pd.read_csv(
        split_panel_paths["train"],
        compression="infer",
        chunksize=CHUNK_SIZE,
        dtype={USER_COLUMN: "string"},
    )
    for chunk in reader:
        values, _, _, _ = _validate_chunk(chunk, feature_columns)
        preprocessor.partial_fit(values)
        train_rows += len(chunk)
    if train_rows != EXPECTED_SPLIT_PROFILE["train"]["rows"]:
        raise ValueError(
            f"Unexpected Train row count for scaler fit: {train_rows}."
        )

    variances = preprocessor.variance_
    constant_indices = np.flatnonzero(variances == 0.0)
    kept_indices = np.flatnonzero(variances > 0.0)
    dropped_features = [feature_columns[i] for i in constant_indices]
    kept_features = [feature_columns[i] for i in kept_indices]
    if dropped_features != ["file_other_count"]:
        raise ValueError(
            f"Unexpected dropped constant features after log1p: {dropped_features}"
        )
    if kept_features != expected_retained_features:
        raise ValueError(
            "Canonical feature manifest disagrees with retained order/hash after log1p."
        )

    split_statistics: dict[str, dict] = {}
    for split_name, input_path in split_panel_paths.items():
        output_final = LAYER2_OUTPUT_FILES[f"{split_name}_scaled"]
        partial_output = partial_paths[output_final]
        total_rows = 0
        active_rows = 0
        users: set[str] = set()
        minimum_date = None
        maximum_date = None
        headers_written = False
        reader = pd.read_csv(
            input_path,
            compression="infer",
            chunksize=CHUNK_SIZE,
            dtype={USER_COLUMN: "string"},
        )
        with gzip.open(
            partial_output,
            mode="wt",
            encoding="utf-8",
            newline="",
            compresslevel=1,
        ) as output_handle:
            for chunk in reader:
                values, active_flags, dates, metadata = _validate_chunk(
                    chunk, feature_columns
                )
                transformed = preprocessor.transform(values)[:, kept_indices]
                if not np.isfinite(transformed).all():
                    raise ValueError(f"Invalid scaled values in {split_name}.")
                scaled_frame = pd.DataFrame(
                    transformed,
                    columns=kept_features,
                )
                output_frame = pd.concat([metadata, scaled_frame], axis=1)
                output_frame.to_csv(
                    output_handle,
                    index=False,
                    header=not headers_written,
                    float_format="%.15g",
                )
                headers_written = True
                total_rows += len(chunk)
                active_rows += int(active_flags.sum())
                users.update(chunk[USER_COLUMN].astype(str).unique().tolist())
                chunk_min = dates.min()
                chunk_max = dates.max()
                if minimum_date is None or chunk_min < minimum_date:
                    minimum_date = chunk_min
                if maximum_date is None or chunk_max > maximum_date:
                    maximum_date = chunk_max
        expected = EXPECTED_SPLIT_PROFILE[split_name]
        if total_rows != expected["rows"]:
            raise ValueError(f"{split_name}: unexpected scaled row count.")
        if len(users) != expected["users"]:
            raise ValueError(f"{split_name}: unexpected scaled user count.")
        if active_rows != expected["active_rows"]:
            raise ValueError(f"{split_name}: unexpected scaled active count.")
        if minimum_date.strftime("%Y-%m-%d") != expected["start"]:
            raise ValueError(f"{split_name}: unexpected scaled start date.")
        if maximum_date.strftime("%Y-%m-%d") != expected["end"]:
            raise ValueError(f"{split_name}: unexpected scaled end date.")
        split_statistics[split_name] = {
            "rows": total_rows,
            "unique_users": len(users),
            "active_rows": active_rows,
            "zero_activity_rows": total_rows - active_rows,
            "start_date": minimum_date.strftime("%Y-%m-%d"),
            "end_date": maximum_date.strftime("%Y-%m-%d"),
            "output_file": str(output_final),
        }

    joblib.dump(
        preprocessor.scaler_,
        partial_paths[LAYER2_OUTPUT_FILES["scaler"]],
    )
    scaler_parameters = {
        feature: {
            "mean": float(preprocessor.mean_[index]),
            "variance": float(preprocessor.variance_[index]),
            "scale": float(preprocessor.scale_[index]),
        }
        for index, feature in enumerate(feature_columns)
    }
    summary = {
        "fit_split": "train",
        "fit_rows": train_rows,
        "candidate_feature_count": len(feature_columns),
        "retained_feature_count": len(kept_features),
        "dropped_constant_features": dropped_features,
        "retained_features": kept_features,
        "scaler_parameters": scaler_parameters,
        "split_statistics": split_statistics,
        "selection_uses_frozen_train_scaler": True,
        "validation_scaler_fit_calls": 0,
        "test_scaler_fit_calls": 0,
    }
    return summary, {
        "feature_columns": feature_columns,
        "kept_features": kept_features,
    }


def run_layer2_input_preprocessing(
    *,
    overwrite: bool = False,
    contract_path: str | Path = LAYER2_CONTRACT_PATH,
) -> dict:
    """Build versioned log1p-transformed Layer 1 artifacts with Train-only scaler."""
    contract = load_layer2_contract(contract_path)
    frozen = contract["layer2"]["input_preprocessing"]
    expected_retained = layer1_retained_features_from_contract(contract_path)

    configured_log1p = tuple(frozen["log1p_features"])
    if configured_log1p != tuple(LOG1P_FEATURES):
        raise ValueError(
            "Frozen contract log1p list differs from preprocessing implementation."
        )
    if frozen["transform_implementation_version"] != (
        LAYER2_TRANSFORM_IMPLEMENTATION_VERSION
    ):
        raise ValueError("Transform implementation version mismatch with contract.")
    if frozen["input_dataset_version"] != LAYER2_INPUT_DATASET_VERSION:
        raise ValueError("Input dataset version mismatch with contract.")

    panel_group = [
        LAYER2_OUTPUT_FILES["daily_features"],
        LAYER2_OUTPUT_FILES["panel"],
        LAYER2_OUTPUT_FILES["train_panel"],
        LAYER2_OUTPUT_FILES["validation_panel"],
        LAYER2_OUTPUT_FILES["test_panel"],
    ]
    final_paths = list(LAYER2_OUTPUT_FILES.values())
    partials = _atomic_partial_paths(final_paths, overwrite=overwrite)
    try:
        # Stage 1: transformed active daily features.
        daily_stats = _log1p_file_to_output(
            LAYER2_SOURCE_FILES["daily_features"],
            partials[LAYER2_OUTPUT_FILES["daily_features"]],
            expected_retained_features=expected_retained,
            log1p_features=configured_log1p,
        )
        # Stage 2: transformed chronological panel + frozen split panels.
        panel_stats, _split_panel_stats = _transform_panel_and_split_files(
            expected_retained_features=expected_retained,
            log1p_features=configured_log1p,
            partial_paths=partials,
        )
        # Stage 3 requires committed v2 panels to fit/transform scaler.
        # Commit panel group first (after all panel validations passed).
        _commit_partials({path: partials.pop(path) for path in panel_group})
        scaler_summary, _schema_info = _fit_scaler_on_v2_train_and_transform(
            expected_retained_features=expected_retained,
            partial_paths=partials,
        )
        schema_hash = compute_layer2_schema_hash(
            expected_retained,
            configured_log1p,
        )
        report = {
            "project": "InsiderThreatDetection",
            "dataset": "CERT r5.2",
            "input_dataset_version": LAYER2_INPUT_DATASET_VERSION,
            "transform_implementation_version": (
                LAYER2_TRANSFORM_IMPLEMENTATION_VERSION
            ),
            "schema_hash": schema_hash,
            "method": "explicit log1p on frozen raw-count list, then StandardScaler",
            "transform_order": frozen["transform_order"],
            "log1p_features": list(configured_log1p),
            "already_log_transformed_features_excluded": list(
                ALREADY_LOG_TRANSFORMED_FEATURES
            ),
            "non_listed_features_unchanged": True,
            "fit_split": "train",
            "scaler_fit_rows": scaler_summary["fit_rows"],
            "selection_uses_frozen_train_scaler": True,
            "validation_scaler_fit_calls": 0,
            "test_scaler_fit_calls": 0,
            "metadata_columns_not_scaled": METADATA_COLUMNS,
            "numeric_candidate_feature_count": scaler_summary[
                "candidate_feature_count"
            ],
            "retained_feature_count": scaler_summary["retained_feature_count"],
            "dropped_constant_features": scaler_summary[
                "dropped_constant_features"
            ],
            "retained_features": scaler_summary["retained_features"],
            "scaler_parameters": scaler_summary["scaler_parameters"],
            "daily_stats": daily_stats,
            "panel_stats": panel_stats,
            "split_statistics": scaler_summary["split_statistics"],
            "input_files": {
                name: str(path) for name, path in LAYER2_SOURCE_FILES.items()
            },
            "output_files": {
                name: str(path) for name, path in LAYER2_OUTPUT_FILES.items()
            },
            "labels_used": False,
            "answers_directory_accessed": False,
            "test_set_status": (
                "Transformed deterministically using the frozen Train scaler only; "
                "no Test observations were used for fitting, feature selection, "
                "or preprocessing decisions."
            ),
            "validation_passed": True,
        }
        with partials[LAYER2_OUTPUT_FILES["preprocessing_report"]].open(
            "w", encoding="utf-8"
        ) as handle:
            json.dump(report, handle, indent=4, ensure_ascii=False)
        _commit_partials(partials)
    except Exception:
        _cleanup_partials(partials)
        raise
    return report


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
    parser.add_argument(
        "--layer2-input",
        action="store_true",
        help="Build versioned Layer 2 input-preprocessing artifacts only.",
    )
    args = parser.parse_args()
    if args.layer2_input:
        run_layer2_input_preprocessing(overwrite=args.overwrite)
        return
    run_preprocessing(overwrite=args.overwrite)


if __name__ == "__main__":
    main()
