from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:
    from ..data.feature_engineering import (
        DAILY_METADATA_COLUMNS as _CANONICAL_METADATA_COLUMNS,
        daily_feature_columns,
        UNDEFINED_RATIO_DEFINITIONS,
        apply_undefined_ratio_sentinels,
    )
except ImportError:
    _CANONICAL_METADATA_COLUMNS = (
        "user_id",
        "date",
        "has_observed_events",
        "has_logon_events",
        "has_device_events",
        "has_file_events",
        "has_email_events",
        "has_http_events",
        "logon_source_available",
        "device_source_available",
        "file_source_available",
        "email_source_available",
        "http_source_available",
        "prior_active_days",
        "has_prior_active_history",
        "has_sufficient_personal_history",
    )
    daily_feature_columns = None
    UNDEFINED_RATIO_DEFINITIONS = {}
    apply_undefined_ratio_sentinels = None


LOGGER = logging.getLogger("personal_profile")


# ============================================================================
# PROJECT PATHS
# ============================================================================

PREPROCESSING_REPORT = Path(
    "data/interim/phase2_preprocessing_report.json"
)

TRAIN_PANEL = Path(
    "data/interim/cert_r52_train_panel.csv.gz"
)

VALIDATION_PANEL = Path(
    "data/interim/cert_r52_validation_panel.csv.gz"
)

TEST_PANEL = Path(
    "data/interim/cert_r52_test_panel.csv.gz"
)


OUTPUT_DIR = Path(
    "data/processed/personal_profile"
)

PROFILE_PATH = (
    OUTPUT_DIR / "train_user_feature_profiles.csv.gz"
)

VALIDATION_DAILY_PATH = (
    OUTPUT_DIR / "validation_personal_daily_scores.csv.gz"
)

TEST_DAILY_PATH = (
    OUTPUT_DIR / "test_personal_daily_scores.csv.gz"
)

VALIDATION_WINDOWS_PATH = (
    OUTPUT_DIR / "validation_personal_windows.csv.gz"
)

TEST_WINDOWS_PATH = (
    OUTPUT_DIR / "test_personal_windows.csv.gz"
)

REPORT_PATH = (
    OUTPUT_DIR / "personal_profile_report.json"
)


# ============================================================================
# CHRONOLOGICAL SPLIT
# ============================================================================

TRAIN_START = "2010-01-02"
TRAIN_END = "2010-11-07"

VALIDATION_START = "2010-11-08"
VALIDATION_END = "2011-02-18"

TEST_START = "2011-02-19"
TEST_END = "2011-06-02"


# ============================================================================
# STATISTICAL CONFIGURATION
# ============================================================================

RATIO_SENTINEL = -1.0

BETA_PRIOR_STRENGTH = 8.0
JEFFREYS_ALPHA = 0.5

MIN_PERSONAL_OCCURRENCE_DAYS = 5
MIN_PERSONAL_MAGNITUDE_SAMPLES = 5
MIN_POPULATION_MAGNITUDE_SAMPLES = 5

# A discrete count change must not be divided by an arbitrarily tiny
# transformed scale. Count magnitude uses its natural one-count step.
MAGNITUDE_SCALE_FLOOR = 0.25
MAGNITUDE_SCORE_CAP = 6.0
MAGNITUDE_PRIOR_STRENGTH = 20.0

OCCURRENCE_MIN_PROBABILITY = 0.01
OCCURRENCE_MAX_PROBABILITY = 0.99
OCCURRENCE_NLL_CAP = float(-np.log(OCCURRENCE_MIN_PROBABILITY))

OCCURRENCE_WEIGHT = 0.45
MAGNITUDE_WEIGHT = 0.55

WINDOW_SIZE = 7
WINDOW_MAX_WEIGHT = 0.50
WINDOW_MEAN_WEIGHT = 0.50

# Per source-group family aggregation is fixed in advance and uses only
# families with finite scores on the row (never zero-padded).
FAMILY_TOP_K = 2

# Frozen group-percentile references are built from chronological expanding
# out-of-sample Train scores. Each held-out Train date block is scored only
# with profiles fitted on strictly earlier Train dates.
TRAIN_REFERENCE_FOLDS = 2

ALERT_QUANTILES = (
    0.90,
    0.95,
    0.975,
)


FEATURE_GROUPS = (
    "hourly_pattern",
    "email",
    "file",
    "http",
    "device",
    "logon",
    "general",
)


METADATA_COLUMNS = set(_CANONICAL_METADATA_COLUMNS)


CANONICAL_DROPPED_FEATURES = ("file_other_count",)

CANONICAL_RETAINED_FEATURES = (
    tuple(
        feature
        for feature in daily_feature_columns()
        if feature not in CANONICAL_DROPPED_FEATURES
    )
    if daily_feature_columns is not None
    else ()
)

# These columns are present in canonical Layer 1 panels but are not model
# features. They are valid support columns for applicability and profile
# witnesses (for example, a parent feature may be a canonical feature while
# source availability is read from metadata).
SUPPORT_COLUMNS = frozenset(METADATA_COLUMNS)


# ============================================================================
# FEATURE REGISTRIES
# ============================================================================

SOURCE_PARENT_FEATURES = {
    "logon_event_count",
    "device_event_count",
    "file_event_count",
    "http_event_count",
    "email_event_count",
}


SOURCE_TEMPORAL_PARENTS = {
    "logon_weekend_event_count": "logon_event_count",
    "device_weekend_event_count": "device_event_count",
    "file_weekend_event_count": "file_event_count",
    "http_weekend_event_count": "http_event_count",
    "email_weekend_event_count": "email_event_count",
}


SOURCE_ORDER = ("logon", "device", "file", "email", "http")

WEEKEND_SOURCE_FEATURES = {
    "logon_weekend_event_count": "logon",
    "device_weekend_event_count": "device",
    "file_weekend_event_count": "file",
    "email_weekend_event_count": "email",
    "http_weekend_event_count": "http",
}

WEEKEND_OCCURRENCE_FEATURES = frozenset({
    "weekend_event_count",
    *SOURCE_TEMPORAL_PARENTS,
})

REMOVABLE_TRANSFER_FEATURES = frozenset({
    "file_to_removable_count",
    "file_from_removable_count",
    "file_removable_activity_count",
})

WEEKEND_SUPPORT_COLUMNS = frozenset({
    *(
        f"{source}_source_available"
        for source in SOURCE_ORDER
    ),
    "has_prior_active_history",
})

OCCURRENCE_REFERENCE_REGISTRY = {
    feature: "weekend"
    for feature in WEEKEND_OCCURRENCE_FEATURES
}


SIGNED_FEATURES = {
    "logon_event_count_deviation",
    "device_event_count_deviation",
    "file_event_count_deviation",
    "email_event_count_deviation",
    "http_event_count_deviation",
    "total_event_count_deviation",
}


CALENDAR_CONTEXT_FEATURES = {
    "is_weekend",
    "day_of_week_sin",
    "day_of_week_cos",
}


RATIO_FEATURES = {
    "hour_bin_00_03_share",
    "hour_bin_04_07_share",
    "hour_bin_08_11_share",
    "hour_bin_12_15_share",
    "hour_bin_16_19_share",
    "hour_bin_20_23_share",
    "http_top_host_share",
}


# ============================================================================
# FEATURE TYPE DETECTION
# ============================================================================

def is_ratio_feature(feature: str) -> bool:
    name = feature.strip().lower()
    tokens = set(name.split("_"))

    # Use explicit registry plus token-bounded suffixes. Substring matching
    # would misclassify event_hour_concentration as a ratio.
    return (
        name in RATIO_FEATURES
        or "ratio" in tokens
        or name.endswith("_share")
    )


def is_calendar_feature(feature: str) -> bool:
    name = feature.strip().lower()
    return name in CALENDAR_CONTEXT_FEATURES


def is_signed_feature(feature: str) -> bool:
    name = feature.strip().lower()
    return (
        name in SIGNED_FEATURES
        or name.endswith("_deviation")
    )


def is_cyclic_feature(feature: str) -> bool:
    name = feature.strip().lower()
    if is_calendar_feature(name):
        return False
    tokens = set(name.split("_"))
    return "sin" in tokens or "cos" in tokens


def is_count_feature(feature: str) -> bool:
    name = feature.strip().lower()

    if is_ratio_feature(name):
        return False

    if is_calendar_feature(name):
        return False

    if is_signed_feature(name) or is_cyclic_feature(name):
        return False

    return (
        name.endswith("_count")
        or name in {
            "total_event_count",
            "active_hours_count",
            "active_source_count",
        }
    )


def feature_domain(feature: str) -> str:
    """Return the mathematical domain used for profile magnitude scoring."""
    name = feature.strip().lower()
    if is_calendar_feature(name):
        return "calendar"
    if is_ratio_feature(name):
        return "ratio"
    if is_signed_feature(name):
        return "signed"
    if is_cyclic_feature(name):
        return "cyclic"
    if is_count_feature(name):
        return "count"
    return "continuous"


def validate_feature_domain_values(
    feature: str,
    values: np.ndarray,
) -> None:
    """Reject negative observations outside signed/cyclic domains.

    Ratio features use -1.0 as an explicit undefined-value sentinel, so only
    finite negatives other than that sentinel are invalid for ratios.
    """
    domain = feature_domain(feature)
    if domain not in {"ratio", "count", "continuous"}:
        return
    array = np.asarray(values, dtype=float)
    finite = array[np.isfinite(array)]
    if domain == "ratio":
        invalid = finite[(finite < 0) & (finite != RATIO_SENTINEL)]
    else:
        invalid = finite[finite < 0]
    if invalid.size:
        raise ValueError(
            f"Negative value in non-negative feature {feature}."
        )


def validate_feature_schema(
    features: list[str] | tuple[str, ...],
) -> None:
    """Reject feature names outside the canonical Layer 1 schema."""
    if not CANONICAL_RETAINED_FEATURES:
        raise RuntimeError(
            "Canonical Layer 1 feature schema could not be loaded."
        )

    names = [str(feature) for feature in features]
    if not names:
        raise ValueError("At least one feature is required.")

    duplicates = sorted(
        {name for name in names if names.count(name) > 1}
    )
    if duplicates:
        raise ValueError(f"Duplicate feature names: {duplicates}")

    metadata = sorted(set(names) & METADATA_COLUMNS)
    if metadata:
        raise ValueError(
            f"Metadata columns cannot be model features: {metadata}"
        )

    unknown = sorted(set(names) - set(CANONICAL_RETAINED_FEATURES))
    if unknown:
        raise ValueError(
            "Unknown or obsolete Layer 1 features: "
            f"{unknown}"
        )


def validate_registry_consistency() -> None:
    """Validate every named registry against canonical Layer 1 names."""
    canonical = set(CANONICAL_RETAINED_FEATURES)
    if len(canonical) != 115:
        raise RuntimeError(
            "Canonical Layer 1 retained feature schema has "
            f"{len(canonical)} features instead of 115."
        )

    registry_names = (
        set(SOURCE_PARENT_FEATURES)
        | set(SOURCE_TEMPORAL_PARENTS)
        | set(SOURCE_TEMPORAL_PARENTS.values())
        | set(OCCURRENCE_REFERENCE_REGISTRY)
        | set(WEEKEND_OCCURRENCE_FEATURES)
        | set(SIGNED_FEATURES)
        | set(CALENDAR_CONTEXT_FEATURES)
        | set(RATIO_FEATURES)
        | set(REMOVABLE_TRANSFER_FEATURES)
    )
    unknown = sorted(registry_names - canonical)
    if unknown:
        raise ValueError(
            f"Registries reference obsolete or unknown features: {unknown}"
        )

    if set(OCCURRENCE_REFERENCE_REGISTRY) != set(WEEKEND_OCCURRENCE_FEATURES):
        raise ValueError(
            "Occurrence reference registry must cover exactly the "
            "canonical weekend occurrence features."
        )
    if set(OCCURRENCE_REFERENCE_REGISTRY.values()) != {"weekend"}:
        raise ValueError(
            "Canonical occurrence reference strata must be weekend."
        )

    for feature, parent in SOURCE_TEMPORAL_PARENTS.items():
        if parent not in SOURCE_PARENT_FEATURES:
            raise ValueError(
                f"Source temporal parent for {feature} is not a source "
                f"parent feature: {parent}"
            )

    if set(WEEKEND_SOURCE_FEATURES) != set(SOURCE_TEMPORAL_PARENTS):
        raise ValueError(
            "Weekend source-feature registry does not match source "
            "temporal parent registry."
        )

    if REMOVABLE_TRANSFER_FEATURES - canonical:
        raise ValueError(
            "Removable-transfer registry references unknown features: "
            f"{sorted(REMOVABLE_TRANSFER_FEATURES - canonical)}"
        )
    for feature in REMOVABLE_TRANSFER_FEATURES:
        if feature_family(feature) != "file:removable_transfer":
            raise ValueError(
                f"{feature} must belong to the file:removable_transfer family."
            )
    if not WEEKEND_SUPPORT_COLUMNS.issubset(SUPPORT_COLUMNS):
        raise ValueError(
            "Weekend support metadata includes unknown columns: "
            f"{sorted(WEEKEND_SUPPORT_COLUMNS - SUPPORT_COLUMNS)}"
        )

    for feature in CANONICAL_RETAINED_FEATURES:
        if feature_domain(feature) not in {
            "calendar",
            "ratio",
            "signed",
            "cyclic",
            "count",
            "continuous",
        }:
            raise ValueError(f"Unclassified feature domain: {feature}")
        if feature_group(feature) not in FEATURE_GROUPS:
            raise ValueError(f"Unclassified feature group: {feature}")
        parent = feature_parent_source(feature)
        if (
            parent is not None
            and parent not in canonical
            and parent not in SUPPORT_COLUMNS
        ):
            raise ValueError(
                f"Feature {feature} references missing parent {parent}."
            )


# ============================================================================
# FEATURE GROUP ASSIGNMENT
# ============================================================================

def feature_group(feature: str) -> str:
    """Assign features to their originating source before temporal type."""
    name = feature.strip().lower()

    # Source prefix has priority: e.g. device_weekend_event_count remains
    # a Device feature, not a generic hourly-pattern feature.
    source_prefixes = (
        ("email_", "email"),
        ("file_", "file"),
        ("http_", "http"),
        ("device_", "device"),
        ("logon_", "logon"),
    )
    for prefix, group in source_prefixes:
        if name.startswith(prefix):
            return group

    if name in {
        "emails_with_attachments_count",
        "total_attachment_count",
        "multi_recipient_email_count",
    }:
        return "email"

    temporal_tokens = (
        "weekend_",
        "first_event_hour",
        "last_event_hour",
        "active_hours",
    )
    if name.startswith("hour_") or any(token in name for token in temporal_tokens):
        return "hourly_pattern"

    if name in {"logon_count", "logoff_count", "logon_logoff_difference"}:
        return "logon"

    return "general"


def feature_family(feature: str) -> str:
    """Collapse highly correlated features into a shared evidence family."""
    name = feature.strip().lower()
    group = feature_group(feature)

    if name.startswith("hour_"):
        return f"{group}:hour_histogram"
    if name in SOURCE_PARENT_FEATURES:
        return f"{group}:source_activity"
    if name in SOURCE_TEMPORAL_PARENTS:
        return f"{group}:source_temporal"
    if name in REMOVABLE_TRANSFER_FEATURES:
        # To/from/union removable counts are correlated views of one transfer
        # behavior. Keep them in one family so File scoring does not triple
        # count the same evidence.
        return f"{group}:removable_transfer"

    parent = feature_parent_source(feature)
    if parent:
        return f"{group}:parent:{parent}"

    if is_ratio_feature(feature):
        return f"{group}:ratios"

    if any(token in name for token in ("size", "bytes", "attachment", "volume")):
        return f"{group}:volume_size"

    if any(token in name for token in ("unique", "diversity", "distinct")):
        return f"{group}:diversity"

    # Remove the source prefix and generic measurement suffixes. This keeps
    # related count/share variants together without merging unrelated sources.
    stem = name
    for prefix in ("email_", "file_", "http_", "device_", "logon_"):
        if stem.startswith(prefix):
            stem = stem[len(prefix):]
            break
    for suffix in ("_event_count", "_count", "_ratio", "_share"):
        if stem.endswith(suffix):
            stem = stem[:-len(suffix)]
            break
    stem = stem.strip("_") or "miscellaneous"
    return f"{group}:{stem}"


def families_by_source_group(
    features: list[str],
) -> dict[str, list[str]]:
    family_keys = {
        (feature_group(feature), feature_family(feature))
        for feature in features
        if not is_calendar_feature(feature)
    }
    return {
        group: sorted(
            family_name
            for group_name, family_name in family_keys
            if group_name == group
        )
        for group in FEATURE_GROUPS
    }


def source_group_weights(
    features: list[str],
) -> dict[str, float]:
    families = families_by_source_group(features)
    raw_weights = {
        group: float(np.sqrt(len(families[group])))
        for group in FEATURE_GROUPS
    }
    total = sum(raw_weights.values())
    if not np.isfinite(total) or total <= 0.0:
        raise ValueError(
            "Cannot derive source-group weights without behavioral families."
        )
    return {
        group: raw_weights[group] / total
        for group in FEATURE_GROUPS
    }


# ============================================================================
# PARENT FEATURE REGISTRY
# ============================================================================

def feature_parent_source(feature: str) -> str | None:

    name = feature.strip().lower()

    # Canonical Layer 1 parent mappings. HTTP mappings deliberately use the
    # canonical layer-1 names (http_event_count / http_unique_host_count).
    exact_parents = {
        "http_top_host_share": "http_unique_host_count",
        "http_host_entropy": "http_unique_host_count",
        "device_file_tree_nonempty_count": "device_event_count",
        "device_unique_drive_count": "device_file_tree_nonempty_count",
        "logon_count": "logon_event_count",
        "logoff_count": "logon_event_count",
        "device_connect_count": "device_event_count",
        "device_disconnect_count": "device_event_count",
    }

    if name in exact_parents:
        return exact_parents[name]

    global_features = {
        "total_event_count",
        "active_hours_count",
        "active_source_count",
        "source_activity_entropy",
        "first_event_hour_sin",
        "first_event_hour_cos",
        "last_event_hour_sin",
        "last_event_hour_cos",
        "event_hour_sin_mean",
        "event_hour_cos_mean",
        "event_hour_concentration",
        "weekend_event_count",
        "hour_bin_00_03_share",
        "hour_bin_04_07_share",
        "hour_bin_08_11_share",
        "hour_bin_12_15_share",
        "hour_bin_16_19_share",
        "hour_bin_20_23_share",
        "is_weekend",
        "day_of_week_sin",
        "day_of_week_cos",
        "total_event_count_deviation",
    }

    if name in global_features:
        return None

    if name.startswith("device_file_tree_"):
        return "device_file_tree_nonempty_count"

    if name.startswith("email_sent_size_"):
        return "email_send_count"

    if name.startswith("email_received_size_"):
        return "email_receive_count"

    if name.startswith("email_"):
        return "email_event_count"

    if name.startswith("device_"):
        return "device_event_count"

    if name.startswith("file_"):
        return "file_event_count"

    if name.startswith("http_"):
        return "http_event_count"

    if name.startswith("logon_"):
        return "logon_event_count"

    return None


# ============================================================================
# CALENDAR CONTEXT
# ============================================================================

def feature_stratum_mask(
    dates: pd.Series,
    feature: str,
) -> np.ndarray:

    day = pd.to_datetime(dates).dt.dayofweek.to_numpy()

    stratum = OCCURRENCE_REFERENCE_REGISTRY.get(feature)

    if stratum is None:
        return np.ones(len(day), dtype=bool)

    if stratum == "weekend":
        return day >= 5

    raise ValueError(
        f"Unsupported calendar stratum: {stratum}"
    )


def _support_boolean_mask(
    series: pd.Series,
    column: str,
) -> np.ndarray:
    if pd.api.types.is_bool_dtype(series):
        return series.to_numpy(dtype=bool)

    numeric = pd.to_numeric(series, errors="coerce")
    numeric_valid = numeric.notna()
    values = numeric.to_numpy(dtype=float)
    if numeric_valid.all():
        if not np.isin(values, [0.0, 1.0]).all():
            raise ValueError(
                f"Invalid binary metadata values in {column}."
            )
        return values.astype(bool)

    normalized = (
        series.astype("string")
        .str.strip()
        .str.lower()
        .map({"true": True, "false": False, "1": True, "0": False})
    )
    if normalized.isna().any():
        raise ValueError(
            f"Invalid binary metadata values in {column}."
        )
    return normalized.to_numpy(dtype=bool)


def _weekend_required_sources(feature: str) -> tuple[str, ...]:
    if feature == "weekend_event_count":
        return SOURCE_ORDER
    if feature in WEEKEND_SOURCE_FEATURES:
        return (WEEKEND_SOURCE_FEATURES[feature],)
    raise ValueError(
        f"Not a canonical weekend occurrence feature: {feature}"
    )


def weekend_occurrence_status(
    panel: pd.DataFrame,
    feature: str,
    values: np.ndarray | None = None,
) -> np.ndarray:
    """Classify every existing user-day row for weekend occurrence.

    The canonical Layer 1 panel is causally complete from a user's first
    observed date onward. A row absent from that panel is outside observation
    history and is never fabricated or counted as an observed zero.

    Within existing rows:
      - observable_positive / observable_zero: weekend, in observation
        history, and all required sources are available. Observable zero
        includes both active-source zero days and explicit inactive zero
        user-days.
      - unavailable_source: weekend row where a required source-availability
        flag is zero; its value must not be interpreted as a true zero.
      - outside_observation_history: no observed or prior active history.
      - not_weekend: weekday row, outside the weekend stratum.
      - invalid_value: non-finite feature value.
    """
    validate_feature_schema([feature])
    required_sources = _weekend_required_sources(feature)

    required_columns = {
        "date",
        "has_observed_events",
        "has_prior_active_history",
        *(f"{source}_source_available" for source in required_sources),
    }
    missing = sorted(required_columns - set(panel.columns))
    if missing:
        raise ValueError(
            f"{feature} weekend occurrence requires metadata columns: "
            f"{missing}"
        )

    day = pd.to_datetime(panel["date"]).dt.day_of_week.to_numpy()
    weekend = day >= 5
    observed = _support_boolean_mask(
        panel["has_observed_events"],
        "has_observed_events",
    )
    prior_history = _support_boolean_mask(
        panel["has_prior_active_history"],
        "has_prior_active_history",
    )
    in_observation_history = observed | prior_history

    available = np.ones(len(panel), dtype=bool)
    for source in required_sources:
        available &= _support_boolean_mask(
            panel[f"{source}_source_available"],
            f"{source}_source_available",
        )

    if values is None:
        values = pd.to_numeric(
            panel[feature],
            errors="coerce",
        ).to_numpy(dtype=float)
    else:
        values = np.asarray(values, dtype=float)
        if values.shape != (len(panel),):
            raise ValueError(
                f"Invalid weekend values shape for {feature}."
            )
    finite = np.isfinite(values)

    status = np.full(len(panel), "not_weekend", dtype=object)
    weekend_rows = weekend
    status[weekend_rows] = "observable_zero"
    status[weekend_rows & ~in_observation_history] = (
        "outside_observation_history"
    )
    status[
        weekend_rows
        & in_observation_history
        & ~available
    ] = "unavailable_source"
    status[
        weekend_rows
        & in_observation_history
        & available
        & finite
        & (values > 0)
    ] = "observable_positive"
    status[
        weekend_rows
        & in_observation_history
        & available
        & finite
        & (values == 0)
    ] = "observable_zero"
    status[
        weekend_rows
        & in_observation_history
        & available
        & ~finite
    ] = "invalid_value"
    return status


# ============================================================================
# FEATURE APPLICABILITY
# ============================================================================

def feature_applicability_masks(
    panel: pd.DataFrame,
    feature: str,
    values: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:

    """
    Return occurrence and magnitude applicability masks.

    Count features:
        Occurrence:
            Observed active user-days only, including genuine source-zero days.
            Train fitting and Validation/Test scoring use this same domain.

        Weekend counts:
            Occurrence uses all eligible observable weekend user-days,
            including explicit inactive zero rows, subject to required source
            availability and observation history. Unavailable sources and
            days outside observation history are excluded, never treated as
            zero. Magnitude still requires positive observed activity.

        Magnitude:
            Positive eligible active-day values only.

    Child count features:
        Parent source must be active.

    Source-temporal counts:
        Measured per eligible active user-day and grouped by source.

    Continuous/event-time features:
        Evaluated only on observed days.

    Ratios:
        Require a valid positive denominator.
    """

    validate_feature_schema([feature])

    row_count = len(panel)

    if values is None:

        values = panel[feature].to_numpy(
            dtype=np.float64,
            copy=False,
        )

    else:

        values = np.asarray(
            values,
            dtype=np.float64,
        )

    if values.shape != (row_count,):
        raise ValueError(
            f"Invalid values shape for {feature}."
        )

    if is_calendar_feature(feature):
        return (
            np.zeros(row_count, dtype=bool),
            np.zeros(row_count, dtype=bool),
        )

    finite = np.isfinite(values)

    context = feature_stratum_mask(
        panel["date"],
        feature,
    )

    # --------------------------------------------------------
    # RATIO FEATURES
    # --------------------------------------------------------

    if is_ratio_feature(feature):

        parent = feature_parent_source(feature)

        if parent and parent in panel.columns:

            denominator = pd.to_numeric(
                panel[parent],
                errors="coerce",
            ).to_numpy(dtype=float)

            denominator_valid = denominator > 0

        else:

            denominator_valid = (
                panel["has_observed_events"]
                .to_numpy(dtype=bool)
            )

        magnitude = (
            context
            & finite
            & (values != RATIO_SENTINEL)
            & denominator_valid
        )

        return (
            np.zeros(row_count, dtype=bool),
            magnitude,
        )

    # --------------------------------------------------------
    # COUNT FEATURES
    # --------------------------------------------------------

    if is_count_feature(feature):

        if feature in WEEKEND_OCCURRENCE_FEATURES:
            status = weekend_occurrence_status(
                panel,
                feature,
                values,
            )
            eligible = (
                (status == "observable_positive")
                | (status == "observable_zero")
            )
            occurrence = eligible & finite
            observed_weekend = _support_boolean_mask(
                panel["has_observed_events"],
                "has_observed_events",
            )
            magnitude = (
                eligible
                & finite
                & observed_weekend
                & (values > 0)
            )
            return occurrence, magnitude

        parent = feature_parent_source(feature)

        is_source_temporal = (
            feature in SOURCE_TEMPORAL_PARENTS
        )

        # Source-temporal counts represent activity frequency
        # per eligible calendar day.
        #
        # Other child counts are conditional on parent activity.

        if (
            parent is not None
            and parent != feature
            and parent in panel.columns
            and not is_source_temporal
            and feature not in OCCURRENCE_REFERENCE_REGISTRY
        ):

            parent_active = pd.to_numeric(
                panel[parent],
                errors="coerce",
            ).to_numpy(dtype=float) > 0

            context = context & parent_active

        # Train and scoring use the same domain: active user-days only.
        # Days with no telemetry anywhere are not interpreted as observed
        # zeros for each source; they are not scored by this pipeline either.
        observed = panel["has_observed_events"].to_numpy(dtype=bool)
        occurrence = context & finite & observed

        magnitude = (
            context
            & finite
            & observed
            & (values > 0)
        )

        return occurrence, magnitude

    # --------------------------------------------------------
    # CONTINUOUS AND EVENT-TIME FEATURES
    # --------------------------------------------------------

    observed = (
        panel["has_observed_events"]
        .to_numpy(dtype=bool)
    )

    parent = feature_parent_source(feature)

    if (
        parent
        and parent != feature
        and parent in panel.columns
    ):

        parent_active = pd.to_numeric(
            panel[parent],
            errors="coerce",
        ).to_numpy(dtype=float) > 0

        magnitude = (
            context
            & observed
            & parent_active
            & finite
        )

    else:

        magnitude = (
            context
            & observed
            & finite
        )

    return (
        np.zeros(row_count, dtype=bool),
        magnitude,
    )


# ============================================================================
# INPUT VALIDATION
# ============================================================================

def configure_logging() -> None:

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )


def parse_boolean(series: pd.Series) -> pd.Series:

    if pd.api.types.is_bool_dtype(series):
        return series.astype(bool)

    if pd.api.types.is_numeric_dtype(series):

        if not series.isin([0, 1]).all():
            raise ValueError(
                "Invalid has_observed_events values."
            )

        return series.astype(bool)

    mapped = (
        series.astype("string")
        .str.strip()
        .str.lower()
        .map({
            "true": True,
            "false": False,
            "1": True,
            "0": False,
        })
    )

    if mapped.isna().any():
        raise ValueError(
            "Invalid has_observed_events values."
        )

    return mapped.astype(bool)


def load_feature_manifest() -> list[str]:

    if not PREPROCESSING_REPORT.is_file():
        raise FileNotFoundError(PREPROCESSING_REPORT)

    with PREPROCESSING_REPORT.open(
        "r",
        encoding="utf-8",
    ) as stream:

        report = json.load(stream)

    features = report.get("retained_features")

    if not isinstance(features, list) or not features:
        raise ValueError(
            "retained_features is missing or empty."
        )

    features = [str(x) for x in features]

    validate_feature_schema(features)
    validate_registry_consistency()

    if tuple(features) != CANONICAL_RETAINED_FEATURES:
        missing = sorted(
            set(CANONICAL_RETAINED_FEATURES) - set(features)
        )
        unexpected = sorted(
            set(features) - set(CANONICAL_RETAINED_FEATURES)
        )
        raise ValueError(
            "Personal Profile manifest does not match canonical Layer 1 "
            f"retained feature schema (missing={missing}, "
            f"unexpected={unexpected}, ordered_match="
            f"{tuple(features) == CANONICAL_RETAINED_FEATURES})."
        )

    return features


def load_panel(
    path: Path,
    features: list[str],
    expected_start: str,
    expected_end: str,
) -> pd.DataFrame:

    validate_feature_schema(features)

    if not path.is_file():
        raise FileNotFoundError(
            f"Panel not found: {path}"
        )

    header = set(
        pd.read_csv(
            path,
            compression="infer",
            nrows=0,
        ).columns
    )

    base_columns = {
        "user_id",
        "date",
        "has_observed_events",
    }

    missing_features = set(features) - header

    if missing_features:
        raise ValueError(
            f"Missing model features in {path}: "
            f"{sorted(missing_features)}"
        )

    support_columns = {
        parent
        for feature in features
        for parent in (
            feature_parent_source(feature),
        )
        if parent is not None and parent != feature
    }

    ratio_components = {
        component
        for feature in features
        for component in UNDEFINED_RATIO_DEFINITIONS.get(
            feature,
            (),
        )
    }

    support_columns.update(ratio_components)

    weekend_sources = {
        source
        for feature in features
        if feature in WEEKEND_OCCURRENCE_FEATURES
        for source in _weekend_required_sources(feature)
    }
    if weekend_sources:
        support_columns.add("has_prior_active_history")
        support_columns.update(
            f"{source}_source_available"
            for source in weekend_sources
        )

    missing_support = support_columns - header

    if missing_support:
        raise ValueError(
            f"Missing feature support columns in {path}: "
            f"{sorted(missing_support)}"
        )

    missing_base = base_columns - header

    if missing_base:
        raise ValueError(
            f"Missing required columns in {path}: "
            f"{sorted(missing_base)}"
        )

    usecols = sorted(
        base_columns
        | set(features)
        | support_columns
    )

    LOGGER.info("Loading panel: %s", path)

    panel = pd.read_csv(
        path,
        compression="infer",
        usecols=usecols,
    )

    if panel.empty:
        raise ValueError(
            f"Panel is empty: {path}"
        )

    panel["user_id"] = (
        panel["user_id"]
        .astype("string")
        .str.strip()
    )

    if (
        panel["user_id"].isna().any()
        or panel["user_id"].eq("").any()
    ):
        raise ValueError(
            f"Blank user_id in {path}"
        )

    panel["date"] = pd.to_datetime(
        panel["date"],
        errors="raise",
    ).dt.normalize()

    panel["has_observed_events"] = parse_boolean(
        panel["has_observed_events"]
    )

    if panel.duplicated(
        ["user_id", "date"]
    ).any():
        raise ValueError(
            f"Duplicate user-day rows in {path}"
        )

    actual_start = panel["date"].min()
    actual_end = panel["date"].max()

    if (
        actual_start != pd.Timestamp(expected_start)
        or actual_end != pd.Timestamp(expected_end)
    ):
        raise ValueError(
            f"Unexpected date range in {path}: "
            f"{actual_start} -> {actual_end}"
        )

    numeric_columns = sorted(
        set(features) | support_columns
    )

    for column in numeric_columns:
        panel[column] = pd.to_numeric(
            panel[column],
            errors="raise",
        )

    numeric = panel[
        numeric_columns
    ].to_numpy(dtype=float)

    if not np.isfinite(numeric).all():
        raise ValueError(
            f"Non-finite feature/support values in {path}"
        )

    # Apply undefined-ratio sentinels in memory.
    # No ratiofixed files are required or generated.

    if apply_undefined_ratio_sentinels is not None:

        panel = apply_undefined_ratio_sentinels(
            panel
        )

    panel = (
        panel.sort_values(
            ["user_id", "date"],
            kind="mergesort",
        )
        .reset_index(drop=True)
    )

    LOGGER.info(
        "Loaded %s rows | %s users | %s features.",
        f"{len(panel):,}",
        f"{panel['user_id'].nunique():,}",
        len(features),
    )

    return panel


# ============================================================================
# STATISTICAL HELPERS
# ============================================================================

def _quantile_summary(
    values: np.ndarray,
) -> dict[str, float]:

    values = np.asarray(
        values,
        dtype=float,
    )

    values = values[np.isfinite(values)]

    if values.size == 0:

        return {
            "q05": np.nan,
            "q25": np.nan,
            "median": np.nan,
            "q75": np.nan,
            "q95": np.nan,
        }

    quantiles = np.quantile(
        values,
        [0.05, 0.25, 0.50, 0.75, 0.95],
    )

    return dict(
        zip(
            ("q05", "q25", "median", "q75", "q95"),
            map(float, quantiles),
        )
    )


def _group_occurrence_statistics(
    user_ids: np.ndarray,
    values: np.ndarray,
    mask: np.ndarray,
) -> pd.DataFrame:

    selected = mask & np.isfinite(values)

    if not selected.any():

        return pd.DataFrame(
            columns=[
                "user_id",
                "occurrence_days",
                "occurrence_events",
                "occurrence_rate",
            ]
        )

    work = pd.DataFrame({
        "user_id": user_ids[selected],
        "value": values[selected],
    })

    grouped = work.groupby(
        "user_id",
        sort=False,
        observed=True,
    )["value"]

    result = grouped.agg(
        occurrence_days="count",
        occurrence_events=lambda x: int(
            (x > 0).sum()
        ),
    ).reset_index()

    result["occurrence_rate"] = (
        result["occurrence_events"]
        / result["occurrence_days"]
    )

    return result


def _group_magnitude_statistics(
    user_ids: np.ndarray,
    values: np.ndarray,
    mask: np.ndarray,
) -> pd.DataFrame:

    selected = mask & np.isfinite(values)

    if not selected.any():

        return pd.DataFrame(
            columns=[
                "user_id",
                "magnitude_days",
                "q05",
                "q25",
                "median",
                "q75",
                "q95",
            ]
        )

    work = pd.DataFrame({
        "user_id": user_ids[selected],
        "value": values[selected],
    })

    grouped = work.groupby(
        "user_id",
        sort=False,
        observed=True,
    )["value"]

    counts = (
        grouped.size()
        .rename("magnitude_days")
        .reset_index()
    )

    quantiles = (
        grouped
        .quantile([
            0.05,
            0.25,
            0.50,
            0.75,
            0.95,
        ])
        .unstack()
    )

    quantiles.columns = [
        "q05",
        "q25",
        "median",
        "q75",
        "q95",
    ]

    return counts.merge(
        quantiles.reset_index(),
        on="user_id",
        how="left",
        validate="one_to_one",
    )


def _population_statistics(
    values: np.ndarray,
    occurrence_mask: np.ndarray,
    magnitude_mask: np.ndarray,
) -> dict[str, Any]:

    occurrence_values = values[
        occurrence_mask & np.isfinite(values)
    ]

    magnitude_values = values[
        magnitude_mask & np.isfinite(values)
    ]

    occurrence_days = int(
        occurrence_values.size
    )

    occurrence_events = int(
        np.count_nonzero(occurrence_values > 0)
    )

    # Jeffreys smoothing is permitted only when actual
    # eligible observations exist.

    if occurrence_days > 0:

        occurrence_rate = (
            occurrence_events + JEFFREYS_ALPHA
        ) / (
            occurrence_days + 2.0 * JEFFREYS_ALPHA
        )

    else:

        occurrence_rate = np.nan

    result = {
        "population_occurrence_days": occurrence_days,
        "population_occurrence_events": occurrence_events,
        "population_occurrence_rate": (
            float(occurrence_rate)
            if np.isfinite(occurrence_rate)
            else np.nan
        ),
        "population_magnitude_days": int(
            magnitude_values.size
        ),
    }

    result.update({
        f"population_{key}": value
        for key, value in _quantile_summary(
            magnitude_values
        ).items()
    })

    return result


# ============================================================================
# PERSONAL PROFILE CONSTRUCTION
# ============================================================================

def build_personal_profiles(
    train: pd.DataFrame,
    features: list[str],
) -> pd.DataFrame:

    """
    Build user-specific behavioral profiles using Train only.

    No fabricated occurrence probability is emitted when neither
    eligible personal observations nor eligible population observations
    exist.
    """

    validate_feature_schema(features)

    LOGGER.info(
        "Building personal profiles from Train only."
    )

    user_ids = (
        train["user_id"]
        .astype(str)
        .to_numpy(dtype=object)
    )

    users = np.sort(
        pd.unique(user_ids)
    )

    profile_frames = []

    for feature_number, feature in enumerate(
        features,
        start=1,
    ):

        values = train[feature].to_numpy(
            dtype=float,
            copy=False,
        )

        validate_feature_domain_values(feature, values)

        occurrence_mask, magnitude_mask = (
            feature_applicability_masks(
                train,
                feature,
                values,
            )
        )

        valid = np.isfinite(values)

        if is_ratio_feature(feature):
            valid &= values != RATIO_SENTINEL

        occurrence_mask &= valid
        magnitude_mask &= valid

        occurrence_stats = (
            _group_occurrence_statistics(
                user_ids,
                values,
                occurrence_mask,
            )
        )

        magnitude_stats = (
            _group_magnitude_statistics(
                user_ids,
                values,
                magnitude_mask,
            )
        )

        population = _population_statistics(
            values,
            occurrence_mask,
            magnitude_mask,
        )

        frame = pd.DataFrame({
            "user_id": users,
        })

        frame = frame.merge(
            occurrence_stats,
            on="user_id",
            how="left",
            validate="one_to_one",
        )

        frame = frame.merge(
            magnitude_stats,
            on="user_id",
            how="left",
            validate="one_to_one",
        )

        for column in (
            "occurrence_days",
            "occurrence_events",
            "magnitude_days",
        ):

            frame[column] = (
                pd.to_numeric(
                    frame[column],
                    errors="coerce",
                )
                .fillna(0)
                .astype(np.int32)
            )

        frame = frame.rename(
            columns={
                "occurrence_days": "personal_occurrence_days",
                "occurrence_events": "personal_occurrence_events",
                "occurrence_rate": "personal_occurrence_rate",
                "magnitude_days": "personal_magnitude_days",
                "q05": "personal_q05",
                "q25": "personal_q25",
                "median": "personal_median",
                "q75": "personal_q75",
                "q95": "personal_q95",
            }
        )

        frame["feature"] = feature

        frame["feature_group"] = feature_group(
            feature
        )

        frame["feature_kind"] = feature_domain(feature)

        frame["calendar_context"] = (
            OCCURRENCE_REFERENCE_REGISTRY.get(
                feature,
                "all_days",
            )
        )

        for key, value in population.items():
            frame[key] = value

        personal_occurrence_days = (
            frame["personal_occurrence_days"]
            .to_numpy(dtype=float)
        )

        personal_occurrence_events = (
            frame["personal_occurrence_events"]
            .to_numpy(dtype=float)
        )

        personal_magnitude_days = (
            frame["personal_magnitude_days"]
            .to_numpy(dtype=float)
        )

        population_occurrence_days = int(
            population["population_occurrence_days"]
        )

        population_magnitude_days = int(
            population["population_magnitude_days"]
        )

        is_count = is_count_feature(feature)

        # ----------------------------------------------------
        # OCCURRENCE MODEL
        # ----------------------------------------------------

        if is_count:

            population_rate = population[
                "population_occurrence_rate"
            ]

            probability = np.full(
                len(frame),
                np.nan,
                dtype=float,
            )

            occurrence_source = np.full(
                len(frame),
                "unavailable",
                dtype=object,
            )

            population_supported = (
                population_occurrence_days > 0
                and np.isfinite(population_rate)
            )

            personal_supported = (
                personal_occurrence_days > 0
            )

            if population_supported:

                # A long series of zeros is not positive personal evidence.
                # In particular, it must not create a near-zero probability
                # for a user's first Device/Email/File/HTTP/Logon event.
                has_personal_positive_history = (
                    personal_occurrence_events > 0
                )

                probability[:] = float(population_rate)
                occurrence_source[:] = "population_fallback"

                # Shrink only users with at least one positive Train event.
                shrunk_probability = (
                    personal_occurrence_events
                    + BETA_PRIOR_STRENGTH * population_rate
                ) / (
                    personal_occurrence_days
                    + BETA_PRIOR_STRENGTH
                )

                probability[has_personal_positive_history] = (
                    shrunk_probability[has_personal_positive_history]
                )

                enough_personal = (
                    personal_occurrence_days >= MIN_PERSONAL_OCCURRENCE_DAYS
                ) & has_personal_positive_history

                occurrence_source[has_personal_positive_history] = np.where(
                    enough_personal[has_personal_positive_history],
                    "personal_shrunk",
                    "hybrid",
                )

                probability = np.clip(
                    probability,
                    OCCURRENCE_MIN_PROBABILITY,
                    OCCURRENCE_MAX_PROBABILITY,
                )

            else:

                # No valid population reference.
                # Use personal evidence only if it exists.

                probability[personal_supported] = (
                    personal_occurrence_events[personal_supported]
                    + JEFFREYS_ALPHA
                ) / (
                    personal_occurrence_days[personal_supported]
                    + 2.0 * JEFFREYS_ALPHA
                )

                occurrence_source[personal_supported] = (
                    "personal_beta"
                )

            frame[
                "effective_occurrence_probability"
            ] = probability

            frame["occurrence_source"] = (
                occurrence_source
            )

        else:

            frame[
                "effective_occurrence_probability"
            ] = np.nan

            frame["occurrence_source"] = (
                "not_applicable"
            )

        # ----------------------------------------------------
        # MAGNITUDE MODEL
        # ----------------------------------------------------

        personal_magnitude_supported = personal_magnitude_days > 0
        population_magnitude_supported = population_magnitude_days > 0

        # Continuous shrinkage: small personal samples remain informative,
        # but are pulled toward the Train population distribution.
        personal_weight = (
            personal_magnitude_days
            / (personal_magnitude_days + MAGNITUDE_PRIOR_STRENGTH)
        )
        personal_weight = np.clip(personal_weight, 0.0, 1.0)

        frame["magnitude_source"] = np.select(
            [
                personal_magnitude_supported & population_magnitude_supported,
                personal_magnitude_supported,
                population_magnitude_supported,
            ],
            [
                "personal_shrunk",
                "personal",
                "population_fallback",
            ],
            default="unavailable",
        )

        for quantile in ("q05", "q25", "median", "q75", "q95"):
            personal_values = pd.to_numeric(
                frame[f"personal_{quantile}"],
                errors="coerce",
            ).to_numpy(dtype=float)

            population_value = float(
                population[f"population_{quantile}"]
            )

            effective_values = np.full(len(frame), np.nan, dtype=float)
            personal_valid = (
                personal_magnitude_supported
                & np.isfinite(personal_values)
            )

            if np.isfinite(population_value):
                effective_values[:] = population_value
                effective_values[personal_valid] = (
                    personal_weight[personal_valid] * personal_values[personal_valid]
                    + (1.0 - personal_weight[personal_valid]) * population_value
                )
            else:
                effective_values[personal_valid] = personal_values[personal_valid]

            frame[f"effective_{quantile}"] = effective_values

        use_personal_magnitude = personal_magnitude_supported
        use_population_magnitude = (
            ~personal_magnitude_supported
            & bool(population_magnitude_supported)
        )

        # ----------------------------------------------------
        # PROFILE SOURCE
        # ----------------------------------------------------

        if is_count:

            personal_occurrence = np.isin(
                occurrence_source,
                [
                    "personal_shrunk",
                    "personal_beta",
                    "hybrid",
                ],
            )

            population_occurrence = np.isin(
                occurrence_source,
                [
                    "population_fallback",
                    "hybrid",
                ],
            )

            has_personal_evidence = (
                personal_occurrence
                | use_personal_magnitude
            )

            has_population_evidence = (
                population_occurrence
                | use_population_magnitude
                | (frame["magnitude_source"].to_numpy() == "personal_shrunk")
            )

            frame["profile_source"] = np.select(
                [
                    has_personal_evidence & has_population_evidence,
                    has_personal_evidence,
                    has_population_evidence,
                ],
                [
                    "hybrid",
                    "personal",
                    "population_fallback",
                ],
                default="unavailable",
            )

            high_confidence = (
                (personal_occurrence_events >= 20)
                & (personal_magnitude_days >= 20)
            )

            medium_confidence = (
                (personal_occurrence_events >= MIN_PERSONAL_OCCURRENCE_DAYS)
                | (personal_magnitude_days >= MIN_PERSONAL_MAGNITUDE_SAMPLES)
            )

        else:

            frame["profile_source"] = (
                frame["magnitude_source"]
            )

            high_confidence = (
                personal_magnitude_days >= 20
            )

            medium_confidence = (
                personal_magnitude_days
                >= MIN_PERSONAL_MAGNITUDE_SAMPLES
            )

        frame["profile_confidence"] = np.select(
            [
                high_confidence,
                medium_confidence,
            ],
            [
                "high",
                "medium",
            ],
            default="low",
        )

        profile_frames.append(frame)

        if (
            feature_number % 25 == 0
            or feature_number == len(features)
        ):

            LOGGER.info(
                "Profiled %d/%d features.",
                feature_number,
                len(features),
            )

    if not profile_frames:
        raise RuntimeError(
            "No feature profiles were constructed."
        )

    profiles = pd.concat(
        profile_frames,
        ignore_index=True,
    )

    if profiles.duplicated(
        ["user_id", "feature"]
    ).any():
        raise RuntimeError(
            "Duplicate user-feature profiles."
        )

    expected_rows = (
        len(users) * len(features)
    )

    if len(profiles) != expected_rows:
        raise RuntimeError(
            f"Profile coverage mismatch: "
            f"{len(profiles)} != {expected_rows}"
        )

    LOGGER.info(
        "Built %s user-feature profiles for %s users.",
        f"{len(profiles):,}",
        f"{len(users):,}",
    )

    return profiles


# ============================================================================
# MAGNITUDE DEVIATION
# ============================================================================

def calculate_magnitude_deviation(
    values: np.ndarray,
    q05: np.ndarray,
    q25: np.ndarray,
    median: np.ndarray,
    q75: np.ndarray,
    q95: np.ndarray,
    feature: str,
) -> np.ndarray:
    """Return a bounded, continuous robust deviation from the profile median.

    Non-negative count/continuous/ratio features use log1p and a robust scale.
    Counts also use a one-count step as a scale lower bound, preventing a 1->2
    change from receiving an extreme score when all Train positives equal one.
    Signed continuous and cyclic sine/cosine features stay in their original
    numerical domain; cyclic features use the same robust scale estimator and
    bounded score cap without an artificial monotonic transform.
    """
    values = np.asarray(values, dtype=float)
    q05, q25, median, q75, q95 = [
        np.asarray(item, dtype=float)
        for item in (q05, q25, median, q75, q95)
    ]

    result = np.full(values.shape, np.nan, dtype=float)
    valid = (
        np.isfinite(values)
        & np.isfinite(q05)
        & np.isfinite(q25)
        & np.isfinite(median)
        & np.isfinite(q75)
        & np.isfinite(q95)
    )
    if not valid.any():
        return result

    x = values[valid]
    q05v, q25v, medv, q75v, q95v = [
        item[valid] for item in (q05, q25, median, q75, q95)
    ]

    domain = feature_domain(feature)
    if domain in {"signed", "cyclic"}:
        tx, t05, t25, tmed, t75, t95 = x, q05v, q25v, medv, q75v, q95v
        discrete = False
    else:
        if (
            (x < 0).any()
            or any((item < 0).any() for item in (q05v, q25v, medv, q75v, q95v))
        ):
            raise ValueError(f"Negative value in non-negative feature {feature}.")
        tx = np.log1p(x)
        t05, t25, tmed, t75, t95 = [
            np.log1p(item) for item in (q05v, q25v, medv, q75v, q95v)
        ]
        discrete = domain == "count"

    iqr_scale = np.maximum(t75 - t25, 0.0) / 1.349
    lower_tail_scale = np.maximum(t25 - t05, 0.0) / 1.645
    upper_tail_scale = np.maximum(t95 - t75, 0.0) / 1.645
    scale = np.maximum.reduce((
        iqr_scale,
        lower_tail_scale,
        upper_tail_scale,
        np.full_like(iqr_scale, MAGNITUDE_SCALE_FLOOR),
    ))

    if discrete:
        # A one-count increment is a meaningful but not extreme deviation.
        one_step = np.log1p(medv + 1.0) - np.log1p(medv)
        scale = np.maximum(scale, one_step)

    distance = np.abs(tx - tmed)
    result[valid] = np.minimum(
        distance / np.maximum(scale, 1e-12),
        MAGNITUDE_SCORE_CAP,
    )
    return result


# ============================================================================
# SAFE ROW MEAN
# ============================================================================

def safe_row_mean(
    matrix: np.ndarray,
) -> np.ndarray:

    valid = np.isfinite(matrix)

    count = valid.sum(axis=1)

    total = np.where(
        valid,
        matrix,
        0.0,
    ).sum(axis=1)

    return np.divide(
        total,
        count,
        out=np.full(
            matrix.shape[0],
            np.nan,
        ),
        where=count > 0,
    )


def top_k_row_mean(
    matrix: np.ndarray,
    k: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Mean of up to the top k finite values per row.

    Missing families are never filled with zero. The second output is the
    number of available (finite) families on each row before selecting top k.
    """
    values = np.asarray(matrix, dtype=float)
    if values.ndim != 2:
        raise ValueError("Family score matrix must be two-dimensional.")
    if k < 1:
        raise ValueError("Top-k family aggregation requires k >= 1.")

    row_count, family_count = values.shape
    finite = np.isfinite(values)
    available_count = finite.sum(axis=1).astype(np.int32)
    result = np.full(row_count, np.nan, dtype=float)

    if family_count == 0:
        return result, available_count

    selected_k = min(int(k), family_count)
    filled = np.where(finite, values, -np.inf)
    top = np.sort(filled, axis=1)[:, -selected_k:]
    top = np.where(np.isfinite(top), top, np.nan)

    top_valid = np.isfinite(top)
    top_count = top_valid.sum(axis=1)
    top_total = np.where(top_valid, top, 0.0).sum(axis=1)
    result = np.divide(
        top_total,
        top_count,
        out=result,
        where=top_count > 0,
    )
    return result, available_count


# ============================================================================
# DAILY PERSONAL SCORING
# ============================================================================

def calculate_daily_scores(
    panel: pd.DataFrame,
    profiles: pd.DataFrame,
    features: list[str],
) -> pd.DataFrame:

    """
    Score observed user-days against frozen Train-derived profiles.

    Profiles are never modified during scoring.
    """

    validate_feature_schema(features)

    required_profile_columns = {
        "user_id",
        "feature",
        "effective_occurrence_probability",
        "effective_q05",
        "effective_q25",
        "effective_median",
        "effective_q75",
        "effective_q95",
        "profile_source",
        "profile_confidence",
    }

    missing = (
        required_profile_columns
        - set(profiles.columns)
    )

    if missing:
        raise ValueError(
            f"Profiles are missing required columns: "
            f"{sorted(missing)}"
        )

    row_count = len(panel)

    users = panel["user_id"].astype(str)

    observed = (
        panel["has_observed_events"]
        .to_numpy(dtype=bool)
    )

    indexed_profiles = {
        feature: group.set_index(
            "user_id"
        ).reindex(users)

        for feature, group in profiles.groupby(
            "feature",
            sort=False,
            observed=True,
        )
    }

    occurrence_family_sums: dict[tuple[str, str], np.ndarray] = {}
    occurrence_family_counts: dict[tuple[str, str], np.ndarray] = {}
    magnitude_family_sums: dict[tuple[str, str], np.ndarray] = {}
    magnitude_family_counts: dict[tuple[str, str], np.ndarray] = {}

    families_by_group = families_by_source_group(features)
    group_weights = source_group_weights(features)

    population_fallback_count = np.zeros(
        row_count,
        dtype=np.int32,
    )

    hybrid_profile_count = np.zeros(
        row_count,
        dtype=np.int32,
    )

    low_confidence_count = np.zeros(
        row_count,
        dtype=np.int32,
    )

    unsupported_count = np.zeros(
        row_count,
        dtype=np.int32,
    )

    per_feature_occurrence = {}
    per_feature_magnitude = {}

    for feature in features:

        if is_calendar_feature(feature):
            continue

        if feature not in indexed_profiles:

            unsupported_count += observed.astype(
                np.int32
            )

            continue

        values = panel[feature].to_numpy(
            dtype=float,
            copy=False,
        )

        validate_feature_domain_values(feature, values)

        occurrence_mask, magnitude_mask = (
            feature_applicability_masks(
                panel,
                feature,
                values,
            )
        )

        scoring_occurrence_mask = (
            occurrence_mask & observed
        )

        scoring_magnitude_mask = (
            magnitude_mask & observed
        )

        group_name = feature_group(feature)
        family_key = (group_name, feature_family(feature))
        if family_key not in occurrence_family_sums:
            occurrence_family_sums[family_key] = np.zeros(row_count, dtype=float)
            occurrence_family_counts[family_key] = np.zeros(row_count, dtype=np.int32)
            magnitude_family_sums[family_key] = np.zeros(row_count, dtype=float)
            magnitude_family_counts[family_key] = np.zeros(row_count, dtype=np.int32)

        profile = indexed_profiles[feature]

        feature_occurrence_scores = np.full(
            row_count,
            np.nan,
            dtype=float,
        )

        feature_magnitude_scores = np.full(
            row_count,
            np.nan,
            dtype=float,
        )

        # ----------------------------------------------------
        # OCCURRENCE SCORE
        # ----------------------------------------------------

        if is_count_feature(feature):

            probability = pd.to_numeric(
                profile[
                    "effective_occurrence_probability"
                ],
                errors="coerce",
            ).to_numpy(dtype=float)

            valid_occurrence = (
                scoring_occurrence_mask
                & np.isfinite(probability)
            )

            if valid_occurrence.any():

                p = np.clip(
                    probability[valid_occurrence],
                    OCCURRENCE_MIN_PROBABILITY,
                    OCCURRENCE_MAX_PROBABILITY,
                )

                event_probability = np.where(
                    values[valid_occurrence] > 0,
                    p,
                    1.0 - p,
                )

                scores = np.minimum(
                    -np.log(event_probability),
                    OCCURRENCE_NLL_CAP,
                )

                occurrence_family_sums[family_key][valid_occurrence] += scores
                occurrence_family_counts[family_key][valid_occurrence] += 1

                feature_occurrence_scores[
                    valid_occurrence
                ] = scores

        # ----------------------------------------------------
        # MAGNITUDE SCORE
        # ----------------------------------------------------

        q05 = pd.to_numeric(
            profile["effective_q05"],
            errors="coerce",
        ).to_numpy(dtype=float)

        q25 = pd.to_numeric(
            profile["effective_q25"],
            errors="coerce",
        ).to_numpy(dtype=float)

        median = pd.to_numeric(
            profile["effective_median"],
            errors="coerce",
        ).to_numpy(dtype=float)

        q75 = pd.to_numeric(
            profile["effective_q75"],
            errors="coerce",
        ).to_numpy(dtype=float)

        q95 = pd.to_numeric(
            profile["effective_q95"],
            errors="coerce",
        ).to_numpy(dtype=float)

        valid_magnitude = (
            scoring_magnitude_mask
            & np.isfinite(values)
            & np.isfinite(q05)
            & np.isfinite(q25)
            & np.isfinite(median)
            & np.isfinite(q75)
            & np.isfinite(q95)
        )

        if valid_magnitude.any():

            scores = calculate_magnitude_deviation(
                values[valid_magnitude],
                q05[valid_magnitude],
                q25[valid_magnitude],
                median[valid_magnitude],
                q75[valid_magnitude],
                q95[valid_magnitude],
                feature,
            )

            finite = np.isfinite(scores)

            positions = (
                np.flatnonzero(valid_magnitude)[finite]
            )

            magnitude_family_sums[family_key][positions] += scores[finite]
            magnitude_family_counts[family_key][positions] += 1

            feature_magnitude_scores[positions] = (
                scores[finite]
            )

        # ----------------------------------------------------
        # PROFILE EVIDENCE DIAGNOSTICS
        # ----------------------------------------------------

        applies = (
            observed
            & (occurrence_mask | magnitude_mask)
        )

        source = (
            profile["profile_source"]
            .astype("string")
            .fillna("unavailable")
            .to_numpy()
        )

        confidence = (
            profile["profile_confidence"]
            .astype("string")
            .fillna("low")
            .to_numpy()
        )

        population_fallback_count += (
            applies
            & (source == "population_fallback")
        ).astype(np.int32)

        hybrid_profile_count += (
            applies
            & (source == "hybrid")
        ).astype(np.int32)

        low_confidence_count += (
            applies
            & (confidence == "low")
        ).astype(np.int32)

        has_score = (
            np.isfinite(feature_occurrence_scores)
            | np.isfinite(feature_magnitude_scores)
        )

        unsupported_count += (
            applies & ~has_score
        ).astype(np.int32)

        per_feature_occurrence[feature] = (
            feature_occurrence_scores
        )

        per_feature_magnitude[feature] = (
            feature_magnitude_scores
        )

    # --------------------------------------------------------
    # BUILD DAILY OUTPUT
    # --------------------------------------------------------

    output = panel[
        [
            "user_id",
            "date",
            "has_observed_events",
        ]
    ].copy()

    occurrence_columns = []
    magnitude_columns = []
    occurrence_family_count_columns = []
    magnitude_family_count_columns = []
    occurrence_group_values: dict[str, np.ndarray] = {}
    magnitude_group_values: dict[str, np.ndarray] = {}

    for group_name in FEATURE_GROUPS:
        family_occurrence_values = []
        family_magnitude_values = []

        for family_name in families_by_group[group_name]:
            key = (group_name, family_name)
            if key not in occurrence_family_sums:
                continue

            occ = np.divide(
                occurrence_family_sums[key],
                occurrence_family_counts[key],
                out=np.full(row_count, np.nan),
                where=occurrence_family_counts[key] > 0,
            )
            mag = np.divide(
                magnitude_family_sums[key],
                magnitude_family_counts[key],
                out=np.full(row_count, np.nan),
                where=magnitude_family_counts[key] > 0,
            )
            family_occurrence_values.append(occ)
            family_magnitude_values.append(mag)

        occurrence_matrix = (
            np.column_stack(family_occurrence_values)
            if family_occurrence_values
            else np.empty((row_count, 0), dtype=float)
        )
        magnitude_matrix = (
            np.column_stack(family_magnitude_values)
            if family_magnitude_values
            else np.empty((row_count, 0), dtype=float)
        )

        occurrence_group, occurrence_family_count = top_k_row_mean(
            occurrence_matrix,
            FAMILY_TOP_K,
        )
        magnitude_group, magnitude_family_count = top_k_row_mean(
            magnitude_matrix,
            FAMILY_TOP_K,
        )

        occurrence_group_values[group_name] = occurrence_group
        magnitude_group_values[group_name] = magnitude_group

        occurrence_column = f"occurrence_{group_name}"
        magnitude_column = f"magnitude_{group_name}"
        occurrence_count_column = (
            f"occurrence_family_count_{group_name}"
        )
        magnitude_count_column = (
            f"magnitude_family_count_{group_name}"
        )
        output[occurrence_column] = occurrence_group
        output[magnitude_column] = magnitude_group
        output[occurrence_count_column] = occurrence_family_count
        output[magnitude_count_column] = magnitude_family_count
        occurrence_columns.append(occurrence_column)
        magnitude_columns.append(magnitude_column)
        occurrence_family_count_columns.append(
            occurrence_count_column
        )
        magnitude_family_count_columns.append(
            magnitude_count_column
        )

    def fixed_weight_group_score(
        group_values: dict[str, np.ndarray],
    ) -> tuple[np.ndarray, np.ndarray]:
        weighted_total = np.zeros(row_count, dtype=float)
        available_weight = np.zeros(row_count, dtype=float)
        for group_name, group_score in group_values.items():
            valid_group = np.isfinite(group_score)
            weight = group_weights[group_name]
            weighted_total += np.where(valid_group, group_score * weight, 0.0)
            available_weight += valid_group.astype(float) * weight
        # Do not renormalize sparse days to 100%: a single available group
        # cannot dominate the final score. Coverage is reported separately.
        score = np.where(available_weight > 0, weighted_total, np.nan)
        return score, available_weight

    output["occurrence_raw"], output["occurrence_group_coverage"] = (
        fixed_weight_group_score(occurrence_group_values)
    )
    output["magnitude_raw"], output["magnitude_group_coverage"] = (
        fixed_weight_group_score(magnitude_group_values)
    )

    output[
        "population_fallback_feature_count"
    ] = population_fallback_count

    output[
        "hybrid_profile_feature_count"
    ] = hybrid_profile_count

    output[
        "low_confidence_feature_count"
    ] = low_confidence_count

    output[
        "unsupported_feature_count"
    ] = unsupported_count

    # Per-feature scores provide traceable evidence.
    for feature, scores in per_feature_occurrence.items():

        output[
            f"feature_occurrence__{feature}"
        ] = scores

    for feature, scores in per_feature_magnitude.items():

        output[
            f"feature_magnitude__{feature}"
        ] = scores

    # No observed activity means no daily behavioral score.
    score_columns = (
        occurrence_columns
        + magnitude_columns
        + [
            "occurrence_raw",
            "magnitude_raw",
        ]
    )

    output.loc[
        ~observed,
        score_columns,
    ] = np.nan

    missing_active = (
        observed
        & output[
            [
                "occurrence_raw",
                "magnitude_raw",
            ]
        ].isna().all(axis=1).to_numpy()
    )

    if missing_active.any():

        examples = output.loc[
            missing_active,
            ["user_id", "date"],
        ].head(10).to_dict("records")

        raise RuntimeError(
            f"{int(missing_active.sum())} observed user-days "
            "have no usable profile evidence. "
            f"Examples: {examples}"
        )

    return output


# ============================================================================
# EMPIRICAL PERCENTILE CALIBRATION
# ============================================================================

def empirical_percentile(
    values: np.ndarray,
    reference: np.ndarray,
) -> np.ndarray:
    """Tie-aware empirical mid-rank percentile against a frozen reference.

    For finite value x, return
    ``(count(reference < x) + 0.5 * count(reference == x)) / reference_count``.
    Missing/non-finite values remain NaN.
    """

    values = np.asarray(
        values,
        dtype=float,
    )

    reference = np.sort(
        np.asarray(
            reference,
            dtype=float,
        )[np.isfinite(reference)]
    )

    if reference.size == 0:
        raise ValueError(
            "Cannot calibrate against an empty reference."
        )

    result = np.full(
        values.shape,
        np.nan,
        dtype=float,
    )

    valid = np.isfinite(values)

    left = np.searchsorted(
        reference,
        values[valid],
        side="left",
    )

    right = np.searchsorted(
        reference,
        values[valid],
        side="right",
    )

    result[valid] = (
        (left + right)
        / (2.0 * reference.size)
    )

    return result


def build_group_percentile_references(
    reference_scores: pd.DataFrame,
) -> dict[str, dict[str, np.ndarray]]:
    """Freeze sorted source-group score references from scored Train rows."""
    references: dict[str, dict[str, np.ndarray]] = {
        channel: {}
        for channel in ("occurrence", "magnitude")
    }

    for channel in references:
        for group in FEATURE_GROUPS:
            column = f"{channel}_{group}"
            if column not in reference_scores.columns:
                continue
            values = pd.to_numeric(
                reference_scores[column],
                errors="coerce",
            ).to_numpy(dtype=float)
            values = values[np.isfinite(values)]
            if values.size:
                references[channel][group] = np.sort(values)
    return references


def build_train_reference_scores(
    train: pd.DataFrame,
    features: list[str],
    folds: int = TRAIN_REFERENCE_FOLDS,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build chronological out-of-sample Train source-group raw scores.

    Unique Train dates are split into contiguous blocks. Each holdout block is
    scored with profiles fitted on strictly earlier Train blocks using an
    expanding window. There is no same-day, future-row, Validation, or Test
    information in any fitted profile or score. Users not yet observed in the
    fitting window are excluded from that fold's holdout support.
    """
    validate_feature_schema(features)

    behavioral_features = [
        feature
        for feature in features
        if not is_calendar_feature(feature)
    ]
    if not behavioral_features:
        raise ValueError(
            "Cannot build Train reference scores without behavioral features."
        )
    if int(folds) < 1:
        raise ValueError("Train reference folds must be at least 1.")

    required_columns = {
        "user_id",
        "date",
        "has_observed_events",
        *behavioral_features,
    }
    missing = sorted(required_columns - set(train.columns))
    if missing:
        raise ValueError(
            f"Train reference scoring requires columns: {missing}"
        )

    dates = np.sort(
        pd.to_datetime(train["date"]).dt.normalize().unique()
    )
    if len(dates) < 2:
        raise ValueError(
            "Chronological out-of-sample Train references require at least "
            "two unique dates."
        )

    folds_used = min(int(folds), len(dates) - 1)
    date_blocks = np.array_split(dates, folds_used + 1)
    row_dates = pd.to_datetime(train["date"]).dt.normalize()
    observed_mask = _support_boolean_mask(
        train["has_observed_events"],
        "has_observed_events",
    )
    raw_group_columns = [
        f"{channel}_{group}"
        for channel in ("occurrence", "magnitude")
        for group in FEATURE_GROUPS
    ]
    reference_frames = []
    fold_details = []

    for fold_index in range(1, folds_used + 1):
        fit_end = pd.Timestamp(date_blocks[fold_index - 1][-1])
        score_start = pd.Timestamp(date_blocks[fold_index][0])
        score_end = pd.Timestamp(date_blocks[fold_index][-1])

        fit_mask = row_dates <= fit_end
        score_mask = (
            (row_dates > fit_end)
            & (row_dates <= score_end)
            & observed_mask
        )
        fit_panel = train.loc[fit_mask].reset_index(drop=True)
        score_panel = train.loc[score_mask].reset_index(drop=True)

        if fit_panel.empty or score_panel.empty:
            continue

        fit_users = set(
            fit_panel["user_id"].astype(str).unique()
        )
        score_users = score_panel["user_id"].astype(str)
        score_panel = score_panel.loc[
            score_users.isin(fit_users)
        ].reset_index(drop=True)
        if score_panel.empty:
            continue

        profiles = build_personal_profiles(
            fit_panel,
            behavioral_features,
        )
        scored = calculate_daily_scores(
            score_panel,
            profiles,
            behavioral_features,
        )

        fold_frame = scored[
            [
                "user_id",
                "date",
                "has_observed_events",
                *raw_group_columns,
            ]
        ].copy()
        fold_frame["reference_fold"] = fold_index
        reference_frames.append(fold_frame)

        finite_reference_counts = {
            column: int(
                np.isfinite(
                    pd.to_numeric(
                        fold_frame[column],
                        errors="coerce",
                    ).to_numpy(dtype=float)
                ).sum()
            )
            for column in raw_group_columns
        }
        fold_details.append({
            "fold": fold_index,
            "fit_date_start": str(
                pd.Timestamp(fit_panel["date"].min()).date()
            ),
            "fit_date_end": str(fit_end.date()),
            "score_date_start": str(score_start.date()),
            "score_date_end": str(score_end.date()),
            "fit_rows": int(len(fit_panel)),
            "score_rows": int(len(fold_frame)),
            "score_users": int(fold_frame["user_id"].nunique()),
            "finite_reference_counts": finite_reference_counts,
        })

        del fit_panel, score_panel, profiles, scored

    if not reference_frames:
        raise RuntimeError(
            "No chronological out-of-sample Train reference scores were built."
        )

    reference_scores = pd.concat(
        reference_frames,
        ignore_index=True,
    )
    metadata = {
        "method": (
            "expanding-window chronological out-of-sample Train profiles "
            "and source-group scores"
        ),
        "reference_source": "Train only",
        "same_day_or_future_rows_used_for_profiles": False,
        "validation_or_test_used": False,
        "folds_requested": int(folds),
        "folds_used": int(len(fold_details)),
        "scored_rows": int(len(reference_scores)),
        "score_date_start": str(
            pd.Timestamp(reference_scores["date"].min()).date()
        ),
        "score_date_end": str(
            pd.Timestamp(reference_scores["date"].max()).date()
        ),
        "fold_details": fold_details,
    }
    return reference_scores, metadata


def build_train_group_percentile_references(
    train: pd.DataFrame,
    features: list[str],
    folds: int = TRAIN_REFERENCE_FOLDS,
    include_metadata: bool = False,
) -> (
    dict[str, dict[str, np.ndarray]]
    | tuple[dict[str, dict[str, np.ndarray]], dict[str, Any]]
):
    reference_scores, metadata = build_train_reference_scores(
        train,
        features,
        folds=folds,
    )
    references = build_group_percentile_references(reference_scores)
    if include_metadata:
        return references, metadata
    return references


def _calibration_group_weights(
    features: list[str] | None,
) -> dict[str, float]:
    if features is not None:
        validate_feature_schema(features)
        selected = list(features)
    else:
        selected = [
            feature
            for feature in CANONICAL_RETAINED_FEATURES
            if not is_calendar_feature(feature)
        ]
    if not selected:
        raise ValueError(
            "Calibration requires behavioral features or the canonical "
            "Layer 1 feature manifest."
        )
    return source_group_weights(selected)


def validate_frozen_group_percentile_references(
    references: dict[str, dict[str, np.ndarray]] | None,
) -> None:
    """Require an explicit, non-empty frozen Train reference mapping."""
    if references is None:
        raise ValueError(
            "Explicit frozen Train-derived source-group percentile references "
            "are required. Build them with "
            "build_train_group_percentile_references; deriving calibration "
            "references from Validation or Test is not permitted."
        )
    if not isinstance(references, dict):
        raise ValueError(
            "Frozen Train-derived group percentile references must be a "
            "mapping keyed by occurrence and magnitude channels."
        )

    usable_reference = False
    for channel, channel_references in references.items():
        if channel not in {"occurrence", "magnitude"}:
            raise ValueError(
                f"Unknown source-group percentile channel: {channel}"
            )
        if not isinstance(channel_references, dict):
            raise ValueError(
                f"Channel {channel} group references must be a mapping."
            )
        for group, reference in channel_references.items():
            if group not in FEATURE_GROUPS:
                raise ValueError(
                    f"Unknown source-group percentile reference: {group}"
                )
            values = np.asarray(reference, dtype=float)
            if np.isfinite(values).any():
                usable_reference = True

    if not usable_reference:
        raise ValueError(
            "Explicit frozen Train-derived source-group percentile references "
            "must contain at least one finite reference array."
        )


def apply_group_percentile_calibration(
    frame: pd.DataFrame,
    references: dict[str, dict[str, np.ndarray]],
    features: list[str] | None = None,
) -> pd.DataFrame:
    """Map raw source-group scores to frozen Train percentile references.

    All raw group scores, family counts, coverage, availability, and support
    columns are preserved unchanged. Missing group references, constant
    (degenerate) references, or unavailable raw group scores remain NaN and
    are never zero-filled or assigned a neutral percentile. Constant
    references are marked unavailable and excluded from aggregation weights.
    """
    validate_frozen_group_percentile_references(references)
    calibrated = frame.copy()
    group_weights = _calibration_group_weights(features)

    for channel in ("occurrence", "magnitude"):
        channel_reference = references.get(channel, {})
        weighted_total = np.zeros(len(calibrated), dtype=float)
        available_weight = np.zeros(len(calibrated), dtype=float)

        for group in FEATURE_GROUPS:
            raw_column = f"{channel}_{group}"
            percentile_column = f"{raw_column}_percentile"
            availability_column = f"{percentile_column}_available"
            constant_column = f"{raw_column}_reference_constant"
            if raw_column in calibrated.columns:
                raw_values = pd.to_numeric(
                    calibrated[raw_column],
                    errors="coerce",
                ).to_numpy(dtype=float)
            else:
                raw_values = np.full(len(calibrated), np.nan)

            reference = channel_reference.get(group)
            if reference is None:
                finite_reference = np.asarray([], dtype=float)
            else:
                reference_array = np.asarray(reference, dtype=float)
                finite_reference = reference_array[
                    np.isfinite(reference_array)
                ]

            reference_constant = bool(
                finite_reference.size
                and np.all(finite_reference == finite_reference[0])
            )
            if finite_reference.size and not reference_constant:
                group_percentile = empirical_percentile(
                    raw_values,
                    finite_reference,
                )
            else:
                group_percentile = np.full(
                    len(calibrated),
                    np.nan,
                    dtype=float,
                )

            valid = np.isfinite(group_percentile)
            calibrated[percentile_column] = group_percentile
            calibrated[availability_column] = valid
            calibrated[constant_column] = np.full(
                len(calibrated),
                reference_constant,
                dtype=bool,
            )
            weight = group_weights[group]
            weighted_total += np.where(
                valid,
                group_percentile * weight,
                0.0,
            )
            available_weight += (
                valid.astype(float) * weight
            )

        calibrated[f"{channel}_group_percentile_coverage"] = (
            available_weight
        )
        calibrated[f"{channel}_raw_percentile"] = np.divide(
            weighted_total,
            available_weight,
            out=np.full(len(calibrated), np.nan, dtype=float),
            where=available_weight > 0,
        )
        calibrated[f"{channel}_raw_percentile_available"] = (
            available_weight > 0
        )

    occurrence = calibrated["occurrence_raw_percentile"].to_numpy(
        dtype=float
    )
    magnitude = calibrated["magnitude_raw_percentile"].to_numpy(
        dtype=float
    )
    occurrence_valid = np.isfinite(occurrence)
    magnitude_valid = np.isfinite(magnitude)

    weighted_sum = (
        OCCURRENCE_WEIGHT * np.where(occurrence_valid, occurrence, 0.0)
        + MAGNITUDE_WEIGHT * np.where(magnitude_valid, magnitude, 0.0)
    )
    available_weight = (
        OCCURRENCE_WEIGHT * occurrence_valid.astype(float)
        + MAGNITUDE_WEIGHT * magnitude_valid.astype(float)
    )
    calibrated["personal_daily_score"] = np.divide(
        weighted_sum,
        available_weight,
        out=np.full(len(calibrated), np.nan),
        where=available_weight > 0,
    )

    if "has_observed_events" in calibrated.columns:
        observed = _support_boolean_mask(
            calibrated["has_observed_events"],
            "has_observed_events",
        )
        calibrated.loc[~observed, "personal_daily_score"] = np.nan
    return calibrated


def calibrate_daily_scores(
    validation: pd.DataFrame,
    test: pd.DataFrame,
    references: dict[str, dict[str, np.ndarray]] | None = None,
    features: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Calibrate daily scores with explicit frozen Train references.

    ``references`` is required and must come from
    ``build_train_group_percentile_references``. There is deliberately no
    Validation- or Test-derived fallback.
    """
    validate_frozen_group_percentile_references(references)

    calibrated_validation = apply_group_percentile_calibration(
        validation,
        references,
        features=features,
    )
    calibrated_test = apply_group_percentile_calibration(
        test,
        references,
        features=features,
    )
    return calibrated_validation, calibrated_test


# ============================================================================
# SEVEN-DAY TEMPORAL WINDOWS
# ============================================================================

def build_temporal_windows(
    daily_scores: pd.DataFrame,
) -> pd.DataFrame:

    def summarize_window(
        sample: np.ndarray,
    ) -> tuple[float, float, float, int]:
        finite = sample[np.isfinite(sample)]
        if finite.size:
            maximum = float(finite.max())
            mean = float(finite.mean())
            score = (
                WINDOW_MAX_WEIGHT * maximum
                + WINDOW_MEAN_WEIGHT * mean
            )
            return maximum, mean, score, int(finite.size)
        return np.nan, np.nan, np.nan, 0

    raw_group_columns = [
        f"{channel}_{group}"
        for channel in ("occurrence", "magnitude")
        for group in FEATURE_GROUPS
        if f"{channel}_{group}" in daily_scores.columns
    ]
    percentile_group_columns = [
        f"{column}_percentile"
        for column in raw_group_columns
        if f"{column}_percentile" in daily_scores.columns
    ]
    family_count_columns = [
        f"{channel}_family_count_{group}"
        for channel in ("occurrence", "magnitude")
        for group in FEATURE_GROUPS
        if f"{channel}_family_count_{group}" in daily_scores.columns
    ]

    records = []

    for user_id, user_frame in daily_scores.groupby(
        "user_id",
        sort=False,
        observed=True,
    ):

        user_frame = (
            user_frame.sort_values(
                "date",
                kind="mergesort",
            )
            .reset_index(drop=True)
        )

        dates = user_frame[
            "date"
        ].to_numpy(dtype="datetime64[ns]")

        scores = user_frame[
            "personal_daily_score"
        ].to_numpy(dtype=float)

        raw_arrays = {
            column: pd.to_numeric(
                user_frame[column],
                errors="coerce",
            ).to_numpy(dtype=float)
            for column in raw_group_columns
        }
        percentile_arrays = {
            column: pd.to_numeric(
                user_frame[column],
                errors="coerce",
            ).to_numpy(dtype=float)
            for column in percentile_group_columns
        }
        family_count_arrays = {
            column: pd.to_numeric(
                user_frame[column],
                errors="coerce",
            ).to_numpy(dtype=float)
            for column in family_count_columns
        }

        if len(user_frame) < WINDOW_SIZE:
            continue

        gaps = (
            np.diff(dates)
            .astype("timedelta64[D]")
            .astype(int)
        )

        if (gaps != 1).any():
            raise ValueError(
                f"Non-contiguous daily panel for user {user_id}."
            )

        for end in range(
            WINDOW_SIZE - 1,
            len(user_frame),
        ):

            start = end - WINDOW_SIZE + 1

            sample = scores[
                start:end + 1
            ]

            maximum, mean, score, _ = summarize_window(sample)

            record = {
                "user_id": str(user_id),

                "window_start_date": pd.Timestamp(
                    dates[start]
                ),

                "window_end_date": pd.Timestamp(
                    dates[end]
                ),

                "window_max_daily_score": maximum,
                "window_mean_daily_score": mean,
                "personal_window_score": score,
            }

            # Preserve independent source-group evidence alongside the
            # compatibility scalar. Every group and channel is aggregated
            # separately with the same frozen window max/mean rule.
            for column, array in raw_arrays.items():
                _, _, group_score, valid_days = summarize_window(
                    array[start:end + 1]
                )
                record[f"{column}_window_score"] = group_score
                record[f"{column}_window_available"] = bool(valid_days)

            for column, array in percentile_arrays.items():
                maximum, mean, group_score, valid_days = (
                    summarize_window(array[start:end + 1])
                )
                record[f"{column}_window_score"] = group_score
                record[f"{column}_window_max"] = maximum
                record[f"{column}_window_mean"] = mean
                record[f"{column}_window_available"] = bool(valid_days)
                record[f"{column}_window_valid_days"] = valid_days

            for column, array in family_count_arrays.items():
                counts = array[start:end + 1]
                finite_counts = counts[np.isfinite(counts)]
                if finite_counts.size:
                    record[f"{column}_window_mean"] = float(
                        finite_counts.mean()
                    )
                    record[f"{column}_window_max"] = float(
                        finite_counts.max()
                    )
                else:
                    record[f"{column}_window_mean"] = np.nan
                    record[f"{column}_window_max"] = np.nan

            records.append(record)

    result = pd.DataFrame.from_records(
        records
    )

    if result.empty:
        raise RuntimeError(
            "No temporal windows were generated."
        )

    return result


# ============================================================================
# VALIDATION-ONLY THRESHOLDS
# ============================================================================

def build_validation_thresholds(
    validation_windows: pd.DataFrame,
) -> dict[str, float]:

    scores = validation_windows[
        "personal_window_score"
    ].to_numpy(dtype=float)

    scores = scores[
        np.isfinite(scores)
    ]

    if not scores.size:
        raise ValueError(
            "No valid Validation window scores."
        )

    return {
        f"q{quantile * 100:g}": float(
            np.quantile(scores, quantile)
        )
        for quantile in ALERT_QUANTILES
    }


def apply_thresholds(
    windows: pd.DataFrame,
    thresholds: dict[str, float],
) -> pd.DataFrame:

    result = windows.copy()

    scores = result[
        "personal_window_score"
    ].to_numpy(dtype=float)

    for name, threshold in thresholds.items():

        result[f"alert_{name}"] = (
            np.isfinite(scores)
            & (scores >= threshold)
        )

    return result


# ============================================================================
# REPORTING HELPERS
# ============================================================================

def distribution_summary(
    values: pd.Series,
) -> dict[str, Any]:

    numeric = (
        pd.to_numeric(
            values,
            errors="coerce",
        )
        .dropna()
    )

    if numeric.empty:
        return {"count": 0}

    quantiles = numeric.quantile([
        0.50,
        0.90,
        0.95,
        0.99,
    ])

    return {
        "count": int(numeric.size),

        "mean": float(
            numeric.mean()
        ),

        "std": float(
            numeric.std(ddof=0)
        ),

        "median": float(
            quantiles.loc[0.50]
        ),

        "q90": float(
            quantiles.loc[0.90]
        ),

        "q95": float(
            quantiles.loc[0.95]
        ),

        "q99": float(
            quantiles.loc[0.99]
        ),

        "maximum": float(
            numeric.max()
        ),
    }


def json_safe(value: Any) -> Any:

    if isinstance(value, dict):

        return {
            str(key): json_safe(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):

        return [
            json_safe(item)
            for item in value
        ]

    if isinstance(value, np.integer):
        return int(value)

    if isinstance(value, np.floating):

        return (
            float(value)
            if np.isfinite(value)
            else None
        )

    if isinstance(value, np.bool_):
        return bool(value)

    if value is pd.NA:
        return None

    if isinstance(value, float) and np.isnan(value):
        return None

    return value


# ============================================================================
# SAFE OUTPUT WRITING
# ============================================================================

def save_frame(
    frame: pd.DataFrame,
    path: Path,
    overwrite: bool,
) -> None:

    if path.exists() and not overwrite:
        raise FileExistsError(
            f"Output already exists: {path}. "
            "Use --overwrite explicitly."
        )

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = path.with_name(
        path.name + ".partial"
    )

    if temporary.exists():
        raise FileExistsError(
            f"Temporary output already exists: {temporary}"
        )

    try:

        frame.to_csv(
            temporary,
            index=False,
            compression="gzip",
            date_format="%Y-%m-%d",
            float_format="%.10g",
        )

        temporary.replace(path)

    except Exception:

        temporary.unlink(
            missing_ok=True
        )

        raise


def save_json(
    data: dict[str, Any],
    path: Path,
    overwrite: bool,
) -> None:

    if path.exists() and not overwrite:
        raise FileExistsError(
            f"Output already exists: {path}. "
            "Use --overwrite explicitly."
        )

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = path.with_name(
        path.name + ".partial"
    )

    if temporary.exists():
        raise FileExistsError(
            f"Temporary output already exists: {temporary}"
        )

    try:

        with temporary.open(
            "w",
            encoding="utf-8",
        ) as stream:

            json.dump(
                json_safe(data),
                stream,
                indent=2,
                ensure_ascii=False,
                allow_nan=False,
            )

        temporary.replace(path)

    except Exception:

        temporary.unlink(
            missing_ok=True
        )

        raise


# ============================================================================
# OUTPUT VALIDATION
# ============================================================================

def validate_daily_scores(
    frame: pd.DataFrame,
    split_name: str,
) -> None:

    required = {
        "user_id",
        "date",
        "has_observed_events",
        "occurrence_raw",
        "magnitude_raw",
        "personal_daily_score",
    }

    missing = (
        required - set(frame.columns)
    )

    if missing:
        raise RuntimeError(
            f"{split_name} output missing columns: "
            f"{sorted(missing)}"
        )

    observed = frame[
        "has_observed_events"
    ].to_numpy(dtype=bool)

    scores = frame[
        "personal_daily_score"
    ].to_numpy(dtype=float)

    if not np.isfinite(scores[observed]).all():
        raise RuntimeError(
            f"{split_name} has observed days without scores."
        )

    if not np.isnan(scores[~observed]).all():
        raise RuntimeError(
            f"{split_name} inactive days unexpectedly have scores."
        )

    if (
        (scores[observed] < 0)
        | (scores[observed] > 1)
    ).any():

        raise RuntimeError(
            f"{split_name} scores are outside [0, 1]."
        )


# ============================================================================
# MAIN PIPELINE
# ============================================================================

def run(
    overwrite: bool = False,
) -> dict[str, Any]:

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_paths = [
        PROFILE_PATH,
        VALIDATION_DAILY_PATH,
        TEST_DAILY_PATH,
        VALIDATION_WINDOWS_PATH,
        TEST_WINDOWS_PATH,
        REPORT_PATH,
    ]

    if not overwrite:

        existing = [
            str(path)
            for path in output_paths
            if path.exists()
        ]

        if existing:

            raise FileExistsError(
                "Existing Personal Profile outputs found. "
                "Use --overwrite to replace them:\n"
                + "\n".join(existing)
            )

    # --------------------------------------------------------
    # FEATURE MANIFEST
    # --------------------------------------------------------

    features = load_feature_manifest()

    behavioral_features = [
        feature
        for feature in features
        if not is_calendar_feature(feature)
    ]

    if not behavioral_features:
        raise ValueError(
            "No behavioral features in retained_features."
        )

    # --------------------------------------------------------
    # TRAIN: PROFILE CONSTRUCTION
    # --------------------------------------------------------

    train = load_panel(
        TRAIN_PANEL,
        features,
        TRAIN_START,
        TRAIN_END,
    )

    profiles = build_personal_profiles(
        train,
        behavioral_features,
    )

    train_summary = {
        "rows": int(len(train)),

        "users": int(
            train["user_id"].nunique()
        ),

        "date_start": TRAIN_START,
        "date_end": TRAIN_END,

        "manifest_features": int(
            len(features)
        ),

        "behavioral_features": int(
            len(behavioral_features)
        ),

        "profile_rows": int(
            len(profiles)
        ),
    }

    (
        group_percentile_references,
        reference_metadata,
    ) = build_train_group_percentile_references(
        train,
        behavioral_features,
        include_metadata=True,
    )

    del train

    # --------------------------------------------------------
    # VALIDATION: FROZEN TRAIN PROFILES
    # --------------------------------------------------------

    validation = load_panel(
        VALIDATION_PANEL,
        features,
        VALIDATION_START,
        VALIDATION_END,
    )

    validation_daily = calculate_daily_scores(
        validation,
        profiles,
        behavioral_features,
    )

    del validation

    # --------------------------------------------------------
    # TEST: FROZEN TRAIN PROFILES
    # --------------------------------------------------------

    test = load_panel(
        TEST_PANEL,
        features,
        TEST_START,
        TEST_END,
    )

    test_daily = calculate_daily_scores(
        test,
        profiles,
        behavioral_features,
    )

    del test

    # --------------------------------------------------------
    # FROZEN TRAIN-REFERENCE PERCENTILE CALIBRATION
    # --------------------------------------------------------

    validation_daily, test_daily = (
        calibrate_daily_scores(
            validation_daily,
            test_daily,
            references=group_percentile_references,
            features=behavioral_features,
        )
    )

    validate_daily_scores(
        validation_daily,
        "Validation",
    )

    validate_daily_scores(
        test_daily,
        "Test",
    )

    # --------------------------------------------------------
    # TEMPORAL WINDOWS
    # --------------------------------------------------------

    validation_windows = (
        build_temporal_windows(
            validation_daily
        )
    )

    test_windows = (
        build_temporal_windows(
            test_daily
        )
    )

    # Thresholds are derived exclusively from Validation.
    thresholds = build_validation_thresholds(
        validation_windows
    )

    validation_windows = apply_thresholds(
        validation_windows,
        thresholds,
    )

    test_windows = apply_thresholds(
        test_windows,
        thresholds,
    )

    # --------------------------------------------------------
    # PROFILE DISTRIBUTIONS
    # --------------------------------------------------------

    profile_source_counts = {
        str(key): int(value)

        for key, value in profiles[
            "profile_source"
        ].value_counts(
            dropna=False
        ).items()
    }

    confidence_counts = {
        str(key): int(value)

        for key, value in profiles[
            "profile_confidence"
        ].value_counts(
            dropna=False
        ).items()
    }

    feature_counts = {
        group: int(
            sum(
                feature_group(feature) == group
                for feature in behavioral_features
            )
        )

        for group in FEATURE_GROUPS
    }

    constant_group_references = [
        f"{channel}_{group}"
        for channel, channel_references in (
            group_percentile_references.items()
        )
        for group, reference in channel_references.items()
        if reference.size and np.all(reference == reference[0])
    ]

    # --------------------------------------------------------
    # SAVE OUTPUTS
    # --------------------------------------------------------

    save_frame(
        profiles,
        PROFILE_PATH,
        overwrite,
    )

    save_frame(
        validation_daily,
        VALIDATION_DAILY_PATH,
        overwrite,
    )

    save_frame(
        test_daily,
        TEST_DAILY_PATH,
        overwrite,
    )

    save_frame(
        validation_windows,
        VALIDATION_WINDOWS_PATH,
        overwrite,
    )

    save_frame(
        test_windows,
        TEST_WINDOWS_PATH,
        overwrite,
    )

    # --------------------------------------------------------
    # REPORT
    # --------------------------------------------------------

    report = {

        "project": "InsiderThreatDetection",

        "dataset": "CERT r5.2",

        "method": (
            "Unsupervised Train-only "
            "user-specific behavioral profiling"
        ),

        "learning_policy": {

            "personal_profiles_source": "Train only",

            "population_reference_source": "Train only",

            "score_percentile_reference_source": "Train only",

            "validation_profile_updates": False,

            "test_profile_updates": False,

            "validation_percentile_reference_updates": False,

            "test_percentile_reference_updates": False,

            "incident_labels_loaded": False,

            "incident_labels_used": False,

            "online_adaptation": False,
        },

        "calibration": {

            "reference_source": "Train only",

            "method": (
                "frozen empirical source-group percentiles referenced to "
                "chronological out-of-sample Train scores"
            ),

            "references": reference_metadata,

            "validation_adaptation": False,

            "test_adaptation": False,

            "raw_group_scores_preserved": True,

            "group_percentile_columns": (
                "{occurrence,magnitude}_{group}_percentile"
            ),

            "group_percentile_coverage_columns": (
                "{occurrence,magnitude}_group_percentile_coverage"
            ),

            "group_percentile_availability_columns": (
                "{occurrence,magnitude}_{group}_percentile_available"
            ),

            "constant_reference_diagnostic_columns": (
                "{occurrence,magnitude}_{group}_reference_constant"
            ),

            "constant_reference_groups": constant_group_references,

            "constant_reference_policy": (
                "Constant source-group references are unavailable (NaN score, "
                "availability false), exclude their group weight, and are "
                "never represented by a neutral 0.5 percentile."
            ),

            "final_score_combination": (
                "Within each channel, available source-group percentiles "
                "are combined with fixed sqrt-family-count group weights "
                "normalized over available calibrated groups (missing "
                "groups remain explicit NaN and are never zero-filled). "
                "The occurrence and magnitude channel percentiles are then "
                "combined with the existing 0.45/0.55 weights normalized "
                "over available channel percentiles to form "
                "personal_daily_score."
            ),
        },

        "occurrence_policy": {

            "count_occurrence_domain": (
                "Observed active user-days only for non-weekend counts; "
                "identical eligibility mask is used for Train fitting and "
                "Validation/Test scoring"
            ),

            "weekend_occurrence_domain": (
                "All eligible observable weekend user-days, including "
                "explicit inactive zero rows, for weekend_event_count and the "
                "five source-specific weekend counts. Required source "
                "availability must be present; unavailable sources and rows "
                "outside observation history are excluded, never treated as "
                "zero or inferred from absence. Weekend magnitude remains "
                "positive observed activity only."
            ),

            "count_magnitude_domain": (
                "Positive eligible values only"
            ),

            "no_evidence_policy": (
                "Zero-positive personal history uses Train population rate; "
                "probabilities are bounded to [0.01, 0.99]"
            ),

            "population_magnitude_minimum_support": (
                MIN_POPULATION_MAGNITUDE_SAMPLES
            ),

            "population_prior_strength": (
                BETA_PRIOR_STRENGTH
            ),
        },

        "training": train_summary,

        "features": {

            "manifest_features": len(features),

            "behavioral_features": len(
                behavioral_features
            ),

            "feature_counts_by_group": feature_counts,

            "profile_source_counts": (
                profile_source_counts
            ),

            "profile_confidence_counts": (
                confidence_counts
            ),
        },

        "scoring": {

            "occurrence_weight": OCCURRENCE_WEIGHT,

            "magnitude_weight": MAGNITUDE_WEIGHT,

            "occurrence_probability_bounds": [
                OCCURRENCE_MIN_PROBABILITY,
                OCCURRENCE_MAX_PROBABILITY,
            ],

            "magnitude_quantile_shrinkage_strength": MAGNITUDE_PRIOR_STRENGTH,

            "magnitude_method": (
                "domain-aware robust median deviation: log1p with discrete "
                "count-step floor for non-negative features; original-domain "
                "robust deviation for signed and cyclic features"
            ),

            "feature_aggregation": (
                "within-family mean, then mean of up to top-2 available "
                "family scores per source group with no zero padding, then "
                "fixed sqrt-family-count group weights"
            ),

            "family_top_k": FAMILY_TOP_K,

            "family_aggregation_no_zero_padding": True,

            "available_family_counts_exposed": (
                "occurrence_family_count_{group} / "
                "magnitude_family_count_{group}"
            ),

            "independent_group_scores_exposed": (
                "occurrence_{group} / magnitude_{group}"
            ),

            "window_group_evidence_exposed_to_layer5": (
                "{occurrence,magnitude}_{group}_percentile_window_score, "
                "_window_available, _window_valid_days; raw "
                "{occurrence,magnitude}_{group}_window_score; and "
                "{occurrence,magnitude}_family_count_{group}_window_mean/max"
            ),

            "window_max_mean_weights": [WINDOW_MAX_WEIGHT, WINDOW_MEAN_WEIGHT],

            "daily_score_range": [0.0, 1.0],

            "window_days": WINDOW_SIZE,

            "percentile_calibration_source": (
                "Frozen chronological out-of-sample Train source-group "
                "references only"
            ),

            "final_daily_score_combination": (
                "source-group percentiles -> fixed-weight available-group "
                "channel percentiles -> 0.45 occurrence / 0.55 magnitude "
                "available-channel fusion"
            ),

            "threshold_calibration_source": (
                "Validation windows only"
            ),

            "thresholds": thresholds,
        },

        "validation": {

            "daily_rows": int(
                len(validation_daily)
            ),

            "windows": int(
                len(validation_windows)
            ),

            "daily_score_distribution": (
                distribution_summary(
                    validation_daily[
                        "personal_daily_score"
                    ]
                )
            ),

            "window_score_distribution": (
                distribution_summary(
                    validation_windows[
                        "personal_window_score"
                    ]
                )
            ),
        },

        "test": {

            "daily_rows": int(
                len(test_daily)
            ),

            "windows": int(
                len(test_windows)
            ),

            "daily_score_distribution": (
                distribution_summary(
                    test_daily[
                        "personal_daily_score"
                    ]
                )
            ),

            "window_score_distribution": (
                distribution_summary(
                    test_windows[
                        "personal_window_score"
                    ]
                )
            ),
        },

        "outputs": {

            "train_profiles": str(
                PROFILE_PATH
            ),

            "validation_daily": str(
                VALIDATION_DAILY_PATH
            ),

            "test_daily": str(
                TEST_DAILY_PATH
            ),

            "validation_windows": str(
                VALIDATION_WINDOWS_PATH
            ),

            "test_windows": str(
                TEST_WINDOWS_PATH
            ),

            "report": str(
                REPORT_PATH
            ),
        },
    }

    save_json(
        report,
        REPORT_PATH,
        overwrite,
    )

    # --------------------------------------------------------
    # CONSOLE SUMMARY
    # --------------------------------------------------------

    print("\n" + "=" * 72)
    print("PERSONAL PROFILE COMPLETED")
    print("=" * 72)

    print(
        f"Train users: {train_summary['users']:,}"
    )

    print(
        f"Behavioral features: {len(behavioral_features):,}"
    )

    print(
        f"Train profile rows: {len(profiles):,}"
    )

    print(
        "Validation daily rows/windows: "
        f"{len(validation_daily):,} / "
        f"{len(validation_windows):,}"
    )

    print(
        "Test daily rows/windows: "
        f"{len(test_daily):,} / "
        f"{len(test_windows):,}"
    )

    print("\nValidation-only thresholds:")

    for name, value in thresholds.items():

        print(
            f"  {name}: {value:.8f}"
        )

    print("\nProfile sources:")

    for name, count in profile_source_counts.items():

        print(
            f"  {name}: {count:,}"
        )

    print(
        "\nIncident labels loaded: NO"
        " | Test labels used: NO"
        " | Online adaptation: NO"
    )

    print(
        f"Outputs: {OUTPUT_DIR.resolve()}"
    )

    return report


# ============================================================================
# COMMAND-LINE INTERFACE
# ============================================================================

def parse_args() -> argparse.Namespace:

    parser = argparse.ArgumentParser(
        description=(
            "Build Train-only personal behavioral profiles "
            "and score CERT r5.2 panels."
        )
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help=(
            "Replace existing Personal Profile outputs."
        ),
    )

    return parser.parse_args()


def main() -> None:

    configure_logging()

    args = parse_args()

    run(
        overwrite=args.overwrite
    )


if __name__ == "__main__":

    main()