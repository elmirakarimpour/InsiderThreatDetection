from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
from collections import Counter, deque
from pathlib import Path, PureWindowsPath

import numpy as np
import pandas as pd


SUPPORTED_SOURCES = {"logon", "device", "file", "http", "email"}
SOURCE_ORDER = ("logon", "device", "file", "email", "http")
SOURCE_FILES = {source: f"{source}.csv" for source in SOURCE_ORDER}

EMAIL_ADDRESS_PATTERN = re.compile(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}")
HOST_EXTRACTION_PATTERN = r"^(?:[A-Za-z][A-Za-z0-9+.\-]*://)?([^/?#:]+)"

FILE_EXTENSION_GROUPS = {
    "document": {".doc", ".docx", ".xls", ".xlsx", ".ppt", ".pptx", ".rtf", ".odt"},
    "pdf": {".pdf"},
    "image": {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".tif", ".tiff"},
    "text": {".txt", ".csv", ".log", ".text"},
    "archive": {".zip", ".rar", ".7z", ".tar", ".gz"},
    "executable": {".exe", ".msi", ".bat", ".cmd", ".ps1", ".sh"},
}
FILE_CATEGORY_ORDER = ("document", "pdf", "image", "text", "archive", "executable", "other")
EXTENSION_TO_CATEGORY = {
    extension: category
    for category, extensions in FILE_EXTENSION_GROUPS.items()
    for extension in extensions
}

# Causal user-history window (prior active days) and support policy.
# Every user's historical statistic uses only that user's observations strictly
# before the evaluated date. No cross-user population statistic is mixed into
# Layer 1 features, preserving strict user isolation.
HISTORY_ACTIVE_DAYS = 30
MIN_PERSONAL_HISTORY_DAYS = 5
HISTORY_STD_SMOOTHING = 0.1
HISTORY_DEVIATION_CLIP = 10.0

SOURCE_ACTIVITY_METADATA = tuple(f"has_{source}_events" for source in SOURCE_ORDER)
SOURCE_AVAILABILITY_METADATA = tuple(
    f"{source}_source_available" for source in SOURCE_ORDER
)
DAILY_METADATA_COLUMNS = (
    "user_id",
    "date",
    "has_observed_events",
    *SOURCE_ACTIVITY_METADATA,
    *SOURCE_AVAILABILITY_METADATA,
    "prior_active_days",
    "has_prior_active_history",
    "has_sufficient_personal_history",
)

TOKEN_HISTORY_CATEGORIES = (
    "pc",
    *(f"pc_{source}" for source in SOURCE_ORDER),
    "host",
    "recipient",
    "file_extension",
    "file_category",
)
TOKEN_USER_KEYS = TOKEN_HISTORY_CATEGORIES
HISTORY_DEVIATION_COLUMNS = tuple(
    f"{source}_event_count_deviation" for source in SOURCE_ORDER
) + ("total_event_count_deviation",)


def _common_source_features(source: str) -> list[str]:
    return [
        f"{source}_event_count",
        f"{source}_active_hours_count",
        f"{source}_first_hour_sin",
        f"{source}_first_hour_cos",
        f"{source}_last_hour_sin",
        f"{source}_last_hour_cos",
        f"{source}_weekend_event_count",
        f"{source}_unique_pc_count",
        f"{source}_new_pc_count",
        f"{source}_event_count_deviation",
    ]


def daily_feature_columns() -> list[str]:
    """Return the deterministic ordered feature list for Layer 1."""
    columns: list[str] = [
        "total_event_count",
        "active_hours_count",
        "first_event_hour_sin",
        "first_event_hour_cos",
        "last_event_hour_sin",
        "last_event_hour_cos",
        "event_hour_sin_mean",
        "event_hour_cos_mean",
        "event_hour_concentration",
        "is_weekend",
        "day_of_week_sin",
        "day_of_week_cos",
        "weekend_event_count",
        "hour_bin_00_03_share",
        "hour_bin_04_07_share",
        "hour_bin_08_11_share",
        "hour_bin_12_15_share",
        "hour_bin_16_19_share",
        "hour_bin_20_23_share",
        "active_source_count",
        "source_activity_entropy",
    ]

    columns.extend(_common_source_features("logon"))
    columns.extend(["logon_count", "logoff_count"])

    columns.extend(_common_source_features("device"))
    columns.extend(
        [
            "device_connect_count",
            "device_disconnect_count",
            "device_file_tree_nonempty_count",
            "device_file_tree_entry_count",
            "device_file_tree_max_entries",
            "device_file_tree_max_depth",
            "device_unique_drive_count",
        ]
    )

    columns.extend(_common_source_features("file"))
    columns.extend(
        [
            "file_open_count",
            "file_write_count",
            "file_to_removable_count",
            "file_from_removable_count",
            "file_removable_activity_count",
            "file_unique_file_count",
            "file_unique_extension_count",
            *[f"file_{category}_count" for category in FILE_CATEGORY_ORDER],
            "file_new_extension_count",
            "file_new_category_count",
        ]
    )

    columns.extend(_common_source_features("email"))
    columns.extend(
        [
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
            "email_sent_size_total_log1p",
            "email_sent_size_mean_log1p",
            "email_received_size_total_log1p",
            "email_received_size_mean_log1p",
            "email_new_recipient_count",
        ]
    )

    columns.extend(_common_source_features("http"))
    columns.extend(
        [
            "http_unique_host_count",
            "http_host_entropy",
            "http_top_host_share",
            "http_new_host_count",
        ]
    )
    columns.append("total_event_count_deviation")
    return columns


FEATURE_COLUMNS = daily_feature_columns()
FEATURE_COLUMNS_SET = set(FEATURE_COLUMNS)
HISTORY_NOVELTY_COLUMNS = {
    *(f"{source}_new_pc_count" for source in SOURCE_ORDER),
    "file_new_extension_count",
    "file_new_category_count",
    "email_new_recipient_count",
    "http_new_host_count",
}


def add_calendar_features(
    frame: pd.DataFrame,
    timestamp_column: str,
) -> pd.DataFrame:
    """Add generic calendar features to a copy of an event-level frame."""
    if timestamp_column not in frame:
        raise ValueError(f"Missing timestamp column: {timestamp_column}")

    result = frame.copy()
    timestamps = pd.to_datetime(result[timestamp_column], errors="raise")
    weekday = timestamps.dt.day_of_week
    result["hour"] = timestamps.dt.hour
    result["day_of_week"] = weekday
    result["is_weekend"] = (weekday >= 5).astype("int8")
    result["day_of_week_sin"] = np.sin(2 * np.pi * weekday / 7)
    result["day_of_week_cos"] = np.cos(2 * np.pi * weekday / 7)
    return result


def _prepare_events(
    events: pd.DataFrame,
    *,
    user_column: str,
    timestamp_column: str,
    pc_column: str,
    source_column: str,
    event_type_column: str,
    weekend_days: tuple[int, ...],
) -> pd.DataFrame:
    required = {user_column, timestamp_column, source_column, event_type_column}
    missing = sorted(required - set(events.columns))
    if missing:
        raise ValueError(f"Events are missing required columns: {missing}")

    weekend_values = set(weekend_days)
    if not weekend_values or not weekend_values.issubset(set(range(7))):
        raise ValueError("weekend_days must contain valid pandas weekday numbers (0-6).")
    if events.empty:
        return events.copy()

    data = events.copy()
    data[user_column] = data[user_column].astype("string").str.strip()
    if data[user_column].isna().any() or data[user_column].eq("").any():
        raise ValueError(f"'{user_column}' contains missing or empty values.")

    data[timestamp_column] = pd.to_datetime(data[timestamp_column], errors="coerce")
    invalid_count = int(data[timestamp_column].isna().sum())
    if invalid_count:
        raise ValueError(f"'{timestamp_column}' contains {invalid_count} invalid timestamps.")

    data[source_column] = data[source_column].astype("string").str.strip().str.lower()
    if data[source_column].isna().any() or data[source_column].eq("").any():
        raise ValueError(f"'{source_column}' contains missing or empty values.")
    unknown_sources = sorted(set(data[source_column].dropna()) - SUPPORTED_SOURCES)
    if unknown_sources:
        raise ValueError(f"Unsupported event sources: {unknown_sources}")

    data[event_type_column] = data[event_type_column].astype("string").fillna("").str.strip().str.lower()
    _validate_event_types(data, source_column, event_type_column)

    if pc_column not in data.columns:
        data[pc_column] = ""
    data[pc_column] = data[pc_column].astype("string").fillna("").str.strip()
    for optional_column in (
        "file_tree",
        "filename",
        "to_removable_media",
        "from_removable_media",
        "url",
        "to",
        "cc",
        "bcc",
        "sender",
        "size",
        "attachments",
    ):
        if optional_column not in data.columns:
            data[optional_column] = ""

    timestamps = data[timestamp_column]
    data["_date"] = timestamps.dt.normalize()
    data["_hour"] = timestamps.dt.hour
    data["_hour_fraction"] = (
        timestamps.dt.hour
        + timestamps.dt.minute / 60.0
        + timestamps.dt.second / 3600.0
    )
    data["_weekday_number"] = timestamps.dt.day_of_week
    data["_is_weekend"] = data["_weekday_number"].isin(weekend_values)
    data["_hour_bin"] = (data["_hour"] // 4).clip(lower=0, upper=5)
    data["_hour_sin"] = np.sin(2 * np.pi * data["_hour_fraction"] / 24.0)
    data["_hour_cos"] = np.cos(2 * np.pi * data["_hour_fraction"] / 24.0)
    return data


def _validate_event_types(
    data: pd.DataFrame,
    source_column: str,
    event_type_column: str,
) -> None:
    """Reject unexpected activity labels rather than silently dropping them."""
    allowed = {
        "logon": {"logon", "logoff"},
        "device": {"connect", "disconnect"},
        "file": {"file open", "file write"},
        "email": {"send", "receive"},
        "http": {"request"},
    }
    for source, valid_types in allowed.items():
        mask = data[source_column].eq(source)
        activity_values = data.loc[mask, event_type_column]
        if activity_values.isna().any() or activity_values.eq("").any():
            raise ValueError(f"{source} events contain missing activity values.")
        unexpected = sorted(set(activity_values) - valid_types)
        if unexpected:
            raise ValueError(f"Unexpected {source} activity values: {unexpected}")


def _extract_host(value: object) -> str:
    if pd.isna(value) or not str(value).strip():
        return ""
    raw = str(value).strip()
    match = re.match(HOST_EXTRACTION_PATTERN, raw)
    if not match:
        return ""
    return match.group(1).strip().lower()


def _extract_addresses(value: object) -> list[str]:
    if pd.isna(value) or not str(value).strip():
        return []
    return sorted({address.lower() for address in EMAIL_ADDRESS_PATTERN.findall(str(value))})


def _boolean_column(frame: pd.DataFrame, column: str) -> pd.Series:
    """Parse boolean-like fields and reject unexpected non-empty values."""
    if column not in frame.columns:
        return pd.Series(False, index=frame.index, dtype=bool)
    values = frame[column].astype("string").fillna("").str.strip().str.lower()
    true_values = {"true", "1", "yes", "y"}
    false_values = {"false", "0", "no", "n", ""}
    unknown = ~values.isin(true_values | false_values)
    if unknown.any():
        examples = values.loc[unknown].drop_duplicates().head(5).tolist()
        raise ValueError(f"Unexpected boolean values in '{column}': {examples}")
    return values.isin(true_values)


def _parse_file_tree(value: object) -> list[str]:
    """Split CERT device file-tree snapshots into non-empty Windows paths."""
    if pd.isna(value) or not str(value).strip():
        return []
    return [part.strip() for part in str(value).split(";") if part.strip()]


def _windows_path_depth(value: str) -> int:
    """Return directory depth below the drive root, without retaining the path."""
    return max(0, len(PureWindowsPath(value).parts) - 1)


def _windows_drive_letters(paths: list[str]) -> set[str]:
    drives = set()
    for value in paths:
        drive = PureWindowsPath(value).drive.strip().lower()
        if drive:
            drives.add(drive)
    return drives


def _file_extension(value: object) -> str:
    if pd.isna(value) or not str(value).strip():
        return ""
    return PureWindowsPath(str(value).strip()).suffix.lower()


def _file_category(extension: str) -> str:
    if not extension:
        return ""
    return EXTENSION_TO_CATEGORY.get(extension, "other")


def _attachment_count(value: object) -> int:
    if pd.isna(value) or not str(value).strip():
        return 0
    return sum(bool(item.strip()) for item in str(value).split(";"))


def _reindex_series(series: pd.Series, user_index: pd.Index, fill_value: float = 0.0) -> pd.Series:
    return series.reindex(user_index, fill_value=fill_value).astype(np.float64)


def _unstack_source_series(
    stacked: pd.Series,
    user_index: pd.Index,
    source: str,
    *,
    fill_value: float = 0.0,
) -> pd.Series:
    unstacked = stacked.unstack(fill_value=fill_value)
    unstacked = unstacked.reindex(index=user_index, columns=SOURCE_ORDER, fill_value=fill_value)
    return unstacked[source].astype(np.float64)


def _empty_token_map(users: list[str]) -> dict[str, dict[str, set[str]]]:
    return {user: {key: set() for key in TOKEN_USER_KEYS} for user in users}


def _build_raw_daily_features(
    events: pd.DataFrame,
    *,
    user_column: str = "user_id",
    timestamp_column: str = "timestamp",
    pc_column: str = "pc_id",
    source_column: str = "source",
    event_type_column: str = "event_type",
    weekend_days: tuple[int, ...] = (5, 6),
) -> tuple[pd.DataFrame, dict[str, dict[str, set[str]]], list[str]]:
    """Build raw active user-day features and per-user daily entity tokens.

    The raw aggregation is a pure function of one day's normalized events and
    does not use future data. Personal history-dependent features are filled
    later by the streaming causal-history layer.
    """
    data = _prepare_events(
        events,
        user_column=user_column,
        timestamp_column=timestamp_column,
        pc_column=pc_column,
        source_column=source_column,
        event_type_column=event_type_column,
        weekend_days=weekend_days,
    )
    if data.empty:
        return pd.DataFrame(columns=FEATURE_COLUMNS), {}, []

    users = sorted(data[user_column].astype(str).unique().tolist())
    user_index = pd.MultiIndex.from_arrays([users], names=[user_column]).get_level_values(0)
    user_grouped = data.groupby(user_column, sort=True)
    source = data[source_column]
    event_type = data[event_type_column]
    values: dict[str, pd.Series | np.ndarray] = {}

    # ------------------------------------------------------------------
    # Global daily temporal features
    # ------------------------------------------------------------------
    values["total_event_count"] = _reindex_series(user_grouped.size(), user_index)
    values["active_hours_count"] = _reindex_series(
        user_grouped["_hour"].nunique(), user_index
    )

    hour_min = user_grouped["_hour_fraction"].min().reindex(user_index)
    hour_max = user_grouped["_hour_fraction"].max().reindex(user_index)
    first_fraction = hour_min.fillna(0.0).to_numpy(dtype=np.float64)
    last_fraction = hour_max.fillna(0.0).to_numpy(dtype=np.float64)
    values["first_event_hour_sin"] = np.sin(2 * np.pi * first_fraction / 24.0)
    values["first_event_hour_cos"] = np.cos(2 * np.pi * first_fraction / 24.0)
    values["last_event_hour_sin"] = np.sin(2 * np.pi * last_fraction / 24.0)
    values["last_event_hour_cos"] = np.cos(2 * np.pi * last_fraction / 24.0)

    event_hour_sin_mean = _reindex_series(
        user_grouped["_hour_sin"].mean(), user_index
    )
    event_hour_cos_mean = _reindex_series(
        user_grouped["_hour_cos"].mean(), user_index
    )
    values["event_hour_sin_mean"] = event_hour_sin_mean
    values["event_hour_cos_mean"] = event_hour_cos_mean
    values["event_hour_concentration"] = np.sqrt(
        event_hour_sin_mean.to_numpy(dtype=np.float64) ** 2
        + event_hour_cos_mean.to_numpy(dtype=np.float64) ** 2
    )

    day_timestamp = pd.Timestamp(data["_date"].iloc[0])
    weekday_number = int(day_timestamp.day_of_week)
    is_weekend_value = int(weekday_number in set(weekend_days))
    is_weekend_series = pd.Series(is_weekend_value, index=user_index, dtype=np.float64)
    values["is_weekend"] = is_weekend_series
    values["day_of_week_sin"] = np.sin(2 * np.pi * weekday_number / 7.0)
    values["day_of_week_cos"] = np.cos(2 * np.pi * weekday_number / 7.0)
    values["weekend_event_count"] = (
        values["total_event_count"] * is_weekend_value
    )

    bin_counts = (
        data.groupby([user_column, "_hour_bin"], sort=True)
        .size()
        .unstack(fill_value=0)
        .reindex(index=user_index, columns=range(6), fill_value=0)
    )
    bin_shares = bin_counts.div(
        values["total_event_count"].replace(0, np.nan), axis=0
    ).fillna(0.0)
    for bin_index in range(6):
        values[f"hour_bin_{bin_index * 4:02d}_{bin_index * 4 + 3:02d}_share"] = (
            bin_shares[bin_index].astype(np.float64)
        )

    # ------------------------------------------------------------------
    # Per-source common temporal / entity features
    # ------------------------------------------------------------------
    source_counts = (
        data.groupby([user_column, source_column], sort=True)
        .size()
        .unstack(fill_value=0)
        .reindex(index=user_index, columns=SOURCE_ORDER, fill_value=0)
    )
    source_active_hours = (
        data.groupby([user_column, source_column], sort=True)["_hour"]
        .nunique()
        .unstack(fill_value=0)
        .reindex(index=user_index, columns=SOURCE_ORDER, fill_value=0)
    )
    source_hour_min = (
        data.groupby([user_column, source_column], sort=True)["_hour_fraction"]
        .min()
        .unstack()
        .reindex(index=user_index, columns=SOURCE_ORDER)
    )
    source_hour_max = (
        data.groupby([user_column, source_column], sort=True)["_hour_fraction"]
        .max()
        .unstack()
        .reindex(index=user_index, columns=SOURCE_ORDER)
    )

    pc_nonempty = data.loc[data[pc_column].ne("")]
    source_unique_pc = (
        pc_nonempty.groupby([user_column, source_column], sort=True)[pc_column]
        .nunique()
        .unstack(fill_value=0)
        .reindex(index=user_index, columns=SOURCE_ORDER, fill_value=0)
    )

    active_source_count = (source_counts > 0).sum(axis=1)
    values["active_source_count"] = active_source_count.astype(np.float64)
    source_probabilities = source_counts.div(
        values["total_event_count"].replace(0, np.nan), axis=0
    ).fillna(0.0)
    probability_values = source_probabilities.to_numpy(dtype=np.float64)
    entropy_terms = np.zeros_like(probability_values)
    positive = probability_values > 0
    entropy_terms[positive] = -probability_values[positive] * np.log2(
        probability_values[positive]
    )
    values["source_activity_entropy"] = entropy_terms.sum(axis=1)

    for source_name in SOURCE_ORDER:
        counts_for_source = source_counts[source_name].astype(np.float64)
        values[f"{source_name}_event_count"] = counts_for_source
        values[f"{source_name}_active_hours_count"] = source_active_hours[
            source_name
        ].astype(np.float64)
        first_source_hour = source_hour_min[source_name].reindex(user_index).fillna(0.0)
        last_source_hour = source_hour_max[source_name].reindex(user_index).fillna(0.0)
        source_active = counts_for_source.gt(0).to_numpy()
        values[f"{source_name}_first_hour_sin"] = np.where(
            source_active,
            np.sin(2 * np.pi * first_source_hour.to_numpy(dtype=np.float64) / 24.0),
            0.0,
        )
        values[f"{source_name}_first_hour_cos"] = np.where(
            source_active,
            np.cos(2 * np.pi * first_source_hour.to_numpy(dtype=np.float64) / 24.0),
            0.0,
        )
        values[f"{source_name}_last_hour_sin"] = np.where(
            source_active,
            np.sin(2 * np.pi * last_source_hour.to_numpy(dtype=np.float64) / 24.0),
            0.0,
        )
        values[f"{source_name}_last_hour_cos"] = np.where(
            source_active,
            np.cos(2 * np.pi * last_source_hour.to_numpy(dtype=np.float64) / 24.0),
            0.0,
        )
        values[f"{source_name}_weekend_event_count"] = (
            counts_for_source * is_weekend_value
        )
        values[f"{source_name}_unique_pc_count"] = source_unique_pc[
            source_name
        ].astype(np.float64)

    # ------------------------------------------------------------------
    # Source-specific count indicators (computed in one grouped pass)
    # ------------------------------------------------------------------
    indicators: dict[str, pd.Series] = {}
    logon_mask = source.eq("logon")
    device_mask = source.eq("device")
    file_mask = source.eq("file")
    email_mask = source.eq("email")
    http_mask = source.eq("http")

    indicators["logon_count"] = logon_mask & event_type.eq("logon")
    indicators["logoff_count"] = logon_mask & event_type.eq("logoff")
    indicators["device_connect_count"] = device_mask & event_type.eq("connect")
    indicators["device_disconnect_count"] = device_mask & event_type.eq("disconnect")

    to_removable = _boolean_column(data, "to_removable_media")
    from_removable = _boolean_column(data, "from_removable_media")
    file_open = file_mask & event_type.eq("file open")
    file_write = file_mask & event_type.eq("file write")
    indicators["file_open_count"] = file_open
    indicators["file_write_count"] = file_write
    indicators["file_to_removable_count"] = file_mask & to_removable
    indicators["file_from_removable_count"] = file_mask & from_removable
    indicators["file_removable_activity_count"] = file_mask & (
        to_removable | from_removable
    )

    filename_series = data["filename"].astype("string").fillna("").str.strip()
    file_extensions = pd.Series("", index=data.index, dtype="object")
    if file_mask.any():
        file_extensions.loc[file_mask] = filename_series.loc[file_mask].map(
            _file_extension
        )
    file_extensions = file_extensions.astype("string").fillna("")
    file_categories = pd.Series("", index=data.index, dtype="object")
    if file_mask.any():
        file_categories.loc[file_mask] = file_extensions.loc[file_mask].map(
            _file_category
        )
    file_categories = file_categories.astype("string").fillna("")
    for category in FILE_CATEGORY_ORDER:
        indicators[f"file_{category}_count"] = file_mask & file_categories.eq(
            category
        )

    indicators["email_send_count"] = email_mask & event_type.eq("send")
    indicators["email_receive_count"] = email_mask & event_type.eq("receive")

    indicator_frame = pd.DataFrame(indicators, index=data.index)
    grouped_indicators = (
        indicator_frame.groupby(data[user_column], sort=True)
        .sum()
        .reindex(index=user_index, fill_value=0)
    )
    for column in indicator_frame.columns:
        values[column] = grouped_indicators[column].astype(np.float64)

    # ------------------------------------------------------------------
    # Device file-tree features
    # ------------------------------------------------------------------
    device_rows = data.loc[
        device_mask, [user_column, "file_tree"]
    ].copy()
    if device_rows.empty:
        for column in (
            "device_file_tree_nonempty_count",
            "device_file_tree_entry_count",
            "device_file_tree_max_entries",
            "device_file_tree_max_depth",
            "device_unique_drive_count",
        ):
            values[column] = 0.0
    else:
        tree_paths = device_rows["file_tree"].astype("string").fillna("").map(
            _parse_file_tree
        )
        device_rows["_entry_count"] = tree_paths.map(len)
        device_rows["_max_depth"] = tree_paths.map(
            lambda paths: max((_windows_path_depth(path) for path in paths), default=0)
        )
        device_rows["_drives"] = tree_paths.map(_windows_drive_letters)
        grouped_devices = device_rows.groupby(user_column, sort=True)
        values["device_file_tree_nonempty_count"] = _reindex_series(
            grouped_devices["_entry_count"].apply(lambda series: int(series.gt(0).sum())),
            user_index,
        )
        values["device_file_tree_entry_count"] = _reindex_series(
            grouped_devices["_entry_count"].sum(), user_index
        )
        values["device_file_tree_max_entries"] = _reindex_series(
            grouped_devices["_entry_count"].max(), user_index
        )
        values["device_file_tree_max_depth"] = _reindex_series(
            grouped_devices["_max_depth"].max(), user_index
        )
        values["device_unique_drive_count"] = _reindex_series(
            grouped_devices["_drives"].agg(
                lambda groups: len(set().union(*groups))
            ),
            user_index,
        )

    # ------------------------------------------------------------------
    # File features (safe aggregates; filenames/extensions not retained)
    # ------------------------------------------------------------------
    file_rows = data.loc[file_mask]
    if file_rows.empty:
        values["file_unique_file_count"] = 0.0
        values["file_unique_extension_count"] = 0.0
    else:
        nonempty_filenames = (
            file_rows["filename"].astype("string").fillna("").str.strip()
        )
        values["file_unique_file_count"] = _reindex_series(
            file_rows.loc[nonempty_filenames.ne("")]
            .assign(_safe_filename=nonempty_filenames.loc[nonempty_filenames.ne("")])
            .groupby(user_column)["_safe_filename"]
            .nunique(),
            user_index,
        )
        nonempty_extensions = file_extensions.loc[file_rows.index]
        nonempty_extensions = nonempty_extensions.loc[nonempty_extensions.ne("")]
        values["file_unique_extension_count"] = _reindex_series(
            file_rows.loc[nonempty_extensions.index]
            .assign(_safe_extension=nonempty_extensions)
            .groupby(user_column)["_safe_extension"]
            .nunique(),
            user_index,
        )

    # ------------------------------------------------------------------
    # Email features (addresses are parsed only for aggregates/novelty)
    # ------------------------------------------------------------------
    tokens_by_user = _empty_token_map(users)
    email_rows = data.loc[email_mask].copy()
    recipient_unique = pd.DataFrame(columns=[user_column, "_recipient"])
    if email_rows.empty:
        for column in (
            "email_to_recipient_count",
            "email_cc_recipient_count",
            "email_bcc_recipient_count",
            "email_unique_recipient_count",
            "email_unique_sender_count",
            "emails_with_attachments_count",
            "total_attachment_count",
            "multi_recipient_email_count",
            "email_sent_size_total_log1p",
            "email_sent_size_mean_log1p",
            "email_received_size_total_log1p",
            "email_received_size_mean_log1p",
        ):
            values[column] = 0.0
    else:
        recipient_frames: list[pd.DataFrame] = []
        for column in ("to", "cc", "bcc"):
            raw_addresses = (
                email_rows[column].astype("string").fillna("").str.strip()
            )
            email_rows[f"_{column}_count"] = raw_addresses.str.count(
                EMAIL_ADDRESS_PATTERN
            ).astype(np.float64)
            address_lists = raw_addresses.str.lower().str.findall(
                EMAIL_ADDRESS_PATTERN
            )
            exploded = pd.DataFrame(
                {
                    user_column: email_rows[user_column].to_numpy(),
                    "_recipient": address_lists.to_numpy(),
                }
            ).explode("_recipient")
            exploded = exploded.dropna(subset=["_recipient"])
            if not exploded.empty:
                recipient_frames.append(exploded[[user_column, "_recipient"]])

        email_rows["_recipient_count"] = email_rows[
            ["_to_count", "_cc_count", "_bcc_count"]
        ].sum(axis=1)
        if recipient_frames:
            recipient_unique = (
                pd.concat(recipient_frames, ignore_index=True)
                .drop_duplicates()
            )
        else:
            recipient_unique = pd.DataFrame(columns=[user_column, "_recipient"])

        values["email_to_recipient_count"] = _reindex_series(
            email_rows.groupby(user_column)["_to_count"].sum(), user_index
        )
        values["email_cc_recipient_count"] = _reindex_series(
            email_rows.groupby(user_column)["_cc_count"].sum(), user_index
        )
        values["email_bcc_recipient_count"] = _reindex_series(
            email_rows.groupby(user_column)["_bcc_count"].sum(), user_index
        )
        values["email_unique_recipient_count"] = _reindex_series(
            recipient_unique.groupby(user_column)["_recipient"].nunique(),
            user_index,
        )
        sender_values = (
            email_rows["sender"].astype("string").fillna("").str.strip().str.lower()
        )
        sender_nonempty = sender_values.ne("")
        values["email_unique_sender_count"] = _reindex_series(
            email_rows.loc[sender_nonempty]
            .assign(_sender=sender_values.loc[sender_nonempty])
            .groupby(user_column)["_sender"]
            .nunique(),
            user_index,
        )

        attachments_raw = (
            email_rows["attachments"].astype("string").fillna("").str.strip()
        )
        attachment_counts = attachments_raw.str.count(r"[^;]+").astype(np.float64)
        email_rows["_attachment_count"] = attachment_counts
        values["emails_with_attachments_count"] = _reindex_series(
            pd.Series(
                attachment_counts.gt(0).to_numpy(),
                index=email_rows.index,
            )
            .groupby(email_rows[user_column])
            .sum(),
            user_index,
        )
        values["total_attachment_count"] = _reindex_series(
            email_rows.groupby(user_column)["_attachment_count"].sum(),
            user_index,
        )
        values["multi_recipient_email_count"] = _reindex_series(
            email_rows.assign(
                _multi=email_rows["_recipient_count"].gt(1)
            )
            .groupby(user_column)["_multi"]
            .sum(),
            user_index,
        )

        sizes = pd.to_numeric(email_rows["size"], errors="coerce").fillna(0.0)
        email_rows["_size"] = sizes.clip(lower=0.0)
        sent_mask = email_rows[event_type_column].eq("send")
        received_mask = email_rows[event_type_column].eq("receive")
        for direction, direction_mask in (
            ("sent", sent_mask),
            ("received", received_mask),
        ):
            direction_rows = email_rows.loc[direction_mask]
            if direction_rows.empty:
                values[f"email_{direction}_size_total_log1p"] = 0.0
                values[f"email_{direction}_size_mean_log1p"] = 0.0
            else:
                total_sizes = direction_rows.groupby(user_column)["_size"].sum()
                mean_sizes = direction_rows.groupby(user_column)["_size"].mean()
                values[f"email_{direction}_size_total_log1p"] = _reindex_series(
                    np.log1p(total_sizes.clip(lower=0.0)), user_index
                )
                values[f"email_{direction}_size_mean_log1p"] = _reindex_series(
                    np.log1p(mean_sizes.fillna(0.0).clip(lower=0.0)),
                    user_index,
                )

    # ------------------------------------------------------------------
    # HTTP features (host-only; raw URLs are never model features)
    # ------------------------------------------------------------------
    http_rows = data.loc[http_mask].copy()
    if http_rows.empty:
        values["http_unique_host_count"] = 0.0
        values["http_host_entropy"] = 0.0
        values["http_top_host_share"] = 0.0
    else:
        raw_urls = http_rows["url"].astype("string").fillna("").str.strip()
        host_values = (
            raw_urls.str.extract(HOST_EXTRACTION_PATTERN, expand=False)
            .fillna("")
            .str.lower()
            .str.strip()
        )
        http_rows["_host"] = host_values
        host_rows = http_rows.loc[http_rows["_host"].ne("")]
        values["http_unique_host_count"] = _reindex_series(
            host_rows.groupby(user_column)["_host"].nunique(), user_index
        )
        if host_rows.empty:
            values["http_host_entropy"] = 0.0
            values["http_top_host_share"] = 0.0
        else:
            host_counts = host_rows.groupby([user_column, "_host"]).size()
            host_totals = host_counts.groupby(level=0).transform("sum")
            host_probabilities = host_counts / host_totals
            entropy = (
                -(host_probabilities * np.log2(host_probabilities))
                .groupby(level=0)
                .sum()
            )
            totals = host_counts.groupby(level=0).sum()
            top_share = host_counts.groupby(level=0).max() / totals
            values["http_host_entropy"] = _reindex_series(entropy, user_index)
            values["http_top_host_share"] = _reindex_series(
                top_share, user_index
            )

    # ------------------------------------------------------------------
    # Causal entity-token sets for user-history novelty
    # ------------------------------------------------------------------
    pc_unique = (
        data.loc[data[pc_column].ne(""), [user_column, source_column, pc_column]]
        .drop_duplicates()
    )
    if not pc_unique.empty:
        for (user, source_name), group in pc_unique.groupby(
            [user_column, source_column], sort=True
        ):
            tokens_by_user[str(user)][f"pc_{source_name}"].update(
                group[pc_column].astype(str).tolist()
            )
        for user, group in pc_unique.groupby(user_column, sort=True):
            tokens_by_user[str(user)]["pc"].update(
                group[pc_column].astype(str).tolist()
            )

    if not file_rows.empty:
        nonempty_extensions = file_extensions.loc[file_rows.index]
        nonempty_extensions = nonempty_extensions.loc[nonempty_extensions.ne("")]
        if not nonempty_extensions.empty:
            extension_frame = file_rows.loc[
                nonempty_extensions.index, [user_column]
            ].assign(_extension=nonempty_extensions)
            for user, group in extension_frame.groupby(user_column, sort=True):
                tokens_by_user[str(user)]["file_extension"].update(
                    group["_extension"].unique().tolist()
                )
        nonempty_categories = file_categories.loc[file_rows.index]
        nonempty_categories = nonempty_categories.loc[nonempty_categories.ne("")]
        if not nonempty_categories.empty:
            category_frame = file_rows.loc[
                nonempty_categories.index, [user_column]
            ].assign(_category=nonempty_categories)
            for user, group in category_frame.groupby(user_column, sort=True):
                tokens_by_user[str(user)]["file_category"].update(
                    group["_category"].unique().tolist()
                )

    if not recipient_unique.empty:
        for user, group in recipient_unique.groupby(user_column, sort=True):
            tokens_by_user[str(user)]["recipient"].update(
                group["_recipient"].unique().tolist()
            )

    if not http_rows.empty and not host_rows.empty:
        for user, group in host_rows.groupby(user_column, sort=True):
            tokens_by_user[str(user)]["host"].update(
                group["_host"].unique().tolist()
            )

    raw_frame = pd.DataFrame(values, index=user_index).astype(np.float64)
    raw_frame = raw_frame.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    for column in FEATURE_COLUMNS:
        if column not in raw_frame.columns:
            raw_frame[column] = 0.0
    raw_frame = raw_frame.loc[:, FEATURE_COLUMNS]
    return raw_frame, tokens_by_user, users


def _hash_tokens(values: set[str]) -> set[int]:
    """Hash entity tokens deterministically without retaining strings globally."""
    return {
        int.from_bytes(
            hashlib.blake2b(
                str(value).encode("utf-8"),
                digest_size=8,
            ).digest(),
            "big",
        )
        for value in values
    }


class CausalUserHistory:
    """Rolling prior-active-day history and hashed entity vocabulary per user.

    All state is owned by one user. Updating it from a day's events happens
    only after that day's features have been computed, so historical
    statistics at date t use strictly earlier observations.
    """

    __slots__ = (
        "days",
        "count_sum",
        "count_sumsq",
        "token_counts",
        "total_active_days",
    )

    def __init__(self) -> None:
        self.days: deque[
            tuple[np.ndarray, tuple[set[int], ...] | None]
        ] = deque()
        self.count_sum = np.zeros(6, dtype=np.float64)
        self.count_sumsq = np.zeros(6, dtype=np.float64)
        self.token_counts: dict[str, dict[int, int]] = {
            category: {} for category in TOKEN_HISTORY_CATEGORIES
        }
        self.total_active_days = 0

    @property
    def history_days(self) -> int:
        """Number of active days currently inside the rolling window."""
        return len(self.days)

    def deviation(self, current_log_counts: np.ndarray) -> np.ndarray:
        """Return the clipped personal-history z-score vector for one day."""
        if self.history_days < MIN_PERSONAL_HISTORY_DAYS:
            return np.zeros(6, dtype=np.float64)
        mean = self.count_sum / self.history_days
        variance = np.maximum(
            self.count_sumsq / self.history_days - mean * mean,
            0.0,
        )
        deviation = (current_log_counts - mean) / (
            np.sqrt(variance) + HISTORY_STD_SMOOTHING
        )
        return np.clip(
            deviation,
            -HISTORY_DEVIATION_CLIP,
            HISTORY_DEVIATION_CLIP,
        )

    def add_day(
        self,
        log_counts: np.ndarray,
        token_id_sets: tuple[set[int], ...] | None = None,
    ) -> None:
        if len(self.days) == HISTORY_ACTIVE_DAYS:
            old_counts, old_tokens = self.days.popleft()
            self.count_sum -= old_counts
            self.count_sumsq -= old_counts * old_counts
            if old_tokens is not None:
                for category, ids in zip(TOKEN_HISTORY_CATEGORIES, old_tokens):
                    category_counts = self.token_counts[category]
                    for token_id in ids:
                        updated = category_counts.get(token_id, 0) - 1
                        if updated <= 0:
                            category_counts.pop(token_id, None)
                        else:
                            category_counts[token_id] = updated

        self.days.append((log_counts.copy(), token_id_sets))
        self.count_sum += log_counts
        self.count_sumsq += log_counts * log_counts
        self.total_active_days += 1
        if token_id_sets is not None:
            for category, ids in zip(TOKEN_HISTORY_CATEGORIES, token_id_sets):
                category_counts = self.token_counts[category]
                for token_id in ids:
                    category_counts[token_id] = category_counts.get(token_id, 0) + 1


def source_availability_for_day(
    day: pd.Timestamp,
    source_availability: dict[str, set[pd.Timestamp]],
) -> dict[str, int]:
    """Return per-source availability for one day from authoritative metadata.

    A missing availability calendar is never silently replaced with an
    all-available assumption: callers must supply the label-free raw quality
    observed-date calendar so unavailable sources remain distinguishable from
    observed zero activity.
    """
    if source_availability is None:
        raise ValueError(
            "Authoritative source_availability metadata is required; refusing "
            "to assume all sources are available."
        )
    normalized_day = pd.Timestamp(day).normalize()
    return {
        source: int(normalized_day in source_availability.get(source, set()))
        for source in SOURCE_ORDER
    }


def _apply_causal_history(
    raw_frame: pd.DataFrame,
    tokens_by_user: dict[str, dict[str, set[str]]],
    users: list[str],
    *,
    day: pd.Timestamp,
    history_state: dict[str, CausalUserHistory],
    source_availability: dict[str, set[pd.Timestamp]] | None,
) -> pd.DataFrame:
    result = raw_frame.copy()
    user_count = len(users)

    source_log_counts = np.column_stack(
        [
            np.log1p(raw_frame[f"{source}_event_count"].to_numpy(dtype=np.float64))
            for source in SOURCE_ORDER
        ]
    )
    total_log_counts = np.log1p(
        raw_frame["total_event_count"].to_numpy(dtype=np.float64)
    )
    log_counts = np.column_stack([source_log_counts, total_log_counts])

    deviations = np.zeros((user_count, 6), dtype=np.float64)
    prior_active_days = np.zeros(user_count, dtype=np.int64)
    new_pc_counts = {
        source: np.zeros(user_count, dtype=np.float64) for source in SOURCE_ORDER
    }
    new_host_counts = np.zeros(user_count, dtype=np.float64)
    new_recipient_counts = np.zeros(user_count, dtype=np.float64)
    new_extension_counts = np.zeros(user_count, dtype=np.float64)
    new_category_counts = np.zeros(user_count, dtype=np.float64)
    token_id_sets_for_day: list[tuple[set[int], ...]] = []

    for row_index, user in enumerate(users):
        user_state = history_state.get(user)
        prior_days = user_state.total_active_days if user_state is not None else 0
        prior_active_days[row_index] = prior_days

        if user_state is not None:
            deviations[row_index] = user_state.deviation(log_counts[row_index])

        tokens = tokens_by_user.get(user)
        if tokens is None:
            tokens = {key: set() for key in TOKEN_USER_KEYS}

        hashed_tokens = {
            category: _hash_tokens(tokens[category])
            for category in TOKEN_HISTORY_CATEGORIES
        }
        token_id_sets_for_day.append(
            tuple(
                hashed_tokens[category]
                for category in TOKEN_HISTORY_CATEGORIES
            )
        )

        if user_state is not None and prior_days > 0:
            for source in SOURCE_ORDER:
                category = f"pc_{source}"
                prior_pc_source = user_state.token_counts[category]
                new_pc_counts[source][row_index] = float(
                    sum(
                        1
                        for token_id in hashed_tokens[category]
                        if token_id not in prior_pc_source
                    )
                )
            prior_host = user_state.token_counts["host"]
            new_host_counts[row_index] = float(
                sum(
                    1
                    for token_id in hashed_tokens["host"]
                    if token_id not in prior_host
                )
            )
            prior_recipient = user_state.token_counts["recipient"]
            new_recipient_counts[row_index] = float(
                sum(
                    1
                    for token_id in hashed_tokens["recipient"]
                    if token_id not in prior_recipient
                )
            )
            prior_extension = user_state.token_counts["file_extension"]
            new_extension_counts[row_index] = float(
                sum(
                    1
                    for token_id in hashed_tokens["file_extension"]
                    if token_id not in prior_extension
                )
            )
            prior_category = user_state.token_counts["file_category"]
            new_category_counts[row_index] = float(
                sum(
                    1
                    for token_id in hashed_tokens["file_category"]
                    if token_id not in prior_category
                )
            )

    for source_index, source in enumerate(SOURCE_ORDER):
        result[f"{source}_event_count_deviation"] = deviations[:, source_index]
        result[f"{source}_new_pc_count"] = new_pc_counts[source]
    result["total_event_count_deviation"] = deviations[:, 5]
    result["http_new_host_count"] = new_host_counts
    result["email_new_recipient_count"] = new_recipient_counts
    result["file_new_extension_count"] = new_extension_counts
    result["file_new_category_count"] = new_category_counts

    # Causal history updates happen only after all features for the day are
    # computed, so no feature for date t can observe events from date t.
    for row_index, user in enumerate(users):
        state = history_state.setdefault(user, CausalUserHistory())
        state.add_day(log_counts[row_index], token_id_sets_for_day[row_index])

    availability = source_availability_for_day(day, source_availability)
    metadata: dict[str, object] = {
        "user_id": users,
        "date": [pd.Timestamp(day).strftime("%Y-%m-%d")] * user_count,
        "has_observed_events": np.ones(user_count, dtype=np.int8),
    }
    for source in SOURCE_ORDER:
        metadata[f"has_{source}_events"] = (
            result[f"{source}_event_count"].to_numpy(dtype=np.float64) > 0
        ).astype(np.int8)
    for source in SOURCE_ORDER:
        metadata[f"{source}_source_available"] = int(availability[source])
    metadata["prior_active_days"] = prior_active_days
    metadata["has_prior_active_history"] = (prior_active_days > 0).astype(np.int8)
    metadata["has_sufficient_personal_history"] = (
        prior_active_days >= MIN_PERSONAL_HISTORY_DAYS
    ).astype(np.int8)

    for column in FEATURE_COLUMNS:
        if column not in result.columns:
            result[column] = 0.0
    result = result.loc[:, FEATURE_COLUMNS].reset_index(drop=True)
    metadata_frame = pd.DataFrame(metadata)
    output = pd.concat([metadata_frame, result], axis=1)
    output = output.loc[:, [*DAILY_METADATA_COLUMNS, *FEATURE_COLUMNS]]
    numeric = output.loc[:, FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    if not np.isfinite(numeric).all():
        raise ValueError(f"Non-finite daily features found on {day.date()}.")
    return output


def aggregate_daily_user_features(
    events: pd.DataFrame,
    *,
    user_column: str = "user_id",
    timestamp_column: str = "timestamp",
    pc_column: str = "pc_id",
    source_column: str = "source",
    event_type_column: str = "event_type",
    weekend_days: tuple[int, ...] = (5, 6),
    source_availability: dict[str, set[pd.Timestamp]] | None = None,
) -> pd.DataFrame:
    """Build causal active user-day features for one or more dates.

    Events are grouped by calendar date and processed in chronological order
    with one per-user causal history. This helper is used by tests and small
    in-memory inspections; production uses the streamed pipeline version.
    """
    if events.empty:
        return pd.DataFrame(columns=[*DAILY_METADATA_COLUMNS, *FEATURE_COLUMNS])
    if source_availability is None:
        raise ValueError(
            "Authoritative source_availability metadata is required for daily "
            "feature aggregation; refusing to assume all sources are available."
        )
    required = {user_column, timestamp_column, source_column, event_type_column}
    missing = sorted(required - set(events.columns))
    if missing:
        raise ValueError(f"Events are missing required columns: {missing}")

    analysis = events.copy()
    timestamps = pd.to_datetime(analysis[timestamp_column], errors="coerce")
    if timestamps.isna().any():
        raise ValueError(
            f"'{timestamp_column}' contains {int(timestamps.isna().sum())} invalid timestamps."
        )
    analysis["_analysis_date"] = timestamps.dt.normalize()

    history_state: dict[str, CausalUserHistory] = {}
    daily_frames: list[pd.DataFrame] = []
    for day, day_events in analysis.groupby("_analysis_date", sort=True):
        day_events = day_events.drop(columns="_analysis_date")
        raw_frame, tokens_by_user, users = _build_raw_daily_features(
            day_events,
            user_column=user_column,
            timestamp_column=timestamp_column,
            pc_column=pc_column,
            source_column=source_column,
            event_type_column=event_type_column,
            weekend_days=weekend_days,
        )
        if raw_frame.empty:
            continue
        daily_frames.append(
            _apply_causal_history(
                raw_frame,
                tokens_by_user,
                users,
                day=pd.Timestamp(day),
                history_state=history_state,
                source_availability=source_availability,
            )
        )
    if not daily_frames:
        return pd.DataFrame(columns=[*DAILY_METADATA_COLUMNS, *FEATURE_COLUMNS])
    return pd.concat(daily_frames, ignore_index=True)


# ---------------------------------------------------------------------------
# Existing undefined-ratio helpers retained for the Personal Profile extension.
# ---------------------------------------------------------------------------
UNDEFINED_RATIO_DEFINITIONS = {
    "weekday_off_hours_event_ratio": (
        "weekday_off_hours_event_count",
        "weekday_event_count",
    ),
    "weekend_event_ratio": (
        "weekend_event_count",
        "total_event_count",
    ),
    "weekday_before_work_hours_ratio": (
        "weekday_before_work_hours_event_count",
        "weekday_event_count",
    ),
    "weekday_after_work_hours_ratio": (
        "weekday_after_work_hours_event_count",
        "weekday_event_count",
    ),
    "file_write_to_open_ratio": (
        "file_write_count",
        "file_open_count",
    ),
    "file_removable_activity_ratio": (
        "file_removable_activity_count",
        "file_event_count",
    ),
    "email_send_receive_ratio": (
        "email_send_count",
        "email_receive_count",
    ),
    "email_attachment_ratio": (
        "emails_with_attachments_count",
        "email_event_count",
    ),
    "http_unique_host_ratio": (
        "unique_host_count",
        "http_request_count",
    ),
}


def _ratio_with_undefined_sentinel(
    numerator: pd.Series,
    denominator: pd.Series,
) -> pd.Series:
    """Calculate a non-negative count ratio without erasing undefined cases."""
    numerator_values = pd.to_numeric(numerator, errors="coerce").to_numpy(
        dtype=np.float64
    )
    denominator_values = pd.to_numeric(denominator, errors="coerce").to_numpy(
        dtype=np.float64
    )

    values = np.full(numerator_values.shape, -1.0, dtype=np.float64)
    valid = (
        np.isfinite(numerator_values)
        & np.isfinite(denominator_values)
        & (denominator_values > 0)
    )
    np.divide(numerator_values, denominator_values, out=values, where=valid)
    return pd.Series(values, index=numerator.index, dtype=np.float64)


def apply_undefined_ratio_sentinels(frame: pd.DataFrame) -> pd.DataFrame:
    """Recalculate registered ratios, using -1.0 for undefined denominators."""
    result = frame.copy()
    for ratio, (numerator, denominator) in UNDEFINED_RATIO_DEFINITIONS.items():
        if ratio not in result.columns:
            continue
        missing = {numerator, denominator} - set(result.columns)
        if missing:
            raise ValueError(
                f"Missing columns required for {ratio}: {sorted(missing)}"
            )
        result[ratio] = _ratio_with_undefined_sentinel(
            result[numerator],
            result[denominator],
        )
    return result


def load_source_availability_from_report(
    report_path: str | Path,
) -> dict[str, set[pd.Timestamp]]:
    """Load the calendar dates on which each source actually has records."""
    path = Path(report_path)
    if not path.is_file():
        raise FileNotFoundError(f"Raw quality report not found: {path}")
    report = json.loads(path.read_text(encoding="utf-8"))
    availability: dict[str, set[pd.Timestamp]] = {}
    for source in SOURCE_ORDER:
        source_report = report.get("sources", {}).get(source)
        if not source_report:
            raise ValueError(
                f"Raw quality report does not contain source {source!r}."
            )
        observed_dates = source_report.get("observed_dates")
        if isinstance(observed_dates, list) and observed_dates:
            availability[source] = {
                pd.Timestamp(value).normalize() for value in observed_dates
            }
            continue
        start = pd.Timestamp(source_report["minimum_date"]).normalize()
        end = pd.Timestamp(source_report["maximum_date"]).normalize()
        expected_days = (end - start).days + 1
        if int(source_report.get("distinct_event_dates", -1)) != expected_days:
            raise ValueError(
                f"Raw quality report for {source} is missing observed_dates "
                "and its distinct date count does not span min..max. "
                "Rerun ingestion.audit_raw_sources."
            )
        availability[source] = set(pd.date_range(start, end, freq="D"))
    return availability


def run_daily_feature_pipeline(
    *,
    dataset_dir: str | Path = "data/raw/r5.2",
    output_path: str | Path = "data/interim/cert_r52_daily_user_features.csv.gz",
    chunksize: int = 100_000,
    weekend_days: tuple[int, ...] = (5, 6),
    source_availability: dict[str, set[pd.Timestamp]] | None = None,
    overwrite: bool = False,
) -> dict[str, object]:
    """Stream all five raw sources into causal active user-day features."""
    from insider_threat_detection.data.ingestion import (
        SOURCE_SCHEMAS,
        iter_normalized_daily_event_frames,
    )

    root = Path.cwd()
    source_dir = Path(dataset_dir)
    if not source_dir.is_absolute():
        source_dir = root / source_dir
    destination = Path(output_path)
    if not destination.is_absolute():
        destination = root / destination

    if chunksize < 1:
        raise ValueError("chunksize must be a positive integer.")
    if not weekend_days or not set(weekend_days).issubset(set(range(7))):
        raise ValueError("weekend_days must contain valid weekday numbers (0-6).")
    if source_availability is None:
        raise ValueError(
            "Authoritative source_availability metadata is required for the "
            "daily feature pipeline; refusing to assume all sources are available."
        )
    for source in SOURCE_SCHEMAS:
        source_path = source_dir / SOURCE_FILES[source]
        if not source_path.is_file():
            raise FileNotFoundError(f"Required CERT source file is missing: {source_path}")

    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and not overwrite:
        raise FileExistsError(
            f"Output already exists: {destination}. Pass overwrite=True only "
            "after validation has confirmed replacement is intended."
        )
    partial_path = destination.with_name(destination.name + ".partial")
    if partial_path.exists():
        raise FileExistsError(
            f"A previous partial output exists: {partial_path}. Inspect it before rerunning."
        )

    history_state: dict[str, CausalUserHistory] = {}

    total_days = 0
    total_rows = 0
    total_events = 0
    unique_users: set[str] = set()
    events_by_source: Counter[str] = Counter()
    insufficient_history_days = 0
    sufficient_history_days = 0
    expected_columns = [*DAILY_METADATA_COLUMNS, *FEATURE_COLUMNS]
    previous_day: pd.Timestamp | None = None

    try:
        with gzip.open(
            partial_path,
            mode="wt",
            encoding="utf-8",
            newline="",
            compresslevel=5,
        ) as output:
            for day, day_events in iter_normalized_daily_event_frames(
                source_dir,
                chunksize=chunksize,
            ):
                if previous_day is not None and day <= previous_day:
                    raise RuntimeError(
                        f"Daily iterator is not strictly chronological: {day}"
                    )
                if day_events.empty:
                    raise RuntimeError(f"Empty event frame received for {day.date()}")

                raw_features, tokens_by_user, users = _build_raw_daily_features(
                    day_events,
                    weekend_days=weekend_days,
                )
                if raw_features.empty:
                    raise RuntimeError(f"No user-day features were generated for {day.date()}")
                if raw_features.index.duplicated().any():
                    raise RuntimeError(f"Duplicate user rows on {day.date()}")

                input_event_count = len(day_events)
                aggregated_event_count = int(
                    round(float(raw_features["total_event_count"].sum()))
                )
                if aggregated_event_count != input_event_count:
                    raise RuntimeError(
                        f"Event conservation failure on {day.date()}: "
                        f"input={input_event_count}, aggregated={aggregated_event_count}"
                    )
                day_source_counts = day_events["source"].value_counts()
                for source in SOURCE_ORDER:
                    expected = int(day_source_counts.get(source, 0))
                    observed = int(round(float(raw_features[f"{source}_event_count"].sum())))
                    if observed != expected:
                        raise RuntimeError(
                            f"{source} count mismatch on {day.date()}: "
                            f"input={expected}, aggregated={observed}"
                        )

                active_features = _apply_causal_history(
                    raw_features,
                    tokens_by_user,
                    users,
                    day=day,
                    history_state=history_state,
                    source_availability=source_availability,
                )
                if list(active_features.columns) != expected_columns:
                    raise RuntimeError(
                        f"Feature schema changed on {day.date()}; refusing inconsistent output."
                    )
                if active_features.duplicated(["user_id", "date"]).any():
                    raise RuntimeError(f"Duplicate user-day rows detected for {day.date()}")
                if not active_features["date"].eq(pd.Timestamp(day).strftime("%Y-%m-%d")).all():
                    raise RuntimeError(f"Feature date mismatch for {day.date()}")

                # Metadata consistency checks.
                if not active_features["has_observed_events"].eq(1).all():
                    raise RuntimeError(f"Inactive row in active features for {day.date()}")
                for source in SOURCE_ORDER:
                    expected_flags = (
                        active_features[f"{source}_event_count"].to_numpy(dtype=np.float64) > 0
                    ).astype(np.int8)
                    if not np.array_equal(
                        active_features[f"has_{source}_events"].to_numpy(dtype=np.int8),
                        expected_flags,
                    ):
                        raise RuntimeError(
                            f"Source activity metadata mismatch for {source} on {day.date()}"
                        )

                numeric_values = active_features.loc[:, FEATURE_COLUMNS].to_numpy(
                    dtype=np.float64
                )
                if not np.isfinite(numeric_values).all():
                    raise RuntimeError(f"Non-finite feature values found on {day.date()}")

                # The observed/generation checks are complete before writing.
                active_features.to_csv(
                    output,
                    index=False,
                    header=(total_days == 0),
                )

                total_days += 1
                total_rows += len(active_features)
                total_events += input_event_count
                unique_users.update(active_features["user_id"].astype(str).tolist())
                events_by_source.update(day_source_counts.to_dict())
                insufficient_history_days += int(
                    active_features["has_sufficient_personal_history"].eq(0).sum()
                )
                sufficient_history_days += int(
                    active_features["has_sufficient_personal_history"].eq(1).sum()
                )
                previous_day = day

                if total_days % 25 == 0:
                    print(
                        f"Processed {day.date()} | active_user_days={total_rows:,} | "
                        f"events={total_events:,}"
                    )

            if total_days == 0 or total_rows == 0:
                raise RuntimeError("No daily user features were generated from the source files.")

        partial_path.replace(destination)
    except Exception:
        partial_path.unlink(missing_ok=True)
        raise

    summary: dict[str, object] = {
        "calendar_days": total_days,
        "active_user_day_rows": total_rows,
        "unique_users": len(unique_users),
        "total_events": total_events,
        "events_by_source": dict(events_by_source),
        "metadata_columns": list(DAILY_METADATA_COLUMNS),
        "feature_count": len(FEATURE_COLUMNS),
        "feature_columns": list(FEATURE_COLUMNS),
        "history_window_active_days": HISTORY_ACTIVE_DAYS,
        "minimum_personal_history_days": MIN_PERSONAL_HISTORY_DAYS,
        "active_days_with_insufficient_personal_history": insufficient_history_days,
        "active_days_with_sufficient_personal_history": sufficient_history_days,
        "labels_accessed": False,
        "answers_directory_accessed": False,
        "output_path": str(destination),
        "output_size_mb": round(destination.stat().st_size / (1024 ** 2), 2),
    }

    print("\n" + "=" * 72)
    print("DAILY FEATURE PIPELINE COMPLETED")
    print("=" * 72)
    for key in (
        "calendar_days",
        "active_user_day_rows",
        "unique_users",
        "total_events",
        "feature_count",
        "active_days_with_insufficient_personal_history",
        "active_days_with_sufficient_personal_history",
        "output_size_mb",
    ):
        print(f"{key}: {summary[key]}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build causal daily user behavior features from CERT r5.2."
    )
    parser.add_argument("--dataset-dir", default="data/raw/r5.2")
    parser.add_argument(
        "--output",
        default="data/interim/cert_r52_daily_user_features.csv.gz",
    )
    parser.add_argument("--chunksize", type=int, default=100_000)
    parser.add_argument(
        "--weekend-days",
        type=int,
        nargs="+",
        default=(5, 6),
        help="Pandas weekday numbers: Monday=0, ..., Sunday=6. Default: 5 6.",
    )
    parser.add_argument(
        "--raw-quality-report",
        default="data/interim/phase1_raw_quality_report.json",
        help="Canonical raw audit used for source availability metadata.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace the canonical output only after full validation succeeds.",
    )
    args = parser.parse_args()
    source_availability = load_source_availability_from_report(args.raw_quality_report)
    run_daily_feature_pipeline(
        dataset_dir=args.dataset_dir,
        output_path=args.output,
        chunksize=args.chunksize,
        weekend_days=tuple(args.weekend_days),
        source_availability=source_availability,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
