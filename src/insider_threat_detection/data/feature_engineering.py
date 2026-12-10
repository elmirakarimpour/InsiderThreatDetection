from __future__ import annotations

import argparse
import gzip
import re
from collections import Counter
from pathlib import Path, PureWindowsPath
from urllib.parse import urlsplit

import numpy as np
import pandas as pd

SUPPORTED_SOURCES = {"logon", "device", "file", "http", "email"}
EMAIL_ADDRESS_PATTERN = re.compile(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}")

FILE_EXTENSION_GROUPS = {
    "document": {".doc", ".docx", ".xls", ".xlsx", ".ppt", ".pptx", ".rtf", ".odt"},
    "pdf": {".pdf"},
    "image": {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".tif", ".tiff"},
    "text": {".txt", ".csv", ".log", ".text"},
    "archive": {".zip", ".rar", ".7z", ".tar", ".gz"},
    "executable": {".exe", ".msi", ".bat", ".cmd", ".ps1", ".sh"},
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
    weekday = timestamps.dt.dayofweek
    result["hour"] = timestamps.dt.hour
    result["day_of_week"] = weekday
    result["is_weekend"] = (weekday >= 5).astype("int8")
    result["day_of_week_sin"] = np.sin(2 * np.pi * weekday / 7)
    result["day_of_week_cos"] = np.cos(2 * np.pi * weekday / 7)
    return result


def aggregate_daily_user_features(
    events: pd.DataFrame,
    *,
    user_column: str = "user_id",
    timestamp_column: str = "timestamp",
    pc_column: str = "pc_id",
    source_column: str = "source",
    event_type_column: str = "event_type",
    workday_start_hour: int = 7,
    workday_end_hour: int = 19,
    weekend_days: tuple[int, ...] = (5, 6),
    internal_domains: set[str] | None = None,
) -> pd.DataFrame:
    """Build candidate behavioral features for each active user-day.

    The input must be a normalized event table with user_id, timestamp,
    source, and event_type. Source-specific columns are optional and are
    consumed only to derive aggregate counts/statistics.

    Weekday off-hours are before workday_start_hour or at/after
    workday_end_hour on non-weekend days. Weekend activity is counted
    separately. User IDs and dates remain as grouping keys; raw identifiers,
    email addresses, URLs, paths, and message content are not model features.

    This function returns active user-days only. Consecutive calendar-day
    completion (including zero-activity days) is handled by sequence building.
    """
    data = _prepare_events(
        events,
        user_column=user_column,
        timestamp_column=timestamp_column,
        pc_column=pc_column,
        source_column=source_column,
        event_type_column=event_type_column,
        workday_start_hour=workday_start_hour,
        workday_end_hour=workday_end_hour,
        weekend_days=weekend_days,
    )
    if data.empty:
        return pd.DataFrame(columns=[user_column, "date"])

    keys = [user_column, "_date"]
    base, first_hour, last_hour = _build_base_features(
        data, keys, timestamp_column, pc_column, event_type_column
    )

    extra: dict[str, pd.Series | int | float] = {
        "first_event_hour": first_hour,
        "last_event_hour": last_hour,
    }
    extra.update(_build_temporal_features(data, keys, source_column))
    extra.update(_build_logon_features(data, keys, source_column, event_type_column))
    extra.update(_build_device_features(data, keys, source_column, event_type_column))
    extra.update(_build_file_features(data, keys, source_column, event_type_column))
    extra.update(
        _build_email_features(
            data,
            keys,
            source_column,
            event_type_column,
            internal_domains,
        )
    )
    extra.update(_build_http_features(data, keys, source_column))

    additional = pd.DataFrame(extra, index=base.index)
    features = pd.concat([base, additional], axis=1)
    features = _add_derived_ratios(features)
    features = (
        features.astype(np.float64)
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
    )

    result = features.reset_index().rename(columns={"_date": "date"})
    return result.sort_values([user_column, "date"]).reset_index(drop=True)


def _prepare_events(
    events: pd.DataFrame,
    *,
    user_column: str,
    timestamp_column: str,
    pc_column: str,
    source_column: str,
    event_type_column: str,
    workday_start_hour: int,
    workday_end_hour: int,
    weekend_days: tuple[int, ...],
) -> pd.DataFrame:
    required = {user_column, timestamp_column, source_column, event_type_column}
    missing = sorted(required - set(events.columns))
    if missing:
        raise ValueError(f"Events are missing required columns: {missing}")
    if not (0 <= workday_start_hour < 24 and 0 <= workday_end_hour < 24):
        raise ValueError("Work-hour boundaries must be between 0 and 23.")
    if workday_start_hour >= workday_end_hour:
        raise ValueError("workday_start_hour must be earlier than workday_end_hour.")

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
    data[event_type_column] = data[event_type_column].astype("string").str.strip().str.lower()
    _validate_event_types(data, source_column, event_type_column)

    if pc_column not in data.columns:
        data[pc_column] = ""
    data[pc_column] = data[pc_column].astype("string").fillna("").str.strip()

    timestamps = data[timestamp_column]
    weekdays = timestamps.dt.dayofweek
    hours = timestamps.dt.hour
    data["_date"] = timestamps.dt.normalize()
    data["_hour"] = hours
    data["_weekday_number"] = weekdays
    data.attrs["workday_start_hour"] = workday_start_hour
    data.attrs["workday_end_hour"] = workday_end_hour
    data["_is_weekend"] = weekdays.isin(weekend_values)
    data["_is_weekday"] = ~data["_is_weekend"]
    data["_weekday_off_hours"] = (
        data["_is_weekday"]
        & ((hours < workday_start_hour) | (hours >= workday_end_hour))
    )
    return data


def _build_base_features(
    data: pd.DataFrame,
    keys: list[str],
    timestamp_column: str,
    pc_column: str,
    event_type_column: str,
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    grouped = data.groupby(keys, sort=True, observed=True)
    base = grouped.agg(
        total_event_count=(event_type_column, "size"),
        active_hours_count=("_hour", "nunique"),
    )
    first_timestamp = grouped[timestamp_column].min()
    last_timestamp = grouped[timestamp_column].max()
    first_hour = (
        first_timestamp.dt.hour
        + first_timestamp.dt.minute / 60
        + first_timestamp.dt.second / 3600
    )
    last_hour = (
        last_timestamp.dt.hour
        + last_timestamp.dt.minute / 60
        + last_timestamp.dt.second / 3600
    )

    pc_rows = data.loc[data[pc_column].ne("")]
    base["unique_pc_count"] = pc_rows.groupby(keys)[pc_column].nunique()
    return base, first_hour, last_hour


def _group_count(
    data: pd.DataFrame,
    keys: list[str],
    mask: pd.Series,
) -> pd.Series:
    return mask.astype("int64").groupby(
        [data[keys[0]], data[keys[1]]], sort=True
    ).sum()


def _group_nunique(
    data: pd.DataFrame,
    keys: list[str],
    mask: pd.Series,
    column: str,
) -> pd.Series:
    if column not in data.columns:
        return pd.Series(dtype="float64")
    values = data.loc[mask & data[column].notna() & data[column].astype(str).ne("")]
    return values.groupby(keys)[column].nunique()


def _build_temporal_features(
    data: pd.DataFrame,
    keys: list[str],
    source_column: str,
) -> dict[str, pd.Series | int | float]:
    features: dict[str, pd.Series | int | float] = {}
    sources = data[source_column]

    for source in sorted(SUPPORTED_SOURCES):
        source_mask = sources.eq(source)
        count_name = "http_request_count" if source == "http" else f"{source}_event_count"
        features[count_name] = _group_count(data, keys, source_mask)
        features[f"{source}_weekday_off_hours_count"] = _group_count(
            data, keys, source_mask & data["_weekday_off_hours"]
        )
        features[f"{source}_weekend_event_count"] = _group_count(
            data, keys, source_mask & data["_is_weekend"]
        )
        features[f"{source}_unique_pc_count"] = _group_nunique(
            data, keys, source_mask, "pc_id"
        )

    features["active_source_count"] = sources.groupby(
        [data[keys[0]], data[keys[1]]], sort=True
    ).nunique()
    features["weekday_event_count"] = _group_count(data, keys, data["_is_weekday"])
    features["weekday_off_hours_event_count"] = _group_count(
        data, keys, data["_weekday_off_hours"]
    )
    features["weekday_before_work_hours_event_count"] = _group_count(
        data,
        keys,
        data["_is_weekday"] & (data["_hour"] < data.attrs.get("workday_start_hour", 7)),
    )
    features["weekday_after_work_hours_event_count"] = _group_count(
        data,
        keys,
        data["_is_weekday"] & (data["_hour"] >= data.attrs.get("workday_end_hour", 19)),
    )
    features["weekday_work_hours_event_count"] = _group_count(
        data, keys, data["_is_weekday"] & ~data["_weekday_off_hours"]
    )
    features["weekend_event_count"] = _group_count(data, keys, data["_is_weekend"])
    features["saturday_event_count"] = _group_count(
        data, keys, data["_weekday_number"].eq(5)
    )
    features["sunday_event_count"] = _group_count(
        data, keys, data["_weekday_number"].eq(6)
    )

    hour_counts = data.groupby(keys + ["_hour"], sort=True).size().unstack("_hour", fill_value=0)
    for hour in range(24):
        features[f"hour_{hour:02d}_count"] = (
            hour_counts[hour] if hour in hour_counts.columns else 0
        )

    grouped_dates = data.groupby(keys, sort=True)["_date"].first()
    day_of_week = grouped_dates.dt.dayofweek
    # The actual weekend flag is already stored per event and is constant per user-day.
    features["is_weekend"] = data.groupby(keys, sort=True)["_is_weekend"].first().astype("int8")
    features["day_of_week_sin"] = np.sin(2 * np.pi * day_of_week / 7)
    features["day_of_week_cos"] = np.cos(2 * np.pi * day_of_week / 7)
    return features


def _build_logon_features(
    data: pd.DataFrame,
    keys: list[str],
    source_column: str,
    event_type_column: str,
) -> dict[str, pd.Series]:
    source_mask = data[source_column].eq("logon")
    event_types = data[event_type_column]
    return {
        "logon_count": _group_count(data, keys, source_mask & event_types.eq("logon")),
        "logoff_count": _group_count(data, keys, source_mask & event_types.eq("logoff")),
    }


def _build_device_features(
    data: pd.DataFrame,
    keys: list[str],
    source_column: str,
    event_type_column: str,
) -> dict[str, pd.Series | int]:
    source_mask = data[source_column].eq("device")
    event_types = data[event_type_column]
    features: dict[str, pd.Series | int] = {
        "device_connect_count": _group_count(data, keys, source_mask & event_types.eq("connect")),
        "device_disconnect_count": _group_count(data, keys, source_mask & event_types.eq("disconnect")),
    }

    if "file_tree" not in data.columns:
        features.update({
            "device_file_tree_nonempty_count": 0,
            "device_file_tree_entry_count": 0,
            "device_file_tree_max_entries": 0,
            "device_file_tree_max_depth": 0,
            "device_unique_drive_count": 0,
        })
        return features

    device_rows = data.loc[source_mask, keys + ["file_tree"]].copy()
    if device_rows.empty:
        features.update({
            "device_file_tree_nonempty_count": 0,
            "device_file_tree_entry_count": 0,
            "device_file_tree_max_entries": 0,
            "device_file_tree_max_depth": 0,
            "device_unique_drive_count": 0,
        })
        return features

    device_rows["_tree_paths"] = device_rows["file_tree"].map(_parse_file_tree)
    device_rows["_tree_entry_count"] = device_rows["_tree_paths"].map(len)
    device_rows["_tree_max_depth"] = device_rows["_tree_paths"].map(
        lambda paths: max((_windows_path_depth(path) for path in paths), default=0)
    )
    device_rows["_tree_drives"] = device_rows["_tree_paths"].map(
        lambda paths: _windows_drive_letters(paths)
    )

    grouped = device_rows.groupby(keys, sort=True)
    features["device_file_tree_nonempty_count"] = grouped["_tree_entry_count"].apply(
        lambda values: int(values.gt(0).sum())
    )
    features["device_file_tree_entry_count"] = grouped["_tree_entry_count"].sum()
    features["device_file_tree_max_entries"] = grouped["_tree_entry_count"].max()
    features["device_file_tree_max_depth"] = grouped["_tree_max_depth"].max()
    features["device_unique_drive_count"] = grouped["_tree_drives"].agg(
        lambda groups: len(set().union(*groups))
    )
    return features


def _build_file_features(
    data: pd.DataFrame,
    keys: list[str],
    source_column: str,
    event_type_column: str,
) -> dict[str, pd.Series | int]:
    features: dict[str, pd.Series | int] = {}
    source_mask = data[source_column].eq("file")
    if source_mask.any():
        required_file_columns = {"filename", "to_removable_media", "from_removable_media"}
        missing_file_columns = sorted(required_file_columns - set(data.columns))
        if missing_file_columns:
            raise ValueError(
                f"File events are missing required source columns: {missing_file_columns}"
            )
    event_types = data[event_type_column]
    file_open = source_mask & event_types.eq("file open")
    file_write = source_mask & event_types.eq("file write")

    features["file_open_count"] = _group_count(data, keys, file_open)
    features["file_write_count"] = _group_count(data, keys, file_write)

    has_to_flag = "to_removable_media" in data.columns
    has_from_flag = "from_removable_media" in data.columns
    to_removable = _boolean_column(data, "to_removable_media")
    from_removable = _boolean_column(data, "from_removable_media")

    features["file_to_removable_count"] = _group_count(data, keys, source_mask & to_removable)
    features["file_from_removable_count"] = _group_count(data, keys, source_mask & from_removable)
    features["file_open_from_removable_count"] = _group_count(
        data, keys, file_open & from_removable
    )
    features["file_write_to_removable_count"] = _group_count(
        data, keys, file_write & to_removable
    )
    features["file_open_from_local_count"] = (
        _group_count(data, keys, file_open & ~from_removable) if has_from_flag else 0
    )
    features["file_write_to_local_count"] = (
        _group_count(data, keys, file_write & ~to_removable) if has_to_flag else 0
    )

    if has_to_flag or has_from_flag:
        any_removable = to_removable | from_removable
        features["file_removable_activity_count"] = _group_count(
            data, keys, source_mask & any_removable
        )
    else:
        features["file_removable_activity_count"] = 0

    if "filename" in data.columns:
        extensions = data["filename"].map(_file_extension)
        features["unique_file_count"] = _group_nunique(data, keys, source_mask, "filename")
        data = data.assign(_file_extension=extensions)
        features["unique_file_extension_count"] = _group_nunique(
            data, keys, source_mask, "_file_extension"
        )
        for category, allowed_extensions in FILE_EXTENSION_GROUPS.items():
            features[f"{category}_file_count"] = _group_count(
                data, keys, source_mask & data["_file_extension"].isin(allowed_extensions)
            )
        known_extensions = set().union(*FILE_EXTENSION_GROUPS.values())
        features["other_file_count"] = _group_count(
            data, keys, source_mask & ~data["_file_extension"].isin(known_extensions)
        )
    else:
        features["unique_file_count"] = 0
        features["unique_file_extension_count"] = 0
        for category in FILE_EXTENSION_GROUPS:
            features[f"{category}_file_count"] = 0
        features["other_file_count"] = 0
    return features


def _build_email_features(
    data: pd.DataFrame,
    keys: list[str],
    source_column: str,
    event_type_column: str,
    internal_domains: set[str] | None,
) -> dict[str, pd.Series | int | float]:
    features: dict[str, pd.Series | int | float] = {}
    email_rows = data.loc[data[source_column].eq("email")].copy()
    if not email_rows.empty:
        required_email_columns = {"size", "attachments", "to", "cc", "bcc"}
        missing_email_columns = sorted(required_email_columns - set(email_rows.columns))
        if missing_email_columns:
            raise ValueError(
                f"Email events are missing required source columns: {missing_email_columns}"
            )

    for column in ("to", "cc", "bcc"):
        raw = (
            email_rows[column]
            if column in email_rows.columns
            else pd.Series("", index=email_rows.index, dtype="string")
        )
        addresses = raw.map(_extract_addresses)
        email_rows[f"_{column}_addresses"] = addresses
        email_rows[f"_{column}_count"] = addresses.map(len).astype("int64")

    email_rows["_recipients"] = [
        sorted(set(to_values + cc_values + bcc_values))
        for to_values, cc_values, bcc_values in zip(
            email_rows["_to_addresses"],
            email_rows["_cc_addresses"],
            email_rows["_bcc_addresses"],
        )
    ]
    email_rows["_recipient_count"] = email_rows[
        ["_to_count", "_cc_count", "_bcc_count"]
    ].sum(axis=1)
    email_rows["_attachment_count"] = (
        email_rows["attachments"].map(_attachment_count)
        if "attachments" in email_rows.columns
        else 0
    )
    has_size = "size" in email_rows.columns
    email_rows["_size"] = (
        pd.to_numeric(email_rows["size"], errors="coerce")
        if has_size
        else pd.Series(np.nan, index=email_rows.index, dtype="float64")
    )
    email_rows["_sent"] = email_rows[event_type_column].eq("send")
    email_rows["_received"] = email_rows[event_type_column].eq("receive")

    for direction, direction_mask in (
        ("send", email_rows["_sent"]),
        ("receive", email_rows["_received"]),
    ):
        features[f"email_{direction}_count"] = email_rows.loc[direction_mask].groupby(keys).size()

    for column in ("to", "cc", "bcc"):
        features[f"email_{column}_recipient_count"] = email_rows.groupby(keys)[
            f"_{column}_count"
        ].sum()

    features["emails_with_attachments_count"] = email_rows.groupby(keys)[
        "_attachment_count"
    ].apply(lambda values: int(values.gt(0).sum()))
    features["total_attachment_count"] = email_rows.groupby(keys)["_attachment_count"].sum()
    features["email_sent_attachment_count"] = email_rows.loc[email_rows["_sent"]].groupby(keys)[
        "_attachment_count"
    ].sum()
    features["email_received_attachment_count"] = email_rows.loc[email_rows["_received"]].groupby(keys)[
        "_attachment_count"
    ].sum()
    features["bcc_email_count"] = email_rows.groupby(keys)["_bcc_count"].apply(
        lambda values: int(values.gt(0).sum())
    )
    features["multi_recipient_email_count"] = email_rows.groupby(keys)["_recipient_count"].apply(
        lambda values: int(values.gt(1).sum())
    )
    features["unique_email_recipient_count"] = email_rows.groupby(keys)["_recipients"].agg(
        lambda groups: len(set().union(*groups))
    )

    for direction, direction_mask in (
        ("sent", email_rows["_sent"]),
        ("received", email_rows["_received"]),
    ):
        size_stats = email_rows.loc[direction_mask].groupby(keys)["_size"].agg(
            ["sum", "mean", "max"]
        )
        features[f"email_{direction}_size_total_log1p"] = np.log1p(
            size_stats["sum"].clip(lower=0)
        )
        features[f"email_{direction}_size_mean_log1p"] = np.log1p(
            size_stats["mean"].clip(lower=0)
        )
        features[f"email_{direction}_size_max_log1p"] = np.log1p(
            size_stats["max"].clip(lower=0)
        )

    features["email_invalid_size_count"] = (
        email_rows.groupby(keys)["_size"].apply(lambda values: int(values.isna().sum()))
        if has_size
        else 0
    )

    if internal_domains is not None:
        domains = {
            str(value).strip().lower().lstrip("@")
            for value in internal_domains
            if str(value).strip()
        }
        if not domains:
            raise ValueError("internal_domains was provided but contains no valid domains.")
        features["unique_external_recipient_count"] = email_rows.groupby(keys)["_recipients"].agg(
            lambda groups: len({
                address
                for group in groups
                for address in group
                if address.rsplit("@", 1)[-1].lower() not in domains
            })
        )
    return features


def _build_http_features(
    data: pd.DataFrame,
    keys: list[str],
    source_column: str,
) -> dict[str, pd.Series | int | float]:
    features: dict[str, pd.Series | int | float] = {}
    http_rows = data.loc[data[source_column].eq("http")].copy()
    if not http_rows.empty and "url" not in data.columns:
        raise ValueError("HTTP events are missing the required 'url' column.")
    if http_rows.empty and "url" not in data.columns:
        return {
            "unique_url_count": 0,
            "unique_host_count": 0,
            "http_host_entropy": 0.0,
            "http_top_host_share": 0.0,
        }
    http_rows["_url"] = http_rows["url"].astype("string").fillna("").str.strip()
    http_rows["_host"] = http_rows["_url"].map(_extract_host)
    features["unique_url_count"] = http_rows.loc[http_rows["_url"].ne("")].groupby(keys)[
        "_url"
    ].nunique()
    host_rows = http_rows.loc[http_rows["_host"].ne("")]
    features["unique_host_count"] = host_rows.groupby(keys)["_host"].nunique()
    host_counts = host_rows.groupby(keys + ["_host"], sort=True).size()
    if host_counts.empty:
        features["http_host_entropy"] = pd.Series(dtype="float64")
        features["http_top_host_share"] = pd.Series(dtype="float64")
    else:
        host_totals = host_counts.groupby(level=[0, 1]).transform("sum")
        probabilities = host_counts / host_totals
        features["http_host_entropy"] = (
            -(probabilities * np.log2(probabilities))
        ).groupby(level=[0, 1]).sum()
        features["http_top_host_share"] = (
            host_counts.groupby(level=[0, 1]).max()
            / host_totals.groupby(level=[0, 1]).first()
        )
    return features


def _add_derived_ratios(features: pd.DataFrame) -> pd.DataFrame:
    result = features.copy()
    result["weekday_off_hours_event_ratio"] = (
        result["weekday_off_hours_event_count"]
        / result["weekday_event_count"].replace(0, np.nan)
    )
    result["weekend_event_ratio"] = (
        result["weekend_event_count"] / result["total_event_count"].replace(0, np.nan)
    )
    result["weekday_before_work_hours_ratio"] = (
        result["weekday_before_work_hours_event_count"]
        / result["weekday_event_count"].replace(0, np.nan)
    )
    result["weekday_after_work_hours_ratio"] = (
        result["weekday_after_work_hours_event_count"]
        / result["weekday_event_count"].replace(0, np.nan)
    )
    result["logon_logoff_difference"] = result["logon_count"] - result["logoff_count"]
    result["device_connect_disconnect_difference"] = (
        result["device_connect_count"] - result["device_disconnect_count"]
    )
    result["file_write_to_open_ratio"] = (
        result["file_write_count"] / result["file_open_count"].replace(0, np.nan)
    )
    result["file_removable_activity_ratio"] = (
        result["file_removable_activity_count"]
        / result["file_event_count"].replace(0, np.nan)
    )
    result["email_send_receive_ratio"] = (
        result["email_send_count"] / result["email_receive_count"].replace(0, np.nan)
    )
    result["email_attachment_ratio"] = (
        result["emails_with_attachments_count"]
        / result["email_event_count"].replace(0, np.nan)
    )
    result["http_unique_host_ratio"] = (
        result["unique_host_count"] / result["http_request_count"].replace(0, np.nan)
    )
    result["active_hour_ratio"] = result["active_hours_count"] / 24.0

    source_columns = [
        "logon_event_count",
        "device_event_count",
        "file_event_count",
        "http_request_count",
        "email_event_count",
    ]
    source_values = result[source_columns].to_numpy(dtype=np.float64)
    source_totals = source_values.sum(axis=1, keepdims=True)
    proportions = np.divide(
        source_values,
        source_totals,
        out=np.zeros_like(source_values),
        where=source_totals > 0,
    )
    entropy_terms = np.zeros_like(proportions)
    positive = proportions > 0
    entropy_terms[positive] = -proportions[positive] * np.log2(proportions[positive])
    result["source_activity_entropy"] = entropy_terms.sum(axis=1)
    return result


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
    }
    for source, valid_types in allowed.items():
        mask = data[source_column].eq(source)
        activity_values = data.loc[mask, event_type_column]
        if activity_values.isna().any() or activity_values.eq("").any():
            raise ValueError(f"{source} events contain missing activity values.")
        unexpected = sorted(set(activity_values) - valid_types)
        if unexpected:
            raise ValueError(f"Unexpected {source} activity values: {unexpected}")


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
    """Return normalized drive letters from a list of Windows paths."""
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


def _attachment_count(value: object) -> int:
    if pd.isna(value) or not str(value).strip():
        return 0
    return sum(bool(item.strip()) for item in str(value).split(";"))


def _extract_addresses(value: object) -> list[str]:
    if pd.isna(value) or not str(value).strip():
        return []
    return sorted({address.lower() for address in EMAIL_ADDRESS_PATTERN.findall(str(value))})


def _extract_host(value: object) -> str:
    if pd.isna(value) or not str(value).strip():
        return ""
    raw = str(value).strip()
    try:
        parsed = urlsplit(raw)
        if not parsed.hostname:
            parsed = urlsplit(f"//{raw}")
        return (parsed.hostname or "").lower()
    except ValueError:
        return ""



def run_daily_feature_pipeline(
    *,
    dataset_dir: str | Path = "data/raw/r5.2",
    output_path: str | Path = "data/interim/cert_r52_daily_user_features.csv.gz",
    chunksize: int = 100_000,
    workday_start_hour: int = 7,
    workday_end_hour: int = 19,
    weekend_days: tuple[int, ...] = (5, 6),
    overwrite: bool = False,
) -> dict[str, object]:
    """Stream CERT sources and write the daily user-feature table.

    The five raw sources are streamed and merged by calendar day through the
    ingestion module. Only one day's normalized events and its user-day
    feature frame are held at a time. The raw dataset is never modified.

    The work-hour definition is configurable. Defaults are 07:00 inclusive
    through 19:00 exclusive on weekdays; Saturday and Sunday are separate
    weekend days (pandas weekday values 5 and 6).
    """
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
    if not (0 <= workday_start_hour < 24 and 0 <= workday_end_hour < 24):
        raise ValueError("Work-hour boundaries must be between 0 and 23.")
    if workday_start_hour >= workday_end_hour:
        raise ValueError("workday_start_hour must be earlier than workday_end_hour.")
    if not weekend_days or not set(weekend_days).issubset(set(range(7))):
        raise ValueError("weekend_days must contain valid weekday numbers (0-6).")

    for source in SOURCE_SCHEMAS:
        source_path = source_dir / f"{source}.csv"
        if not source_path.is_file():
            raise FileNotFoundError(f"Required CERT source file is missing: {source_path}")

    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and not overwrite:
        raise FileExistsError(
            f"Output already exists: {destination}. Pass overwrite=True only "
            "after checking that replacement is intended."
        )

    partial_path = destination.with_name(destination.name + ".partial")
    if partial_path.exists():
        raise FileExistsError(
            f"A previous partial output exists: {partial_path}. Inspect it before rerunning."
        )

    source_feature_columns = {
        "logon": "logon_event_count",
        "device": "device_event_count",
        "file": "file_event_count",
        "http": "http_request_count",
        "email": "email_event_count",
    }

    total_days = 0
    total_rows = 0
    total_events = 0
    off_hours_events = 0
    weekend_events = 0
    saturday_events = 0
    sunday_events = 0
    unique_users: set[str] = set()
    events_by_source: Counter[str] = Counter()
    expected_columns: list[str] | None = None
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

                daily_features = aggregate_daily_user_features(
                    day_events,
                    workday_start_hour=workday_start_hour,
                    workday_end_hour=workday_end_hour,
                    weekend_days=weekend_days,
                )
                if daily_features.empty:
                    raise RuntimeError(f"No user-day features were generated for {day.date()}")
                if not daily_features["date"].eq(day).all():
                    raise RuntimeError(f"Feature date mismatch for {day.date()}")
                if daily_features.duplicated(["user_id", "date"]).any():
                    raise RuntimeError(f"Duplicate user-day rows detected for {day.date()}")

                input_event_count = len(day_events)
                aggregated_event_count = int(round(daily_features["total_event_count"].sum()))
                if aggregated_event_count != input_event_count:
                    raise RuntimeError(
                        f"Event conservation failure on {day.date()}: "
                        f"input={input_event_count}, aggregated={aggregated_event_count}"
                    )

                weekday_partition = (
                    daily_features["weekday_event_count"]
                    + daily_features["weekend_event_count"]
                )
                if not np.allclose(
                    weekday_partition.to_numpy(dtype=np.float64),
                    daily_features["total_event_count"].to_numpy(dtype=np.float64),
                ):
                    raise RuntimeError(
                        f"Weekday/weekend partition mismatch on {day.date()}"
                    )

                workday_partition = (
                    daily_features["weekday_off_hours_event_count"]
                    + daily_features["weekday_work_hours_event_count"]
                )
                if not np.allclose(
                    workday_partition.to_numpy(dtype=np.float64),
                    daily_features["weekday_event_count"].to_numpy(dtype=np.float64),
                ):
                    raise RuntimeError(
                        f"Work-hours/off-hours partition mismatch on {day.date()}"
                    )

                if set(weekend_days) == {5, 6}:
                    weekend_split = (
                        daily_features["saturday_event_count"]
                        + daily_features["sunday_event_count"]
                    )
                    if not np.allclose(
                        weekend_split.to_numpy(dtype=np.float64),
                        daily_features["weekend_event_count"].to_numpy(dtype=np.float64),
                    ):
                        raise RuntimeError(
                            f"Saturday/Sunday partition mismatch on {day.date()}"
                        )

                day_source_counts = day_events["source"].value_counts()
                for source, feature_column in source_feature_columns.items():
                    expected = int(day_source_counts.get(source, 0))
                    observed = int(round(daily_features[feature_column].sum()))
                    if observed != expected:
                        raise RuntimeError(
                            f"{source} count mismatch on {day.date()}: "
                            f"input={expected}, aggregated={observed}"
                        )

                if expected_columns is None:
                    expected_columns = list(daily_features.columns)
                elif list(daily_features.columns) != expected_columns:
                    raise RuntimeError(
                        f"Feature schema changed on {day.date()}; refusing inconsistent output."
                    )

                feature_columns = [
                    column for column in daily_features.columns
                    if column not in {"user_id", "date"}
                ]
                numeric_values = daily_features[feature_columns].to_numpy(dtype=np.float64)
                if not np.isfinite(numeric_values).all():
                    raise RuntimeError(f"Non-finite feature values found on {day.date()}")

                daily_features.to_csv(
                    output,
                    index=False,
                    header=(total_days == 0),
                )

                total_days += 1
                total_rows += len(daily_features)
                total_events += input_event_count
                off_hours_events += int(daily_features["weekday_off_hours_event_count"].sum())
                weekend_events += int(daily_features["weekend_event_count"].sum())
                saturday_events += int(daily_features["saturday_event_count"].sum())
                sunday_events += int(daily_features["sunday_event_count"].sum())
                unique_users.update(daily_features["user_id"].astype(str))
                events_by_source.update(day_source_counts.to_dict())
                previous_day = day

                print(
                    f"Processed {day.date()} | events={input_event_count:,} | "
                    f"active_user_days={len(daily_features):,}"
                )

        if total_days == 0 or total_rows == 0:
            raise RuntimeError("No daily user features were generated from the source files.")

        # Publish only a fully completed output file.
        partial_path.replace(destination)

    except Exception:
        # Do not expose a failed/partial result under the final output name.
        # Keep the partial file for diagnosis and safe manual recovery.
        raise

    summary: dict[str, object] = {
        "calendar_days": total_days,
        "active_user_day_rows": total_rows,
        "unique_users": len(unique_users),
        "total_events": total_events,
        "events_by_source": dict(events_by_source),
        "weekday_off_hours_events": off_hours_events,
        "weekend_events": weekend_events,
        "saturday_events": saturday_events,
        "sunday_events": sunday_events,
        "total_columns": len(expected_columns or []),
        "numeric_candidate_features": max(0, len(expected_columns or []) - 2),
        "output_path": str(destination),
        "output_size_mb": round(destination.stat().st_size / (1024 ** 2), 2),
    }

    print("\n" + "=" * 72)
    print("DAILY FEATURE PIPELINE COMPLETED")
    print("=" * 72)
    for key, value in summary.items():
        print(f"{key}: {value}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build daily user-behavior features from CERT r5.2."
    )
    parser.add_argument("--dataset-dir", default="data/raw/r5.2")
    parser.add_argument(
        "--output",
        default="data/interim/cert_r52_daily_user_features.csv.gz",
    )
    parser.add_argument("--chunksize", type=int, default=100_000)
    parser.add_argument("--workday-start-hour", type=int, default=7)
    parser.add_argument("--workday-end-hour", type=int, default=19)
    parser.add_argument(
        "--weekend-days",
        type=int,
        nargs="+",
        default=(5, 6),
        help="Pandas weekday numbers: Monday=0, ..., Sunday=6. Default: 5 6.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing output after explicit user request.",
    )
    args = parser.parse_args()

    run_daily_feature_pipeline(
        dataset_dir=args.dataset_dir,
        output_path=args.output,
        chunksize=args.chunksize,
        workday_start_hour=args.workday_start_hour,
        workday_end_hour=args.workday_end_hour,
        weekend_days=tuple(args.weekend_days),
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
