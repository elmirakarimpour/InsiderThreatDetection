from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
import heapq
import json
from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd


# CERT r5.2 source schemas. Large text/content fields are intentionally excluded
# from the behavioral feature pipeline to reduce memory use and avoid text/PII leakage.
SOURCE_SCHEMAS: Final[dict[str, tuple[str, ...]]] = {
    "logon": ("id", "date", "user", "pc", "activity"),
    "device": ("id", "date", "user", "pc", "file_tree", "activity"),
    "file": (
        "id",
        "date",
        "user",
        "pc",
        "filename",
        "activity",
        "to_removable_media",
        "from_removable_media",
    ),
    "http": ("id", "date", "user", "pc", "url"),
    "email": (
        "id",
        "date",
        "user",
        "pc",
        "to",
        "cc",
        "bcc",
        "from",
        "activity",
        "size",
        "attachments",
    ),
}

SOURCE_FILES: Final[dict[str, str]] = {
    source: f"{source}.csv" for source in SOURCE_SCHEMAS
}

NORMALIZED_COLUMNS: Final[tuple[str, ...]] = (
    "event_id",
    "timestamp",
    "event_date",
    "event_hour",
    "day_of_week",
    "user_id",
    "pc_id",
    "source",
    "event_type",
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
)

DATE_FORMAT: Final[str] = "%m/%d/%Y %H:%M:%S"

EXPECTED_ACTIVITY_TYPES: Final[dict[str, set[str]]] = {
    "logon": {"logon", "logoff"},
    "device": {"connect", "disconnect"},
    "file": {"file open", "file write"},
    "email": {"send", "receive"},
    # HTTP has no activity column in CERT r5.2; it is represented as "request".
    "http": {"request"},
}


def read_csv(path: str | Path, **kwargs: object) -> pd.DataFrame:
    """Read a small CSV file into memory without modifying its source.

    Use ``iter_normalized_source_chunks`` for the large CERT activity logs.
    """
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Dataset file does not exist: {source}")
    return pd.read_csv(source, **kwargs)


def iter_normalized_source_chunks(
    dataset_dir: str | Path,
    source: str,
    *,
    chunksize: int = 100_000,
    encoding: str = "utf-8-sig",
) -> Iterator[pd.DataFrame]:
    """Yield normalized, memory-bounded chunks from one CERT r5.2 source.

    Each yielded frame uses the same canonical columns. Source-specific values
    are retained only when needed by behavioral feature extraction. Raw message
    and web-page content are never loaded.

    The function validates required fields and timestamps and fails fast rather
    than silently dropping malformed records. It does not sort or concatenate
    chunks; downstream aggregation must be order-independent or explicitly sort.
    """
    normalized_source = str(source).strip().lower()
    if normalized_source not in SOURCE_SCHEMAS:
        supported = ", ".join(sorted(SOURCE_SCHEMAS))
        raise ValueError(f"Unsupported source '{source}'. Expected one of: {supported}.")
    if chunksize < 1:
        raise ValueError("chunksize must be a positive integer.")

    root = Path(dataset_dir)
    path = root / SOURCE_FILES[normalized_source]
    if not path.is_file():
        raise FileNotFoundError(f"CERT source file does not exist: {path}")

    raw_columns = list(SOURCE_SCHEMAS[normalized_source])
    try:
        reader = pd.read_csv(
            path,
            usecols=raw_columns,
            dtype=str,
            keep_default_na=False,
            encoding=encoding,
            chunksize=chunksize,
            on_bad_lines="error",
        )
        for chunk_number, raw in enumerate(reader, start=1):
            yield _normalize_chunk(raw, normalized_source, chunk_number)
    except ValueError as exc:
        # Include the source path while preserving the original parsing details.
        raise ValueError(f"Could not parse required columns/rows in {path}: {exc}") from exc


def iter_normalized_event_chunks(
    dataset_dir: str | Path,
    *,
    sources: tuple[str, ...] | list[str] | None = None,
    chunksize: int = 100_000,
    encoding: str = "utf-8-sig",
) -> Iterator[pd.DataFrame]:
    """Yield normalized chunks from the requested sources, one source at a time.

    The default order is logon, device, file, http, email. Chunks are not merged
    across files, so the caller can process them without loading the complete
    multi-gigabyte dataset into memory.
    """
    selected_sources = tuple(sources) if sources is not None else tuple(SOURCE_SCHEMAS)
    normalized_sources = tuple(str(item).strip().lower() for item in selected_sources)
    unknown = sorted(set(normalized_sources) - set(SOURCE_SCHEMAS))
    if unknown:
        raise ValueError(f"Unsupported sources requested: {unknown}")
    if len(set(normalized_sources)) != len(normalized_sources):
        raise ValueError("Each source may be requested only once.")

    for source in normalized_sources:
        yield from iter_normalized_source_chunks(
            dataset_dir,
            source,
            chunksize=chunksize,
            encoding=encoding,
        )


def _normalize_chunk(
    raw: pd.DataFrame,
    source: str,
    chunk_number: int,
) -> pd.DataFrame:
    """Map one source-specific raw chunk to the canonical event schema."""
    rename_map = {
        "id": "event_id",
        "date": "timestamp",
        "user": "user_id",
        "pc": "pc_id",
        "activity": "event_type",
        "from": "sender",
    }
    frame = raw.rename(columns=rename_map).copy()

    # HTTP records do not have an activity column in CERT r5.2.
    if source == "http":
        frame["event_type"] = "request"

    for column in NORMALIZED_COLUMNS:
        if column not in frame.columns:
            frame[column] = pd.NA

    frame["event_id"] = frame["event_id"].astype("string").str.strip()
    frame["user_id"] = frame["user_id"].astype("string").str.strip()
    frame["pc_id"] = frame["pc_id"].astype("string").fillna("").str.strip()
    frame["source"] = source
    frame["event_type"] = (
        frame["event_type"].astype("string").fillna("").str.strip().str.lower()
    )

    invalid_id = frame["event_id"].isna() | frame["event_id"].eq("")
    invalid_user = frame["user_id"].isna() | frame["user_id"].eq("")
    invalid_type = frame["event_type"].isna() | frame["event_type"].eq("")

    if invalid_id.any():
        raise ValueError(
            f"{source} chunk {chunk_number} contains {int(invalid_id.sum())} "
            "missing/empty event IDs."
        )
    if invalid_user.any():
        raise ValueError(
            f"{source} chunk {chunk_number} contains {int(invalid_user.sum())} "
            "missing/empty user IDs."
        )
    if invalid_type.any():
        raise ValueError(
            f"{source} chunk {chunk_number} contains {int(invalid_type.sum())} "
            "missing/empty activity types."
        )

    raw_timestamps = frame["timestamp"].astype("string").str.strip()
    timestamps = pd.to_datetime(
        raw_timestamps,
        format=DATE_FORMAT,
        errors="coerce",
    )
    invalid_timestamp = timestamps.isna()
    if invalid_timestamp.any():
        examples = raw_timestamps.loc[invalid_timestamp].head(5).tolist()
        raise ValueError(
            f"{source} chunk {chunk_number} contains "
            f"{int(invalid_timestamp.sum())} invalid timestamps. "
            f"Expected format {DATE_FORMAT!r}; examples: {examples}"
        )
    frame["timestamp"] = timestamps
    frame["event_date"] = timestamps.dt.normalize()
    frame["event_hour"] = timestamps.dt.hour.astype("int8")
    frame["day_of_week"] = timestamps.dt.day_of_week.astype("int8")

    # Normalize CERT boolean flags as strings here. The feature layer validates
    # their values before using them, preserving the distinction from other sources.
    for column in ("to_removable_media", "from_removable_media"):
        if column in frame.columns:
            frame[column] = frame[column].astype("string").str.strip()

    # Preserve the event attributes needed downstream, but exclude raw content.
    return frame.loc[:, NORMALIZED_COLUMNS].reset_index(drop=True)


def iter_normalized_source_day_frames(
    dataset_dir: str | Path,
    source: str,
    *,
    chunksize: int = 100_000,
    encoding: str = "utf-8-sig",
) -> Iterator[tuple[pd.Timestamp, pd.DataFrame]]:
    """Yield complete calendar-day event frames from one source.

    The source file must be globally chronological by timestamp. Ordering is
    validated across and within chunks. The final day in each chunk is retained
    until the next chunk arrives, preventing a user-day from being split at a
    chunk boundary. At most one unfinished day plus one input chunk is held.

    A ValueError is raised if timestamps are out of order; silently aggregating
    an incomplete day would produce incorrect daily behavioural features.
    """
    pending: pd.DataFrame | None = None
    previous_timestamp: pd.Timestamp | None = None

    for chunk_number, chunk in enumerate(
        iter_normalized_source_chunks(
            dataset_dir, source, chunksize=chunksize, encoding=encoding
        ),
        start=1,
    ):
        timestamps = chunk["timestamp"]
        if not timestamps.is_monotonic_increasing:
            raise ValueError(
                f"{source}.csv chunk {chunk_number} is not chronological. "
                "Daily streaming aggregation requires globally sorted timestamps."
            )
        if previous_timestamp is not None and not chunk.empty:
            first_timestamp = timestamps.iloc[0]
            if first_timestamp < previous_timestamp:
                raise ValueError(
                    f"{source}.csv is not chronological at chunk boundary "
                    f"{chunk_number}: {first_timestamp} follows {previous_timestamp}."
                )
        if not chunk.empty:
            previous_timestamp = timestamps.iloc[-1]

        combined = (
            chunk
            if pending is None or pending.empty
            else pd.concat([pending, chunk], ignore_index=True)
        )
        if combined.empty:
            continue

        calendar_days = combined["timestamp"].dt.normalize()
        final_day = calendar_days.max()
        complete_mask = calendar_days < final_day
        complete = combined.loc[complete_mask]
        pending = combined.loc[~complete_mask].reset_index(drop=True)

        if not complete.empty:
            complete = complete.assign(_calendar_day=complete["timestamp"].dt.normalize())
            for day, day_frame in complete.groupby("_calendar_day", sort=True):
                yield pd.Timestamp(day), day_frame.drop(columns="_calendar_day").reset_index(drop=True)

    if pending is not None and not pending.empty:
        pending_day = pending["timestamp"].dt.normalize()
        pending = pending.assign(_calendar_day=pending_day)
        for day, day_frame in pending.groupby("_calendar_day", sort=True):
            yield pd.Timestamp(day), day_frame.drop(columns="_calendar_day").reset_index(drop=True)


def iter_normalized_daily_event_frames(
    dataset_dir: str | Path,
    *,
    sources: tuple[str, ...] | list[str] | None = None,
    chunksize: int = 100_000,
    encoding: str = "utf-8-sig",
) -> Iterator[tuple[pd.Timestamp, pd.DataFrame]]:
    """Merge source streams into one event frame per calendar day.

    Each raw source is streamed independently and must be chronologically
    ordered. A small heap performs a five-way merge by calendar day, so events
    from different sources for the same date are aggregated together. The
    yielded frame contains only one day's events, not the complete dataset.
    """
    selected_sources = tuple(sources) if sources is not None else tuple(SOURCE_SCHEMAS)
    normalized_sources = tuple(str(item).strip().lower() for item in selected_sources)
    unknown = sorted(set(normalized_sources) - set(SOURCE_SCHEMAS))
    if unknown:
        raise ValueError(f"Unsupported sources requested: {unknown}")
    if len(set(normalized_sources)) != len(normalized_sources):
        raise ValueError("Each source may be requested only once.")

    iterators = {
        source: iter(
            iter_normalized_source_day_frames(
                dataset_dir, source, chunksize=chunksize, encoding=encoding
            )
        )
        for source in normalized_sources
    }
    heap: list[tuple[pd.Timestamp, str, pd.DataFrame]] = []

    for source, iterator in iterators.items():
        try:
            day, frame = next(iterator)
        except StopIteration:
            continue
        heapq.heappush(heap, (day, source, frame))

    while heap:
        current_day = heap[0][0]
        daily_parts: list[pd.DataFrame] = []
        sources_to_advance: list[str] = []

        while heap and heap[0][0] == current_day:
            _, source, frame = heapq.heappop(heap)
            daily_parts.append(frame)
            sources_to_advance.append(source)

        combined_day = pd.concat(daily_parts, ignore_index=True, sort=False)
        yield current_day, combined_day

        for source in sources_to_advance:
            iterator = iterators[source]
            try:
                next_day, next_frame = next(iterator)
            except StopIteration:
                continue
            heapq.heappush(heap, (next_day, source, next_frame))


def audit_raw_sources(
    dataset_dir: str | Path = "data/raw/r5.2",
    *,
    output_path: str | Path | None = None,
    chunksize: int = 200_000,
    encoding: str = "utf-8-sig",
    overwrite: bool = False,
) -> dict[str, object]:
    """Inspect every record of the five CERT r5.2 sources with bounded memory.

    The audit reports actual headers, usable/excluded columns, row and user
    counts, missing fields, invalid timestamps, duplicate event IDs (using a
    64-bit deterministic pandas hash with negligible collision probability for
    this row count), event-type values, timestamp ordering, and date coverage.
    It never reads answer files or raw content fields.
    """
    root = Path(dataset_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"CERT dataset directory does not exist: {root}")
    if chunksize < 1:
        raise ValueError("chunksize must be positive.")

    source_reports: dict[str, object] = {}
    all_unique_users: set[str] = set()
    for source in SOURCE_SCHEMAS:
        path = root / SOURCE_FILES[source]
        if not path.is_file():
            raise FileNotFoundError(f"CERT source file does not exist: {path}")

        actual_header = pd.read_csv(
            path,
            nrows=0,
            encoding=encoding,
        ).columns.tolist()
        usable_columns = list(SOURCE_SCHEMAS[source])
        missing_required_header = [
            column for column in usable_columns if column not in actual_header
        ]
        if missing_required_header:
            raise ValueError(
                f"{path} is missing required columns: {missing_required_header}"
            )

        row_count = 0
        unique_users: set[str] = set()
        empty_counts: Counter[str] = Counter()
        event_type_counts: Counter[str] = Counter()
        invalid_timestamp_count = 0
        minimum_timestamp: pd.Timestamp | None = None
        maximum_timestamp: pd.Timestamp | None = None
        unique_dates: set[str] = set()
        out_of_order_transitions = 0
        previous_valid_timestamp: pd.Timestamp | None = None
        hash_chunks: list[np.ndarray] = []

        reader = pd.read_csv(
            path,
            usecols=usable_columns,
            dtype=str,
            keep_default_na=False,
            encoding=encoding,
            chunksize=chunksize,
            on_bad_lines="error",
        )
        for raw in reader:
            chunk_rows = len(raw)
            row_count += chunk_rows
            if chunk_rows == 0:
                continue

            for column in usable_columns:
                values = raw[column].astype("string").str.strip()
                empty_counts[column] += int(values.eq("").sum())

            users = raw["user"].astype("string").str.strip()
            chunk_users = users.loc[users.ne("")].unique().tolist()
            unique_users.update(chunk_users)
            all_unique_users.update(chunk_users)

            raw_timestamps = raw["date"].astype("string").str.strip()
            parsed = pd.to_datetime(
                raw_timestamps,
                format=DATE_FORMAT,
                errors="coerce",
            )
            invalid = parsed.isna()
            invalid_timestamp_count += int(invalid.sum())

            valid = parsed.loc[~invalid]
            if not valid.empty:
                if previous_valid_timestamp is not None:
                    if valid.iloc[0] < previous_valid_timestamp:
                        out_of_order_transitions += 1
                diffs = valid.diff().dropna()
                out_of_order_transitions += int((diffs < pd.Timedelta(0)).sum())
                previous_valid_timestamp = valid.iloc[-1]

                chunk_min = valid.min()
                chunk_max = valid.max()
                if minimum_timestamp is None or chunk_min < minimum_timestamp:
                    minimum_timestamp = chunk_min
                if maximum_timestamp is None or chunk_max > maximum_timestamp:
                    maximum_timestamp = chunk_max
                unique_dates.update(
                    valid.dt.normalize().dt.strftime("%Y-%m-%d").unique().tolist()
                )

            if source == "http":
                event_type_counts["request"] += chunk_rows
            else:
                activity = (
                    raw["activity"]
                    .astype("string")
                    .str.strip()
                    .str.lower()
                )
                event_type_counts.update(activity.value_counts().to_dict())

            # A compact 64-bit deterministic hash is enough to detect duplicate
            # event IDs without retaining 59 million identifier strings in RAM.
            hashed = pd.util.hash_pandas_object(
                raw["id"].astype("string").str.strip(),
                index=False,
            ).to_numpy(dtype=np.uint64)
            hash_chunks.append(hashed)

        duplicate_id_rows = 0
        if hash_chunks:
            all_hashes = np.concatenate(hash_chunks)
            del hash_chunks
            all_hashes.sort()
            if len(all_hashes) > 1:
                duplicate_id_rows = int(
                    len(all_hashes)
                    - (1 + np.count_nonzero(all_hashes[1:] != all_hashes[:-1]))
                )
            del all_hashes

        observed_types = sorted(event_type_counts)
        unexpected_types = sorted(
            set(observed_types) - EXPECTED_ACTIVITY_TYPES[source]
        )
        excluded_columns = sorted(set(actual_header) - set(usable_columns))
        source_reports[source] = {
            "file": str(path),
            "actual_header": actual_header,
            "usable_columns": usable_columns,
            "excluded_columns": excluded_columns,
            "exclusion_reason": (
                "Raw free-text content is never loaded or used as a model feature."
                if excluded_columns
                else "No excluded content column present."
            ),
            "row_count": row_count,
            "unique_users": len(unique_users),
            "missing_or_empty_by_column": {
                column: int(empty_counts[column]) for column in usable_columns
            },
            "missing_event_id_count": int(empty_counts["id"]),
            "missing_user_count": int(empty_counts["user"]),
            "missing_timestamp_count": int(empty_counts["date"]),
            "invalid_timestamp_count": invalid_timestamp_count,
            "duplicate_event_id_rows": duplicate_id_rows,
            "duplicate_event_id_method": (
                "64-bit deterministic pandas hash of stripped event IDs; "
                "duplicate hash count is reported (negligible collision risk)."
            ),
            "event_type_counts": dict(sorted(event_type_counts.items())),
            "unexpected_event_types": unexpected_types,
            "minimum_timestamp": (
                minimum_timestamp.strftime("%Y-%m-%d %H:%M:%S")
                if minimum_timestamp is not None
                else None
            ),
            "maximum_timestamp": (
                maximum_timestamp.strftime("%Y-%m-%d %H:%M:%S")
                if maximum_timestamp is not None
                else None
            ),
            "minimum_date": (
                minimum_timestamp.strftime("%Y-%m-%d")
                if minimum_timestamp is not None
                else None
            ),
            "maximum_date": (
                maximum_timestamp.strftime("%Y-%m-%d")
                if maximum_timestamp is not None
                else None
            ),
            "distinct_event_dates": len(unique_dates),
            "observed_dates": sorted(unique_dates),
            "timestamp_nondecreasing": out_of_order_transitions == 0,
            "out_of_order_transitions": out_of_order_transitions,
        }

    report: dict[str, object] = {
        "project": "InsiderThreatDetection",
        "dataset": "CERT r5.2",
        "audit_method": "chunked streaming over all records; no content columns",
        "chunksize": chunksize,
        "sources": source_reports,
        "labels_accessed": False,
        "answers_directory_accessed": False,
        "all_required_schemas_valid": True,
        "all_timestamps_valid": all(
            item["invalid_timestamp_count"] == 0
            and item["missing_timestamp_count"] == 0
            for item in source_reports.values()
        ),
        "all_sources_chronological": all(
            item["timestamp_nondecreasing"]
            for item in source_reports.values()
        ),
        "total_rows": int(
            sum(item["row_count"] for item in source_reports.values())
        ),
        "total_unique_users": len(all_unique_users),
    }

    if output_path is not None:
        destination = Path(output_path)
        if destination.exists() and not overwrite:
            raise FileExistsError(
                f"Raw quality report already exists: {destination}. "
                "Pass overwrite=True only for an intentional refresh."
            )
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(destination.name + ".partial")
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=4, ensure_ascii=False)
        temporary.replace(destination)

    return report
