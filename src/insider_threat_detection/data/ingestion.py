from __future__ import annotations

from collections.abc import Iterator
import heapq
from pathlib import Path
from typing import Final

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
