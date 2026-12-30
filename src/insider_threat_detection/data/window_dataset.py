from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from ..training.autoencoder_config import AutoencoderConfig, validate_preprocessing_reports

DAY_MASK_INVALID = 0
DAY_MASK_INACTIVE = 1
DAY_MASK_ACTIVE = 2
ALLOWED_SPLITS = ("train", "validation")
METADATA_COLUMNS = (
    "sequence_index",
    "user_id",
    "window_end_date",
    "end_day_has_observed_events",
)
DEFAULT_METADATA_CHUNK_SIZE = 100_000
FEATURE_FINITE_CHUNK_SIZE = 50_000


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True)
class SequenceSplitPaths:
    split: str
    split_dir: Path
    features: Path
    window_indices: Path
    day_mask: Path
    metadata: Path


def sequence_split_paths(
    config: AutoencoderConfig,
    split: str,
    *,
    root: str | Path | None = None,
) -> SequenceSplitPaths:
    if split not in ALLOWED_SPLITS:
        raise ValueError(
            "Layer 2 training/selection may access only Train and Validation "
            f"sequence artifacts; refusing split {split!r}."
        )
    base = Path(root).resolve() if root is not None else config.root
    split_dir = base / config.preprocessing["sequences_root"] / split
    return SequenceSplitPaths(
        split=split,
        split_dir=split_dir,
        features=split_dir / "features.npy",
        window_indices=split_dir / "window_indices.npy",
        day_mask=split_dir / "day_mask.npy",
        metadata=split_dir / "metadata.csv.gz",
    )


def _default_used_hashes(
    config: AutoencoderConfig,
    artifact_hashes: dict[str, str],
) -> dict[str, str]:
    sequences_root = config.preprocessing["sequences_root"].rstrip("/")
    prefixes = (
        f"{sequences_root}/train/",
        f"{sequences_root}/validation/",
    )
    report_paths = {
        config.preprocessing["preprocessing_report"],
        config.preprocessing["sequence_report"],
    }
    selected: dict[str, str] = {}
    for relative_path, expected_hash in artifact_hashes.items():
        normalized = str(relative_path).replace("\\", "/")
        if normalized in report_paths or normalized.startswith(prefixes):
            selected[normalized] = str(expected_hash)
    return selected


def verify_preprocessing_artifact_hashes(
    config: AutoencoderConfig,
    *,
    root: str | Path | None = None,
    artifact_hashes: dict[str, str] | None = None,
) -> dict[str, str]:
    """Verify hashes for used Train/Selection artifacts against the contract.

    Test artifacts are intentionally excluded: Layer 2 training and selection
    must not read or inspect Test. Only the reports plus Train and Validation
    sequence artifacts used by this stage are hashed.
    """
    base = Path(root).resolve() if root is not None else config.root
    hashes = (
        artifact_hashes
        if artifact_hashes is not None
        else dict(config.contract["layer2"]["input_preprocessing"]["dataset_hashes"])
    )
    selected = _default_used_hashes(config, hashes)
    if not selected:
        raise ValueError("No used Layer 2 artifact hashes were selected.")
    verified: dict[str, str] = {}
    mismatches: list[str] = []
    for relative_path, expected_hash in sorted(selected.items()):
        target = base / relative_path
        if not target.is_file():
            raise FileNotFoundError(
                f"Required Layer 2 artifact missing: {relative_path}"
            )
        actual = sha256_file(target)
        if actual != expected_hash:
            mismatches.append(
                f"{relative_path}: expected {expected_hash}, got {actual}"
            )
        verified[relative_path] = actual
    if mismatches:
        raise ValueError(
            "Layer 2 artifact hash mismatch against the frozen contract:\n"
            + "\n".join(mismatches)
        )
    return verified


class WindowDataset(Dataset):
    """Memory-mapped seven-day sequence dataset with aligned day masks.

    The feature matrix is accessed through a read-only NumPy memmap. Only the
    rows referenced by the selected window rows are validated for finiteness,
    so a Selection subset never inspects calibration rows.
    """

    def __init__(
        self,
        features_path: str | Path,
        window_indices_path: str | Path,
        day_mask_path: str | Path,
        *,
        feature_count: int = 115,
        sequence_length: int = 7,
        subset_indices: np.ndarray | list[int] | None = None,
        name: str = "sequence_split",
    ) -> None:
        self.name = str(name)
        self.features_path = Path(features_path)
        self.window_indices_path = Path(window_indices_path)
        self.day_mask_path = Path(day_mask_path)
        self.feature_count = int(feature_count)
        self.sequence_length = int(sequence_length)

        if not self.features_path.is_file():
            raise FileNotFoundError(f"Features file not found: {self.features_path}")
        if not self.window_indices_path.is_file():
            raise FileNotFoundError(
                f"Window indices file not found: {self.window_indices_path}"
            )
        if not self.day_mask_path.is_file():
            raise FileNotFoundError(f"Day mask file not found: {self.day_mask_path}")

        self._features = np.load(self.features_path, mmap_mode="r")
        self._window_indices = np.load(self.window_indices_path, mmap_mode="r")
        self._day_mask = np.load(self.day_mask_path, mmap_mode="r")

        self._validate_file_structure()
        if subset_indices is None:
            self._subset_indices: np.ndarray | None = None
            selected_rows = np.arange(len(self._window_indices), dtype=np.int64)
        else:
            subset = np.asarray(subset_indices, dtype=np.int64)
            if subset.ndim != 1:
                raise ValueError("subset_indices must be one-dimensional.")
            if subset.size and (
                int(subset.min()) < 0
                or int(subset.max()) >= len(self._window_indices)
            ):
                raise ValueError("subset_indices contain out-of-range window rows.")
            if len(np.unique(subset)) != len(subset):
                raise ValueError("subset_indices contains duplicate window rows.")
            if subset.size > 1 and not np.all(subset[1:] > subset[:-1]):
                raise ValueError("subset_indices must be strictly increasing.")
            self._subset_indices = subset.copy()
            selected_rows = self._subset_indices
        self.selected_rows = selected_rows
        self._validate_selected_rows(selected_rows)

    def _validate_file_structure(self) -> None:
        if self._features.ndim != 2:
            raise ValueError(
                f"{self.name} features must be a 2D matrix; got {self._features.shape}."
            )
        if self._features.shape[1] != self.feature_count:
            raise ValueError(
                f"{self.name} features expected {self.feature_count} columns; "
                f"got {self._features.shape[1]}."
            )
        if self._features.dtype != np.float32:
            raise ValueError(
                f"{self.name} features must have dtype float32; "
                f"got {self._features.dtype}."
            )
        if self._window_indices.ndim != 2 or self._window_indices.shape[1] != self.sequence_length:
            raise ValueError(
                f"{self.name} window_indices must have shape (N, {self.sequence_length}); "
                f"got {self._window_indices.shape}."
            )
        if self._window_indices.dtype != np.int64:
            raise ValueError(
                f"{self.name} window_indices must have dtype int64; "
                f"got {self._window_indices.dtype}."
            )
        if self._day_mask.shape != self._window_indices.shape:
            raise ValueError(
                f"{self.name} day_mask shape {self._day_mask.shape} does not match "
                f"window_indices shape {self._window_indices.shape}."
            )
        if self._day_mask.dtype != np.uint8:
            raise ValueError(
                f"{self.name} day_mask must have dtype uint8; "
                f"got {self._day_mask.dtype}."
            )
        if len(self._window_indices) == 0:
            raise ValueError(f"{self.name} contains zero windows.")

    def _validate_selected_rows(self, rows: np.ndarray) -> None:
        if rows.size:
            selected_window_indices = np.asarray(self._window_indices[rows])
            if not np.isfinite(selected_window_indices).all():
                raise ValueError(f"{self.name} window_indices contain non-finite values.")
            if (
                int(selected_window_indices.min()) < 0
                or int(selected_window_indices.max()) >= self._features.shape[0]
            ):
                raise ValueError(
                    f"{self.name} window_indices contain out-of-range feature rows."
                )
        else:
            selected_window_indices = np.empty(
                (0, self.sequence_length),
                dtype=np.int64,
            )

        selected_masks = np.asarray(self._day_mask[rows]) if rows.size else np.empty(
            (0, self.sequence_length),
            dtype=np.uint8,
        )
        if selected_masks.size and not np.isin(
            selected_masks,
            (DAY_MASK_INVALID, DAY_MASK_INACTIVE, DAY_MASK_ACTIVE),
        ).all():
            raise ValueError(
                f"{self.name} day_mask contains codes outside the frozen set {{0, 1, 2}}."
            )

        if rows.size:
            referenced_rows = np.unique(selected_window_indices.reshape(-1))
            for start in range(0, len(referenced_rows), FEATURE_FINITE_CHUNK_SIZE):
                chunk_rows = referenced_rows[
                    start:start + FEATURE_FINITE_CHUNK_SIZE
                ]
                chunk = np.asarray(self._features[chunk_rows], dtype=np.float32)
                if not np.isfinite(chunk).all():
                    raise ValueError(
                        f"{self.name} feature matrix contains non-finite values."
                    )

    def __len__(self) -> int:
        if self._subset_indices is None:
            return len(self._window_indices)
        return len(self._subset_indices)

    def _row_ids(self, indices: int | np.ndarray) -> np.ndarray:
        local = np.asarray(indices, dtype=np.int64)
        if local.ndim == 0:
            local = local.reshape(1)
        if local.size and (
            int(local.min()) < 0 or int(local.max()) >= len(self)
        ):
            raise IndexError("Dataset index out of range.")
        if self._subset_indices is None:
            return local
        return self._subset_indices[local]

    def _get_batch(self, indices: int | np.ndarray | list[int]) -> list[dict[str, torch.Tensor]]:
        rows = self._row_ids(indices)
        if rows.size == 0:
            return []
        window_rows = np.asarray(self._window_indices[rows], dtype=np.int64)
        sequences = np.asarray(self._features[window_rows], dtype=np.float32)
        masks = np.array(self._day_mask[rows], dtype=np.uint8, copy=True)
        if sequences.shape != (len(rows), self.sequence_length, self.feature_count):
            raise ValueError(
                f"{self.name} materialized unexpected sequence shape {sequences.shape}."
            )
        if not np.isfinite(sequences).all():
            raise ValueError(
                f"{self.name} loaded a batch containing non-finite values."
            )
        if not np.isin(
            masks,
            (DAY_MASK_INVALID, DAY_MASK_INACTIVE, DAY_MASK_ACTIVE),
        ).all():
            raise ValueError(f"{self.name} loaded a batch with invalid day-mask codes.")
        return [
            {
                "sequence": torch.from_numpy(sequences[position]),
                "day_mask": torch.from_numpy(masks[position]),
                "sequence_index": torch.tensor(int(rows[position]), dtype=torch.int64),
            }
            for position in range(len(rows))
        ]

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return self._get_batch(int(index))[0]

    def __getitems__(self, indices: list[int]) -> list[dict[str, torch.Tensor]]:
        # Vectorized memmap gather used by PyTorch DataLoader batch fetching.
        return self._get_batch(indices)

    def selected_final_day_codes(self) -> np.ndarray:
        rows = self.selected_rows
        if rows.size == 0:
            return np.empty((0,), dtype=np.uint8)
        return np.array(self._day_mask[rows, -1], dtype=np.uint8, copy=True)


def _parse_observed_flag(series: pd.Series) -> np.ndarray:
    if pd.api.types.is_bool_dtype(series):
        return series.to_numpy(dtype=bool)
    normalized = series.astype("string").str.strip().str.lower()
    mapped = normalized.map({"true": True, "false": False, "1": True, "0": False})
    if mapped.isna().any():
        raise ValueError("Metadata activity flag contains unrecognized values.")
    return mapped.to_numpy(dtype=bool)


def load_split_metadata(
    metadata_path: str | Path,
    *,
    selection_bounds: tuple[str, str] | None = None,
    chunksize: int = DEFAULT_METADATA_CHUNK_SIZE,
) -> pd.DataFrame:
    """Load only aligned metadata columns, optionally filtering Selection dates."""
    columns = list(METADATA_COLUMNS)
    filtered_chunks: list[pd.DataFrame] = []
    total_rows = 0
    for chunk in pd.read_csv(
        metadata_path,
        usecols=columns,
        chunksize=chunksize,
        dtype={"user_id": "string"},
    ):
        if "sequence_index" not in chunk or "window_end_date" not in chunk:
            raise ValueError("Sequence metadata is missing required columns.")
        expected_indices = np.arange(
            total_rows,
            total_rows + len(chunk),
            dtype=np.int64,
        )
        if not np.array_equal(
            chunk["sequence_index"].to_numpy(dtype=np.int64),
            expected_indices,
        ):
            raise ValueError(
                "Sequence metadata sequence_index is not contiguous/aligned."
            )
        total_rows += len(chunk)
        if selection_bounds is None:
            filtered_chunks.append(chunk.copy())
        else:
            start_date, end_date = selection_bounds
            dates = chunk["window_end_date"].astype("string")
            mask = (dates >= start_date) & (dates <= end_date)
            if bool(mask.any()):
                filtered_chunks.append(chunk.loc[mask].copy())

    if filtered_chunks:
        result = pd.concat(filtered_chunks, ignore_index=True)
    else:
        result = pd.DataFrame(columns=columns)

    if len(result):
        result["sequence_index"] = result["sequence_index"].astype(np.int64)
        result["window_end_date"] = result["window_end_date"].astype("string")
        if not (result["window_end_date"].str.match(r"^\d{4}-\d{2}-\d{2}$")).all():
            raise ValueError("Metadata window_end_date must be ISO YYYY-MM-DD.")
        result["end_day_has_observed_events"] = _parse_observed_flag(
            result["end_day_has_observed_events"]
        )
    else:
        result["sequence_index"] = pd.Series(dtype=np.int64)
        result["window_end_date"] = pd.Series(dtype="string")
        result["end_day_has_observed_events"] = pd.Series(dtype=bool)
    result["user_id"] = result["user_id"].astype("string")
    return result.reset_index(drop=True)


def load_selection_metadata(
    config: AutoencoderConfig,
    *,
    root: str | Path | None = None,
) -> pd.DataFrame:
    paths = sequence_split_paths(config, "validation", root=root)
    selection = config.selection
    metadata = load_split_metadata(
        paths.metadata,
        selection_bounds=(
            str(selection["window_end_start"]),
            str(selection["window_end_end"]),
        ),
    )
    if metadata.empty:
        raise ValueError("Selection metadata is empty for the frozen interval.")
    if metadata["sequence_index"].duplicated().any():
        raise ValueError("Selection metadata contains duplicate sequence indices.")
    if not metadata["sequence_index"].is_monotonic_increasing:
        raise ValueError("Selection metadata sequence indices are not sorted.")
    return metadata


def validate_selection_metadata_against_masks(
    config: AutoencoderConfig,
    selection_metadata: pd.DataFrame,
    *,
    root: str | Path | None = None,
) -> dict[str, int]:
    paths = sequence_split_paths(config, "validation", root=root)
    mask = np.load(paths.day_mask, mmap_mode="r")
    if mask.dtype != np.uint8 or mask.ndim != 2 or mask.shape[1] != config.sequence_length:
        raise ValueError("Validation day_mask has an unexpected shape or dtype.")
    indices = selection_metadata["sequence_index"].to_numpy(dtype=np.int64)
    if len(indices) == 0:
        raise ValueError("Selection metadata contains no rows.")
    if int(indices.min()) < 0 or int(indices.max()) >= len(mask):
        raise ValueError("Selection metadata sequence indices exceed day_mask length.")
    selection_mask = np.asarray(mask[indices])
    if not np.isin(selection_mask, (DAY_MASK_INVALID, DAY_MASK_INACTIVE, DAY_MASK_ACTIVE)).all():
        raise ValueError("Selection day_mask contains invalid codes.")
    observed = selection_metadata["end_day_has_observed_events"].to_numpy(dtype=bool)
    if not np.array_equal(selection_mask[:, -1] == DAY_MASK_ACTIVE, observed):
        raise ValueError(
            "Selection metadata end-day activity disagrees with day_mask[:, -1] == 2."
        )
    final_codes = selection_mask[:, -1]
    return {
        "selection_window_count": int(len(selection_mask)),
        "active_final_day_window_count": int((final_codes == DAY_MASK_ACTIVE).sum()),
        "inactive_final_day_window_count": int((final_codes == DAY_MASK_INACTIVE).sum()),
        "invalid_final_day_window_count": int((final_codes == DAY_MASK_INVALID).sum()),
    }


@dataclass
class PreparedWindowData:
    train_dataset: WindowDataset
    selection_dataset: WindowDataset
    active_selection_dataset: WindowDataset
    train_metadata: pd.DataFrame
    selection_metadata: pd.DataFrame
    selection_active_local_positions: np.ndarray
    selection_summary: dict[str, int]
    verified_artifact_hashes: dict[str, str]
    report_hashes: dict[str, str]


def prepare_window_data(
    config: AutoencoderConfig,
    *,
    root: str | Path | None = None,
) -> PreparedWindowData:
    """Verify frozen artifacts and prepare Train plus Selection-only datasets."""
    base = Path(root).resolve() if root is not None else config.root
    verified_hashes = verify_preprocessing_artifact_hashes(config, root=base)
    report_hashes = validate_preprocessing_reports(config, root=base)

    train_paths = sequence_split_paths(config, "train", root=base)
    validation_paths = sequence_split_paths(config, "validation", root=base)

    train_dataset = WindowDataset(
        train_paths.features,
        train_paths.window_indices,
        train_paths.day_mask,
        feature_count=config.feature_count,
        sequence_length=config.sequence_length,
        name="train",
    )
    train_metadata = load_split_metadata(train_paths.metadata)
    if len(train_metadata) != len(train_dataset):
        raise ValueError(
            "Train metadata row count does not match Train sequence windows."
        )
    train_observed = train_metadata["end_day_has_observed_events"].to_numpy(
        dtype=bool
    )
    if not np.array_equal(
        train_dataset.selected_final_day_codes() == DAY_MASK_ACTIVE,
        train_observed,
    ):
        raise ValueError("Train metadata end-day activity disagrees with day_mask.")

    selection_metadata = load_selection_metadata(config, root=base)
    selection_summary = validate_selection_metadata_against_masks(
        config,
        selection_metadata,
        root=base,
    )
    selection_indices = selection_metadata["sequence_index"].to_numpy(dtype=np.int64)
    selection_dataset = WindowDataset(
        validation_paths.features,
        validation_paths.window_indices,
        validation_paths.day_mask,
        feature_count=config.feature_count,
        sequence_length=config.sequence_length,
        subset_indices=selection_indices,
        name="selection",
    )
    if not np.array_equal(
        selection_dataset.selected_final_day_codes() == DAY_MASK_ACTIVE,
        selection_metadata["end_day_has_observed_events"].to_numpy(dtype=bool),
    ):
        raise ValueError("Selection dataset masks disagree with Selection metadata.")

    active_local_positions = np.flatnonzero(
        selection_metadata["end_day_has_observed_events"].to_numpy(dtype=bool)
    )
    active_selection_indices = selection_indices[active_local_positions]
    active_selection_dataset = WindowDataset(
        validation_paths.features,
        validation_paths.window_indices,
        validation_paths.day_mask,
        feature_count=config.feature_count,
        sequence_length=config.sequence_length,
        subset_indices=active_selection_indices,
        name="selection_active_final_day",
    )

    return PreparedWindowData(
        train_dataset=train_dataset,
        selection_dataset=selection_dataset,
        active_selection_dataset=active_selection_dataset,
        train_metadata=train_metadata,
        selection_metadata=selection_metadata,
        selection_active_local_positions=active_local_positions,
        selection_summary=selection_summary,
        verified_artifact_hashes=verified_hashes,
        report_hashes=report_hashes,
    )
