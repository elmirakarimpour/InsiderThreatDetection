from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from ..models.bilstm_autoencoder import BiLSTMAutoencoder
from ..training.unsupervised import (
    CHECKPOINT_PATH,
    IndexedNpySequenceDataset,
    SEQUENCE_REPORT_PATH,
    compute_feature_order_hash,
    extract_latents,
    score_clusters_from_latents,
    score_sequence_dataset,
)


SEQUENCE_ROOT = Path("data/processed/sequences")
DEFAULT_OUTPUT_DIR = Path(
    "data/processed/anomaly_scores/bilstm_autoencoder_baseline"
)
IDEC_OUTPUT_DIR = Path(
    "data/processed/anomaly_scores/bilstm_idec"
)
SPLITS = ("train", "validation", "test")
DEFAULT_BATCH_SIZE = 128
DEFAULT_VALIDATION_QUANTILE = 0.95
PERSONAL_PROFILE_DIR = Path("data/processed/personal_profile")
PERSONAL_PROFILE_WINDOW_FILES = {
    "validation": PERSONAL_PROFILE_DIR / "validation_personal_windows.csv.gz",
    "test": PERSONAL_PROFILE_DIR / "test_personal_windows.csv.gz",
}
PERSONAL_PROFILE_GROUPS = (
    "hourly_pattern",
    "email",
    "file",
    "http",
    "device",
    "logon",
    "general",
)
PERSONAL_PROFILE_GROUP_EVIDENCE_COLUMNS = [
    column
    for channel in ("occurrence", "magnitude")
    for group in PERSONAL_PROFILE_GROUPS
    for column in (
        f"{channel}_{group}_window_score",
        f"{channel}_{group}_window_available",
        f"{channel}_{group}_percentile_window_score",
        f"{channel}_{group}_percentile_window_max",
        f"{channel}_{group}_percentile_window_mean",
        f"{channel}_{group}_percentile_window_available",
        f"{channel}_{group}_percentile_window_valid_days",
        f"{channel}_family_count_{group}_window_mean",
        f"{channel}_family_count_{group}_window_max",
    )
]
HYBRID_QUANTILES = (0.90, 0.95, 0.975)
HYBRID_BILSTM_WEIGHT = 0.50
HYBRID_PROFILE_WEIGHT = 0.50

# Predefined, label-free IDEC fusion strategy. These base weights are not
# tuned on incident labels. Because the personal profile channel can have
# incomplete Validation coverage, its effective base weight is multiplied by
# its Validation coverage before per-window availability normalization.
IDEC_BILSTM_WEIGHT = 0.45
IDEC_PROFILE_WEIGHT = 0.30
IDEC_CLUSTER_WEIGHT = 0.25

JOIN_KEYS = ["user_id", "window_start_date", "window_end_date"]


def _load_trained_model(
    checkpoint_path: Path,
    device: torch.device,
) -> tuple[BiLSTMAutoencoder, dict[str, Any]]:
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Model checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )
    if not isinstance(checkpoint, dict):
        raise ValueError("Checkpoint must contain a dictionary.")

    required_keys = {"model_state_dict", "model_config"}
    missing_keys = required_keys.difference(checkpoint)
    if missing_keys:
        raise ValueError(
            "Checkpoint is missing required keys: "
            + ", ".join(sorted(missing_keys))
        )

    model_config = checkpoint["model_config"]
    if not isinstance(model_config, dict):
        raise ValueError("Checkpoint model_config must be a dictionary.")

    model = BiLSTMAutoencoder(**model_config)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(device)
    model.eval()
    return model, checkpoint


def _is_idec_checkpoint(checkpoint: dict[str, Any]) -> bool:
    return (
        checkpoint.get("checkpoint_type") == "bilstm_idec"
        or "cluster_centers" in checkpoint
    )


def _validate_sequence_spec(
    checkpoint: dict[str, Any],
    *,
    clustering_enabled: bool,
) -> dict[str, Any]:
    """Validate checkpoint metadata against the sequence construction report."""
    spec: dict[str, Any] = {}
    if SEQUENCE_REPORT_PATH.is_file():
        with SEQUENCE_REPORT_PATH.open("r", encoding="utf-8") as file:
            sequence_report = json.load(file)
        feature_columns = sequence_report.get("feature_columns")
        feature_count = sequence_report.get("feature_count")
        sequence_length = sequence_report.get("sequence_length_days")
        if isinstance(feature_columns, list) and feature_columns:
            spec["feature_order"] = list(feature_columns)
            spec["feature_order_hash"] = compute_feature_order_hash(
                list(feature_columns)
            )
            if feature_count is not None:
                spec["feature_count"] = int(feature_count)
        if sequence_length is not None:
            spec["sequence_length"] = int(sequence_length)

    model_config = checkpoint.get("model_config", {})
    model_features = int(model_config.get("n_features", -1))
    if "feature_count" in spec and model_features != spec["feature_count"]:
        raise ValueError(
            "Checkpoint feature count does not match the sequence report."
        )
    if clustering_enabled:
        required = {
            "cluster_centers",
            "cluster_count",
            "cluster_alpha",
            "clustering_loss_weight",
            "cluster_score_reference",
            "feature_count",
            "sequence_length",
        }
        missing = required.difference(checkpoint)
        if missing:
            raise ValueError(
                "IDEC checkpoint is missing required keys: "
                + ", ".join(sorted(missing))
            )
        if int(checkpoint["feature_count"]) != model_features:
            raise ValueError(
                "IDEC checkpoint feature_count does not match model_config."
            )
        if "feature_count" in spec and int(
            checkpoint["feature_count"]
        ) != spec["feature_count"]:
            raise ValueError(
                "IDEC checkpoint feature count does not match sequence report."
            )
        if "sequence_length" in spec and int(
            checkpoint["sequence_length"]
        ) != spec["sequence_length"]:
            raise ValueError(
                "IDEC checkpoint sequence length does not match sequence report."
            )
        checkpoint_hash = checkpoint.get("feature_order_hash")
        if (
            checkpoint_hash is not None
            and spec.get("feature_order_hash") is not None
            and checkpoint_hash != spec["feature_order_hash"]
        ):
            raise ValueError(
                "IDEC checkpoint feature order hash does not match the "
                "sequence report."
            )
        centers = np.asarray(checkpoint["cluster_centers"])
        alpha = float(checkpoint["cluster_alpha"])
        if centers.ndim != 2:
            raise ValueError("IDEC cluster centers must be a 2D array.")
        if centers.shape[0] != int(checkpoint["cluster_count"]):
            raise ValueError("IDEC cluster_count does not match centers.")
        if centers.shape[1] != int(model_config.get("latent_size", -1)):
            raise ValueError(
                "IDEC cluster center dimension does not match latent_size."
            )
        if not np.isfinite(centers).all() or not np.isfinite(alpha):
            raise ValueError("IDEC cluster parameters contain non-finite values.")
        if alpha <= 0:
            raise ValueError("IDEC alpha must be positive.")
    return spec


def _load_split_dataset(split: str) -> tuple[IndexedNpySequenceDataset, pd.DataFrame]:
    split_dir = SEQUENCE_ROOT / split
    dataset = IndexedNpySequenceDataset(
        split_dir / "features.npy",
        split_dir / "window_indices.npy",
    )

    metadata_path = split_dir / "metadata.csv.gz"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Metadata file not found: {metadata_path}")

    metadata = pd.read_csv(metadata_path)
    if len(metadata) != len(dataset):
        raise ValueError(
            f"{split}: metadata rows ({len(metadata):,}) do not match "
            f"sequence windows ({len(dataset):,})."
        )

    if "sequence_index" not in metadata.columns:
        raise ValueError(f"{split}: metadata has no sequence_index column.")

    expected_indices = np.arange(len(metadata), dtype=np.int64)
    actual_indices = metadata["sequence_index"].to_numpy()
    if not np.array_equal(actual_indices, expected_indices):
        raise ValueError(
            f"{split}: sequence_index must be continuous and aligned "
            "with window_indices.npy row order."
        )

    return dataset, metadata


def _score_split(
    model: BiLSTMAutoencoder,
    split: str,
    device: torch.device,
    batch_size: int,
    output_dir: Path,
    *,
    clustering_enabled: bool = False,
    cluster_centers: np.ndarray | None = None,
    cluster_reference: dict[str, object] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    dataset, metadata = _load_split_dataset(split)
    scores = score_sequence_dataset(
        model,
        dataset,
        batch_size=batch_size,
        device=device,
    )

    if len(scores) != len(metadata):
        raise RuntimeError(
            f"{split}: score count ({len(scores):,}) does not match "
            f"metadata rows ({len(metadata):,})."
        )
    if not np.isfinite(scores).all():
        raise FloatingPointError(f"{split}: anomaly scores contain NaN or infinity.")

    output = metadata.copy()
    output["anomaly_score"] = scores

    cluster_summary: dict[str, Any] = {}
    if clustering_enabled:
        if cluster_centers is None or cluster_reference is None:
            raise RuntimeError(
                "Clustering is enabled but centers or reference are missing."
            )
        latents = extract_latents(
            model,
            dataset,
            batch_size=batch_size,
            device=device,
        )
        if len(latents) != len(metadata):
            raise RuntimeError(
                f"{split}: latent count does not match metadata rows."
            )
        ids, distances, cluster_scores = score_clusters_from_latents(
            latents,
            cluster_centers,
            cluster_reference,
        )
        if not np.isfinite(cluster_scores).all():
            raise FloatingPointError(
                f"{split}: cluster scores contain NaN or infinity."
            )
        output["cluster_id"] = ids
        output["cluster_distance"] = distances
        output["cluster_score"] = cluster_scores
        cluster_summary = {
            "cluster_score_min": float(np.min(cluster_scores)),
            "cluster_score_median": float(np.median(cluster_scores)),
            "cluster_score_mean": float(np.mean(cluster_scores)),
            "cluster_score_max": float(np.max(cluster_scores)),
            "cluster_region_counts": {
                str(int(key)): int(value)
                for key, value in zip(
                    *np.unique(ids, return_counts=True)
                )
            },
        }

    output_path = output_dir / f"anomaly_scores_{split}.csv.gz"
    output.to_csv(output_path, index=False, compression="gzip")

    summary: dict[str, Any] = {
        "split": split,
        "windows": int(len(scores)),
        "score_min": float(np.min(scores)),
        "score_median": float(np.median(scores)),
        "score_mean": float(np.mean(scores)),
        "score_max": float(np.max(scores)),
        "output_file": str(output_path),
    }
    if cluster_summary:
        summary["clustering"] = cluster_summary
    return scores, summary


def _empirical_midrank(values: np.ndarray, reference: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    reference = np.asarray(reference, dtype=float)
    reference = np.sort(reference[np.isfinite(reference)])
    if reference.size == 0:
        return np.full(values.shape, np.nan, dtype=float)
    output = np.full(values.shape, np.nan, dtype=float)
    valid = np.isfinite(values)
    left = np.searchsorted(reference, values[valid], side="left")
    right = np.searchsorted(reference, values[valid], side="right")
    output[valid] = (left + right) / (2.0 * reference.size)
    return output


def _fusion_config(clustering_enabled: bool) -> dict[str, Any]:
    if clustering_enabled:
        return {
            "clustering_enabled": True,
            "method": (
                "availability_aware_idec_reconstruction_cluster_profile_"
                "late_fusion_of_validation_midranks"
            ),
            "base_weights": {
                "bilstm": IDEC_BILSTM_WEIGHT,
                "profile": IDEC_PROFILE_WEIGHT,
                "cluster": IDEC_CLUSTER_WEIGHT,
            },
            "coverage_adjusted": True,
            "weight_normalization": (
                "per_window_over_available_channels; IDEC base weights are "
                "multiplied by Validation channel availability coverage"
            ),
        }
    return {
        "clustering_enabled": False,
        "method": (
            "legacy_availability_aware_50_50_bilstm_profile_"
            "late_fusion_of_validation_midranks"
        ),
        "base_weights": {
            "bilstm": HYBRID_BILSTM_WEIGHT,
            "profile": HYBRID_PROFILE_WEIGHT,
        },
        "coverage_adjusted": False,
        "weight_normalization": (
            "legacy 50/50 for windows with both channels; normalized over "
            "available channels when Personal Profile is unavailable; "
            "cluster channel disabled"
        ),
    }


def _canonicalize_keys(
    frame: pd.DataFrame,
    split: str,
    name: str,
) -> pd.DataFrame:
    missing = set(JOIN_KEYS).difference(frame.columns)
    if missing:
        raise ValueError(
            f"{name} {split} input missing key columns: {sorted(missing)}"
        )
    result = frame.copy()
    result["user_id"] = result["user_id"].astype(str).str.strip().str.upper()
    for column in ("window_start_date", "window_end_date"):
        result[column] = pd.to_datetime(
            result[column], errors="coerce"
        ).dt.normalize()
    if result[JOIN_KEYS].isna().any().any():
        raise ValueError(f"Invalid user/window key in {name} {split} input.")
    if result.duplicated(JOIN_KEYS).any():
        raise ValueError(f"Duplicate user/window keys in {name} {split} input.")
    return result


def _load_profile_windows(
    split: str,
) -> tuple[pd.DataFrame | None, dict[str, Any]]:
    profile_path = PERSONAL_PROFILE_WINDOW_FILES.get(split)
    if profile_path is None:
        return None, {
            "profile_windows_file": None,
            "profile_windows_file_available": False,
            "reason": "split_has_no_personal_profile_windows",
        }
    if not profile_path.is_file():
        return None, {
            "profile_windows_file": str(profile_path),
            "profile_windows_file_available": False,
            "reason": "profile_windows_file_missing",
        }
    profile = pd.read_csv(profile_path, compression="infer", low_memory=False)
    required = set(JOIN_KEYS + ["personal_window_score"])
    if missing := required.difference(profile.columns):
        raise ValueError(
            f"Personal Profile {split} file missing columns: {sorted(missing)}"
        )
    group_evidence_columns = [
        column
        for column in PERSONAL_PROFILE_GROUP_EVIDENCE_COLUMNS
        if column in profile.columns
    ]
    profile = _canonicalize_keys(
        profile[
            JOIN_KEYS + ["personal_window_score", *group_evidence_columns]
        ],
        split,
        "Personal Profile",
    ).rename(columns={"personal_window_score": "profile_score"})
    values = pd.to_numeric(profile["profile_score"], errors="coerce").to_numpy(
        dtype=float
    )
    profile["profile_score"] = np.where(np.isfinite(values), values, np.nan)
    for column in group_evidence_columns:
        if column.endswith("_available"):
            series = profile[column]
            if pd.api.types.is_bool_dtype(series):
                profile[column] = series.fillna(False).astype(bool)
            else:
                profile[column] = (
                    series.astype("string")
                    .str.strip()
                    .str.lower()
                    .map({
                        "true": True,
                        "false": False,
                        "1": True,
                        "0": False,
                    })
                    .fillna(False)
                    .astype(bool)
                )
        else:
            numeric = pd.to_numeric(
                profile[column],
                errors="coerce",
            ).to_numpy(dtype=float)
            profile[column] = np.where(np.isfinite(numeric), numeric, np.nan)
    return profile, {
        "profile_windows_file": str(profile_path),
        "profile_windows_file_available": True,
        "profile_rows": int(len(profile)),
        "profile_group_evidence_columns": group_evidence_columns,
        "profile_group_evidence_available": bool(group_evidence_columns),
    }


def _prepare_channel_frame(
    bilstm: pd.DataFrame,
    profile: pd.DataFrame | None,
    *,
    split: str,
    clustering_enabled: bool,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Left-join optional channels onto the complete BiLSTM window table."""
    base = _canonicalize_keys(bilstm, split, "BiLSTM")
    required = {"anomaly_score"}
    if missing := required.difference(base.columns):
        raise ValueError(f"BiLSTM {split} score file missing columns: {sorted(missing)}")
    base["anomaly_score"] = pd.to_numeric(
        base["anomaly_score"], errors="coerce"
    )
    base["bilstm_available"] = np.isfinite(
        base["anomaly_score"].to_numpy(dtype=float)
    )
    if not base["bilstm_available"].all():
        raise FloatingPointError(
            f"{split}: BiLSTM reconstruction scores must all be finite."
        )

    total_windows = int(len(base))
    profile_matched = np.zeros(total_windows, dtype=bool)
    if profile is not None and len(profile):
        profile_merge = _canonicalize_keys(
            profile,
            split,
            "Personal Profile",
        )
        if "profile_score" not in profile_merge.columns:
            raise ValueError(
                f"Personal Profile {split} input missing profile_score column."
            )
        profile_group_columns = [
            column
            for column in PERSONAL_PROFILE_GROUP_EVIDENCE_COLUMNS
            if column in profile_merge.columns
        ]
        profile_merge["_profile_key_matched"] = 1
        merged = base.merge(
            profile_merge,
            on=JOIN_KEYS,
            how="left",
            validate="many_to_one",
            sort=False,
        )
        if len(merged) != total_windows:
            raise RuntimeError(
                f"{split}: left join changed the BiLSTM window count."
            )
        for column in profile_group_columns:
            if column.endswith("_available"):
                merged[column] = (
                    merged[column].fillna(False).astype(bool)
                )
        profile_matched = (
            merged.pop("_profile_key_matched")
            .fillna(0)
            .astype(bool)
            .to_numpy()
        )
        profile_score = pd.to_numeric(
            merged["profile_score"], errors="coerce"
        ).to_numpy(dtype=float)
        merged["profile_score"] = np.where(
            np.isfinite(profile_score), profile_score, np.nan
        )
        merged["profile_available"] = (
            profile_matched & np.isfinite(merged["profile_score"].to_numpy(float))
        )
        base = merged
    else:
        base["profile_score"] = np.nan
        base["profile_available"] = False

    profile_score_values = base["profile_score"].to_numpy(dtype=float)
    profile_available = (
        np.isfinite(profile_score_values)
        & base["profile_available"].to_numpy(dtype=bool)
    )
    base["profile_available"] = profile_available

    clustering_available = np.zeros(total_windows, dtype=bool)
    if clustering_enabled:
        if "cluster_score" not in base.columns:
            raise ValueError(
                f"IDEC {split} score file missing cluster_score column."
            )
        base["cluster_score"] = pd.to_numeric(
            base["cluster_score"], errors="coerce"
        )
        cluster_scores = base["cluster_score"].to_numpy(dtype=float)
        clustering_available = np.isfinite(cluster_scores)
        base["cluster_score"] = np.where(
            clustering_available, cluster_scores, np.nan
        )
    base["cluster_available"] = clustering_available

    summary: dict[str, Any] = {
        "split": split,
        "total_windows": total_windows,
        "bilstm_windows": int(base["bilstm_available"].sum()),
        "profile_matched_rows": int(profile_matched.sum()),
        "profile_unmatched_rows": int(total_windows - profile_matched.sum()),
        "profile_windows_available": int(base["profile_available"].sum()),
        "profile_missing_score_rows": int(
            profile_matched.sum() - base["profile_available"].sum()
        ),
        "cluster_windows_available": int(base["cluster_available"].sum()),
        "cluster_missing_windows": int(
            total_windows - base["cluster_available"].sum()
        ),
        "windows_with_all_channels": int(
            (
                base["bilstm_available"].to_numpy(bool)
                & base["profile_available"].to_numpy(bool)
                & base["cluster_available"].to_numpy(bool)
            ).sum()
        )
        if clustering_enabled
        else int(
            (
                base["bilstm_available"].to_numpy(bool)
                & base["profile_available"].to_numpy(bool)
            ).sum()
        ),
        "windows_with_any_channel_missing": int(
            (
                ~(
                    base["bilstm_available"].to_numpy(bool)
                    & base["profile_available"].to_numpy(bool)
                    & base["cluster_available"].to_numpy(bool)
                )
            ).sum()
        )
        if clustering_enabled
        else int(
            (
                ~(
                    base["bilstm_available"].to_numpy(bool)
                    & base["profile_available"].to_numpy(bool)
                )
            ).sum()
        ),
    }
    return base, summary


def _validation_references(
    validation_frame: pd.DataFrame,
    *,
    clustering_enabled: bool,
) -> dict[str, np.ndarray]:
    references: dict[str, np.ndarray] = {
        "bilstm": validation_frame["anomaly_score"]
        .to_numpy(dtype=float),
        "profile": validation_frame["profile_score"]
        .to_numpy(dtype=float),
    }
    references["bilstm"] = references["bilstm"][
        np.isfinite(references["bilstm"])
    ]
    references["profile"] = references["profile"][
        np.isfinite(references["profile"])
    ]
    if clustering_enabled:
        cluster = validation_frame["cluster_score"].to_numpy(dtype=float)
        references["cluster"] = cluster[np.isfinite(cluster)]
    return references


def _resolve_weights(
    config: dict[str, Any],
    validation_coverage: dict[str, float],
) -> dict[str, float]:
    base_weights = config["base_weights"]
    weights: dict[str, float] = {}
    for channel, base in base_weights.items():
        coverage = 1.0
        if config["coverage_adjusted"]:
            coverage = float(validation_coverage.get(channel, 0.0))
            if not np.isfinite(coverage):
                coverage = 0.0
            coverage = max(0.0, min(1.0, coverage))
        weights[channel] = float(base) * coverage
    if sum(weights.values()) <= 0:
        raise RuntimeError("No fusion channel has positive weight.")
    return weights


def _fuse_prepared_frame(
    frame: pd.DataFrame,
    *,
    weights: dict[str, float],
    references: dict[str, np.ndarray],
    thresholds: dict[str, float] | None,
    clustering_enabled: bool,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute channel ranks and exactly one final fusion score per window."""
    fused = frame.copy()
    fused["bilstm_rank"] = _empirical_midrank(
        fused["anomaly_score"].to_numpy(dtype=float),
        references["bilstm"],
    )
    profile_reference = references.get("profile", np.asarray([], dtype=float))
    if profile_reference.size:
        fused["profile_rank"] = _empirical_midrank(
            fused["profile_score"].to_numpy(dtype=float),
            profile_reference,
        )
    else:
        fused["profile_rank"] = np.nan

    rank_columns: dict[str, str] = {
        "bilstm": "bilstm_rank",
        "profile": "profile_rank",
    }
    availability_columns: dict[str, str] = {
        "bilstm": "bilstm_available",
        "profile": "profile_available",
    }
    if clustering_enabled:
        fused["cluster_rank"] = _empirical_midrank(
            fused["cluster_score"].to_numpy(dtype=float),
            references["cluster"],
        )
        rank_columns["cluster"] = "cluster_rank"
        availability_columns["cluster"] = "cluster_available"

    numerator = np.zeros(len(fused), dtype=float)
    denominator = np.zeros(len(fused), dtype=float)
    for channel, rank_column in rank_columns.items():
        weight = float(weights.get(channel, 0.0))
        if weight <= 0:
            continue
        ranks = fused[rank_column].to_numpy(dtype=float)
        available = (
            fused[availability_columns[channel]].to_numpy(dtype=bool)
            & np.isfinite(ranks)
        )
        numerator[available] += weight * ranks[available]
        denominator[available] += weight
    if (denominator <= 0).any():
        raise RuntimeError(
            "At least one fusion channel must be available for every window."
        )
    fused["combined_score"] = numerator / denominator
    if not np.isfinite(fused["combined_score"].to_numpy(float)).all():
        raise FloatingPointError(
            "Final fused score contains NaN or infinity."
        )

    threshold_names: list[str] = []
    if thresholds is not None:
        for name, threshold in thresholds.items():
            column = f"hybrid_alert_{name}"
            fused[column] = (
                fused["combined_score"].to_numpy(dtype=float)
                >= float(threshold)
            )
            threshold_names.append(column)
    summary = {
        "effective_weights_before_row_normalization": {
            key: float(value) for key, value in weights.items()
        },
        "combined_score_min": float(fused["combined_score"].min()),
        "combined_score_median": float(fused["combined_score"].median()),
        "combined_score_mean": float(fused["combined_score"].mean()),
        "combined_score_max": float(fused["combined_score"].max()),
        "combined_score_quantiles": {
            f"q{quantile * 100:g}": float(
                np.quantile(fused["combined_score"], quantile)
            )
            for quantile in HYBRID_QUANTILES
        },
        "alert_columns": threshold_names,
    }
    return fused, summary


def _integrate_personal_profile(
    split: str,
    output_dir: Path,
    validation_bilstm_reference: np.ndarray,
    *,
    validation_profile_reference: np.ndarray | None = None,
    validation_cluster_reference: np.ndarray | None = None,
    validation_hybrid_thresholds: dict[str, float] | None = None,
    clustering_enabled: bool = False,
    validation_coverage: dict[str, float] | None = None,
    validation_references: dict[str, np.ndarray] | None = None,
    weights: dict[str, float] | None = None,
) -> tuple[dict[str, Any], dict[str, np.ndarray] | None, dict[str, float] | None, dict[str, float]]:
    """Left-join channels and write the single fused score into BiLSTM CSV.

    Backward-compatible keyword parameters are accepted, but fusion always
    starts from the complete BiLSTM window table and never drops a window.
    """
    if split not in SPLITS:
        raise ValueError(f"Unknown split: {split}")
    bilstm_path = output_dir / f"anomaly_scores_{split}.csv.gz"
    if not bilstm_path.is_file():
        raise FileNotFoundError(f"BiLSTM score file not found: {bilstm_path}")

    bilstm = pd.read_csv(bilstm_path, compression="infer", low_memory=False)
    profile, profile_meta = _load_profile_windows(split)
    frame, summary = _prepare_channel_frame(
        bilstm,
        profile,
        split=split,
        clustering_enabled=clustering_enabled,
    )
    summary.update(profile_meta)
    config = _fusion_config(clustering_enabled)

    if validation_references is None:
        references: dict[str, np.ndarray] = {
            "bilstm": np.asarray(validation_bilstm_reference, dtype=float)
        }
        if validation_profile_reference is not None:
            references["profile"] = np.asarray(
                validation_profile_reference, dtype=float
            )
        if clustering_enabled and validation_cluster_reference is not None:
            references["cluster"] = np.asarray(
                validation_cluster_reference, dtype=float
            )
    else:
        references = validation_references

    if validation_coverage is None:
        validation_coverage = {
            "bilstm": 1.0,
            "profile": float(frame["profile_available"].mean()),
            "cluster": (
                float(frame["cluster_available"].mean())
                if clustering_enabled
                else 0.0
            ),
        }
    resolved_weights = (
        dict(weights)
        if weights is not None
        else _resolve_weights(config, validation_coverage)
    )
    fused, fusion_summary = _fuse_prepared_frame(
        frame,
        weights=resolved_weights,
        references=references,
        thresholds=validation_hybrid_thresholds,
        clustering_enabled=clustering_enabled,
    )
    if split == "validation" and validation_hybrid_thresholds is None:
        derived_thresholds = {
            f"q{quantile * 100:g}": float(
                np.quantile(fused["combined_score"], quantile)
            )
            for quantile in HYBRID_QUANTILES
        }
        for name, threshold in derived_thresholds.items():
            fused[f"hybrid_alert_{name}"] = (
                fused["combined_score"].to_numpy(dtype=float)
                >= float(threshold)
            )
        fusion_summary["alert_columns"] = [
            f"hybrid_alert_{name}" for name in derived_thresholds
        ]
        validation_hybrid_thresholds = derived_thresholds

    fused.to_csv(bilstm_path, index=False, compression="gzip")
    summary.update(fusion_summary)
    summary.update(
        {
            "split": split,
            "output_file": str(bilstm_path),
            "fusion_method": config["method"],
            "threshold_source": (
                "Validation fused-score quantiles"
                if validation_hybrid_thresholds is not None
                else None
            ),
        }
    )
    return summary, references, validation_hybrid_thresholds, validation_coverage


def _write_scoring_report(output_dir: Path, report: dict[str, Any]) -> Path:
    report_path = output_dir / "scoring_report.json"
    temporary_path = report_path.with_name(report_path.name + ".partial")
    try:
        with temporary_path.open("w", encoding="utf-8") as file:
            json.dump(report, file, indent=4, ensure_ascii=False)
        temporary_path.replace(report_path)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise
    return report_path


def run_scoring_pipeline(
    *,
    checkpoint_path: Path = CHECKPOINT_PATH,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    batch_size: int = DEFAULT_BATCH_SIZE,
    validation_quantile: float = DEFAULT_VALIDATION_QUANTILE,
    overwrite: bool = False,
) -> dict[str, Any]:
    if batch_size < 1:
        raise ValueError("batch_size must be positive.")
    if not 0.0 < validation_quantile < 1.0:
        raise ValueError("validation_quantile must be between 0 and 1.")

    output_dir.mkdir(parents=True, exist_ok=True)
    expected_outputs = [
        output_dir / f"anomaly_scores_{split}.csv.gz" for split in SPLITS
    ] + [output_dir / "scoring_report.json"]
    existing_outputs = [path for path in expected_outputs if path.exists()]
    if existing_outputs and not overwrite:
        raise FileExistsError(
            "Existing BiLSTM scoring outputs found. Re-run with --overwrite "
            "to replace the existing canonical score files."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = _load_trained_model(checkpoint_path, device)
    clustering_enabled = _is_idec_checkpoint(checkpoint)
    _validate_sequence_spec(checkpoint, clustering_enabled=clustering_enabled)

    cluster_centers = None
    cluster_reference = None
    if clustering_enabled:
        cluster_centers = np.asarray(
            checkpoint["cluster_centers"].detach().cpu().numpy()
            if isinstance(checkpoint["cluster_centers"], torch.Tensor)
            else checkpoint["cluster_centers"],
            dtype=np.float32,
        )
        cluster_reference = dict(checkpoint["cluster_score_reference"])

    print("=" * 68)
    print("BILSTM AUTOENCODER ANOMALY SCORING")
    if clustering_enabled:
        print("Clustering channel: IDEC enabled")
    else:
        print("Clustering channel: disabled (legacy checkpoint)")
    print("=" * 68)
    print(f"Device: {device}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Best training epoch: {checkpoint.get('best_epoch', 'unknown')}")
    print("Labels loaded: no")

    split_summaries: list[dict[str, Any]] = []
    for split in SPLITS:
        scores, summary = _score_split(
            model=model,
            split=split,
            device=device,
            batch_size=batch_size,
            output_dir=output_dir,
            clustering_enabled=clustering_enabled,
            cluster_centers=cluster_centers,
            cluster_reference=cluster_reference,
        )
        split_summaries.append(summary)
        print(
            f"{split:>10}: {summary['windows']:,} windows | "
            f"mean={summary['score_mean']:.6f} | "
            f"median={summary['score_median']:.6f} | "
            f"max={summary['score_max']:.6f}"
        )

    config = _fusion_config(clustering_enabled)
    # Validation supplies all calibration references, channel coverage, and
    # the single fused-score threshold system. No labels are used.
    validation_bilstm = pd.read_csv(
        output_dir / "anomaly_scores_validation.csv.gz",
        compression="infer",
        low_memory=False,
    )
    validation_profile, validation_profile_meta = _load_profile_windows(
        "validation"
    )
    validation_prepared, validation_summary = _prepare_channel_frame(
        validation_bilstm,
        validation_profile,
        split="validation",
        clustering_enabled=clustering_enabled,
    )
    validation_summary.update(validation_profile_meta)
    references = _validation_references(
        validation_prepared,
        clustering_enabled=clustering_enabled,
    )
    if references["bilstm"].size == 0:
        raise RuntimeError("Validation BiLSTM reference is empty.")
    validation_coverage = {
        "bilstm": float(validation_prepared["bilstm_available"].mean()),
        "profile": float(validation_prepared["profile_available"].mean()),
        "cluster": (
            float(validation_prepared["cluster_available"].mean())
            if clustering_enabled
            else 0.0
        ),
    }
    config["validation_channel_coverage"] = validation_coverage
    weights = _resolve_weights(config, validation_coverage)
    config["effective_base_weights"] = weights

    validation_fused, validation_fusion_summary = _fuse_prepared_frame(
        validation_prepared,
        weights=weights,
        references=references,
        thresholds=None,
        clustering_enabled=clustering_enabled,
    )
    fused_thresholds = {
        f"q{quantile * 100:g}": float(
            np.quantile(validation_fused["combined_score"], quantile)
        )
        for quantile in HYBRID_QUANTILES
    }
    for name, threshold in fused_thresholds.items():
        validation_fused[f"hybrid_alert_{name}"] = (
            validation_fused["combined_score"].to_numpy(dtype=float)
            >= float(threshold)
        )
    validation_fusion_summary["alert_columns"] = [
        f"hybrid_alert_{name}" for name in fused_thresholds
    ]
    validation_fusion_summary["window_preservation"] = {
        "input_bilstm_windows": len(validation_bilstm),
        "output_windows": len(validation_fused),
        "rows_dropped": 0,
    }
    validation_fused.to_csv(
        output_dir / "anomaly_scores_validation.csv.gz",
        index=False,
        compression="gzip",
    )
    validation_summary.update(validation_fusion_summary)
    validation_summary.update(
        {
            "split": "validation",
            "output_file": str(output_dir / "anomaly_scores_validation.csv.gz"),
            "fusion_method": config["method"],
            "threshold_source": "Validation fused-score quantiles",
        }
    )

    fusion_summaries = [validation_summary]
    for split in ("train", "test"):
        summary, _, _, _ = _integrate_personal_profile(
            split=split,
            output_dir=output_dir,
            validation_bilstm_reference=references["bilstm"],
            validation_profile_reference=references.get("profile"),
            validation_cluster_reference=references.get("cluster"),
            validation_hybrid_thresholds=fused_thresholds,
            clustering_enabled=clustering_enabled,
            validation_coverage=validation_coverage,
            validation_references=references,
            weights=weights,
        )
        summary["window_preservation"] = {
            "input_bilstm_windows": summary["total_windows"],
            "output_windows": summary["total_windows"],
            "rows_dropped": 0,
        }
        fusion_summaries.append(summary)

    report: dict[str, Any] = {
        "project": "InsiderThreatDetection",
        "dataset": "CERT r5.2",
        "model": (
            "BiLSTM Autoencoder + IDEC"
            if clustering_enabled
            else "BiLSTM Autoencoder"
        ),
        "checkpoint": str(checkpoint_path),
        "best_epoch": checkpoint.get("best_epoch"),
        "best_validation_loss": checkpoint.get("best_validation_loss"),
        "best_validation_objective": checkpoint.get("best_validation_objective"),
        "device": str(device),
        "batch_size": batch_size,
        "labels_loaded_or_used": False,
        "fusion": {
            **config,
            "calibration_source": "Validation only",
            "labels_used": False,
            "final_score_column": "combined_score",
            "threshold_quantile_names": [
                f"q{quantile * 100:g}" for quantile in HYBRID_QUANTILES
            ],
            "thresholds_from_validation": fused_thresholds,
            "alert_columns": [
                f"hybrid_alert_q{quantile * 100:g}"
                for quantile in HYBRID_QUANTILES
            ],
            "splits": fusion_summaries,
        },
        "hybrid_fusion": {
            "method": config["method"],
            "bilstm_weight": weights.get("bilstm"),
            "personal_profile_weight": weights.get("profile"),
            "cluster_weight": weights.get("cluster"),
            "base_weights": config["base_weights"],
            "calibration_source": "Validation only",
            "labels_used": False,
            "thresholds_from_validation": fused_thresholds,
            "splits": fusion_summaries,
        },
        "clustering": {
            "enabled": clustering_enabled,
            "cluster_count": checkpoint.get("cluster_count"),
            "alpha": checkpoint.get("cluster_alpha"),
            "gamma": checkpoint.get("clustering_loss_weight"),
        },
        "splits": split_summaries,
    }
    report_path = _write_scoring_report(output_dir, report)

    print("-" * 68)
    print("Single fused score column: combined_score")
    print("Single Validation-derived threshold system:")
    for name, value in fused_thresholds.items():
        print(f"  hybrid_alert_{name}: {value:.8f}")
    for row in fusion_summaries:
        print(
            f"{row['split']:>10}: windows={row['total_windows']:,} | "
            f"profile_available={row['profile_windows_available']:,} | "
            f"profile_unmatched={row['profile_unmatched_rows']:,} | "
            f"cluster_available={row['cluster_windows_available']:,}"
        )
    print(f"Scoring report: {report_path}")
    print("Scoring completed. No incident labels were loaded.")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Generate BiLSTM Autoencoder (and optional IDEC cluster) anomaly "
            "scores for all splits and calibrate one fused threshold system "
            "using Validation only."
        )
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=CHECKPOINT_PATH,
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
    )
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument(
        "--quantile",
        type=float,
        default=DEFAULT_VALIDATION_QUANTILE,
        help=(
            "Retained for API compatibility; final decisions use the fixed "
            "Validation fused-score quantiles q90, q95 and q97.5."
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing canonical score files in place.",
    )
    args = parser.parse_args()

    run_scoring_pipeline(
        checkpoint_path=args.checkpoint,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        validation_quantile=args.quantile,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
