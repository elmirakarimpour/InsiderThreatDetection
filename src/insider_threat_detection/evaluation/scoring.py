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
    score_sequence_dataset,
)
from .thresholds import threshold_from_validation_quantile


SEQUENCE_ROOT = Path("data/processed/sequences")
DEFAULT_OUTPUT_DIR = Path(
    "data/processed/anomaly_scores/bilstm_autoencoder_baseline"
)
SPLITS = ("train", "validation", "test")
DEFAULT_BATCH_SIZE = 128
DEFAULT_VALIDATION_QUANTILE = 0.95


def _load_trained_model(
    checkpoint_path: Path,
    device: torch.device,
) -> tuple[BiLSTMAutoencoder, dict[str, Any]]:
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Model checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location="cpu")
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
    output_path = output_dir / f"anomaly_scores_{split}.csv.gz"
    output.to_csv(output_path, index=False, compression="gzip")

    summary = {
        "split": split,
        "windows": int(len(scores)),
        "score_min": float(np.min(scores)),
        "score_median": float(np.median(scores)),
        "score_mean": float(np.mean(scores)),
        "score_max": float(np.max(scores)),
        "output_file": str(output_path),
    }
    return scores, summary


def run_scoring_pipeline(
    *,
    checkpoint_path: Path = CHECKPOINT_PATH,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    batch_size: int = DEFAULT_BATCH_SIZE,
    validation_quantile: float = DEFAULT_VALIDATION_QUANTILE,
) -> dict[str, Any]:
    if batch_size < 1:
        raise ValueError("batch_size must be positive.")
    if not 0.0 < validation_quantile < 1.0:
        raise ValueError("validation_quantile must be between 0 and 1.")

    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            f"Scoring output directory is not empty: {output_dir}. "
            "Choose another --output-dir or move the existing results first."
        )
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = _load_trained_model(checkpoint_path, device)

    print("=" * 68)
    print("BILSTM AUTOENCODER ANOMALY SCORING")
    print("=" * 68)
    print(f"Device: {device}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Best training epoch: {checkpoint.get('best_epoch', 'unknown')}")
    print("Labels loaded: no")

    split_summaries: list[dict[str, Any]] = []
    validation_scores: np.ndarray | None = None

    for split in SPLITS:
        scores, summary = _score_split(
            model=model,
            split=split,
            device=device,
            batch_size=batch_size,
            output_dir=output_dir,
        )
        split_summaries.append(summary)
        if split == "validation":
            validation_scores = scores
        print(
            f"{split:>10}: {summary['windows']:,} windows | "
            f"mean={summary['score_mean']:.6f} | "
            f"median={summary['score_median']:.6f} | "
            f"max={summary['score_max']:.6f}"
        )

    if validation_scores is None:
        raise RuntimeError("Validation scores were not generated.")

    threshold = threshold_from_validation_quantile(
        validation_scores,
        quantile=validation_quantile,
    )
    report: dict[str, Any] = {
        "project": "InsiderThreatDetection",
        "dataset": "CERT r5.2",
        "model": "BiLSTM Autoencoder",
        "checkpoint": str(checkpoint_path),
        "best_epoch": checkpoint.get("best_epoch"),
        "best_validation_loss": checkpoint.get("best_validation_loss"),
        "device": str(device),
        "batch_size": batch_size,
        "labels_loaded_or_used": False,
        "threshold_calibration": {
            "method": "validation_score_quantile",
            "quantile": validation_quantile,
            "threshold": threshold,
            "labels_used": False,
        },
        "splits": split_summaries,
    }

    report_path = output_dir / "scoring_report.json"
    temporary_path = report_path.with_name(report_path.name + ".partial")
    try:
        with temporary_path.open("w", encoding="utf-8") as file:
            json.dump(report, file, indent=4, ensure_ascii=False)
        temporary_path.replace(report_path)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise

    print("-" * 68)
    print(f"Validation quantile: {validation_quantile:.4f}")
    print(f"Unsupervised threshold: {threshold:.8f}")
    print(f"Scoring report: {report_path}")
    print("Scoring completed. No incident labels were loaded.")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Generate BiLSTM Autoencoder anomaly scores for all data splits "
            "and calibrate a threshold using Validation scores only."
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
    )
    args = parser.parse_args()

    run_scoring_pipeline(
        checkpoint_path=args.checkpoint,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        validation_quantile=args.quantile,
    )


if __name__ == "__main__":
    main()
