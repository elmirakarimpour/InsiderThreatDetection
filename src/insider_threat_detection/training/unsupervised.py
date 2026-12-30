"""Legacy unsupervised training entry point retained for compatibility with existing scoring paths."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import random
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import silhouette_score
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset, TensorDataset

from ..models.bilstm_autoencoder import BiLSTMAutoencoder


# ============================================================
# Configuration
# ============================================================

SEQUENCE_ROOT = Path("data/processed/sequences")

TRAIN_FEATURES_PATH = SEQUENCE_ROOT / "train" / "features.npy"
TRAIN_INDICES_PATH = SEQUENCE_ROOT / "train" / "window_indices.npy"

VALIDATION_FEATURES_PATH = SEQUENCE_ROOT / "validation" / "features.npy"
VALIDATION_INDICES_PATH = SEQUENCE_ROOT / "validation" / "window_indices.npy"

TRAINING_OUTPUT_DIR = Path("data/processed/model_training")
CHECKPOINT_PATH = TRAINING_OUTPUT_DIR / "bilstm_autoencoder_best.pt"
HISTORY_PATH = TRAINING_OUTPUT_DIR / "bilstm_autoencoder_history.json"
IDEC_CHECKPOINT_PATH = TRAINING_OUTPUT_DIR / "bilstm_idec_best.pt"
IDEC_HISTORY_PATH = TRAINING_OUTPUT_DIR / "bilstm_idec_history.json"
SEQUENCE_REPORT_PATH = SEQUENCE_ROOT / "phase2_sequence_report.json"

SEQUENCE_LENGTH = 7
EXPECTED_FEATURE_COUNT = 121

HIDDEN_SIZE = 64
LATENT_SIZE = 32
NUM_LAYERS = 1
DROPOUT = 0.0

DEFAULT_EPOCHS = 30
DEFAULT_BATCH_SIZE = 128
DEFAULT_LEARNING_RATE = 1e-3
DEFAULT_WEIGHT_DECAY = 1e-5
DEFAULT_PATIENCE = 5
DEFAULT_MIN_DELTA = 1e-5
DEFAULT_GRAD_CLIP_NORM = 1.0
DEFAULT_SEED = 42

# Improved Deep Embedded Clustering (IDEC) configuration.
IDEC_DEFAULT_EPOCHS = 12
IDEC_DEFAULT_LEARNING_RATE = 3e-4
IDEC_DEFAULT_WEIGHT_DECAY = DEFAULT_WEIGHT_DECAY
IDEC_DEFAULT_GAMMA = 0.1
IDEC_DEFAULT_ALPHA = 1.0
IDEC_DEFAULT_PATIENCE = 4
IDEC_TARGET_UPDATE_INTERVAL = 1
IDEC_CLUSTER_CANDIDATES = (8, 12, 16, 24, 32)
IDEC_MIN_CLUSTER_SUPPORT = 100
IDEC_SILHOUETTE_SAMPLE_SIZE = 10000
IDEC_CLUSTER_SELECTION_MIN_FRACTION = 0.001
IDEC_COLLAPSE_MAX_SHARE = 0.98
IDEC_SCORE_CLIP = 1000.0


# ============================================================
# Memory-mapped sequence dataset
# ============================================================

class IndexedNpySequenceDataset(Dataset[torch.Tensor]):
    """Read sequence windows lazily from a feature matrix and row indices.

    ``features.npy`` stores each user-day feature vector once.
    ``window_indices.npy`` maps each sequence to its seven feature rows.
    No labels or metadata are loaded by this Dataset.
    """

    def __init__(
        self,
        features_path: str | Path,
        indices_path: str | Path,
    ) -> None:
        self.features_path = Path(features_path)
        self.indices_path = Path(indices_path)

        if not self.features_path.is_file():
            raise FileNotFoundError(
                f"Feature matrix not found: {self.features_path}"
            )
        if not self.indices_path.is_file():
            raise FileNotFoundError(
                f"Window indices not found: {self.indices_path}"
            )

        self.features = np.load(
            self.features_path,
            mmap_mode="r",
            allow_pickle=False,
        )
        self.window_indices = np.load(
            self.indices_path,
            mmap_mode="r",
            allow_pickle=False,
        )

        if self.features.ndim != 2:
            raise ValueError(
                f"Feature matrix must be 2D; got {self.features.shape}."
            )
        if self.window_indices.ndim != 2:
            raise ValueError(
                "Window indices must be 2D with shape "
                "(number_of_windows, sequence_length)."
            )
        if self.features.shape[0] == 0 or self.features.shape[1] == 0:
            raise ValueError("Feature matrix must not be empty.")
        if self.window_indices.shape[0] == 0:
            raise ValueError("No sequence windows are available.")
        if self.features.dtype != np.float32:
            raise ValueError(
                f"Expected float32 features, got {self.features.dtype}."
            )
        if self.window_indices.dtype.kind not in "iu":
            raise ValueError(
                "Window indices must use an integer NumPy dtype."
            )

        if int(self.window_indices.min()) < 0:
            raise ValueError("Window indices contain negative row indices.")
        if int(self.window_indices.max()) >= self.features.shape[0]:
            raise ValueError(
                "Window indices reference rows outside the feature matrix."
            )

        self.sequence_length = int(self.window_indices.shape[1])
        self.n_features = int(self.features.shape[1])

    def __len__(self) -> int:
        return int(self.window_indices.shape[0])

    def __getitem__(self, index: int) -> torch.Tensor:
        row_indices = self.window_indices[index]
        sequence = np.array(
            self.features[row_indices],
            dtype=np.float32,
            copy=True,
        )

        if sequence.shape != (self.sequence_length, self.n_features):
            raise RuntimeError(
                f"Unexpected sequence shape: {sequence.shape}."
            )
        if not np.isfinite(sequence).all():
            raise ValueError(
                f"Sequence {index} contains NaN or infinite values."
            )

        return torch.from_numpy(sequence)


# ============================================================
# Data loading helpers
# ============================================================

def _as_dataset(
    sequences: Dataset[torch.Tensor] | np.ndarray,
) -> Dataset:
    """Support both lazy indexed datasets and the original ndarray API."""

    if isinstance(sequences, Dataset):
        return sequences

    values = np.asarray(sequences, dtype=np.float32)
    if values.ndim != 3 or len(values) == 0:
        raise ValueError(
            "Sequences must be a non-empty 3D array or a non-empty Dataset."
        )
    if not np.isfinite(values).all():
        raise ValueError(
            "Sequences contain NaN or infinite values."
        )

    values = np.ascontiguousarray(values)
    return TensorDataset(torch.from_numpy(values))


def _make_loader(
    sequences: Dataset[torch.Tensor] | np.ndarray,
    *,
    batch_size: int,
    shuffle: bool,
    device: torch.device,
    seed: int = DEFAULT_SEED,
) -> DataLoader:
    if batch_size < 1:
        raise ValueError("batch_size must be positive.")

    dataset = _as_dataset(sequences)
    generator = torch.Generator()
    generator.manual_seed(seed)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
        generator=generator if shuffle else None,
    )


def _extract_batch(item: Any) -> torch.Tensor:
    """Handle both a Tensor dataset and the legacy TensorDataset wrapper."""

    batch = item[0] if isinstance(item, (tuple, list)) else item
    if not isinstance(batch, torch.Tensor):
        raise TypeError("DataLoader must yield a torch.Tensor batch.")
    if batch.ndim != 3:
        raise ValueError(
            "Each batch must have shape (batch, timesteps, features)."
        )
    if not torch.isfinite(batch).all():
        raise ValueError("A batch contains NaN or infinite values.")
    return batch


# ============================================================
# Training and validation
# ============================================================

def _evaluate_reconstruction_loss(
    model: nn.Module,
    loader: DataLoader,
    *,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    model.eval()
    total_loss = 0.0
    total_sequences = 0

    with torch.no_grad():
        for item in loader:
            batch = _extract_batch(item).to(
                device,
                non_blocking=device.type == "cuda",
            )
            reconstruction = model(batch)

            if reconstruction.shape != batch.shape:
                raise RuntimeError(
                    "Model output shape does not match input shape: "
                    f"{reconstruction.shape} vs {batch.shape}."
                )

            loss = criterion(reconstruction, batch)
            batch_size = int(batch.shape[0])
            total_loss += float(loss.item()) * batch_size
            total_sequences += batch_size

    if total_sequences == 0:
        raise ValueError("Validation dataset produced no batches.")

    return total_loss / total_sequences


def _save_best_checkpoint(
    model: nn.Module,
    checkpoint_path: Path,
    *,
    epoch: int,
    validation_loss: float,
    model_config: dict[str, int | float],
) -> None:
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = checkpoint_path.with_name(
        checkpoint_path.name + ".partial"
    )

    if temporary_path.exists():
        raise FileExistsError(
            f"Partial checkpoint already exists: {temporary_path}"
        )

    state = {
        key: value.detach().cpu()
        for key, value in model.state_dict().items()
    }

    try:
        torch.save(
            {
                "model_state_dict": state,
                "model_config": model_config,
                "best_epoch": epoch,
                "best_validation_loss": validation_loss,
            },
            temporary_path,
        )
        temporary_path.replace(checkpoint_path)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise


def _fit_model(
    model: nn.Module,
    train_sequences: Dataset[torch.Tensor] | np.ndarray,
    *,
    validation_sequences: Dataset[torch.Tensor] | np.ndarray | None,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    weight_decay: float,
    device: str | torch.device,
    patience: int | None,
    min_delta: float,
    grad_clip_norm: float | None,
    seed: int,
    checkpoint_path: Path | None,
    model_config: dict[str, int | float] | None,
) -> dict[str, object]:
    if epochs < 1 or batch_size < 1:
        raise ValueError("epochs and batch_size must be positive.")
    if learning_rate <= 0 or weight_decay < 0:
        raise ValueError("Invalid learning rate or weight decay.")
    if patience is not None and patience < 1:
        raise ValueError("patience must be positive or None.")
    if min_delta < 0:
        raise ValueError("min_delta must not be negative.")
    if grad_clip_norm is not None and grad_clip_norm <= 0:
        raise ValueError("grad_clip_norm must be positive or None.")

    target_device = torch.device(device)
    model.to(target_device)

    train_loader = _make_loader(
        train_sequences,
        batch_size=batch_size,
        shuffle=True,
        device=target_device,
        seed=seed,
    )

    validation_loader = None
    if validation_sequences is not None:
        validation_loader = _make_loader(
            validation_sequences,
            batch_size=batch_size,
            shuffle=False,
            device=target_device,
            seed=seed,
        )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    criterion = nn.MSELoss()

    history: dict[str, object] = {
        "train_loss": [],
        "validation_loss": [],
        "best_epoch": None,
        "best_validation_loss": None,
        "epochs_completed": 0,
    }

    best_state: dict[str, torch.Tensor] | None = None
    best_validation_loss = float("inf")
    best_epoch: int | None = None
    epochs_without_improvement = 0

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        seen_sequences = 0

        for item in train_loader:
            batch = _extract_batch(item).to(
                target_device,
                non_blocking=target_device.type == "cuda",
            )

            optimizer.zero_grad(set_to_none=True)
            reconstruction = model(batch)

            if reconstruction.shape != batch.shape:
                raise RuntimeError(
                    "Model output shape does not match input shape: "
                    f"{reconstruction.shape} vs {batch.shape}."
                )

            loss = criterion(reconstruction, batch)
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"Non-finite training loss at epoch {epoch}."
                )

            loss.backward()

            if grad_clip_norm is not None:
                nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=grad_clip_norm,
                )

            optimizer.step()

            batch_count = int(batch.shape[0])
            running_loss += float(loss.detach().item()) * batch_count
            seen_sequences += batch_count

        if seen_sequences == 0:
            raise ValueError("Training dataset produced no batches.")

        train_loss = running_loss / seen_sequences
        history["train_loss"].append(train_loss)  # type: ignore[union-attr]
        history["epochs_completed"] = epoch

        if validation_loader is not None:
            validation_loss = _evaluate_reconstruction_loss(
                model,
                validation_loader,
                criterion=criterion,
                device=target_device,
            )
            history["validation_loss"].append(validation_loss)  # type: ignore[union-attr]

            improved = (
                validation_loss < best_validation_loss - min_delta
            )

            if improved:
                best_validation_loss = validation_loss
                best_epoch = epoch
                epochs_without_improvement = 0
                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                }

                if checkpoint_path is not None:
                    _save_best_checkpoint(
                        model,
                        checkpoint_path,
                        epoch=epoch,
                        validation_loss=validation_loss,
                        model_config=model_config or {},
                    )
            else:
                epochs_without_improvement += 1

            print(
                f"Epoch {epoch:02d}/{epochs} | "
                f"train_loss={train_loss:.6f} | "
                f"validation_loss={validation_loss:.6f}"
            )

            if patience is not None and epochs_without_improvement >= patience:
                print(
                    f"Early stopping: validation loss did not improve "
                    f"for {patience} consecutive epochs."
                )
                break
        else:
            print(
                f"Epoch {epoch:02d}/{epochs} | "
                f"train_loss={train_loss:.6f}"
            )

    if validation_loader is not None:
        if best_state is None or best_epoch is None:
            raise RuntimeError(
                "Training finished without a valid best validation checkpoint."
            )

        model.load_state_dict(best_state)
        history["best_epoch"] = best_epoch
        history["best_validation_loss"] = best_validation_loss

    return history


def train_autoencoder(
    model: nn.Module,
    train_sequences: Dataset[torch.Tensor] | np.ndarray,
    *,
    epochs: int = 30,
    batch_size: int = 128,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-5,
    device: str | torch.device = "cpu",
) -> list[float]:
    """Train on input sequences only; retain the original ndarray API.

    This compatibility function returns mean training loss per epoch.
    For the main project pipeline, use train_autoencoder_with_validation.
    """

    history = _fit_model(
        model,
        train_sequences,
        validation_sequences=None,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        device=device,
        patience=None,
        min_delta=0.0,
        grad_clip_norm=DEFAULT_GRAD_CLIP_NORM,
        seed=DEFAULT_SEED,
        checkpoint_path=None,
        model_config=None,
    )
    return list(history["train_loss"])  # type: ignore[arg-type]


def train_autoencoder_with_validation(
    model: nn.Module,
    train_sequences: Dataset[torch.Tensor] | np.ndarray,
    validation_sequences: Dataset[torch.Tensor] | np.ndarray,
    *,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    weight_decay: float = DEFAULT_WEIGHT_DECAY,
    patience: int = DEFAULT_PATIENCE,
    min_delta: float = DEFAULT_MIN_DELTA,
    device: str | torch.device = "cpu",
    checkpoint_path: str | Path | None = None,
    model_config: dict[str, int | float] | None = None,
    seed: int = DEFAULT_SEED,
) -> dict[str, object]:
    """Train without labels and select the epoch using validation loss only."""

    path = Path(checkpoint_path) if checkpoint_path is not None else None
    return _fit_model(
        model,
        train_sequences,
        validation_sequences=validation_sequences,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        device=device,
        patience=patience,
        min_delta=min_delta,
        grad_clip_norm=DEFAULT_GRAD_CLIP_NORM,
        seed=seed,
        checkpoint_path=path,
        model_config=model_config,
    )


# ============================================================
# Anomaly scoring
# ============================================================

@torch.no_grad()
def score_sequences(
    model: nn.Module,
    sequences: np.ndarray,
    *,
    batch_size: int = 256,
    device: str | torch.device = "cpu",
) -> np.ndarray:
    """Compute one reconstruction-error score per in-memory sequence."""

    values = np.asarray(sequences, dtype=np.float32)
    if values.ndim != 3:
        raise ValueError("sequences must be a 3D array.")
    if len(values) == 0:
        return np.asarray([], dtype=np.float32)
    if batch_size < 1:
        raise ValueError("batch_size must be positive.")
    if not np.isfinite(values).all():
        raise ValueError("Sequences contain NaN or infinite values.")

    target_device = torch.device(device)
    model.to(target_device)
    model.eval()

    dataset = TensorDataset(
        torch.from_numpy(np.ascontiguousarray(values))
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=target_device.type == "cuda",
    )

    outputs: list[np.ndarray] = []
    for (batch,) in loader:
        batch = batch.to(
            target_device,
            non_blocking=target_device.type == "cuda",
        )
        reconstruction = model(batch)
        scores = model.anomaly_scores(batch, reconstruction)
        outputs.append(scores.cpu().numpy())

    return np.concatenate(outputs).astype(np.float32)


@torch.no_grad()
def score_sequence_dataset(
    model: nn.Module,
    sequences: Dataset[torch.Tensor],
    *,
    batch_size: int = 256,
    device: str | torch.device = "cpu",
) -> np.ndarray:
    """Compute scores from a lazy Dataset without materializing all windows."""

    if batch_size < 1:
        raise ValueError("batch_size must be positive.")

    target_device = torch.device(device)
    model.to(target_device)
    model.eval()

    loader = _make_loader(
        sequences,
        batch_size=batch_size,
        shuffle=False,
        device=target_device,
    )

    outputs: list[np.ndarray] = []
    for item in loader:
        batch = _extract_batch(item).to(
            target_device,
            non_blocking=target_device.type == "cuda",
        )
        reconstruction = model(batch)
        scores = model.anomaly_scores(batch, reconstruction)
        outputs.append(scores.cpu().numpy())

    if not outputs:
        return np.asarray([], dtype=np.float32)

    return np.concatenate(outputs).astype(np.float32)


# ============================================================
# Improved Deep Embedded Clustering (IDEC)
# ============================================================

class ClusterCollapseError(RuntimeError):
    """Raised when clustering assignments collapse or become invalid."""


class StudentTClustering(nn.Module):
    """Student-t soft clustering layer kept separate from the base autoencoder.

    Cluster centers live in this module's own state_dict and are never
    registered as parameters or buffers of ``BiLSTMAutoencoder``.
    """

    def __init__(
        self,
        n_clusters: int,
        latent_size: int,
        alpha: float = IDEC_DEFAULT_ALPHA,
    ) -> None:
        super().__init__()
        if n_clusters < 2:
            raise ValueError("n_clusters must be at least 2.")
        if latent_size < 1:
            raise ValueError("latent_size must be positive.")
        if alpha <= 0 or not math.isfinite(alpha):
            raise ValueError("alpha must be a positive finite number.")
        self.n_clusters = int(n_clusters)
        self.latent_size = int(latent_size)
        self.alpha = float(alpha)
        self.centers = nn.Parameter(
            torch.empty(self.n_clusters, self.latent_size)
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.centers, mean=0.0, std=1.0)

    @torch.no_grad()
    def initialize_centers(self, centers: np.ndarray | torch.Tensor) -> None:
        values = torch.as_tensor(
            np.asarray(centers, dtype=np.float32)
            if not isinstance(centers, torch.Tensor)
            else centers.detach().cpu().to(torch.float32)
        )
        if tuple(values.shape) != (self.n_clusters, self.latent_size):
            raise ValueError(
                "Initial centers must have shape "
                f"({self.n_clusters}, {self.latent_size}); got "
                f"{tuple(values.shape)}."
            )
        if not torch.isfinite(values).all():
            raise ValueError("Initial centers contain NaN or infinity.")
        self.centers.copy_(values.to(self.centers.device))

    @staticmethod
    def squared_distances(
        latents: torch.Tensor,
        centers: torch.Tensor,
    ) -> torch.Tensor:
        return torch.cdist(latents, centers, p=2.0).pow(2)

    def soft_assign(self, latents: torch.Tensor) -> torch.Tensor:
        """Return row-normalized Student-t soft assignments q."""
        if latents.ndim != 2 or latents.size(1) != self.latent_size:
            raise ValueError(
                "Latents must have shape (batch, latent_size)."
            )
        squared = self.squared_distances(latents, self.centers)
        kernel = (1.0 + squared / self.alpha).clamp_min(1e-12).pow(
            -(self.alpha + 1.0) / 2.0
        )
        return kernel / kernel.sum(dim=1, keepdim=True).clamp_min(1e-12)

    def nearest_cluster(self, latents: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        squared = self.squared_distances(latents, self.centers)
        distance, cluster_id = torch.min(squared, dim=1)
        return cluster_id, distance

    @staticmethod
    def sharpened_target(q: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
        """Return the IDEC sharpened target distribution p for soft q."""
        if q.ndim != 2 or q.size(0) == 0 or q.size(1) == 0:
            raise ValueError("q must be a non-empty 2D tensor.")
        q = q.clamp_min(0.0)
        frequencies = q.sum(dim=0, keepdim=True).clamp_min(eps)
        numerator = q.pow(2) / frequencies
        denominator = numerator.sum(dim=1, keepdim=True).clamp_min(eps)
        return numerator / denominator

    @staticmethod
    def kl_divergence(
        target: torch.Tensor,
        q: torch.Tensor,
        eps: float = 1e-12,
    ) -> torch.Tensor:
        """Mean KL(P || Q) across rows, computed on clamped probabilities."""
        if target.shape != q.shape:
            raise ValueError("target and q must have identical shapes.")
        p = target.clamp_min(eps)
        q_clamped = q.clamp_min(eps)
        return (p * (torch.log(p) - torch.log(q_clamped))).sum(dim=1).mean()


class _IndexedSequenceDataset(Dataset):
    """Expose (index, sequence) pairs so a batch can select its target row."""

    def __init__(self, dataset: Dataset[torch.Tensor]) -> None:
        self.dataset = dataset

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int):
        return index, self.dataset[index]


def validate_cluster_health(
    assignments: np.ndarray,
    num_clusters: int,
    *,
    min_active_clusters: int | None = None,
    max_single_cluster_share: float = IDEC_COLLAPSE_MAX_SHARE,
    context: str = "cluster assignments",
) -> dict[str, object]:
    """Compute occupancy diagnostics and fail on invalid/collapsed clusters."""
    if num_clusters < 2:
        raise ValueError("num_clusters must be at least 2.")
    if not 0.0 < max_single_cluster_share <= 1.0:
        raise ValueError("max_single_cluster_share must be in (0, 1].")
    values = np.asarray(assignments)
    if values.ndim != 1 or len(values) == 0:
        raise ValueError(f"{context}: assignments must be a non-empty 1D array.")
    if not np.issubdtype(values.dtype, np.integer):
        values = values.astype(np.int64)
    if int(values.min()) < 0 or int(values.max()) >= num_clusters:
        raise ValueError(f"{context}: assignment ids are out of range.")
    counts = np.bincount(values, minlength=num_clusters).astype(np.int64)
    active = int((counts > 0).sum())
    max_share = float(counts.max() / len(values))
    if min_active_clusters is None:
        # Any dead cluster is treated as collapse and fails loudly rather
        # than being silently carried forward.
        min_active_clusters = num_clusters
    if min_active_clusters < 1 or min_active_clusters > num_clusters:
        raise ValueError("min_active_clusters is out of range.")
    metrics: dict[str, object] = {
        "cluster_counts": [int(value) for value in counts],
        "active_clusters": active,
        "dead_clusters": int(num_clusters - active),
        "max_cluster_share": max_share,
    }
    if active < min_active_clusters:
        raise ClusterCollapseError(
            f"{context}: cluster collapse detected; only {active}/"
            f"{num_clusters} clusters are active (counts={counts.tolist()})."
        )
    if max_share > max_single_cluster_share:
        raise ClusterCollapseError(
            f"{context}: cluster collapse detected; one cluster holds "
            f"{max_share:.4f} of windows (limit "
            f"{max_single_cluster_share:.4f})."
        )
    return metrics


@torch.no_grad()
def extract_latents(
    model: BiLSTMAutoencoder,
    sequences: Dataset[torch.Tensor] | np.ndarray,
    *,
    batch_size: int = DEFAULT_BATCH_SIZE,
    device: str | torch.device = "cpu",
) -> np.ndarray:
    """Extract 32-D encoder latents in batches without loading all tensors."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive.")
    target_device = torch.device(device)
    model.to(target_device)
    model.eval()
    loader = _make_loader(
        sequences,
        batch_size=batch_size,
        shuffle=False,
        device=target_device,
    )
    outputs: list[np.ndarray] = []
    for item in loader:
        batch = _extract_batch(item).to(
            target_device,
            non_blocking=target_device.type == "cuda",
        )
        latent = model.encode(batch)
        if latent.ndim != 2:
            raise RuntimeError("Encoder latent must be a 2D tensor.")
        if not torch.isfinite(latent).all():
            raise FloatingPointError("Encoder produced non-finite latents.")
        outputs.append(
            latent.detach().cpu().numpy().astype(np.float32, copy=False)
        )
    if not outputs:
        raise ValueError("Latent extraction produced no batches.")
    return np.concatenate(outputs, axis=0)


def _select_cluster_count(
    train_latents: np.ndarray,
    validation_latents: np.ndarray,
    *,
    candidates: tuple[int, ...] | list[int] = IDEC_CLUSTER_CANDIDATES,
    seed: int = DEFAULT_SEED,
    batch_size: int = 4096,
    silhouette_sample_size: int = IDEC_SILHOUETTE_SAMPLE_SIZE,
    min_cluster_fraction: float = IDEC_CLUSTER_SELECTION_MIN_FRACTION,
    min_cluster_count: int = IDEC_MIN_CLUSTER_SUPPORT,
) -> dict[str, object]:
    """Select K by a predefined label-free criterion on Validation latents.

    For each candidate K, MiniBatchKMeans is fit on Train latents only and
    scored by silhouette on a deterministic Validation subsample. A candidate
    is eligible only when every Train cluster has support of at least
    max(min_cluster_count, min_cluster_fraction * N_train). Ties prefer smaller
    K. No labels or Test embeddings are involved.
    """
    train_values = np.asarray(train_latents, dtype=np.float32)
    validation_values = np.asarray(validation_latents, dtype=np.float32)
    if train_values.ndim != 2 or validation_values.ndim != 2:
        raise ValueError("Latents must be 2D arrays.")
    if train_values.shape[1] != validation_values.shape[1]:
        raise ValueError("Train and Validation latent sizes do not match.")
    if len(train_values) < 2 or len(validation_values) < 2:
        raise ValueError("Latent arrays must be non-empty.")
    if not np.isfinite(train_values).all() or not np.isfinite(validation_values).all():
        raise ValueError("Latents contain NaN or infinity.")
    candidate_list = sorted({int(k) for k in candidates})
    if len(candidate_list) < 1:
        raise ValueError("At least one candidate cluster count is required.")
    if any(k < 2 or k > len(train_values) for k in candidate_list):
        raise ValueError("Every candidate K must satisfy 2 <= K <= N_train.")

    rng = np.random.default_rng(seed)
    sample_size = min(int(silhouette_sample_size), len(validation_values))
    if sample_size < 2:
        raise ValueError("Validation latent array is too small.")
    sample_indices = np.sort(
        rng.choice(len(validation_values), size=sample_size, replace=False)
    )
    validation_sample = np.ascontiguousarray(validation_values[sample_indices])
    required_support = max(
        int(min_cluster_count),
        int(math.ceil(float(min_cluster_fraction) * len(train_values))),
    )
    results: list[dict[str, object]] = []
    centers_by_k: dict[int, np.ndarray] = {}
    for k in candidate_list:
        kmeans = MiniBatchKMeans(
            n_clusters=k,
            batch_size=min(int(batch_size), len(train_values)),
            n_init=3,
            max_iter=100,
            reassignment_ratio=0.01,
            max_no_improvement=10,
            random_state=seed,
        )
        train_labels = kmeans.fit_predict(train_values)
        counts = np.bincount(train_labels, minlength=k).astype(np.int64)
        min_count = int(counts.min())
        eligible = bool(
            int((counts > 0).sum()) == k and min_count >= required_support
        )
        validation_labels = kmeans.predict(validation_sample)
        if 2 <= len(np.unique(validation_labels)) < len(validation_labels):
            silhouette = float(
                silhouette_score(
                    validation_sample,
                    validation_labels,
                    metric="euclidean",
                )
            )
        else:
            silhouette = float("-inf")
        results.append(
            {
                "k": k,
                "silhouette_validation_sample": silhouette,
                "train_inertia": float(kmeans.inertia_),
                "train_min_cluster_count": min_count,
                "train_max_cluster_count": int(counts.max()),
                "eligible": eligible,
            }
        )
        centers_by_k[k] = np.asarray(
            kmeans.cluster_centers_, dtype=np.float32
        )
    eligible_results = [
        row
        for row in results
        if bool(row["eligible"]) and math.isfinite(float(row["silhouette_validation_sample"]))
    ]
    finite_results = [
        row
        for row in results
        if math.isfinite(float(row["silhouette_validation_sample"]))
    ]
    pool = eligible_results or finite_results or results
    best = max(
        pool,
        key=lambda row: (
            float(row["silhouette_validation_sample"]),
            -int(row["k"]),
        ),
    )
    return {
        "n_clusters": int(best["k"]),
        "criterion": (
            "max validation silhouette on deterministic subsample; "
            "eligible requires every Train cluster to have support >= "
            "max(min_support, min_fraction * N_train)"
        ),
        "silhouette_sample_size": int(sample_size),
        "required_train_cluster_support": int(required_support),
        "candidates": results,
        "selected_centers": centers_by_k[int(best["k"])],
    }


def _nearest_center(
    latents: np.ndarray,
    centers: np.ndarray,
    *,
    chunk_size: int = 100000,
) -> tuple[np.ndarray, np.ndarray]:
    values = np.ascontiguousarray(np.asarray(latents, dtype=np.float32))
    center_values = np.ascontiguousarray(np.asarray(centers, dtype=np.float32))
    if values.ndim != 2 or center_values.ndim != 2:
        raise ValueError("latents and centers must be 2D arrays.")
    if values.shape[1] != center_values.shape[1]:
        raise ValueError("Latents and centers have different dimensions.")
    if len(values) == 0 or len(center_values) == 0:
        raise ValueError("Latents and centers must be non-empty.")
    if not np.isfinite(values).all() or not np.isfinite(center_values).all():
        raise ValueError("Latents or centers contain NaN or infinity.")
    center_norm = np.einsum("ij,ij->i", center_values, center_values)
    count = len(values)
    ids = np.empty(count, dtype=np.int64)
    distances = np.empty(count, dtype=np.float32)
    for start in range(0, count, chunk_size):
        stop = min(start + chunk_size, count)
        chunk = values[start:stop]
        chunk_norm = np.einsum("ij,ij->i", chunk, chunk)
        squared = (
            chunk_norm[:, None]
            + center_norm[None, :]
            - 2.0 * (chunk @ center_values.T)
        )
        np.maximum(squared, 0.0, out=squared)
        nearest = np.argmin(squared, axis=1)
        ids[start:stop] = nearest
        distances[start:stop] = squared[
            np.arange(stop - start), nearest
        ].astype(np.float32)
    return ids, distances


def build_cluster_reference(
    train_latents: np.ndarray,
    centers: np.ndarray,
    *,
    min_support: int = IDEC_MIN_CLUSTER_SUPPORT,
    clip_max: float = IDEC_SCORE_CLIP,
) -> dict[str, object]:
    """Build Train-derived cluster-specific distance normalization.

    Per-cluster median and robust MAD scale are used where Train support is
    sufficient. Clusters with support below ``min_support`` use the global
    Train-derived median/scale instead; simply belonging to a small cluster
    never makes a window anomalous by itself.
    """
    if min_support < 1:
        raise ValueError("min_support must be positive.")
    ids, distances = _nearest_center(train_latents, centers)
    center_values = np.asarray(centers, dtype=np.float32)
    k = len(center_values)
    counts = np.bincount(ids, minlength=k).astype(np.int64)
    global_median = float(np.median(distances))
    global_mad = float(np.median(np.abs(distances - global_median)))
    global_scale = 1.4826 * global_mad
    if not math.isfinite(global_scale) or global_scale <= 1e-9:
        global_scale = float(np.std(distances))
    if not math.isfinite(global_scale) or global_scale <= 1e-9:
        global_scale = 1.0
    medians: list[float] = []
    scales: list[float] = []
    fallback: list[bool] = []
    for cluster in range(k):
        mask = ids == cluster
        if int(counts[cluster]) >= int(min_support):
            cluster_distances = distances[mask]
            median = float(np.median(cluster_distances))
            mad = float(
                np.median(np.abs(cluster_distances - median))
            )
            scale = 1.4826 * mad
            if not math.isfinite(scale) or scale <= 1e-9:
                scale = global_scale
            medians.append(median)
            scales.append(scale)
            fallback.append(False)
        else:
            medians.append(global_median)
            scales.append(global_scale)
            fallback.append(True)
    if not math.isfinite(global_median):
        raise FloatingPointError("Global cluster distance median is not finite.")
    return {
        "min_support": int(min_support),
        "cluster_support": [int(value) for value in counts],
        "cluster_medians": medians,
        "cluster_scales": scales,
        "cluster_global_fallback": fallback,
        "global_median": global_median,
        "global_scale": float(global_scale),
        "clip_min": -10.0,
        "clip_max": float(clip_max),
    }


def score_clusters_from_latents(
    latents: np.ndarray,
    centers: np.ndarray,
    reference: dict[str, object],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (cluster_id, squared_distance, cluster_anomaly_score) per window."""
    ids, distances = _nearest_center(latents, centers)
    medians = np.asarray(reference["cluster_medians"], dtype=np.float64)
    scales = np.asarray(reference["cluster_scales"], dtype=np.float64)
    num_clusters = len(np.asarray(centers))
    if len(medians) != num_clusters or len(scales) != num_clusters:
        raise ValueError("Cluster reference does not match center count.")
    global_scale = float(reference["global_scale"])
    if not math.isfinite(global_scale) or global_scale <= 0:
        global_scale = 1.0
    med = medians[ids]
    scale = scales[ids]
    scale = np.where(np.isfinite(scale) & (scale > 0), scale, global_scale)
    normalized = (distances.astype(np.float64) - med) / scale
    if not np.isfinite(normalized).all():
        raise FloatingPointError(
            "Cluster anomaly scores contain NaN or infinity."
        )
    clip_min = float(reference.get("clip_min", -10.0))
    clip_max = float(reference.get("clip_max", IDEC_SCORE_CLIP))
    normalized = np.clip(normalized, clip_min, clip_max)
    return (
        ids.astype(np.int32),
        distances.astype(np.float32),
        normalized.astype(np.float32),
    )


def _compute_target_and_health(
    latents: np.ndarray,
    clustering: StudentTClustering,
    device: torch.device,
    *,
    context: str,
) -> tuple[torch.Tensor, dict[str, object]]:
    values = torch.from_numpy(
        np.ascontiguousarray(np.asarray(latents, dtype=np.float32))
    ).to(device)
    with torch.no_grad():
        q = clustering.soft_assign(values)
        if not torch.isfinite(q).all():
            raise FloatingPointError(f"{context}: non-finite soft assignments.")
        p = clustering.sharpened_target(q)
        if not torch.isfinite(p).all():
            raise FloatingPointError(f"{context}: non-finite target distribution.")
        hard = q.argmax(dim=1).detach().cpu().numpy().astype(np.int64)
        k = clustering.n_clusters
        if k > 1:
            q_clamped = q.clamp_min(1e-12)
            entropy = float(
                (-(q_clamped * torch.log(q_clamped)).sum(dim=1))
                .mean()
                .item()
                / math.log(k)
            )
        else:
            entropy = 0.0
        health = validate_cluster_health(
            hard,
            k,
            context=context,
        )
        health["assignment_entropy"] = max(0.0, min(1.0, entropy))
    return p.detach(), health


def _evaluate_idec_validation(
    model: BiLSTMAutoencoder,
    clustering: StudentTClustering,
    loader: DataLoader,
    *,
    criterion: nn.Module,
    device: torch.device,
    gamma: float,
) -> tuple[float, float, float, dict[str, object]]:
    model.eval()
    total_reconstruction = 0.0
    total_sequences = 0
    latent_chunks: list[torch.Tensor] = []
    with torch.no_grad():
        for item in loader:
            batch = _extract_batch(item).to(
                device,
                non_blocking=device.type == "cuda",
            )
            latent = model.encode(batch)
            reconstruction = model.decode(latent, batch.size(1))
            if reconstruction.shape != batch.shape:
                raise RuntimeError(
                    "Validation reconstruction shape mismatch."
                )
            loss = criterion(reconstruction, batch)
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    "Non-finite validation reconstruction loss."
                )
            count = int(batch.shape[0])
            total_reconstruction += float(loss.item()) * count
            total_sequences += count
            latent_chunks.append(latent.detach().cpu())
        if total_sequences == 0:
            raise ValueError("Validation dataset produced no batches.")
        latents = torch.cat(latent_chunks, dim=0).to(device)
        q = clustering.soft_assign(latents)
        if not torch.isfinite(q).all():
            raise FloatingPointError(
                "Validation soft assignments are not finite."
            )
        p = clustering.sharpened_target(q)
        cluster_loss = float(clustering.kl_divergence(p, q).item())
        if not math.isfinite(cluster_loss):
            raise FloatingPointError("Validation clustering loss is not finite.")
        reconstruction_loss = total_reconstruction / total_sequences
        objective = reconstruction_loss + gamma * cluster_loss
        if not math.isfinite(objective):
            raise FloatingPointError(
                "Validation IDEC objective is not finite."
            )
        q_clamped = q.clamp_min(1e-12)
        entropy = float(
            (-(q_clamped * torch.log(q_clamped)).sum(dim=1)).mean().item()
            / math.log(clustering.n_clusters)
        )
        validation_health = validate_cluster_health(
            q.argmax(dim=1).detach().cpu().numpy().astype(np.int64),
            clustering.n_clusters,
            context="IDEC Validation assignments",
        )
    return objective, reconstruction_loss, cluster_loss, {
        "validation_assignment_entropy": max(0.0, min(1.0, entropy)),
        "validation_cluster_counts": validation_health["cluster_counts"],
        "validation_active_clusters": validation_health["active_clusters"],
        "validation_dead_clusters": validation_health["dead_clusters"],
        "validation_max_cluster_share": validation_health["max_cluster_share"],
    }


def fit_idec(
    model: BiLSTMAutoencoder,
    train_sequences: Dataset[torch.Tensor] | np.ndarray,
    validation_sequences: Dataset[torch.Tensor] | np.ndarray,
    *,
    n_clusters: int | None = None,
    cluster_candidates: tuple[int, ...] | list[int] = IDEC_CLUSTER_CANDIDATES,
    epochs: int = IDEC_DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    learning_rate: float = IDEC_DEFAULT_LEARNING_RATE,
    weight_decay: float = IDEC_DEFAULT_WEIGHT_DECAY,
    gamma: float = IDEC_DEFAULT_GAMMA,
    alpha: float = IDEC_DEFAULT_ALPHA,
    patience: int | None = IDEC_DEFAULT_PATIENCE,
    min_delta: float = DEFAULT_MIN_DELTA,
    grad_clip_norm: float | None = DEFAULT_GRAD_CLIP_NORM,
    device: str | torch.device = "cpu",
    seed: int = DEFAULT_SEED,
    target_update_interval: int = IDEC_TARGET_UPDATE_INTERVAL,
    cluster_min_support: int = IDEC_MIN_CLUSTER_SUPPORT,
    silhouette_sample_size: int = IDEC_SILHOUETTE_SAMPLE_SIZE,
    verbose: bool = True,
) -> dict[str, object]:
    """Fine-tune a pretrained BiLSTM Autoencoder with the IDEC objective.

    Reconstruction plus ``gamma * KL(P || Q)`` is optimized on Train only.
    Validation supplies the unsupervised model-selection objective. No labels
    and no Test split are accessed.
    """
    if epochs < 1 or batch_size < 1:
        raise ValueError("epochs and batch_size must be positive.")
    if learning_rate <= 0 or weight_decay < 0 or gamma < 0:
        raise ValueError("Invalid learning rate, weight decay, or gamma.")
    if alpha <= 0 or not math.isfinite(alpha):
        raise ValueError("alpha must be a positive finite number.")
    if patience is not None and patience < 1:
        raise ValueError("patience must be positive or None.")
    if min_delta < 0:
        raise ValueError("min_delta must not be negative.")
    if grad_clip_norm is not None and grad_clip_norm <= 0:
        raise ValueError("grad_clip_norm must be positive or None.")
    if target_update_interval < 1:
        raise ValueError("target_update_interval must be positive.")

    _seed_everything(seed)
    target_device = torch.device(device)
    model.to(target_device)
    latent_size = int(model.to_latent.out_features)
    train_base = _as_dataset(train_sequences)
    validation_base = _as_dataset(validation_sequences)
    if len(train_base) < 2 or len(validation_base) < 2:
        raise ValueError("Train and Validation need at least two sequences.")

    train_latents = extract_latents(
        model,
        train_base,
        batch_size=batch_size,
        device=target_device,
    )
    validation_latents = extract_latents(
        model,
        validation_base,
        batch_size=batch_size,
        device=target_device,
    )
    if len(train_latents) != len(train_base) or len(validation_latents) != len(validation_base):
        raise RuntimeError("Latent extraction returned an unexpected row count.")

    if n_clusters is None:
        selection = _select_cluster_count(
            train_latents,
            validation_latents,
            candidates=cluster_candidates,
            seed=seed,
            silhouette_sample_size=silhouette_sample_size,
            min_cluster_count=cluster_min_support,
        )
        num_clusters = int(selection["n_clusters"])
        initial_centers = np.asarray(selection["selected_centers"], dtype=np.float32)
        selection_info = {
            key: value
            for key, value in selection.items()
            if key != "selected_centers"
        }
    else:
        num_clusters = int(n_clusters)
        if num_clusters < 2 or num_clusters > len(train_base):
            raise ValueError("n_clusters is out of range.")
        kmeans = MiniBatchKMeans(
            n_clusters=num_clusters,
            batch_size=min(4096, len(train_latents)),
            n_init=3,
            max_iter=100,
            reassignment_ratio=0.01,
            max_no_improvement=10,
            random_state=seed,
        )
        kmeans.fit(train_latents)
        initial_centers = np.asarray(kmeans.cluster_centers_, dtype=np.float32)
        selection_info = {
            "n_clusters": num_clusters,
            "criterion": "user_specified_cluster_count",
            "candidates": [],
        }

    clustering = StudentTClustering(
        n_clusters=num_clusters,
        latent_size=latent_size,
        alpha=alpha,
    ).to(target_device)
    clustering.initialize_centers(initial_centers)
    parameters = list(model.parameters()) + list(clustering.parameters())
    optimizer = torch.optim.AdamW(
        parameters,
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    criterion = nn.MSELoss()
    validation_loader = _make_loader(
        validation_base,
        batch_size=batch_size,
        shuffle=False,
        device=target_device,
        seed=seed,
    )
    indexed_train = _IndexedSequenceDataset(train_base)

    initial_p, initial_health = _compute_target_and_health(
        train_latents,
        clustering,
        target_device,
        context="IDEC initial Train target",
    )
    del train_latents, validation_latents
    if target_device.type == "cuda":
        torch.cuda.empty_cache()

    history: dict[str, object] = {
        "train_reconstruction_loss": [],
        "train_cluster_loss": [],
        "train_total_loss": [],
        "validation_reconstruction_loss": [],
        "validation_cluster_loss": [],
        "validation_objective": [],
        "cluster_counts": [],
        "active_clusters": [],
        "dead_clusters": [],
        "max_cluster_share": [],
        "assignment_entropy": [],
        "validation_assignment_entropy": [],
        "validation_cluster_counts": [],
        "validation_active_clusters": [],
        "validation_dead_clusters": [],
        "validation_max_cluster_share": [],
        "mean_grad_norm": [],
        "max_grad_norm": [],
        "target_refreshed": [],
        "best_epoch": None,
        "best_validation_objective": None,
        "epochs_completed": 0,
    }
    best_state: dict[str, torch.Tensor] | None = None
    best_centers: torch.Tensor | None = None
    best_objective = float("inf")
    best_epoch: int | None = None
    best_reconstruction = None
    best_cluster = None
    epochs_without_improvement = 0
    current_target = initial_p
    current_health = initial_health

    for epoch in range(1, epochs + 1):
        target_refreshed = False
        if epoch > 1 and (epoch - 1) % target_update_interval == 0:
            fresh_latents = extract_latents(
                model,
                train_base,
                batch_size=batch_size,
                device=target_device,
            )
            current_target, current_health = _compute_target_and_health(
                fresh_latents,
                clustering,
                target_device,
                context=f"IDEC epoch {epoch} Train target",
            )
            del fresh_latents
            target_refreshed = True
            if target_device.type == "cuda":
                torch.cuda.empty_cache()
        if not torch.isfinite(clustering.centers).all():
            raise FloatingPointError(
                f"IDEC epoch {epoch}: cluster centers are not finite."
            )

        generator = torch.Generator()
        generator.manual_seed(seed + epoch)
        train_loader = DataLoader(
            indexed_train,
            batch_size=batch_size,
            shuffle=True,
            drop_last=False,
            num_workers=0,
            pin_memory=target_device.type == "cuda",
            generator=generator,
        )
        model.train()
        clustering.train()
        totals = {"recon": 0.0, "cluster": 0.0, "total": 0.0}
        seen_sequences = 0
        grad_norms: list[float] = []

        for item in train_loader:
            indices = torch.as_tensor(
                item[0], dtype=torch.long, device=target_device
            )
            batch = _extract_batch(item[1]).to(
                target_device,
                non_blocking=target_device.type == "cuda",
            )
            optimizer.zero_grad(set_to_none=True)
            latent = model.encode(batch)
            reconstruction = model.decode(latent, batch.size(1))
            if reconstruction.shape != batch.shape:
                raise RuntimeError(
                    "IDEC reconstruction shape does not match input shape."
                )
            reconstruction_loss = criterion(reconstruction, batch)
            q = clustering.soft_assign(latent)
            target = current_target[indices]
            cluster_loss = clustering.kl_divergence(target, q)
            total_loss = reconstruction_loss + gamma * cluster_loss
            if not (
                torch.isfinite(reconstruction_loss)
                and torch.isfinite(cluster_loss)
                and torch.isfinite(total_loss)
                and torch.isfinite(q).all()
                and torch.isfinite(latent).all()
            ):
                raise FloatingPointError(
                    f"Non-finite IDEC loss/assignment at epoch {epoch}."
                )
            total_loss.backward()
            if grad_clip_norm is not None:
                grad_norm_tensor = nn.utils.clip_grad_norm_(
                    parameters,
                    max_norm=grad_clip_norm,
                )
                if not torch.isfinite(grad_norm_tensor):
                    raise FloatingPointError(
                        f"Non-finite gradient norm at epoch {epoch}."
                    )
                grad_norms.append(float(grad_norm_tensor.detach().item()))
            optimizer.step()

            count = int(batch.shape[0])
            totals["recon"] += float(reconstruction_loss.detach().item()) * count
            totals["cluster"] += float(cluster_loss.detach().item()) * count
            totals["total"] += float(total_loss.detach().item()) * count
            seen_sequences += count

        if seen_sequences != len(train_base):
            raise RuntimeError(
                f"IDEC epoch {epoch} saw {seen_sequences} of "
                f"{len(train_base)} Train windows."
            )
        if not torch.isfinite(clustering.centers).all():
            raise FloatingPointError(
                f"IDEC epoch {epoch}: cluster centers became non-finite."
            )

        train_recon = totals["recon"] / seen_sequences
        train_cluster = totals["cluster"] / seen_sequences
        train_total = totals["total"] / seen_sequences
        objective, validation_recon, validation_cluster, validation_extra = (
            _evaluate_idec_validation(
                model,
                clustering,
                validation_loader,
                criterion=criterion,
                device=target_device,
                gamma=gamma,
            )
        )

        history["train_reconstruction_loss"].append(train_recon)  # type: ignore[union-attr]
        history["train_cluster_loss"].append(train_cluster)  # type: ignore[union-attr]
        history["train_total_loss"].append(train_total)  # type: ignore[union-attr]
        history["validation_reconstruction_loss"].append(validation_recon)  # type: ignore[union-attr]
        history["validation_cluster_loss"].append(validation_cluster)  # type: ignore[union-attr]
        history["validation_objective"].append(objective)  # type: ignore[union-attr]
        history["cluster_counts"].append(current_health["cluster_counts"])  # type: ignore[union-attr]
        history["active_clusters"].append(current_health["active_clusters"])  # type: ignore[union-attr]
        history["dead_clusters"].append(current_health["dead_clusters"])  # type: ignore[union-attr]
        history["max_cluster_share"].append(current_health["max_cluster_share"])  # type: ignore[union-attr]
        history["assignment_entropy"].append(current_health["assignment_entropy"])  # type: ignore[union-attr]
        history["validation_assignment_entropy"].append(validation_extra["validation_assignment_entropy"])  # type: ignore[union-attr]
        history["validation_cluster_counts"].append(validation_extra["validation_cluster_counts"])  # type: ignore[union-attr]
        history["validation_active_clusters"].append(validation_extra["validation_active_clusters"])  # type: ignore[union-attr]
        history["validation_dead_clusters"].append(validation_extra["validation_dead_clusters"])  # type: ignore[union-attr]
        history["validation_max_cluster_share"].append(validation_extra["validation_max_cluster_share"])  # type: ignore[union-attr]
        history["mean_grad_norm"].append(float(np.mean(grad_norms)) if grad_norms else 0.0)  # type: ignore[union-attr]
        history["max_grad_norm"].append(float(np.max(grad_norms)) if grad_norms else 0.0)  # type: ignore[union-attr]
        history["target_refreshed"].append(target_refreshed)  # type: ignore[union-attr]
        history["epochs_completed"] = epoch

        improved = objective < best_objective - min_delta
        if improved:
            best_objective = objective
            best_epoch = epoch
            best_reconstruction = validation_recon
            best_cluster = validation_cluster
            epochs_without_improvement = 0
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            best_centers = clustering.centers.detach().cpu().clone()
        else:
            epochs_without_improvement += 1

        if verbose:
            print(
                f"Epoch {epoch:02d}/{epochs} | "
                f"train_recon={train_recon:.6f} | "
                f"train_kl={train_cluster:.6f} | "
                f"validation_objective={objective:.6f} | "
                f"val_recon={validation_recon:.6f} | "
                f"val_kl={validation_cluster:.6f} | "
                f"active={current_health['active_clusters']}/{num_clusters} | "
                f"entropy={current_health['assignment_entropy']:.4f}"
            )
        if patience is not None and epochs_without_improvement >= patience:
            if verbose:
                print(
                    f"Early stopping: validation IDEC objective did not "
                    f"improve for {patience} consecutive epochs."
                )
            break

    if best_state is None or best_epoch is None or best_centers is None:
        raise RuntimeError(
            "IDEC training finished without a valid best Validation checkpoint."
        )
    model.load_state_dict(best_state)
    with torch.no_grad():
        clustering.centers.copy_(best_centers.to(clustering.centers.device))
    model.to(target_device)
    history["best_epoch"] = best_epoch
    history["best_validation_objective"] = best_objective
    history["best_validation_reconstruction_loss"] = best_reconstruction
    history["best_validation_cluster_loss"] = best_cluster

    best_train_latents = extract_latents(
        model,
        train_base,
        batch_size=batch_size,
        device=target_device,
    )
    final_centers = np.asarray(
        clustering.centers.detach().cpu().numpy(), dtype=np.float32
    )
    cluster_reference = build_cluster_reference(
        best_train_latents,
        final_centers,
        min_support=cluster_min_support,
    )
    del best_train_latents
    if target_device.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "clustering": clustering,
        "cluster_centers": final_centers,
        "cluster_reference": cluster_reference,
        "cluster_selection": selection_info,
        "n_clusters": num_clusters,
        "alpha": float(alpha),
        "gamma": float(gamma),
        "latent_size": latent_size,
        "history": history,
        "best_epoch": int(best_epoch),
        "best_validation_objective": float(best_objective),
        "best_validation_reconstruction_loss": float(best_reconstruction),
        "best_validation_cluster_loss": float(best_cluster),
        "epochs_requested": int(epochs),
        "epochs_completed": int(history["epochs_completed"]),
    }


def compute_feature_order_hash(feature_order: list[str]) -> str:
    payload = "\n".join(str(name) for name in feature_order).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def load_sequence_feature_order() -> tuple[list[str] | None, str | None]:
    if not SEQUENCE_REPORT_PATH.is_file():
        return None, None
    with SEQUENCE_REPORT_PATH.open("r", encoding="utf-8") as file:
        report = json.load(file)
    columns = report.get("feature_columns")
    if isinstance(columns, list) and columns and all(
        isinstance(column, str) for column in columns
    ):
        return list(columns), compute_feature_order_hash(columns)
    return None, None


def _software_versions() -> dict[str, str]:
    versions = {"python": platform.python_version()}
    for name in ("torch", "numpy", "pandas", "scikit-learn"):
        try:
            versions[name] = importlib_metadata.version(name)
        except importlib_metadata.PackageNotFoundError:
            versions[name] = "unknown"
    return versions


def _save_idec_checkpoint(
    model: BiLSTMAutoencoder,
    clustering: StudentTClustering,
    checkpoint_path: Path,
    *,
    model_config: dict[str, int | float],
    cluster_reference: dict[str, object],
    cluster_selection: dict[str, object],
    training_config: dict[str, object],
    best_epoch: int,
    best_validation_objective: float,
    best_validation_reconstruction_loss: float,
    best_validation_cluster_loss: float,
    feature_count: int,
    sequence_length: int,
    feature_order: list[str] | None,
    feature_order_hash: str | None,
    history: dict[str, object],
    seed: int,
) -> None:
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = checkpoint_path.with_name(
        checkpoint_path.name + ".partial"
    )
    if temporary_path.exists():
        raise FileExistsError(
            f"Partial IDEC checkpoint already exists: {temporary_path}"
        )
    state = {
        key: value.detach().cpu().clone()
        for key, value in model.state_dict().items()
    }
    payload: dict[str, object] = {
        "checkpoint_type": "bilstm_idec",
        "model_state_dict": state,
        "model_config": dict(model_config),
        "cluster_centers": clustering.centers.detach().cpu().clone(),
        "cluster_count": int(clustering.n_clusters),
        "cluster_alpha": float(clustering.alpha),
        "clustering_loss_weight": float(training_config["gamma"]),
        "cluster_selection": cluster_selection,
        "cluster_score_reference": cluster_reference,
        "training_config": training_config,
        "best_epoch": int(best_epoch),
        "best_validation_objective": float(best_validation_objective),
        "best_validation_reconstruction_loss": float(
            best_validation_reconstruction_loss
        ),
        "best_validation_cluster_loss": float(best_validation_cluster_loss),
        "seed": int(seed),
        "feature_count": int(feature_count),
        "sequence_length": int(sequence_length),
        "feature_order": feature_order,
        "feature_order_hash": feature_order_hash,
        "software_versions": _software_versions(),
        "history": history,
        "labels_used": False,
        "test_split_loaded_or_used": False,
    }
    try:
        torch.save(payload, temporary_path)
        temporary_path.replace(checkpoint_path)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise


def run_idec_training_pipeline(
    *,
    epochs: int = IDEC_DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    learning_rate: float = IDEC_DEFAULT_LEARNING_RATE,
    gamma: float = IDEC_DEFAULT_GAMMA,
    alpha: float = IDEC_DEFAULT_ALPHA,
    patience: int | None = IDEC_DEFAULT_PATIENCE,
    seed: int = DEFAULT_SEED,
    n_clusters: int | None = None,
    cluster_candidates: tuple[int, ...] | list[int] = IDEC_CLUSTER_CANDIDATES,
    base_checkpoint_path: Path = CHECKPOINT_PATH,
    checkpoint_path: Path = IDEC_CHECKPOINT_PATH,
    history_path: Path = IDEC_HISTORY_PATH,
    overwrite: bool = False,
) -> dict[str, object]:
    """Initialize IDEC from the best BiLSTM checkpoint and fine-tune on Train.

    The Test split and all attack labels are never loaded here.
    """
    if not base_checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Baseline BiLSTM checkpoint not found: {base_checkpoint_path}"
        )
    if not overwrite and (checkpoint_path.exists() or history_path.exists()):
        raise FileExistsError(
            "IDEC training outputs already exist. Refusing to overwrite:\n"
            f" - {checkpoint_path}\n - {history_path}"
        )
    _seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_dataset, validation_dataset = _load_project_datasets()
    feature_order, feature_order_hash = load_sequence_feature_order()
    if feature_order is not None and len(feature_order) != train_dataset.n_features:
        raise ValueError(
            "Sequence report feature order length does not match dataset."
        )

    base_checkpoint = torch.load(
        base_checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )
    if not isinstance(base_checkpoint, dict):
        raise ValueError("Baseline checkpoint must contain a dictionary.")
    model_config = base_checkpoint.get("model_config")
    if not isinstance(model_config, dict):
        raise ValueError("Baseline checkpoint model_config is missing.")
    if int(model_config.get("n_features", -1)) != train_dataset.n_features:
        raise ValueError("Baseline checkpoint feature count does not match data.")
    model = BiLSTMAutoencoder(**model_config)
    model.load_state_dict(base_checkpoint["model_state_dict"], strict=True)
    model.to(device)

    print("=" * 68)
    print("UNSUPERVISED BILSTM AUTOENCODER + IDEC TRAINING")
    print("=" * 68)
    print(f"Device: {device}")
    print(f"Base BiLSTM checkpoint: {base_checkpoint_path}")
    print(f"Train windows: {len(train_dataset):,}")
    print(f"Validation windows: {len(validation_dataset):,}")
    print(f"Sequence length: {train_dataset.sequence_length}")
    print(f"Model features: {train_dataset.n_features}")
    print(f"Latent size: {int(model.to_latent.out_features)}")
    print(
        "Cluster count: "
        + ("label-free Validation silhouette selection"
           if n_clusters is None else f"fixed K={int(n_clusters)}")
    )
    print("Labels used: no")
    print("Test split loaded: no")

    result = fit_idec(
        model,
        train_dataset,
        validation_dataset,
        n_clusters=n_clusters,
        cluster_candidates=cluster_candidates,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        weight_decay=IDEC_DEFAULT_WEIGHT_DECAY,
        gamma=gamma,
        alpha=alpha,
        patience=patience,
        min_delta=DEFAULT_MIN_DELTA,
        grad_clip_norm=DEFAULT_GRAD_CLIP_NORM,
        device=device,
        seed=seed,
        verbose=True,
    )
    clustering = result["clustering"]
    assert isinstance(clustering, StudentTClustering)
    history = result["history"]
    assert isinstance(history, dict)
    training_config: dict[str, object] = {
        "epochs_requested": int(epochs),
        "epochs_completed": int(result["epochs_completed"]),
        "batch_size": int(batch_size),
        "learning_rate": float(learning_rate),
        "weight_decay": float(IDEC_DEFAULT_WEIGHT_DECAY),
        "gamma": float(gamma),
        "alpha": float(alpha),
        "early_stopping_patience": patience,
        "min_delta": float(DEFAULT_MIN_DELTA),
        "gradient_clip_norm": float(DEFAULT_GRAD_CLIP_NORM),
        "seed": int(seed),
        "target_update_interval": int(IDEC_TARGET_UPDATE_INTERVAL),
        "n_clusters": int(result["n_clusters"]),
    }
    cluster_reference = result["cluster_reference"]
    cluster_selection = result["cluster_selection"]
    assert isinstance(cluster_reference, dict)
    assert isinstance(cluster_selection, dict)
    _save_idec_checkpoint(
        model,
        clustering,
        checkpoint_path,
        model_config=model_config,
        cluster_reference=cluster_reference,
        cluster_selection=cluster_selection,
        training_config=training_config,
        best_epoch=int(result["best_epoch"]),
        best_validation_objective=float(result["best_validation_objective"]),
        best_validation_reconstruction_loss=float(
            result["best_validation_reconstruction_loss"]
        ),
        best_validation_cluster_loss=float(
            result["best_validation_cluster_loss"]
        ),
        feature_count=train_dataset.n_features,
        sequence_length=train_dataset.sequence_length,
        feature_order=feature_order,
        feature_order_hash=feature_order_hash,
        history=history,
        seed=seed,
    )

    report: dict[str, object] = {
        "project": "InsiderThreatDetection",
        "dataset": "CERT r5.2",
        "model": "BiLSTM Autoencoder + IDEC",
        "training_method": (
            "Unsupervised reconstruction + Student-t KL clustering (IDEC)"
        ),
        "labels_used": False,
        "test_split_loaded_or_used": False,
        "device": str(device),
        "base_checkpoint": str(base_checkpoint_path),
        "model_config": model_config,
        "clustering_config": {
            "n_clusters": int(result["n_clusters"]),
            "alpha": float(alpha),
            "gamma": float(gamma),
            "target_update_interval": int(IDEC_TARGET_UPDATE_INTERVAL),
            "cluster_selection": cluster_selection,
            "cluster_score_reference": cluster_reference,
        },
        "training_config": training_config,
        "train_windows": len(train_dataset),
        "validation_windows": len(validation_dataset),
        "sequence_length": train_dataset.sequence_length,
        "feature_count": train_dataset.n_features,
        "feature_order": feature_order,
        "feature_order_hash": feature_order_hash,
        "best_epoch": int(result["best_epoch"]),
        "best_validation_objective": float(
            result["best_validation_objective"]
        ),
        "best_validation_reconstruction_loss": float(
            result["best_validation_reconstruction_loss"]
        ),
        "best_validation_cluster_loss": float(
            result["best_validation_cluster_loss"]
        ),
        "history": history,
        "software_versions": _software_versions(),
        "checkpoint": str(checkpoint_path),
    }
    history_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_history = history_path.with_name(history_path.name + ".partial")
    if temporary_history.exists():
        temporary_history.unlink()
    try:
        with temporary_history.open("w", encoding="utf-8") as file:
            json.dump(report, file, indent=4, ensure_ascii=False)
        temporary_history.replace(history_path)
    except Exception:
        temporary_history.unlink(missing_ok=True)
        raise

    print("\n" + "=" * 68)
    print("IDEC TRAINING COMPLETED")
    print("=" * 68)
    print(f"Selected clusters K: {result['n_clusters']}")
    print(f"Best epoch: {result['best_epoch']}")
    print(
        "Best validation objective: "
        f"{float(result['best_validation_objective']):.6f}"
    )
    print(
        "Best validation reconstruction loss: "
        f"{float(result['best_validation_reconstruction_loss']):.6f}"
    )
    print(
        "Best validation clustering loss: "
        f"{float(result['best_validation_cluster_loss']):.6f}"
    )
    print(f"IDEC checkpoint: {checkpoint_path}")
    print(f"IDEC training report: {history_path}")
    print("Test split was not loaded or used.")
    return report


def run_idec_smoke_test(
    *,
    batch_size: int = 64,
    seed: int = DEFAULT_SEED,
    n_clusters: int = 4,
    epochs: int = 1,
) -> dict[str, object]:
    """Small real-data IDEC smoke test; never loads the Test split or labels."""
    _seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_dataset, validation_dataset = _load_project_datasets()
    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(
            f"Baseline BiLSTM checkpoint not found: {CHECKPOINT_PATH}"
        )
    rng = random.Random(seed)
    train_size = min(2048, len(train_dataset))
    validation_size = min(1024, len(validation_dataset))
    train_indices = sorted(rng.sample(range(len(train_dataset)), train_size))
    validation_indices = sorted(
        rng.sample(range(len(validation_dataset)), validation_size)
    )
    train_subset = Subset(train_dataset, train_indices)
    validation_subset = Subset(validation_dataset, validation_indices)

    base_checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=False,
    )
    model = BiLSTMAutoencoder(**base_checkpoint["model_config"])
    model.load_state_dict(base_checkpoint["model_state_dict"], strict=True)
    model.to(device)

    result = fit_idec(
        model,
        train_subset,
        validation_subset,
        n_clusters=n_clusters,
        epochs=epochs,
        batch_size=batch_size,
        device=device,
        seed=seed,
        verbose=True,
    )
    objective = float(result["best_validation_objective"])
    if not math.isfinite(objective):
        raise FloatingPointError("IDEC smoke-test objective is not finite.")
    summary: dict[str, object] = {
        "device": str(device),
        "train_subset_windows": train_size,
        "validation_subset_windows": validation_size,
        "sequence_length": train_dataset.sequence_length,
        "feature_count": train_dataset.n_features,
        "n_clusters": int(result["n_clusters"]),
        "epochs": int(epochs),
        "best_validation_objective": objective,
        "cluster_reference_global_scale": float(
            result["cluster_reference"]["global_scale"]
        ),
        "test_split_loaded": False,
        "labels_loaded": False,
    }
    print("=" * 68)
    print("IDEC REAL-DATA SMOKE TEST")
    print("=" * 68)
    for key, value in summary.items():
        print(f"{key}: {value}")
    print("IDEC SMOKE TEST: PASSED")
    return summary


# ============================================================
# Reproducibility and project pipeline
# ============================================================

def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _load_project_datasets() -> tuple[
    IndexedNpySequenceDataset,
    IndexedNpySequenceDataset,
]:
    train_dataset = IndexedNpySequenceDataset(
        TRAIN_FEATURES_PATH,
        TRAIN_INDICES_PATH,
    )
    validation_dataset = IndexedNpySequenceDataset(
        VALIDATION_FEATURES_PATH,
        VALIDATION_INDICES_PATH,
    )

    if train_dataset.n_features != validation_dataset.n_features:
        raise ValueError(
            "Train and Validation feature counts do not match."
        )
    if train_dataset.sequence_length != validation_dataset.sequence_length:
        raise ValueError(
            "Train and Validation sequence lengths do not match."
        )

    if train_dataset.n_features != EXPECTED_FEATURE_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_FEATURE_COUNT} model features, "
            f"found {train_dataset.n_features}."
        )
    if train_dataset.sequence_length != SEQUENCE_LENGTH:
        raise ValueError(
            f"Expected sequence length {SEQUENCE_LENGTH}, "
            f"found {train_dataset.sequence_length}."
        )

    return train_dataset, validation_dataset


def run_data_smoke_test(
    *,
    batch_size: int = 16,
    seed: int = DEFAULT_SEED,
) -> dict[str, int | float | str]:
    """Test one train and validation batch plus one optimizer step.

    This does not train a project model or touch the Test split.
    """

    _seed_everything(seed)
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    train_dataset, validation_dataset = _load_project_datasets()

    train_loader = _make_loader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        device=device,
        seed=seed,
    )
    validation_loader = _make_loader(
        validation_dataset,
        batch_size=batch_size,
        shuffle=False,
        device=device,
        seed=seed,
    )

    train_batch = _extract_batch(next(iter(train_loader))).to(device)
    validation_batch = _extract_batch(
        next(iter(validation_loader))
    ).to(device)

    model_config: dict[str, int | float] = {
        "n_features": train_dataset.n_features,
        "hidden_size": HIDDEN_SIZE,
        "latent_size": LATENT_SIZE,
        "num_layers": NUM_LAYERS,
        "dropout": DROPOUT,
    }

    model = BiLSTMAutoencoder(**model_config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=DEFAULT_LEARNING_RATE,
        weight_decay=DEFAULT_WEIGHT_DECAY,
    )
    criterion = nn.MSELoss()

    model.train()
    optimizer.zero_grad(set_to_none=True)
    train_reconstruction = model(train_batch)

    if train_reconstruction.shape != train_batch.shape:
        raise RuntimeError(
            "Train smoke-test output shape does not match input shape."
        )

    train_loss = criterion(train_reconstruction, train_batch)
    if not torch.isfinite(train_loss):
        raise FloatingPointError("Train smoke-test loss is not finite.")
    train_loss.backward()
    nn.utils.clip_grad_norm_(
        model.parameters(),
        max_norm=DEFAULT_GRAD_CLIP_NORM,
    )
    optimizer.step()

    model.eval()
    with torch.no_grad():
        validation_reconstruction = model(validation_batch)
        if validation_reconstruction.shape != validation_batch.shape:
            raise RuntimeError(
                "Validation smoke-test output shape does not match input shape."
            )
        validation_loss = criterion(
            validation_reconstruction,
            validation_batch,
        )

    if not torch.isfinite(validation_loss):
        raise FloatingPointError(
            "Validation smoke-test loss is not finite."
        )

    result: dict[str, int | float | str] = {
        "device": str(device),
        "train_windows": len(train_dataset),
        "validation_windows": len(validation_dataset),
        "sequence_length": train_dataset.sequence_length,
        "feature_count": train_dataset.n_features,
        "batch_size": batch_size,
        "train_batch_shape": list(train_batch.shape).__str__(),
        "validation_batch_shape": list(validation_batch.shape).__str__(),
        "train_batch_loss": float(train_loss.detach().cpu().item()),
        "validation_batch_loss": float(validation_loss.detach().cpu().item()),
        "optimizer_step_completed": "yes",
        "test_split_loaded": "no",
    }

    print("=" * 65)
    print("BILSTM AUTOENCODER DATA SMOKE TEST")
    print("=" * 65)
    for key, value in result.items():
        print(f"{key}: {value}")
    print("SMOKE TEST: PASSED")

    return result


def run_training_pipeline(
    *,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    patience: int = DEFAULT_PATIENCE,
    seed: int = DEFAULT_SEED,
) -> dict[str, object]:
    """Train the baseline model on Train and select epoch on Validation.

    The Test split and attack labels are deliberately not loaded here.
    """

    if CHECKPOINT_PATH.exists() or HISTORY_PATH.exists():
        raise FileExistsError(
            "Training outputs already exist. Refusing to overwrite:\n"
            f" - {CHECKPOINT_PATH}\n - {HISTORY_PATH}"
        )

    _seed_everything(seed)
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    train_dataset, validation_dataset = _load_project_datasets()

    model_config: dict[str, int | float] = {
        "n_features": train_dataset.n_features,
        "hidden_size": HIDDEN_SIZE,
        "latent_size": LATENT_SIZE,
        "num_layers": NUM_LAYERS,
        "dropout": DROPOUT,
    }
    model = BiLSTMAutoencoder(**model_config)

    print("=" * 65)
    print("UNSUPERVISED BILSTM AUTOENCODER TRAINING")
    print("=" * 65)
    print(f"Device: {device}")
    print(f"Train windows: {len(train_dataset):,}")
    print(f"Validation windows: {len(validation_dataset):,}")
    print(f"Sequence length: {train_dataset.sequence_length}")
    print(f"Model features: {train_dataset.n_features}")
    print("Labels used: no")
    print("Test split loaded: no")

    history = train_autoencoder_with_validation(
        model,
        train_dataset,
        validation_dataset,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        weight_decay=DEFAULT_WEIGHT_DECAY,
        patience=patience,
        min_delta=DEFAULT_MIN_DELTA,
        device=device,
        checkpoint_path=CHECKPOINT_PATH,
        model_config=model_config,
        seed=seed,
    )

    TRAINING_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    report: dict[str, object] = {
        "project": "InsiderThreatDetection",
        "dataset": "CERT r5.2",
        "model": "BiLSTM Autoencoder",
        "training_method": "Unsupervised reconstruction",
        "labels_used": False,
        "test_split_loaded_or_used": False,
        "device": str(device),
        "model_config": model_config,
        "training_config": {
            "epochs_requested": epochs,
            "epochs_completed": history["epochs_completed"],
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "weight_decay": DEFAULT_WEIGHT_DECAY,
            "early_stopping_patience": patience,
            "min_delta": DEFAULT_MIN_DELTA,
            "gradient_clip_norm": DEFAULT_GRAD_CLIP_NORM,
            "seed": seed,
        },
        "train_windows": len(train_dataset),
        "validation_windows": len(validation_dataset),
        "best_epoch": history["best_epoch"],
        "best_validation_loss": history["best_validation_loss"],
        "history": history,
        "checkpoint": str(CHECKPOINT_PATH),
    }

    history_partial = HISTORY_PATH.with_name(
        HISTORY_PATH.name + ".partial"
    )
    try:
        with history_partial.open("w", encoding="utf-8") as file:
            json.dump(report, file, indent=4, ensure_ascii=False)
        history_partial.replace(HISTORY_PATH)
    except Exception:
        history_partial.unlink(missing_ok=True)
        raise

    print("\n" + "=" * 65)
    print("TRAINING COMPLETED")
    print("=" * 65)
    print(f"Best epoch: {history['best_epoch']}")
    print(
        "Best validation loss: "
        f"{float(history['best_validation_loss']):.6f}"
    )
    print(f"Checkpoint: {CHECKPOINT_PATH}")
    print(f"Training report: {HISTORY_PATH}")
    print("Test split was not loaded or used.")

    return report


# ============================================================
# Entry point
# ============================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Train or smoke-test the unsupervised BiLSTM Autoencoder and "
            "IDEC clustering using memory-mapped sequence windows."
        )
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--train",
        action="store_true",
        help="Run full baseline reconstruction training (not a smoke test).",
    )
    mode_group.add_argument(
        "--smoke-test",
        action="store_true",
        help="Test baseline data loading and one optimizer step only.",
    )
    mode_group.add_argument(
        "--idec",
        action="store_true",
        help=(
            "Fine-tune the existing best BiLSTM checkpoint with IDEC "
            "clustering (Train fit, label-free Validation selection)."
        ),
    )
    mode_group.add_argument(
        "--idec-smoke-test",
        action="store_true",
        help="Run a small real-data IDEC smoke test without Test or labels.",
    )
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=None,
    )
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--n-clusters",
        type=int,
        default=None,
        help="Optional fixed K; default uses label-free Validation selection.",
    )
    parser.add_argument(
        "--cluster-candidates",
        type=int,
        nargs="+",
        default=list(IDEC_CLUSTER_CANDIDATES),
    )
    parser.add_argument("--gamma", type=float, default=IDEC_DEFAULT_GAMMA)
    parser.add_argument("--alpha", type=float, default=IDEC_DEFAULT_ALPHA)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow replacing existing separate IDEC outputs.",
    )
    parser.add_argument(
        "--base-checkpoint",
        type=Path,
        default=CHECKPOINT_PATH,
    )
    parser.add_argument(
        "--idec-checkpoint",
        type=Path,
        default=IDEC_CHECKPOINT_PATH,
    )
    parser.add_argument(
        "--idec-history",
        type=Path,
        default=IDEC_HISTORY_PATH,
    )
    args = parser.parse_args()

    if args.idec:
        run_idec_training_pipeline(
            epochs=IDEC_DEFAULT_EPOCHS if args.epochs is None else args.epochs,
            batch_size=args.batch_size,
            learning_rate=(
                IDEC_DEFAULT_LEARNING_RATE
                if args.learning_rate is None
                else args.learning_rate
            ),
            gamma=args.gamma,
            alpha=args.alpha,
            patience=IDEC_DEFAULT_PATIENCE if args.patience is None else args.patience,
            seed=args.seed,
            n_clusters=args.n_clusters,
            cluster_candidates=tuple(args.cluster_candidates),
            base_checkpoint_path=args.base_checkpoint,
            checkpoint_path=args.idec_checkpoint,
            history_path=args.idec_history,
            overwrite=args.overwrite,
        )
    elif args.idec_smoke_test:
        run_idec_smoke_test(
            batch_size=min(args.batch_size, 64),
            seed=args.seed,
            n_clusters=args.n_clusters or 4,
            epochs=IDEC_DEFAULT_EPOCHS if args.epochs is None else args.epochs,
        )
    elif args.train:
        run_training_pipeline(
            epochs=DEFAULT_EPOCHS if args.epochs is None else args.epochs,
            batch_size=args.batch_size,
            learning_rate=(
                DEFAULT_LEARNING_RATE
                if args.learning_rate is None
                else args.learning_rate
            ),
            patience=DEFAULT_PATIENCE if args.patience is None else args.patience,
            seed=args.seed,
        )
    else:
        # Default to the safe, one-batch smoke test. Full training is explicit.
        run_data_smoke_test(
            batch_size=min(args.batch_size, 16),
            seed=args.seed,
        )


if __name__ == "__main__":
    main()
