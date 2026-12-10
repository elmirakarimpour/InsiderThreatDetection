from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, TensorDataset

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
            "Train or smoke-test the unsupervised BiLSTM Autoencoder "
            "using memory-mapped sequence windows."
        )
    )
    parser.add_argument(
        "--train",
        action="store_true",
        help="Run full Train/Validation training (not a smoke test).",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Test data loading and one optimizer step only.",
    )
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=DEFAULT_LEARNING_RATE,
    )
    parser.add_argument("--patience", type=int, default=DEFAULT_PATIENCE)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    if args.train and args.smoke_test:
        parser.error("Choose either --train or --smoke-test, not both.")

    if args.train:
        run_training_pipeline(
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            patience=args.patience,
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
