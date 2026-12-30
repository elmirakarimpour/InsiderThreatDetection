from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import platform
import random
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from ..models.temporal_autoencoder import (
    CHECKPOINT_FORMAT_VERSION,
    TemporalAutoencoder,
    load_autoencoder_checkpoint,
    save_autoencoder_checkpoint,
)
from .autoencoder_config import (
    AutoencoderConfig,
    feature_order_hash,
    load_autoencoder_config,
    sha256_file,
)
from ..data.window_dataset import (
    DAY_MASK_ACTIVE,
    DAY_MASK_INACTIVE,
    DAY_MASK_INVALID,
    WindowDataset,
    PreparedWindowData,
    prepare_window_data,
)
from ..losses.reconstruction import (
    SCORE_1_LIMITATION,
    group_balanced_huber_loss,
    group_balanced_huber_weighted_terms,
    score1_from_reconstruction,
)

DEFAULT_OUTPUT_ROOT = "data/processed/layer2_bilstm_autoencoder"
DEFAULT_EVALUATION_BATCH_SIZE = 1024
REQUIRED_PER_SEED_FILES = (
    "best_checkpoint.pt",
    "frozen_config.yaml",
    "training_history.json",
    "selection_diagnostics.json",
    "train_latents.npz",
    "selection_latents.npz",
    "train_score1.csv.gz",
    "selection_score1.csv.gz",
    "run_manifest.json",
)


def _json_default(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable.")


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=_json_default) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _relative_or_absolute(path: Path, root: Path) -> str:
    try:
        return str(path.resolve().relative_to(root.resolve())).replace("\\", "/")
    except ValueError:
        return str(path.resolve())


def copy_frozen_config(config: AutoencoderConfig, target_path: Path) -> str:
    source_bytes = config.path.read_bytes()
    digest = _sha256_bytes(source_bytes)
    if digest != config.sha256:
        raise ValueError(
            "Layer 2 configuration changed after loading/validation: "
            f"expected {config.sha256}, got {digest}."
        )
    if target_path.exists():
        raise FileExistsError(f"Frozen config copy already exists: {target_path}")
    target_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(config.path, target_path)
    target_digest = sha256_file(target_path)
    if target_digest != digest:
        raise RuntimeError("Frozen config copy hash mismatch after copy.")
    return digest


def create_fresh_run_directory(
    output_root: str | Path,
    *,
    run_id: str | None = None,
) -> tuple[Path, str]:
    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    if run_id is not None:
        if not str(run_id).strip():
            raise ValueError("run_id must not be empty.")
        candidate = root / str(run_id)
        if candidate.exists():
            raise FileExistsError(
                f"Refusing to overwrite existing Layer 2 run directory: {candidate}"
            )
        candidate.mkdir(parents=False, exist_ok=False)
        return candidate, str(run_id)

    base_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    suffix = 0
    while True:
        candidate_id = base_id if suffix == 0 else f"{base_id}_{suffix}"
        candidate = root / candidate_id
        if not candidate.exists():
            candidate.mkdir(parents=False, exist_ok=False)
            return candidate, candidate_id
        suffix += 1


@dataclass(frozen=True)
class GitState:
    branch: str | None
    commit: str | None
    status_porcelain: tuple[str, ...]
    dirty_paths: tuple[str, ...]
    tracked_dirty_paths: tuple[str, ...]
    untracked_paths: tuple[str, ...]
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "branch": self.branch,
            "commit": self.commit,
            "status_porcelain": list(self.status_porcelain),
            "dirty_paths": list(self.dirty_paths),
            "tracked_dirty_paths": list(self.tracked_dirty_paths),
            "untracked_paths": list(self.untracked_paths),
            "error": self.error,
        }


def collect_git_state(root: str | Path) -> GitState:
    base = Path(root)
    try:
        branch = subprocess.run(
            ["git", "branch", "--show-current"],
            cwd=base,
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        ).stdout.strip()
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=base,
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        ).stdout.strip()
        status_output = subprocess.run(
            ["git", "status", "--porcelain=v1"],
            cwd=base,
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        ).stdout
        lines = [line for line in status_output.splitlines() if line.strip()]
        dirty_paths: list[str] = []
        tracked: list[str] = []
        untracked: list[str] = []
        for line in lines:
            path_text = line[3:].strip()
            if " -> " in path_text:
                path_text = path_text.split(" -> ", 1)[1]
            dirty_paths.append(path_text)
            if line.startswith("??"):
                untracked.append(path_text)
            else:
                tracked.append(path_text)
        return GitState(
            branch=branch or None,
            commit=commit or None,
            status_porcelain=tuple(lines),
            dirty_paths=tuple(dirty_paths),
            tracked_dirty_paths=tuple(tracked),
            untracked_paths=tuple(untracked),
        )
    except Exception as exc:  # pragma: no cover - environment fallback
        return GitState(
            branch=None,
            commit=None,
            status_porcelain=(),
            dirty_paths=(),
            tracked_dirty_paths=(),
            untracked_paths=(),
            error=f"{type(exc).__name__}: {exc}",
        )


def _peak_process_memory_bytes() -> int | None:
    try:
        import resource  # type: ignore

        usage = resource.getrusage(resource.RUSAGE_SELF)
        multiplier = 1 if sys.platform == "darwin" else 1024
        return int(usage.ru_maxrss) * multiplier
    except Exception:
        pass
    if sys.platform.startswith("win"):
        try:
            from ctypes import wintypes

            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            counters = PROCESS_MEMORY_COUNTERS()
            counters.cb = ctypes.sizeof(counters)
            kernel32 = ctypes.windll.kernel32
            kernel32.GetCurrentProcess.restype = wintypes.HANDLE
            handle = kernel32.GetCurrentProcess()
            psapi = ctypes.windll.psapi
            psapi.GetProcessMemoryInfo.argtypes = [
                wintypes.HANDLE,
                ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
                wintypes.DWORD,
            ]
            psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
            if psapi.GetProcessMemoryInfo(
                handle,
                ctypes.byref(counters),
                counters.cb,
            ):
                return int(counters.PeakWorkingSetSize)
        except Exception:
            return None
    return None


def resolve_device(device: str | None = None) -> torch.device:
    requested = "auto" if device is None else str(device)
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    resolved = torch.device(requested)
    if resolved.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA device requested but CUDA is unavailable.")
    return resolved


def configure_determinism(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)


def collect_environment(device: torch.device) -> dict[str, Any]:
    cuda_available = bool(torch.cuda.is_available())
    device_name = None
    if device.type == "cuda" and cuda_available:
        device_name = torch.cuda.get_device_name(device)
    return {
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "cuda_available": cuda_available,
        "cuda_device_count": int(torch.cuda.device_count()) if cuda_available else 0,
        "device": str(device),
        "device_name": device_name,
        "torch_num_threads": int(torch.get_num_threads()),
        "cudnn_version": torch.backends.cudnn.version(),
        "determinism": {
            "seeded_initialization": True,
            "seeded_dataloader_shuffle": True,
            "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
            "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
            "use_deterministic_algorithms": bool(
                torch.are_deterministic_algorithms_enabled()
            ),
            "limitations": [
                "Determinism is limited to the recorded software and hardware stack.",
                "Bitwise reproducibility across different GPUs, CUDA/cuDNN/PyTorch "
                "versions, CPU thread counts, or hardware is not guaranteed.",
                "Floating-point reduction order may differ across devices even when "
                "seeded initialization and data order are fixed.",
            ],
        },
    }


def _model_from_config(
    config: AutoencoderConfig,
    device: torch.device,
) -> TemporalAutoencoder:
    architecture = config.architecture
    model = TemporalAutoencoder(
        input_size=config.feature_count,
        sequence_length=config.sequence_length,
        hidden_size=int(architecture["encoder"]["hidden_size_per_direction"]),
        latent_size=int(architecture["latent"]["latent_size"]),
        positional_embedding_size=int(
            architecture["decoder"]["positional_day_embedding_size"]
        ),
        encoder_num_layers=int(architecture["encoder"]["num_layers"]),
        decoder_num_layers=int(architecture["decoder"]["num_layers"]),
    )
    return model.to(device)


def _make_loader(
    dataset: WindowDataset,
    *,
    batch_size: int,
    shuffle: bool,
    seed: int | None = None,
) -> DataLoader:
    generator = None
    if shuffle:
        generator = torch.Generator()
        generator.manual_seed(int(seed if seed is not None else 0))
    return DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=shuffle,
        num_workers=0,
        drop_last=False,
        generator=generator,
    )


def _validate_batch_shapes(
    sequences: torch.Tensor,
    day_mask: torch.Tensor,
    config: AutoencoderConfig,
) -> None:
    if sequences.ndim != 3 or tuple(sequences.shape[1:]) != (
        config.sequence_length,
        config.feature_count,
    ):
        raise ValueError(
            "Loaded sequence batch has unexpected shape "
            f"{tuple(sequences.shape)}; expected (B, {config.sequence_length}, "
            f"{config.feature_count})."
        )
    if day_mask.ndim != 2 or tuple(day_mask.shape) != tuple(sequences.shape[:2]):
        raise ValueError(
            f"Loaded day_mask shape {tuple(day_mask.shape)} does not align with "
            f"sequence batch {tuple(sequences.shape)}."
        )
    if day_mask.is_floating_point():
        raise ValueError("Loaded day_mask must use integer status codes.")


def compute_zero_baseline(
    config: AutoencoderConfig,
    selection_dataset: WindowDataset,
    *,
    device: torch.device,
    batch_size: int = DEFAULT_EVALUATION_BATCH_SIZE,
) -> dict[str, Any]:
    """Evaluate the all-zero reconstruction baseline once in scaled input space."""
    loader = _make_loader(
        selection_dataset,
        batch_size=batch_size,
        shuffle=False,
    )
    all_numerator = 0.0
    all_denominator = 0.0
    active_score_sum = 0.0
    active_count = 0
    unavailable_count = 0
    final_code_counts = {
        str(DAY_MASK_INVALID): 0,
        str(DAY_MASK_INACTIVE): 0,
        str(DAY_MASK_ACTIVE): 0,
    }
    started = time.perf_counter()
    with torch.no_grad():
        for batch in loader:
            sequences = batch["sequence"].to(device)
            day_mask = batch["day_mask"].to(device)
            _validate_batch_shapes(sequences, day_mask, config)
            zero_reconstruction = torch.zeros_like(sequences)
            numerator, denominator = group_balanced_huber_weighted_terms(
                zero_reconstruction,
                sequences,
                day_mask,
                config.group_feature_indices,
                delta=float(config.loss["huber_delta"]),
            )
            all_numerator += float(numerator.detach().double().item())
            all_denominator += float(denominator.detach().double().item())
            scores, available = score1_from_reconstruction(
                zero_reconstruction,
                sequences,
                day_mask,
                config.group_feature_indices,
                delta=float(config.loss["huber_delta"]),
            )
            available_cpu = available.detach().cpu()
            if bool(available_cpu.any()):
                active_score_sum += float(
                    scores[available].detach().double().sum().item()
                )
                active_count += int(available_cpu.sum().item())
            unavailable_count += int((~available_cpu).sum().item())
            final_codes = day_mask[:, -1].detach().cpu().numpy()
            for code in (DAY_MASK_INVALID, DAY_MASK_INACTIVE, DAY_MASK_ACTIVE):
                final_code_counts[str(code)] += int((final_codes == code).sum())
    if active_count == 0:
        raise ValueError("Selection contains no active-final-day windows for baseline.")
    if all_denominator <= 0:
        raise ValueError("Selection all-window baseline denominator is zero.")
    active_error = active_score_sum / active_count
    all_window_error = all_numerator / all_denominator
    return {
        "computed_once_in_scaled_input_space": True,
        "reconstruction": "all_zero_tensor",
        "active_final_day_selection_window_count": int(active_count),
        "unavailable_score1_count": int(unavailable_count),
        "selection_window_count": int(len(selection_dataset)),
        "final_day_mask_counts": final_code_counts,
        "active_endpoint_group_balanced_huber_error": float(active_error),
        "all_window_weighted_group_balanced_huber_error": float(all_window_error),
        "all_window_weighted_denominator": float(all_denominator),
        "huber_delta": float(config.loss["huber_delta"]),
        "evaluation_batch_size": int(batch_size),
        "elapsed_wall_seconds": float(time.perf_counter() - started),
    }


def evaluate_active_selection_loss(
    model: TemporalAutoencoder,
    active_selection_dataset: WindowDataset,
    config: AutoencoderConfig,
    *,
    device: torch.device,
    batch_size: int = DEFAULT_EVALUATION_BATCH_SIZE,
) -> float:
    loader = _make_loader(
        active_selection_dataset,
        batch_size=batch_size,
        shuffle=False,
    )
    model.eval()
    score_sum = 0.0
    score_count = 0
    with torch.no_grad():
        for batch in loader:
            sequences = batch["sequence"].to(device)
            day_mask = batch["day_mask"].to(device)
            _validate_batch_shapes(sequences, day_mask, config)
            reconstruction, _ = model(sequences)
            scores, available = score1_from_reconstruction(
                reconstruction,
                sequences,
                day_mask,
                config.group_feature_indices,
                delta=float(config.loss["huber_delta"]),
            )
            if not bool(available.all().item()):
                raise ValueError(
                    "Active-final-day Selection dataset contains an unavailable "
                    "endpoint."
                )
            if not bool(torch.isfinite(scores).all().item()):
                raise FloatingPointError(
                    "Non-finite active-final-day Selection loss encountered."
                )
            score_sum += float(scores.detach().double().sum().item())
            score_count += int(scores.numel())
    if score_count == 0:
        raise ValueError("Active-final-day Selection dataset is empty.")
    return score_sum / score_count


def infer_selection_outputs(
    model: TemporalAutoencoder,
    selection_dataset: WindowDataset,
    config: AutoencoderConfig,
    *,
    device: torch.device,
    expected_sequence_indices: np.ndarray | None = None,
    batch_size: int = DEFAULT_EVALUATION_BATCH_SIZE,
) -> dict[str, Any]:
    """Run inference on all selected windows, producing Score 1 and latents."""
    loader = _make_loader(selection_dataset, batch_size=batch_size, shuffle=False)
    window_count = len(selection_dataset)
    latents = np.full(
        (window_count, int(config.architecture["latent"]["latent_size"])),
        np.nan,
        dtype=np.float32,
    )
    score1 = np.full((window_count,), np.nan, dtype=np.float64)
    available = np.zeros((window_count,), dtype=bool)
    sequence_indices = np.empty((window_count,), dtype=np.int64)
    final_day_mask = np.empty((window_count,), dtype=np.uint8)

    all_numerator = 0.0
    all_denominator = 0.0
    active_score_sum = 0.0
    active_count = 0
    unavailable_count = 0
    offset = 0
    model.eval()
    with torch.no_grad():
        for batch in loader:
            sequences = batch["sequence"].to(device)
            day_mask = batch["day_mask"].to(device)
            batch_indices = batch["sequence_index"].to(dtype=torch.int64).cpu().numpy()
            _validate_batch_shapes(sequences, day_mask, config)
            reconstruction, latent = model(sequences)
            scores, score_available = score1_from_reconstruction(
                reconstruction,
                sequences,
                day_mask,
                config.group_feature_indices,
                delta=float(config.loss["huber_delta"]),
            )
            numerator, denominator = group_balanced_huber_weighted_terms(
                reconstruction,
                sequences,
                day_mask,
                config.group_feature_indices,
                delta=float(config.loss["huber_delta"]),
            )
            batch_size_actual = int(sequences.shape[0])
            stop = offset + batch_size_actual
            latents[offset:stop] = (
                latent.detach().cpu().numpy().astype(np.float32, copy=False)
            )
            score1[offset:stop] = (
                scores.detach().double().cpu().numpy().astype(np.float64, copy=False)
            )
            available[offset:stop] = (
                score_available.detach().cpu().numpy().astype(bool, copy=False)
            )
            sequence_indices[offset:stop] = batch_indices
            final_day_mask[offset:stop] = (
                day_mask[:, -1].detach().cpu().numpy().astype(np.uint8, copy=False)
            )
            all_numerator += float(numerator.detach().double().item())
            all_denominator += float(denominator.detach().double().item())
            available_cpu = score_available.detach().cpu()
            if bool(available_cpu.any()):
                active_score_sum += float(
                    scores[score_available].detach().double().sum().item()
                )
                active_count += int(available_cpu.sum().item())
            unavailable_count += int((~available_cpu).sum().item())
            offset = stop
    if offset != window_count:
        raise RuntimeError(
            f"Inference processed {offset} windows but dataset has {window_count}."
        )
    if expected_sequence_indices is not None and not np.array_equal(
        sequence_indices,
        expected_sequence_indices,
    ):
        raise ValueError("Inference sequence indices do not align with metadata.")
    if active_count == 0:
        raise ValueError("Selection has no active-final-day windows.")
    if all_denominator <= 0:
        raise ValueError("Selection all-window weighted loss denominator is zero.")
    return {
        "latents": latents,
        "score1": score1,
        "score1_available": available,
        "sequence_indices": sequence_indices,
        "final_day_mask": final_day_mask,
        "active_endpoint_loss": float(active_score_sum / active_count),
        "all_window_weighted_loss": float(all_numerator / all_denominator),
        "active_final_day_count": int(active_count),
        "unavailable_score1_count": int(unavailable_count),
        "all_window_weighted_denominator": float(all_denominator),
    }


def infer_train_outputs(
    model: TemporalAutoencoder,
    train_dataset: WindowDataset,
    config: AutoencoderConfig,
    *,
    device: torch.device,
    batch_size: int = DEFAULT_EVALUATION_BATCH_SIZE,
) -> dict[str, Any]:
    loader = _make_loader(train_dataset, batch_size=batch_size, shuffle=False)
    window_count = len(train_dataset)
    latent_size = int(config.architecture["latent"]["latent_size"])
    latents = np.full((window_count, latent_size), np.nan, dtype=np.float32)
    score1 = np.full((window_count,), np.nan, dtype=np.float64)
    available = np.zeros((window_count,), dtype=bool)
    final_day_mask = np.empty((window_count,), dtype=np.uint8)
    sequence_indices = np.empty((window_count,), dtype=np.int64)
    all_numerator = 0.0
    all_denominator = 0.0
    unavailable_count = 0
    offset = 0
    model.eval()
    with torch.no_grad():
        for batch in loader:
            sequences = batch["sequence"].to(device)
            day_mask = batch["day_mask"].to(device)
            batch_indices = batch["sequence_index"].to(dtype=torch.int64).cpu().numpy()
            _validate_batch_shapes(sequences, day_mask, config)
            reconstruction, latent = model(sequences)
            scores, score_available = score1_from_reconstruction(
                reconstruction,
                sequences,
                day_mask,
                config.group_feature_indices,
                delta=float(config.loss["huber_delta"]),
            )
            numerator, denominator = group_balanced_huber_weighted_terms(
                reconstruction,
                sequences,
                day_mask,
                config.group_feature_indices,
                delta=float(config.loss["huber_delta"]),
            )
            stop = offset + int(sequences.shape[0])
            latents[offset:stop] = (
                latent.detach().cpu().numpy().astype(np.float32, copy=False)
            )
            score1[offset:stop] = (
                scores.detach().double().cpu().numpy().astype(np.float64, copy=False)
            )
            available[offset:stop] = (
                score_available.detach().cpu().numpy().astype(bool, copy=False)
            )
            sequence_indices[offset:stop] = batch_indices
            final_day_mask[offset:stop] = (
                day_mask[:, -1].detach().cpu().numpy().astype(np.uint8, copy=False)
            )
            all_numerator += float(numerator.detach().double().item())
            all_denominator += float(denominator.detach().double().item())
            unavailable_count += int((~score_available).sum().item())
            offset = stop
    if offset != window_count:
        raise RuntimeError(
            f"Train inference processed {offset} windows of {window_count}."
        )
    if not np.array_equal(sequence_indices, np.arange(window_count, dtype=np.int64)):
        raise ValueError("Train inference sequence indices are not contiguous.")
    if all_denominator <= 0:
        raise ValueError("Train weighted loss denominator is zero.")
    return {
        "latents": latents,
        "score1": score1,
        "score1_available": available,
        "sequence_indices": sequence_indices,
        "final_day_mask": final_day_mask,
        "train_weighted_loss": float(all_numerator / all_denominator),
        "unavailable_score1_count": int(unavailable_count),
        "train_window_count": int(window_count),
    }


def build_score1_frame(
    metadata: pd.DataFrame,
    *,
    score1: np.ndarray,
    available: np.ndarray,
    seed: int,
    run_id: str,
    columns: list[str] | tuple[str, ...],
) -> pd.DataFrame:
    if len(metadata) != len(score1) or len(metadata) != len(available):
        raise ValueError("Score 1 arrays do not align with metadata rows.")
    if np.any(np.asarray(available, dtype=bool) & ~np.isfinite(score1)):
        raise ValueError("Available Score 1 values must be finite.")
    if np.any(~np.asarray(available, dtype=bool) & ~np.isnan(score1)):
        raise ValueError("Unavailable Score 1 values must be NaN, not zero-filled.")
    frame = pd.DataFrame(
        {
            "user_id": metadata["user_id"].astype("string").to_numpy(),
            "date": metadata["window_end_date"].astype("string").to_numpy(),
            "score1": np.asarray(score1, dtype=np.float64),
            "score1_available": np.asarray(available, dtype=bool),
            "seed": np.full(len(metadata), int(seed), dtype=np.int64),
            "run_id": np.full(len(metadata), str(run_id), dtype=object),
        }
    )
    return frame.loc[:, list(columns)]


def _save_latent_archive(
    path: Path,
    *,
    latents: np.ndarray,
    sequence_indices: np.ndarray,
    final_day_mask: np.ndarray,
) -> None:
    if path.exists():
        raise FileExistsError(f"Latent archive already exists: {path}")
    np.savez_compressed(
        path,
        latents=latents.astype(np.float32, copy=False),
        sequence_indices=sequence_indices.astype(np.int64, copy=False),
        final_day_mask=final_day_mask.astype(np.uint8, copy=False),
    )


def _latent_diagnostics(
    latents: np.ndarray,
    final_day_mask: np.ndarray,
    *,
    minimum_std: float,
) -> dict[str, Any]:
    active = final_day_mask == DAY_MASK_ACTIVE
    if not bool(active.any()):
        raise ValueError("No active-final-day rows for latent diagnostics.")
    active_latents = latents[active].astype(np.float64, copy=False)
    std_values = np.std(active_latents, axis=0, ddof=0)
    if len(std_values) != 32:
        raise ValueError(f"Expected 32 latent dimensions; got {len(std_values)}.")
    if not np.isfinite(std_values).all():
        raise FloatingPointError("Latent standard deviations are not finite.")
    collapsed = np.flatnonzero(std_values < float(minimum_std))
    return {
        "population": "selection_active_final_day_windows",
        "row_count": int(active.sum()),
        "std_ddof": 0,
        "minimum_std_threshold": float(minimum_std),
        "latent_dimension_count": int(len(std_values)),
        "latent_std_per_dimension": [float(value) for value in std_values],
        "collapsed_dimensions": [int(index) for index in collapsed],
        "collapsed_dimension_count": int(len(collapsed)),
        "any_collapsed_dimension": bool(len(collapsed) > 0),
    }


@dataclass
class SeedAcceptanceEvidence:
    seed: int
    active_sequence_indices: np.ndarray
    active_scores: np.ndarray
    latent_std: list[float]
    collapsed_dimensions: list[int]
    active_model_loss: float
    active_zero_baseline_error: float
    all_window_model_loss: float
    all_window_zero_baseline_error: float


@dataclass
class SeedRunOutcome:
    seed: int
    diagnostics: dict[str, Any]
    manifest: dict[str, Any]
    evidence: SeedAcceptanceEvidence


def train_seed_run(
    config: AutoencoderConfig,
    seed: int,
    data: PreparedWindowData,
    *,
    seed_dir: Path,
    root_run_id: str,
    run_id: str,
    baseline: dict[str, Any],
    device: torch.device,
) -> SeedRunOutcome:
    """Train, select, restore, and score one frozen Layer 2 seed."""
    started = time.perf_counter()
    if seed_dir.exists():
        raise FileExistsError(f"Seed output directory already exists: {seed_dir}")
    seed_dir.parent.mkdir(parents=True, exist_ok=True)
    seed_dir.mkdir(parents=False, exist_ok=False)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    configure_determinism(seed)

    frozen_config_sha256 = copy_frozen_config(config, seed_dir / "frozen_config.yaml")
    training_cfg = config.training
    learning_rate = float(training_cfg["learning_rate"])
    weight_decay = float(training_cfg["weight_decay"])
    batch_size = int(training_cfg["batch_size"])
    max_epochs = int(training_cfg["max_epochs"])
    patience_limit = int(training_cfg["early_stopping_patience"])
    clip_norm = float(training_cfg["gradient_clip_norm"])
    huber_delta = float(config.loss["huber_delta"])
    assert training_cfg["optimizer"] == "AdamW"

    model = _model_from_config(config, device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    train_loader = _make_loader(
        data.train_dataset,
        batch_size=batch_size,
        shuffle=True,
        seed=seed,
    )

    history: list[dict[str, Any]] = []
    best_selection_loss = float("inf")
    best_epoch = 0
    patience_counter = 0
    early_stopping_reason = "max_epochs"
    training_started = time.perf_counter()

    for epoch in range(1, max_epochs + 1):
        epoch_started = time.perf_counter()
        model.train()
        epoch_weighted_sum = torch.zeros((), dtype=torch.float64, device=device)
        epoch_denominator = torch.zeros((), dtype=torch.float64, device=device)
        optimizer.zero_grad(set_to_none=True)
        batch_count = 0
        for batch in train_loader:
            sequences = batch["sequence"].to(device)
            day_mask = batch["day_mask"].to(device)
            _validate_batch_shapes(sequences, day_mask, config)
            optimizer.zero_grad(set_to_none=True)
            reconstruction, _ = model(sequences)
            loss, denominator = group_balanced_huber_loss(
                reconstruction,
                sequences,
                day_mask,
                config.group_feature_indices,
                delta=huber_delta,
                return_denominator=True,
            )
            if not bool(torch.isfinite(loss).item()):
                raise FloatingPointError(
                    f"Non-finite training loss at seed {seed}, epoch {epoch}."
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
            optimizer.step()
            detached_loss = loss.detach().to(torch.float64)
            detached_denominator = denominator.detach().to(torch.float64)
            epoch_weighted_sum = epoch_weighted_sum + detached_loss * detached_denominator
            epoch_denominator = epoch_denominator + detached_denominator
            batch_count += 1
        if float(epoch_denominator.detach().item()) <= 0:
            raise ValueError(
                f"Train epoch denominator is zero at seed {seed}, epoch {epoch}."
            )
        train_weighted_loss = float(
            (epoch_weighted_sum / epoch_denominator).detach().item()
        )
        if not np.isfinite(train_weighted_loss):
            raise FloatingPointError(
                f"Non-finite epoch Train loss at seed {seed}, epoch {epoch}."
            )

        selection_active_loss = evaluate_active_selection_loss(
            model,
            data.active_selection_dataset,
            config,
            device=device,
        )
        improved = selection_active_loss < best_selection_loss
        if improved:
            best_selection_loss = selection_active_loss
            best_epoch = epoch
            patience_counter = 0
            save_autoencoder_checkpoint(
                seed_dir / "best_checkpoint.pt",
                model,
                epoch=epoch,
                seed=seed,
                run_id=run_id,
                metadata={
                    "optimizer_state_dict": optimizer.state_dict(),
                    "selection_active_endpoint_loss": float(selection_active_loss),
                    "train_weighted_loss": float(train_weighted_loss),
                    "frozen_config_sha256": frozen_config_sha256,
                },
                overwrite=True,
            )
        else:
            patience_counter += 1
        epoch_seconds = time.perf_counter() - epoch_started
        history.append(
            {
                "epoch": int(epoch),
                "train_weighted_loss": float(train_weighted_loss),
                "selection_active_endpoint_loss": float(selection_active_loss),
                "epoch_improved": bool(improved),
                "best_selection_active_endpoint_loss_so_far": float(best_selection_loss),
                "best_epoch_so_far": int(best_epoch),
                "non_improving_epochs_in_a_row": int(patience_counter),
                "batch_count": int(batch_count),
                "epoch_wall_seconds": float(epoch_seconds),
            }
        )
        print(
            f"[layer2 seed={seed}] epoch {epoch:02d}/{max_epochs} "
            f"train={train_weighted_loss:.6f} "
            f"selection_active={selection_active_loss:.6f} "
            f"best_epoch={best_epoch} patience={patience_counter}",
            flush=True,
        )
        if patience_counter >= patience_limit:
            early_stopping_reason = "early_stopping_patience"
            break

    epochs_completed = len(history)
    training_wall_seconds = time.perf_counter() - training_started
    final_train_weighted_loss = float(history[-1]["train_weighted_loss"]) if history else float("nan")
    if best_epoch == 0 or not (seed_dir / "best_checkpoint.pt").is_file():
        raise RuntimeError("Training completed without producing a best checkpoint.")

    restored_model, checkpoint_payload = load_autoencoder_checkpoint(
        seed_dir / "best_checkpoint.pt",
        map_location=device,
    )
    restored_model.to(device)
    restored_model.eval()
    if int(checkpoint_payload.get("epoch", -1)) != int(best_epoch):
        raise RuntimeError("Restored checkpoint epoch does not match best epoch.")

    diagnostics_started = time.perf_counter()
    selection_results = infer_selection_outputs(
        restored_model,
        data.selection_dataset,
        config,
        device=device,
        expected_sequence_indices=data.selection_metadata[
            "sequence_index"
        ].to_numpy(dtype=np.int64),
    )
    train_results = infer_train_outputs(
        restored_model,
        data.train_dataset,
        config,
        device=device,
    )
    diagnostics_wall_seconds = time.perf_counter() - diagnostics_started

    latent_minimum_std = float(
        config.acceptance_criteria["latent_collapse"]["dimension_std_min"]
    )
    latent_diagnostics = _latent_diagnostics(
        selection_results["latents"],
        selection_results["final_day_mask"],
        minimum_std=latent_minimum_std,
    )
    if latent_diagnostics["row_count"] != data.selection_summary[
        "active_final_day_window_count"
    ]:
        raise ValueError("Latent diagnostic population disagrees with Selection masks.")

    restored_active_loss = float(selection_results["active_endpoint_loss"])
    all_window_loss = float(selection_results["all_window_weighted_loss"])
    baseline_active = float(
        baseline["active_endpoint_group_balanced_huber_error"]
    )
    baseline_all_window = float(
        baseline["all_window_weighted_group_balanced_huber_error"]
    )
    if baseline_active <= 0 or baseline_all_window <= 0:
        raise ValueError("All-zero baseline errors must be positive to compute improvements.")
    active_improvement = 1.0 - restored_active_loss / baseline_active
    all_window_improvement = 1.0 - all_window_loss / baseline_all_window

    elapsed_after_diagnostics = time.perf_counter() - started
    peak_gpu_allocated = None
    peak_gpu_reserved = None
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak_gpu_allocated = int(torch.cuda.max_memory_allocated(device))
        peak_gpu_reserved = int(torch.cuda.max_memory_reserved(device))
    peak_cpu_memory = _peak_process_memory_bytes()

    required_columns = list(config.raw["score_1"]["score_output_columns"])
    train_score_frame = build_score1_frame(
        data.train_metadata,
        score1=train_results["score1"],
        available=train_results["score1_available"],
        seed=seed,
        run_id=run_id,
        columns=required_columns,
    )
    selection_score_frame = build_score1_frame(
        data.selection_metadata,
        score1=selection_results["score1"],
        available=selection_results["score1_available"],
        seed=seed,
        run_id=run_id,
        columns=required_columns,
    )
    train_score_frame.to_csv(
        seed_dir / "train_score1.csv.gz",
        index=False,
        compression="gzip",
        na_rep="NaN",
    )
    selection_score_frame.to_csv(
        seed_dir / "selection_score1.csv.gz",
        index=False,
        compression="gzip",
        na_rep="NaN",
    )
    _save_latent_archive(
        seed_dir / "selection_latents.npz",
        latents=selection_results["latents"],
        sequence_indices=selection_results["sequence_indices"],
        final_day_mask=selection_results["final_day_mask"],
    )
    _save_latent_archive(
        seed_dir / "train_latents.npz",
        latents=train_results["latents"],
        sequence_indices=train_results["sequence_indices"],
        final_day_mask=train_results["final_day_mask"],
    )

    diagnostics: dict[str, Any] = {
        "seed": int(seed),
        "run_id": run_id,
        "root_run_id": root_run_id,
        "config_version": config.raw["layer2_config_version"],
        "best_epoch": int(best_epoch),
        "epochs_completed": int(epochs_completed),
        "max_epochs": int(max_epochs),
        "early_stopping_patience": int(patience_limit),
        "early_stopping_reason": early_stopping_reason,
        "final_train_weighted_loss": float(final_train_weighted_loss),
        "restored_best_checkpoint_train_weighted_loss": float(
            train_results["train_weighted_loss"]
        ),
        "best_selection_active_endpoint_loss_during_training": float(
            best_selection_loss
        ),
        "selection_active_endpoint_loss": restored_active_loss,
        "selection_all_window_weighted_loss": all_window_loss,
        "zero_baseline_active_endpoint_error": baseline_active,
        "zero_baseline_all_window_weighted_error": baseline_all_window,
        "active_endpoint_improvement_vs_zero": float(active_improvement),
        "all_window_improvement_vs_zero": float(all_window_improvement),
        "active_final_day_selection_window_count": int(
            data.selection_summary["active_final_day_window_count"]
        ),
        "selection_window_count": int(data.selection_summary["selection_window_count"]),
        "unavailable_score1_count_selection": int(
            selection_results["unavailable_score1_count"]
        ),
        "unavailable_score1_count_train": int(
            train_results["unavailable_score1_count"]
        ),
        "selection_final_day_mask_counts": {
            "invalid_or_unavailable": int(
                data.selection_summary["invalid_final_day_window_count"]
            ),
            "observed_zero_activity": int(
                data.selection_summary["inactive_final_day_window_count"]
            ),
            "observed_active": int(
                data.selection_summary["active_final_day_window_count"]
            ),
        },
        "latent_collapse": latent_diagnostics,
        "all_zero_baseline": baseline,
        "score_1_limitation": SCORE_1_LIMITATION,
        "selected_score1_output_columns": required_columns,
        "runtime": {
            "training_wall_seconds": float(training_wall_seconds),
            "final_diagnostics_wall_seconds": float(diagnostics_wall_seconds),
            "seed_run_wall_seconds": float(elapsed_after_diagnostics),
            "peak_cpu_working_set_bytes": peak_cpu_memory,
            "peak_gpu_memory_allocated_bytes": peak_gpu_allocated,
            "peak_gpu_memory_reserved_bytes": peak_gpu_reserved,
        },
        "determinism": collect_environment(device)["determinism"],
    }
    _write_json(seed_dir / "training_history.json", {
        "seed": int(seed),
        "run_id": run_id,
        "config_sha256": frozen_config_sha256,
        "epochs_completed": int(epochs_completed),
        "best_epoch": int(best_epoch),
        "best_selection_active_endpoint_loss_during_training": float(best_selection_loss),
        "early_stopping_reason": early_stopping_reason,
        "records": history,
    })
    _write_json(seed_dir / "selection_diagnostics.json", diagnostics)

    artifact_paths = {}
    for filename in REQUIRED_PER_SEED_FILES:
        path = seed_dir / filename
        if filename == "run_manifest.json":
            continue
        if not path.is_file():
            raise RuntimeError(f"Required Layer 2 artifact not created: {path}")
        artifact_paths[filename] = {
            "path": filename,
            "bytes": int(path.stat().st_size),
        }

    seed_manifest = {
        "run_id": run_id,
        "root_run_id": root_run_id,
        "seed": int(seed),
        "frozen_downstream_seed": int(config.downstream_seed),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "git": collect_git_state(config.root).to_dict(),
        "config": {
            "path": _relative_or_absolute(config.path, config.root),
            "sha256": frozen_config_sha256,
            "layer2_config_version": config.raw["layer2_config_version"],
            "status": config.raw["status"],
        },
        "contract": {
            "path": _relative_or_absolute(config.contract_path, config.root),
            "sha256": sha256_file(config.contract_path),
            "contract_version": config.contract.get("contract_version"),
            "layer2_contract_version": config.contract["layer2"].get(
                "contract_version"
            ),
        },
        "preprocessing": {
            "input_dataset_version": config.preprocessing["input_dataset_version"],
            "transform_implementation_version": config.preprocessing[
                "transform_implementation_version"
            ],
            "schema_hash": config.preprocessing["schema_hash"],
            "feature_order_hash": config.preprocessing["feature_order_hash"],
            "feature_order_hash_recomputed": feature_order_hash(
                config.feature_columns
            ),
            "verified_artifact_hashes": data.verified_artifact_hashes,
            "report_hashes": data.report_hashes,
            "test_artifacts_verified_or_loaded": False,
        },
        "data": {
            "train_sequence_window_count": int(len(data.train_dataset)),
            "selection_window_count": int(len(data.selection_dataset)),
            "selection_active_final_day_window_count": int(
                len(data.active_selection_dataset)
            ),
            "selection_interval": {
                "window_end_start": config.selection["window_end_start"],
                "window_end_end": config.selection["window_end_end"],
            },
            "selection_final_day_mask_counts": {
                "invalid_or_unavailable": int(
                    data.selection_summary["invalid_final_day_window_count"]
                ),
                "observed_zero_activity": int(
                    data.selection_summary["inactive_final_day_window_count"]
                ),
                "observed_active": int(
                    data.selection_summary["active_final_day_window_count"]
                ),
            },
            "all_zero_baseline": baseline,
        },
        "architecture": config.architecture,
        "model_config": model.model_config(),
        "optimizer": {
            "type": training_cfg["optimizer"],
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "gradient_clip_norm": clip_norm,
        },
        "loss": config.loss,
        "training": {
            "batch_size": batch_size,
            "max_epochs": max_epochs,
            "early_stopping_patience": patience_limit,
            "huber_delta": huber_delta,
            "inactive_day_weight": float(training_cfg["inactive_day_weight"]),
            "seeds": list(config.seeds),
            "downstream_seed": int(config.downstream_seed),
            "deterministic": bool(training_cfg["deterministic"]),
            "dataloader": training_cfg["dataloader"],
        },
        "score_1": config.raw["score_1"],
        "selection": config.selection,
        "acceptance_criteria": config.acceptance_criteria,
        "threshold_dependency": config.raw["threshold_dependency"],
        "environment": collect_environment(device),
        "checkpoint": {
            "checkpoint_format_version": CHECKPOINT_FORMAT_VERSION,
            "best_epoch": int(best_epoch),
            "restored_before_final_diagnostics": True,
            "eval_mode_and_no_grad_inference": True,
        },
        "training_outcome": {
            "best_epoch": int(best_epoch),
            "epochs_completed": int(epochs_completed),
            "early_stopping_reason": early_stopping_reason,
            "final_train_weighted_loss": float(final_train_weighted_loss),
            "restored_best_checkpoint_train_weighted_loss": float(
                train_results["train_weighted_loss"]
            ),
            "selection_active_endpoint_loss_during_training": float(
                best_selection_loss
            ),
            "selection_active_endpoint_loss": restored_active_loss,
            "selection_all_window_weighted_loss": all_window_loss,
            "active_endpoint_improvement_vs_zero": float(active_improvement),
            "all_window_improvement_vs_zero": float(all_window_improvement),
            "latent_collapse": latent_diagnostics,
            "runtime": diagnostics["runtime"],
        },
        "artifacts": artifact_paths,
        "output_directory": _relative_or_absolute(seed_dir, config.root),
        "user_identifiers_in_aggregate_manifest": False,
    }
    _write_json(seed_dir / "run_manifest.json", seed_manifest)

    active_mask = selection_results["final_day_mask"] == DAY_MASK_ACTIVE
    evidence = SeedAcceptanceEvidence(
        seed=int(seed),
        active_sequence_indices=np.asarray(
            selection_results["sequence_indices"][active_mask],
            dtype=np.int64,
        ),
        active_scores=np.asarray(
            selection_results["score1"][active_mask],
            dtype=np.float64,
        ),
        latent_std=list(latent_diagnostics["latent_std_per_dimension"]),
        collapsed_dimensions=list(latent_diagnostics["collapsed_dimensions"]),
        active_model_loss=restored_active_loss,
        active_zero_baseline_error=baseline_active,
        all_window_model_loss=all_window_loss,
        all_window_zero_baseline_error=baseline_all_window,
    )
    return SeedRunOutcome(
        seed=int(seed),
        diagnostics=diagnostics,
        manifest=seed_manifest,
        evidence=evidence,
    )


def spearman_correlation(left: np.ndarray, right: np.ndarray) -> float:
    if len(left) != len(right):
        raise ValueError("Spearman inputs must have equal length.")
    if len(left) < 2:
        return float("nan")
    left_values = np.asarray(left, dtype=np.float64)
    right_values = np.asarray(right, dtype=np.float64)
    if not np.isfinite(left_values).all() or not np.isfinite(right_values).all():
        return float("nan")
    left_ranks = pd.Series(left_values).rank(method="average").to_numpy(dtype=np.float64)
    right_ranks = pd.Series(right_values).rank(method="average").to_numpy(dtype=np.float64)
    if np.all(left_ranks == left_ranks[0]) or np.all(right_ranks == right_ranks[0]):
        return float("nan")
    correlation = float(np.corrcoef(left_ranks, right_ranks)[0, 1])
    return correlation


def evaluate_acceptance_criteria(
    config: AutoencoderConfig,
    evidence_by_seed: dict[int, SeedAcceptanceEvidence],
) -> dict[str, Any]:
    expected_seeds = list(config.seeds)
    present_seeds = [int(seed) for seed in evidence_by_seed]
    all_five_present = (
        len(present_seeds) == len(expected_seeds)
        and sorted(present_seeds) == sorted(expected_seeds)
    )
    missing_seeds = [seed for seed in expected_seeds if seed not in evidence_by_seed]
    unexpected_seeds = [seed for seed in present_seeds if seed not in expected_seeds]

    improvement_threshold = float(
        config.acceptance_criteria["selection_reconstruction_improvement"][
            "minimum_relative_improvement_vs_all_zero"
        ]
    )
    collapse_minimum_std = float(
        config.acceptance_criteria["latent_collapse"]["dimension_std_min"]
    )
    spearman_threshold = float(
        config.acceptance_criteria["cross_seed_stability"][
            "minimum_pairwise_spearman"
        ]
    )

    improvement_per_seed: dict[str, Any] = {}
    collapse_per_seed: dict[str, Any] = {}
    for seed in expected_seeds:
        if seed not in evidence_by_seed:
            continue
        evidence = evidence_by_seed[seed]
        baseline_active = float(evidence.active_zero_baseline_error)
        baseline_all = float(evidence.all_window_zero_baseline_error)
        active_improvement = (
            1.0 - float(evidence.active_model_loss) / baseline_active
            if baseline_active > 0
            else float("nan")
        )
        all_window_improvement = (
            1.0 - float(evidence.all_window_model_loss) / baseline_all
            if baseline_all > 0
            else float("nan")
        )
        active_passed = bool(
            np.isfinite(active_improvement)
            and active_improvement >= improvement_threshold
        )
        improvement_per_seed[str(seed)] = {
            "model_error_active_endpoint": float(evidence.active_model_loss),
            "zero_baseline_error_active_endpoint": baseline_active,
            "relative_improvement_active_endpoint": float(active_improvement),
            "minimum_required": improvement_threshold,
            "passed": active_passed,
            "all_window_secondary": {
                "model_error": float(evidence.all_window_model_loss),
                "zero_baseline_error": baseline_all,
                "relative_improvement": float(all_window_improvement),
                "note": (
                    "Secondary diagnostic only using predefined day weights over "
                    "all valid Selection windows; does not replace primary criterion."
                ),
                "used_as_acceptance_gate": False,
            },
        }

        std_values = list(evidence.latent_std)
        if len(std_values) != 32:
            raise ValueError(
                f"Seed {seed} latent diagnostics must report exactly 32 dimensions."
            )
        recomputed_collapsed = [
            index
            for index, value in enumerate(std_values)
            if not np.isfinite(value) or float(value) < collapse_minimum_std
        ]
        collapse_passed = bool(len(recomputed_collapsed) == 0)
        collapse_per_seed[str(seed)] = {
            "latent_std_per_dimension": [float(value) for value in std_values],
            "minimum_std_threshold": collapse_minimum_std,
            "collapsed_dimensions": recomputed_collapsed,
            "collapsed_dimension_count": int(len(recomputed_collapsed)),
            "any_collapsed_dimension": bool(len(recomputed_collapsed) > 0),
            "passed": collapse_passed,
            "condition": (
                "fails if std of any of the 32 latent dimensions is below 1e-4"
            ),
        }

    present_expected = [seed for seed in expected_seeds if seed in evidence_by_seed]
    active_index_sets = [
        np.unique(
            np.asarray(evidence_by_seed[seed].active_sequence_indices, dtype=np.int64)
        )
        for seed in present_expected
    ]
    if active_index_sets:
        common_indices = active_index_sets[0]
        for indices in active_index_sets[1:]:
            common_indices = np.intersect1d(common_indices, indices)
        common_indices = np.sort(common_indices)
    else:
        common_indices = np.empty((0,), dtype=np.int64)
    identical_active_sets = bool(
        len(active_index_sets) == len(expected_seeds)
        and all(
            np.array_equal(indices, active_index_sets[0])
            for indices in active_index_sets[1:]
        )
    )
    common_index_count = int(len(common_indices))

    aligned_scores: dict[int, np.ndarray] = {}
    for seed in present_expected:
        evidence = evidence_by_seed[seed]
        indices = np.asarray(evidence.active_sequence_indices, dtype=np.int64)
        scores = np.asarray(evidence.active_scores, dtype=np.float64)
        if len(indices) != len(scores):
            raise ValueError(
                f"Seed {seed} active Score 1 array length does not match indices."
            )
        series = pd.Series(scores, index=indices)
        if series.index.duplicated().any():
            raise ValueError(f"Seed {seed} contains duplicate active window indices.")
        aligned = series.reindex(common_indices).to_numpy(dtype=np.float64)
        aligned_scores[seed] = aligned

    seed_count = len(expected_seeds)
    spearman_matrix = np.full((seed_count, seed_count), np.nan, dtype=np.float64)
    for row_index, row_seed in enumerate(expected_seeds):
        if row_seed in aligned_scores:
            spearman_matrix[row_index, row_index] = 1.0
    pairwise: list[dict[str, Any]] = []
    for first_position in range(seed_count):
        for second_position in range(first_position + 1, seed_count):
            first_seed = expected_seeds[first_position]
            second_seed = expected_seeds[second_position]
            if first_seed in aligned_scores and second_seed in aligned_scores:
                correlation = spearman_correlation(
                    aligned_scores[first_seed],
                    aligned_scores[second_seed],
                )
            else:
                correlation = float("nan")
            passed = bool(
                np.isfinite(correlation) and correlation >= spearman_threshold
            )
            spearman_matrix[first_position, second_position] = correlation
            spearman_matrix[second_position, first_position] = correlation
            pairwise.append(
                {
                    "seed_a": int(first_seed),
                    "seed_b": int(second_seed),
                    "spearman": float(correlation),
                    "minimum_required": spearman_threshold,
                    "passed": passed,
                }
            )
    finite_off_diagonal = [
        entry["spearman"] for entry in pairwise if np.isfinite(entry["spearman"])
    ]
    minimum_pairwise = (
        float(min(finite_off_diagonal)) if finite_off_diagonal else float("nan")
    )
    all_pairs_passed = bool(
        len(pairwise) == 10 and all(entry["passed"] for entry in pairwise)
    )

    criterion_a_passed = bool(
        all_five_present
        and len(improvement_per_seed) == 5
        and all(entry["passed"] for entry in improvement_per_seed.values())
    )
    criterion_b_passed = bool(
        all_five_present
        and len(collapse_per_seed) == 5
        and all(entry["passed"] for entry in collapse_per_seed.values())
    )
    criterion_c_passed = bool(
        all_five_present
        and identical_active_sets
        and common_index_count > 1
        and len(pairwise) == 10
        and all_pairs_passed
    )
    failed_criteria: list[str] = []
    if not criterion_a_passed:
        failed_criteria.append("A_selection_reconstruction_improvement")
    if not criterion_b_passed:
        failed_criteria.append("B_latent_collapse")
    if not criterion_c_passed:
        failed_criteria.append("C_cross_seed_stability")
    if not all_five_present:
        failed_criteria.append("all_five_seeds_present")
    overall_passed = bool(
        all_five_present
        and criterion_a_passed
        and criterion_b_passed
        and criterion_c_passed
    )

    return {
        "criteria_frozen_before_training": True,
        "expected_seeds": expected_seeds,
        "present_seeds": sorted(present_seeds),
        "missing_seeds": missing_seeds,
        "unexpected_seeds": unexpected_seeds,
        "all_five_seeds_present": all_five_present,
        "criteria": {
            "A_selection_reconstruction_improvement": {
                "description": (
                    "Relative reconstruction improvement versus the identical "
                    "all-zero baseline in scaled input space on Selection "
                    "active-final-day windows."
                ),
                "metric": "group_balanced_huber_reconstruction_error",
                "population": "selection_active_final_day_windows",
                "minimum_relative_improvement": improvement_threshold,
                "per_seed": improvement_per_seed,
                "all_seeds_passed": bool(
                    len(improvement_per_seed) == 5
                    and all(entry["passed"] for entry in improvement_per_seed.values())
                ),
                "passed": criterion_a_passed,
            },
            "B_latent_collapse": {
                "description": (
                    "For every seed, all 32 latent dimensions must have std >= 1e-4 "
                    "on the same active-final-day Selection population."
                ),
                "population": "selection_active_final_day_windows",
                "minimum_std": collapse_minimum_std,
                "per_seed": collapse_per_seed,
                "all_seeds_passed": bool(
                    len(collapse_per_seed) == 5
                    and all(entry["passed"] for entry in collapse_per_seed.values())
                ),
                "passed": criterion_b_passed,
            },
            "C_cross_seed_stability": {
                "description": (
                    "All 10 pairwise Spearman correlations of per-window Score 1 "
                    "on common active-final-day Selection windows must be >= 0.8."
                ),
                "seeds": expected_seeds,
                "population": "common_selection_active_final_day_window_indices",
                "common_active_final_day_selection_window_indices_count": common_index_count,
                "identical_active_window_indices_all_seeds": identical_active_sets,
                "minimum_pairwise_spearman": spearman_threshold,
                "spearman_5x5_matrix": spearman_matrix.tolist(),
                "pairwise_spearman_all_10_pairs": pairwise,
                "minimum_observed_pairwise_spearman": minimum_pairwise,
                "all_10_pairs_passed": all_pairs_passed,
                "all_selection_losses_reported_separately_elsewhere": True,
                "passed": criterion_c_passed,
            },
        },
        "failed_criteria": failed_criteria,
        "overall_passed": overall_passed,
        "score_1_limitation": SCORE_1_LIMITATION,
    }


def _write_summary_markdown(
    path: Path,
    *,
    acceptance_report: dict[str, Any],
    root_manifest: dict[str, Any],
    seed_diagnostics: dict[int, dict[str, Any]],
) -> None:
    # Accept either the run-level report (with nested "acceptance") or the
    # acceptance payload itself.
    acceptance = acceptance_report.get("acceptance", acceptance_report)
    criteria = acceptance["criteria"]
    lines = [
        "# Layer 2 BiLSTM Autoencoder Acceptance Summary",
        "",
        f"- Run ID: `{root_manifest['run_id']}`",
        f"- Git commit: `{root_manifest['git']['commit']}`",
        f"- Branch: `{root_manifest['git']['branch']}`",
        f"- Device: `{root_manifest['environment']['device']}`",
        f"- Config SHA256: `{root_manifest['config']['sha256']}`",
        f"- Overall acceptance: **{'PASS' if acceptance['overall_passed'] else 'FAIL'}**",
        f"- Failed criteria: `{acceptance['failed_criteria']}`",
        "",
        "## Per-seed diagnostics",
        "",
        "| Seed | Best epoch | Epochs | Final Train loss | Restored best Train loss | "
        "Selection active loss | Selection all-window loss | Active improvement | "
        "All-window improvement (secondary) | Collapsed dims | Eligible active | "
        "Unavailable Score 1 (Selection) |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for seed in acceptance["expected_seeds"]:
        diagnostic = seed_diagnostics.get(int(seed))
        if diagnostic is None:
            lines.append(f"| {seed} | MISSING | - | - | - | - | - | - | - | - | - | - |")
            continue
        lines.append(
            "| {seed} | {best_epoch} | {epochs} | {final_train:.6f} | "
            "{restored_train:.6f} | {active_loss:.6f} | {all_loss:.6f} | "
            "{active_imp:.4f} | {all_imp:.4f} | {collapsed} | {eligible} | "
            "{unavailable} |".format(
                seed=seed,
                best_epoch=diagnostic["best_epoch"],
                epochs=diagnostic["epochs_completed"],
                final_train=diagnostic["final_train_weighted_loss"],
                restored_train=diagnostic[
                    "restored_best_checkpoint_train_weighted_loss"
                ],
                active_loss=diagnostic["selection_active_endpoint_loss"],
                all_loss=diagnostic["selection_all_window_weighted_loss"],
                active_imp=diagnostic["active_endpoint_improvement_vs_zero"],
                all_imp=diagnostic["all_window_improvement_vs_zero"],
                collapsed=diagnostic["latent_collapse"][
                    "collapsed_dimension_count"
                ],
                eligible=diagnostic["active_final_day_selection_window_count"],
                unavailable=diagnostic["unavailable_score1_count_selection"],
            )
        )
    lines.extend([
        "",
        "## Acceptance criteria",
        "",
        f"- A reconstruction improvement (>= {criteria['A_selection_reconstruction_improvement']['minimum_relative_improvement']}): "
        f"**{'PASS' if criteria['A_selection_reconstruction_improvement']['passed'] else 'FAIL'}**",
        f"- B latent collapse (all 32 dims std >= {criteria['B_latent_collapse']['minimum_std']}): "
        f"**{'PASS' if criteria['B_latent_collapse']['passed'] else 'FAIL'}**",
        f"- C cross-seed stability (all 10 pairs >= {criteria['C_cross_seed_stability']['minimum_pairwise_spearman']}): "
        f"**{'PASS' if criteria['C_cross_seed_stability']['passed'] else 'FAIL'}**",
        f"- Common active-final-day Selection windows: "
        f"{criteria['C_cross_seed_stability']['common_active_final_day_selection_window_indices_count']}",
        "",
        "### Pairwise Spearman correlations",
        "",
        "| Seed pair | Spearman | Passed |",
        "|---|---:|---|",
    ])
    for pair in criteria["C_cross_seed_stability"]["pairwise_spearman_all_10_pairs"]:
        lines.append(
            f"| {pair['seed_a']} vs {pair['seed_b']} | {pair['spearman']:.6f} | "
            f"{pair['passed']} |"
        )
    lines.extend([
        "",
        "## Frozen baseline and limitations",
        "",
        f"- All-zero baseline active-endpoint error: "
        f"{root_manifest['data']['all_zero_baseline']['active_endpoint_group_balanced_huber_error']:.6f}",
        f"- All-zero baseline all-window weighted error: "
        f"{root_manifest['data']['all_zero_baseline']['all_window_weighted_group_balanced_huber_error']:.6f}",
        "- The all-zero baseline was evaluated once in the exact scaled model input "
        "space with the same groups, features, Huber delta, endpoint, eligibility, "
        "and aggregation, and reused identically across seeds.",
        f"- Score 1 limitation: {SCORE_1_LIMITATION}",
        "- The all-window metric is a secondary diagnostic using predefined day "
        "weights and never replaces the primary active-final-day criterion.",
        "- q95 alert budget remains `PENDING_AUTHORITATIVE_ALERT_BUDGET`; it is a "
        "Layer 5 dependency and was not derived or fabricated from Selection, "
        "Calibration, Threshold, or Test.",
        f"- Determinism limitations: {'; '.join(root_manifest['environment']['determinism']['limitations'])}",
        "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")


def run_autoencoder_pretraining(
    config_path: str | Path = "configs/temporal_autoencoder.yaml",
    *,
    output_root: str | Path | None = None,
    run_id: str | None = None,
    device: str | None = None,
) -> dict[str, Any]:
    total_started = time.perf_counter()
    config = load_autoencoder_config(config_path)
    resolved_device = resolve_device(device)
    configure_determinism(int(config.seeds[0]))
    data = prepare_window_data(config)

    configured_output_root = Path(
        output_root if output_root is not None else config.outputs["root"]
    )
    if not configured_output_root.is_absolute():
        configured_output_root = config.root / configured_output_root
    run_dir, root_run_id = create_fresh_run_directory(
        configured_output_root,
        run_id=run_id,
    )
    git_state = collect_git_state(config.root)
    environment = collect_environment(resolved_device)
    contract_sha256 = sha256_file(config.contract_path)
    frozen_config_sha256 = copy_frozen_config(config, run_dir / "frozen_config.yaml")

    baseline = compute_zero_baseline(
        config,
        data.selection_dataset,
        device=resolved_device,
    )
    print(
        f"[layer2] baseline active={baseline['active_endpoint_group_balanced_huber_error']:.6f} "
        f"all_window={baseline['all_window_weighted_group_balanced_huber_error']:.6f}",
        flush=True,
    )

    outcomes: dict[int, SeedRunOutcome] = {}
    for seed in config.seeds:
        seed_directory = run_dir / f"seed_{int(seed)}"
        seed_run_id = f"{root_run_id}-seed-{int(seed)}"
        outcome = train_seed_run(
            config,
            int(seed),
            data,
            seed_dir=seed_directory,
            root_run_id=root_run_id,
            run_id=seed_run_id,
            baseline=baseline,
            device=resolved_device,
        )
        outcomes[int(seed)] = outcome

    evidence_by_seed = {
        int(seed): outcome.evidence for seed, outcome in outcomes.items()
    }
    acceptance = evaluate_acceptance_criteria(config, evidence_by_seed)
    seed_diagnostics = {
        int(seed): outcome.diagnostics for seed, outcome in outcomes.items()
    }
    per_seed_manifest_summary = {
        str(seed): {
            "run_id": outcome.manifest["run_id"],
            "run_directory": outcome.manifest["output_directory"],
            "best_epoch": outcome.diagnostics["best_epoch"],
            "epochs_completed": outcome.diagnostics["epochs_completed"],
            "final_train_weighted_loss": outcome.diagnostics[
                "final_train_weighted_loss"
            ],
            "restored_best_checkpoint_train_weighted_loss": outcome.diagnostics[
                "restored_best_checkpoint_train_weighted_loss"
            ],
            "selection_active_endpoint_loss": outcome.diagnostics[
                "selection_active_endpoint_loss"
            ],
            "selection_all_window_weighted_loss": outcome.diagnostics[
                "selection_all_window_weighted_loss"
            ],
            "active_endpoint_improvement_vs_zero": outcome.diagnostics[
                "active_endpoint_improvement_vs_zero"
            ],
            "all_window_improvement_vs_zero": outcome.diagnostics[
                "all_window_improvement_vs_zero"
            ],
            "latent_collapse": outcome.diagnostics["latent_collapse"],
            "runtime": outcome.diagnostics["runtime"],
        }
        for seed, outcome in outcomes.items()
    }
    generated_at = datetime.now(timezone.utc).isoformat()
    acceptance_report = {
        "report_type": "layer2_acceptance_report",
        "generated_at_utc": generated_at,
        "root_run_id": root_run_id,
        "config_version": config.raw["layer2_config_version"],
        "contract_version": config.contract.get("contract_version"),
        "layer2_contract_version": config.contract["layer2"].get("contract_version"),
        "frozen_config_sha256": frozen_config_sha256,
        "contract_sha256": contract_sha256,
        "feature_order_hash": feature_order_hash(config.feature_columns),
        "schema_hash": config.preprocessing["schema_hash"],
        "dataset_version": config.preprocessing["input_dataset_version"],
        "transform_implementation_version": config.preprocessing[
            "transform_implementation_version"
        ],
        "verified_artifact_hashes": data.verified_artifact_hashes,
        "selection_summary": data.selection_summary,
        "selection_interval": {
            "window_end_start": config.selection["window_end_start"],
            "window_end_end": config.selection["window_end_end"],
        },
        "all_zero_baseline": baseline,
        "acceptance": acceptance,
        "per_seed_diagnostics": {
            str(seed): diagnostics
            for seed, diagnostics in seed_diagnostics.items()
        },
        "threshold_dependency": config.raw["threshold_dependency"],
        "score_1_limitation": SCORE_1_LIMITATION,
        "user_identifiers_in_aggregate_reports": False,
        "no_attack_label_metrics_included": True,
    }
    acceptance_path = run_dir / "layer2_acceptance_report.json"
    _write_json(acceptance_path, acceptance_report)

    total_wall_seconds = time.perf_counter() - total_started
    root_manifest = {
        "manifest_type": "layer2_run_manifest",
        "run_id": root_run_id,
        "created_at_utc": generated_at,
        "git": git_state.to_dict(),
        "config": {
            "path": _relative_or_absolute(config.path, config.root),
            "sha256": frozen_config_sha256,
            "layer2_config_version": config.raw["layer2_config_version"],
            "status": config.raw["status"],
        },
        "contract": {
            "path": _relative_or_absolute(config.contract_path, config.root),
            "sha256": contract_sha256,
            "contract_version": config.contract.get("contract_version"),
            "layer2_contract_version": config.contract["layer2"].get(
                "contract_version"
            ),
        },
        "preprocessing": {
            "input_dataset_version": config.preprocessing["input_dataset_version"],
            "transform_implementation_version": config.preprocessing[
                "transform_implementation_version"
            ],
            "schema_hash": config.preprocessing["schema_hash"],
            "feature_order_hash": config.preprocessing["feature_order_hash"],
            "feature_order_hash_recomputed": feature_order_hash(
                config.feature_columns
            ),
            "verified_artifact_hashes": data.verified_artifact_hashes,
            "report_hashes": data.report_hashes,
            "test_artifacts_verified_or_loaded": False,
        },
        "architecture": config.architecture,
        "optimizer": {
            "type": config.training["optimizer"],
            "learning_rate": float(config.training["learning_rate"]),
            "weight_decay": float(config.training["weight_decay"]),
            "gradient_clip_norm": float(config.training["gradient_clip_norm"]),
        },
        "loss": config.loss,
        "training_config": {
            "batch_size": int(config.training["batch_size"]),
            "max_epochs": int(config.training["max_epochs"]),
            "early_stopping_patience": int(
                config.training["early_stopping_patience"]
            ),
            "huber_delta": float(config.training["huber_delta"]),
            "inactive_day_weight": float(config.training["inactive_day_weight"]),
            "latent_size": int(config.training["latent_size"]),
            "positional_embedding_size": int(
                config.training["positional_embedding_size"]
            ),
            "seeds": list(config.seeds),
            "downstream_seed": int(config.downstream_seed),
            "deterministic": bool(config.training["deterministic"]),
            "dataloader": config.training["dataloader"],
        },
        "score_1": config.raw["score_1"],
        "selection": config.selection,
        "acceptance_criteria": config.acceptance_criteria,
        "threshold_dependency": config.raw["threshold_dependency"],
        "environment": environment,
        "data": {
            "train_sequence_window_count": int(len(data.train_dataset)),
            "selection_window_count": int(len(data.selection_dataset)),
            "selection_active_final_day_window_count": int(
                len(data.active_selection_dataset)
            ),
            "selection_summary": data.selection_summary,
            "all_zero_baseline": baseline,
        },
        "seed_runs": per_seed_manifest_summary,
        "seed_run_order": [int(seed) for seed in config.seeds],
        "acceptance": {
            "overall_passed": acceptance["overall_passed"],
            "failed_criteria": acceptance["failed_criteria"],
            "all_five_seeds_present": acceptance["all_five_seeds_present"],
            "criteria_passed": {
                key: value["passed"]
                for key, value in acceptance["criteria"].items()
            },
            "report_file": acceptance_path.name,
            "summary_file": "layer2_summary.md",
        },
        "runtime": {
            "total_wall_seconds": float(total_wall_seconds),
            "peak_cpu_working_set_bytes": _peak_process_memory_bytes(),
            "evaluation_batch_size": int(DEFAULT_EVALUATION_BATCH_SIZE),
        },
        "artifacts": {
            "run_directory": str(run_dir),
            "per_seed_required_files": list(REQUIRED_PER_SEED_FILES),
            "run_level_files": [
                "frozen_config.yaml",
                "run_manifest.json",
                "layer2_acceptance_report.json",
                "layer2_summary.md",
            ],
            "acceptance_report_sha256": sha256_file(acceptance_path),
        },
        "limitations": {
            "score_1": SCORE_1_LIMITATION,
            "all_window_metric_is_secondary_only": True,
            "alert_budget_status": config.raw["threshold_dependency"][
                "alert_budget_status"
            ],
            "determinism": environment["determinism"]["limitations"],
        },
        "user_identifiers_in_aggregate_manifest": False,
    }
    summary_path = run_dir / "layer2_summary.md"
    _write_summary_markdown(
        summary_path,
        acceptance_report=acceptance_report,
        root_manifest=root_manifest,
        seed_diagnostics=seed_diagnostics,
    )
    root_manifest["artifacts"]["summary_sha256"] = sha256_file(summary_path)
    _write_json(run_dir / "run_manifest.json", root_manifest)

    return {
        "run_dir": str(run_dir),
        "run_id": root_run_id,
        "acceptance_report": acceptance_report,
        "manifest_path": str(run_dir / "run_manifest.json"),
        "summary_path": str(summary_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train and evaluate the frozen Layer 2 BiLSTM autoencoder."
    )
    parser.add_argument(
        "--config",
        default="configs/temporal_autoencoder.yaml",
        help="Frozen Layer 2 configuration path.",
    )
    parser.add_argument(
        "--output-root",
        default=None,
        help="Override configured run output root.",
    )
    parser.add_argument(
        "--run-id",
        default=None,
        help="Optional unique run id; refuses to overwrite an existing directory.",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Device override: auto, cpu, cuda, or cuda:N.",
    )
    args = parser.parse_args()
    result = run_autoencoder_pretraining(
        args.config,
        output_root=args.output_root,
        run_id=args.run_id,
        device=args.device,
    )
    acceptance = result["acceptance_report"]["acceptance"]
    print(f"Run directory: {result['run_dir']}")
    print(
        "Acceptance report: "
        + str(Path(result["run_dir"]) / "layer2_acceptance_report.json")
    )
    print(
        "OVERALL ACCEPTANCE: "
        + ("PASS" if acceptance["overall_passed"] else "FAIL")
    )
    if acceptance["failed_criteria"]:
        print(f"Failed criteria: {acceptance['failed_criteria']}")


if __name__ == "__main__":
    main()
