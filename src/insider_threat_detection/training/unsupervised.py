from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def train_autoencoder(
    model: nn.Module,
    train_sequences: np.ndarray,
    *,
    epochs: int = 30,
    batch_size: int = 128,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-5,
    device: str | torch.device = "cpu",
) -> list[float]:
    """Train using input sequences only. This API intentionally accepts no labels."""
    values = np.asarray(train_sequences, dtype=np.float32)
    if values.ndim != 3 or len(values) == 0:
        raise ValueError("train_sequences must be a non-empty 3D array.")
    if epochs < 1 or batch_size < 1:
        raise ValueError("epochs and batch_size must be positive.")
    if not np.isfinite(values).all():
        raise ValueError("Training sequences contain NaN or infinite values.")

    target_device = torch.device(device)
    model.to(target_device)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(values)),
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    criterion = nn.MSELoss()
    history: list[float] = []

    for _ in range(epochs):
        model.train()
        running_loss = 0.0
        batches = 0
        for (batch,) in loader:
            batch = batch.to(target_device)
            optimizer.zero_grad(set_to_none=True)
            reconstruction = model(batch)
            loss = criterion(reconstruction, batch)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.detach().cpu())
            batches += 1
        history.append(running_loss / batches)
    return history


@torch.no_grad()
def score_sequences(
    model: nn.Module,
    sequences: np.ndarray,
    *,
    batch_size: int = 256,
    device: str | torch.device = "cpu",
) -> np.ndarray:
    """Compute anomaly scores without reading labels."""
    values = np.asarray(sequences, dtype=np.float32)
    if values.ndim != 3:
        raise ValueError("sequences must be a 3D array.")
    if len(values) == 0:
        return np.asarray([], dtype=np.float32)
    target_device = torch.device(device)
    model.to(target_device)
    model.eval()
    outputs = []
    for start in range(0, len(values), batch_size):
        batch = torch.from_numpy(values[start : start + batch_size]).to(target_device)
        reconstruction = model(batch)
        scores = model.anomaly_scores(batch, reconstruction)
        outputs.append(scores.cpu().numpy())
    return np.concatenate(outputs).astype(np.float32)
