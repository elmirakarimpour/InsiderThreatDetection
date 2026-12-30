from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn


CHECKPOINT_TYPE = "layer2_bilstm_autoencoder"
CHECKPOINT_FORMAT_VERSION = "layer2_bilstm_autoencoder_checkpoint_v1"


class Encoder(nn.Module):
    """One-layer bidirectional LSTM encoder with a 128 -> 32 latent projection."""

    def __init__(
        self,
        input_size: int = 115,
        hidden_size: int = 64,
        num_layers: int = 1,
        latent_size: int = 32,
    ) -> None:
        super().__init__()
        if input_size < 1 or hidden_size < 1 or latent_size < 1:
            raise ValueError("Encoder dimensions must be positive.")
        if num_layers != 1:
            raise ValueError("The frozen Layer 2 encoder must have one layer.")
        self.input_size = int(input_size)
        self.hidden_size = int(hidden_size)
        self.latent_size = int(latent_size)
        self.num_layers = int(num_layers)
        self.lstm = nn.LSTM(
            input_size=self.input_size,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=0.0,
        )
        self.latent_projection = nn.Linear(
            self.hidden_size * 2,
            self.latent_size,
        )

    def forward(self, sequences: torch.Tensor) -> torch.Tensor:
        if sequences.ndim != 3:
            raise ValueError(
                "Encoder input must have shape (batch, timesteps, features)."
            )
        if sequences.shape[-1] != self.input_size:
            raise ValueError(
                f"Encoder expected {self.input_size} features; "
                f"got {sequences.shape[-1]}."
            )
        _, (hidden, _) = self.lstm(sequences)
        # For one bidirectional layer: [-2] is forward, [-1] is backward.
        concatenated = torch.cat((hidden[-2], hidden[-1]), dim=1)
        return self.latent_projection(concatenated)


class Decoder(nn.Module):
    """One-layer unidirectional LSTM decoder with learned positional day embedding."""

    def __init__(
        self,
        latent_size: int = 32,
        positional_embedding_size: int = 8,
        sequence_length: int = 7,
        hidden_size: int = 64,
        out_features: int = 115,
    ) -> None:
        super().__init__()
        if latent_size < 1 or positional_embedding_size < 1 or sequence_length < 1:
            raise ValueError("Decoder embedding dimensions must be positive.")
        if hidden_size < 1 or out_features < 1:
            raise ValueError("Decoder hidden size and output size must be positive.")
        self.latent_size = int(latent_size)
        self.positional_embedding_size = int(positional_embedding_size)
        self.sequence_length = int(sequence_length)
        self.hidden_size = int(hidden_size)
        self.out_features = int(out_features)
        self.per_day_input_size = self.latent_size + self.positional_embedding_size
        self.positional_embedding = nn.Embedding(
            self.sequence_length,
            self.positional_embedding_size,
        )
        self.lstm = nn.LSTM(
            input_size=self.per_day_input_size,
            hidden_size=self.hidden_size,
            num_layers=1,
            batch_first=True,
            bidirectional=False,
            dropout=0.0,
        )
        self.head = nn.Linear(self.hidden_size, self.out_features)

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        if latent.ndim != 2:
            raise ValueError("Decoder latent must have shape (batch, latent_size).")
        if latent.shape[-1] != self.latent_size:
            raise ValueError(
                f"Decoder expected latent size {self.latent_size}; "
                f"got {latent.shape[-1]}."
            )
        batch_size = latent.shape[0]
        repeated = latent.unsqueeze(1).expand(-1, self.sequence_length, -1)
        positions = torch.arange(self.sequence_length, device=latent.device)
        day_embedding = self.positional_embedding(positions)
        day_embedding = day_embedding.unsqueeze(0).expand(batch_size, -1, -1)
        decoder_input = torch.cat((repeated, day_embedding), dim=-1)
        decoded, _ = self.lstm(decoder_input)
        return self.head(decoded)


class Layer2BiLSTMAutoencoder(nn.Module):
    """Frozen Layer 2 BiLSTM autoencoder.

    Forward returns ``(reconstruction, latent)`` with shapes
    ``(batch, 7, 115)`` and ``(batch, 32)``.
    """

    def __init__(
        self,
        input_size: int = 115,
        sequence_length: int = 7,
        hidden_size: int = 64,
        latent_size: int = 32,
        positional_embedding_size: int = 8,
        encoder_num_layers: int = 1,
        decoder_num_layers: int = 1,
    ) -> None:
        super().__init__()
        if encoder_num_layers != 1 or decoder_num_layers != 1:
            raise ValueError("Both encoder and decoder must have exactly one layer.")
        if sequence_length < 1:
            raise ValueError("sequence_length must be positive.")
        self.input_size = int(input_size)
        self.sequence_length = int(sequence_length)
        self.hidden_size = int(hidden_size)
        self.latent_size = int(latent_size)
        self.positional_embedding_size = int(positional_embedding_size)
        self.encoder_num_layers = int(encoder_num_layers)
        self.decoder_num_layers = int(decoder_num_layers)
        self.encoder = Encoder(
            input_size=self.input_size,
            hidden_size=self.hidden_size,
            num_layers=self.encoder_num_layers,
            latent_size=self.latent_size,
        )
        self.decoder = Decoder(
            latent_size=self.latent_size,
            positional_embedding_size=self.positional_embedding_size,
            sequence_length=self.sequence_length,
            hidden_size=self.hidden_size,
            out_features=self.input_size,
        )

    def encode(self, sequences: torch.Tensor) -> torch.Tensor:
        return self.encoder(sequences)

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        return self.decoder(latent)

    def forward(
        self,
        sequences: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if sequences.ndim != 3:
            raise ValueError(
                "Model input must have shape (batch, timesteps, features)."
            )
        if sequences.shape[1] != self.sequence_length:
            raise ValueError(
                f"Model expected {self.sequence_length} timesteps; "
                f"got {sequences.shape[1]}."
            )
        latent = self.encode(sequences)
        reconstruction = self.decode(latent)
        return reconstruction, latent

    def model_config(self) -> dict[str, int]:
        return {
            "input_size": self.input_size,
            "sequence_length": self.sequence_length,
            "hidden_size": self.hidden_size,
            "latent_size": self.latent_size,
            "positional_embedding_size": self.positional_embedding_size,
            "encoder_num_layers": self.encoder_num_layers,
            "decoder_num_layers": self.decoder_num_layers,
        }


def save_layer2_checkpoint(
    path: str | Path,
    model: Layer2BiLSTMAutoencoder,
    *,
    epoch: int,
    seed: int,
    run_id: str,
    metadata: dict[str, Any] | None = None,
    overwrite: bool = False,
) -> Path:
    """Atomically save a frozen-architecture Layer 2 checkpoint."""
    target = Path(path)
    if target.exists() and not overwrite:
        raise FileExistsError(f"Checkpoint already exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".partial")
    if partial.exists():
        raise FileExistsError(f"Partial checkpoint already exists: {partial}")
    payload: dict[str, Any] = {
        "checkpoint_type": CHECKPOINT_TYPE,
        "checkpoint_format_version": CHECKPOINT_FORMAT_VERSION,
        "model_config": model.model_config(),
        "model_state_dict": model.state_dict(),
        "epoch": int(epoch),
        "seed": int(seed),
        "run_id": str(run_id),
    }
    if metadata:
        reserved = set(payload)
        overlap = reserved & set(metadata)
        if overlap:
            raise ValueError(
                f"Checkpoint metadata overlaps reserved fields: {sorted(overlap)}"
            )
        payload.update(metadata)
    try:
        torch.save(payload, partial)
        partial.replace(target)
    except Exception:
        partial.unlink(missing_ok=True)
        raise
    return target


def load_layer2_checkpoint(
    path: str | Path,
    *,
    map_location: str | torch.device = "cpu",
) -> tuple[Layer2BiLSTMAutoencoder, dict[str, Any]]:
    """Load a Layer 2 checkpoint and restore the model with strict key matching."""
    checkpoint_path = Path(path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Layer 2 checkpoint not found: {checkpoint_path}")
    payload = torch.load(
        checkpoint_path,
        map_location=map_location,
        weights_only=False,
    )
    if not isinstance(payload, dict):
        raise ValueError("Layer 2 checkpoint must contain a dictionary.")
    if payload.get("checkpoint_type") != CHECKPOINT_TYPE:
        raise ValueError("Unexpected checkpoint type.")
    if payload.get("checkpoint_format_version") != CHECKPOINT_FORMAT_VERSION:
        raise ValueError("Unexpected checkpoint format version.")
    model_config = payload.get("model_config")
    if not isinstance(model_config, dict):
        raise ValueError("Checkpoint model_config is missing.")
    allowed = {
        "input_size",
        "sequence_length",
        "hidden_size",
        "latent_size",
        "positional_embedding_size",
        "encoder_num_layers",
        "decoder_num_layers",
    }
    unknown = set(model_config) - allowed
    if unknown:
        raise ValueError(f"Unapproved model_config keys: {sorted(unknown)}")
    model = Layer2BiLSTMAutoencoder(**model_config)
    state_dict = payload.get("model_state_dict")
    if not isinstance(state_dict, dict):
        raise ValueError("Checkpoint model_state_dict is missing.")
    model.load_state_dict(state_dict, strict=True)
    return model, payload
