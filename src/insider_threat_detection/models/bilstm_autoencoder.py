"""Legacy baseline BiLSTM autoencoder retained for compatibility with existing scoring paths."""

from __future__ import annotations

import torch
from torch import nn


class BiLSTMAutoencoder(nn.Module):
    """Sequence autoencoder. It reconstructs input behaviour without attack labels."""

    def __init__(
        self,
        n_features: int,
        hidden_size: int = 64,
        latent_size: int = 32,
        num_layers: int = 1,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if n_features < 1 or hidden_size < 1 or latent_size < 1 or num_layers < 1:
            raise ValueError("Model dimensions and num_layers must be positive.")
        effective_dropout = dropout if num_layers > 1 else 0.0
        self.encoder = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=effective_dropout,
        )
        self.to_latent = nn.Linear(hidden_size * 2, latent_size)
        self.from_latent = nn.Linear(latent_size, hidden_size * 2)
        self.decoder = nn.LSTM(
            input_size=hidden_size * 2,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=effective_dropout,
        )
        self.output_layer = nn.Linear(hidden_size * 2, n_features)

    def encode(self, sequences: torch.Tensor) -> torch.Tensor:
        """Return the 32-D latent representation without altering reconstruction."""
        if sequences.ndim != 3:
            raise ValueError("Input must have shape (batch, timesteps, features).")
        _, (hidden, _) = self.encoder(sequences)
        # Concatenate the final forward and backward states of the top layer.
        return self.to_latent(torch.cat((hidden[-2], hidden[-1]), dim=1))

    def decode(self, latent: torch.Tensor, timesteps: int) -> torch.Tensor:
        """Decode latent vectors back to a sequence reconstruction."""
        if latent.ndim != 2:
            raise ValueError("Latent must have shape (batch, latent_size).")
        if timesteps < 1:
            raise ValueError("timesteps must be positive.")
        repeated = self.from_latent(latent).unsqueeze(1).expand(-1, timesteps, -1)
        decoded, _ = self.decoder(repeated)
        return self.output_layer(decoded)

    def get_latent(self, sequences: torch.Tensor) -> torch.Tensor:
        """Backward-compatible alias for :meth:`encode`."""
        return self.encode(sequences)

    def forward(self, sequences: torch.Tensor) -> torch.Tensor:
        latent = self.encode(sequences)
        return self.decode(latent, sequences.size(1))

    @staticmethod
    def anomaly_scores(sequences: torch.Tensor, reconstruction: torch.Tensor) -> torch.Tensor:
        """Return one mean-squared reconstruction error per sequence; higher means more anomalous."""
        if sequences.shape != reconstruction.shape:
            raise ValueError("Input and reconstruction tensors must have identical shapes.")
        return (sequences - reconstruction).pow(2).mean(dim=(1, 2))
