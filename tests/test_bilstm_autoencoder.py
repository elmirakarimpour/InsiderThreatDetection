import torch
from insider_threat_detection.models.bilstm_autoencoder import BiLSTMAutoencoder


def test_bilstm_autoencoder_preserves_input_shape():
    model = BiLSTMAutoencoder(n_features=5, hidden_size=8, latent_size=4)
    inputs = torch.randn(3, 7, 5)
    outputs = model(inputs)
    assert outputs.shape == inputs.shape
    scores = model.anomaly_scores(inputs, outputs)
    assert scores.shape == (3,)
