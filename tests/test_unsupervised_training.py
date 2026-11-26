import numpy as np
from insider_threat_detection.models.bilstm_autoencoder import BiLSTMAutoencoder
from insider_threat_detection.training.unsupervised import train_autoencoder, score_sequences


def test_training_and_scoring_use_only_sequences():
    rng = np.random.default_rng(7)
    sequences = rng.normal(size=(8, 4, 3)).astype(np.float32)
    model = BiLSTMAutoencoder(n_features=3, hidden_size=4, latent_size=4)
    history = train_autoencoder(model, sequences, epochs=1, batch_size=4)
    scores = score_sequences(model, sequences, batch_size=4)
    assert len(history) == 1
    assert np.isfinite(history).all()
    assert scores.shape == (8,)
    assert np.isfinite(scores).all()
