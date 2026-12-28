import torch
from insider_threat_detection.models.bilstm_autoencoder import BiLSTMAutoencoder
from insider_threat_detection.training.unsupervised import StudentTClustering


def test_bilstm_autoencoder_preserves_input_shape():
    model = BiLSTMAutoencoder(n_features=5, hidden_size=8, latent_size=4)
    inputs = torch.randn(3, 7, 5)
    outputs = model(inputs)
    assert outputs.shape == inputs.shape
    scores = model.anomaly_scores(inputs, outputs)
    assert scores.shape == (3,)


def test_encode_get_latent_and_decode_preserve_reconstruction():
    torch.manual_seed(0)
    model = BiLSTMAutoencoder(
        n_features=5,
        hidden_size=8,
        latent_size=4,
        num_layers=2,
        dropout=0.1,
    )
    model.eval()
    inputs = torch.randn(3, 7, 5)
    base_keys = set(model.state_dict())
    latent = model.encode(inputs)
    alias = model.get_latent(inputs)
    decoded = model.decode(latent, inputs.size(1))
    assert latent.shape == (3, 4)
    assert torch.allclose(latent, alias)
    assert torch.allclose(decoded, model(inputs), atol=1e-6)
    assert set(model.state_dict()) == base_keys
    assert not any("cluster" in key or "center" in key for key in base_keys)
    model.train()
    inputs.requires_grad_(True)
    loss = model(inputs).pow(2).mean()
    loss.backward()
    assert inputs.grad is not None
    assert torch.isfinite(inputs.grad).all()


def test_idec_centers_live_outside_autoencoder_state_dict_and_strict_load():
    torch.manual_seed(1)
    model = BiLSTMAutoencoder(n_features=5, hidden_size=8, latent_size=4)
    clustering = StudentTClustering(n_clusters=3, latent_size=4, alpha=1.0)
    original_keys = {
        "encoder.weight_ih_l0",
        "encoder.weight_hh_l0",
        "encoder.bias_ih_l0",
        "encoder.bias_hh_l0",
        "encoder.weight_ih_l0_reverse",
        "encoder.weight_hh_l0_reverse",
        "encoder.bias_ih_l0_reverse",
        "encoder.bias_hh_l0_reverse",
        "to_latent.weight",
        "to_latent.bias",
        "from_latent.weight",
        "from_latent.bias",
        "decoder.weight_ih_l0",
        "decoder.weight_hh_l0",
        "decoder.bias_ih_l0",
        "decoder.bias_hh_l0",
        "decoder.weight_ih_l0_reverse",
        "decoder.weight_hh_l0_reverse",
        "decoder.bias_ih_l0_reverse",
        "decoder.bias_hh_l0_reverse",
        "output_layer.weight",
        "output_layer.bias",
    }
    assert set(model.state_dict()) == original_keys
    assert set(clustering.state_dict()) == {"centers"}
    assert clustering.centers.shape == (3, 4)
    restored = BiLSTMAutoencoder(n_features=5, hidden_size=8, latent_size=4)
    restored.load_state_dict(model.state_dict(), strict=True)
    state = restored.state_dict()
    assert not any("center" in key or "cluster" in key for key in state)
