import inspect
import json
import math

import numpy as np
import pandas as pd
import pytest
import torch

from insider_threat_detection.evaluation import metrics as metrics_module
from insider_threat_detection.evaluation import scoring as scoring_module
from insider_threat_detection.models.bilstm_autoencoder import BiLSTMAutoencoder
from insider_threat_detection.training import unsupervised as unsupervised_module
from insider_threat_detection.training.unsupervised import (
    CHECKPOINT_PATH,
    TRAIN_FEATURES_PATH,
    ClusterCollapseError,
    StudentTClustering,
    _save_idec_checkpoint,
    _select_cluster_count,
    build_cluster_reference,
    compute_feature_order_hash,
    fit_idec,
    run_idec_smoke_test,
    score_clusters_from_latents,
    score_sequences,
    train_autoencoder,
    validate_cluster_health,
)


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


def test_idec_kl_is_pq_direction_with_detached_target_and_q_gradient():
    from insider_threat_detection.training.idec_objective import (
        compute_dec_target_distribution,
        kl_divergence_pq,
    )

    q = torch.tensor(
        [[0.2, 0.8, 0.0], [0.6, 0.4, 0.0], [0.1, 0.2, 0.7]],
        dtype=torch.float64,
    )
    p_expected = compute_dec_target_distribution(q)
    frequencies = q.sum(dim=0, keepdim=True)
    numerator = q.pow(2) / frequencies
    p_manual = numerator / numerator.sum(dim=1, keepdim=True)
    assert torch.allclose(p_expected, p_manual, atol=1e-12)
    assert torch.allclose(p_expected.sum(dim=1), torch.ones(3, dtype=torch.float64))
    assert p_expected.requires_grad is False

    p = torch.tensor(
        [[0.7, 0.2, 0.1], [0.1, 0.6, 0.3]],
        dtype=torch.float64,
        requires_grad=True,
    )
    q_model = torch.tensor(
        [[0.5, 0.3, 0.2], [0.2, 0.5, 0.3]],
        dtype=torch.float64,
        requires_grad=True,
    )
    loss = kl_divergence_pq(p, q_model)
    expected = (
        p.detach()
        * (torch.log(p.detach()) - torch.log(q_model))
    ).sum(dim=1).mean()
    assert torch.allclose(loss, expected, atol=1e-12)
    loss.backward()
    assert p.grad is None
    assert q_model.grad is not None
    assert torch.isfinite(q_model.grad).all()
    assert torch.any(q_model.grad.abs() > 0)

    q_target = q_model.detach().clone().requires_grad_(True)
    p_from_q = compute_dec_target_distribution(q_target)
    assert p_from_q.requires_grad is False
    detached_loss = kl_divergence_pq(p_from_q, q_target.detach())
    assert torch.isfinite(detached_loss)
    assert torch.allclose(
        p_from_q.sum(dim=1),
        torch.ones(p_from_q.shape[0], dtype=torch.float64),
        atol=1e-12,
    )
    assert torch.allclose(
        kl_divergence_pq(p.detach(), q_model.detach()),
        expected.detach(),
        atol=1e-12,
    )
    reverse = kl_divergence_pq(q_model.detach(), p.detach())
    assert not torch.allclose(expected.detach(), reverse, atol=1e-6)


def test_idec_student_t_soft_assign_sharpened_target_and_kl():
    torch.manual_seed(11)
    clustering = StudentTClustering(n_clusters=4, latent_size=3, alpha=1.0)
    latents = torch.randn(12, 3)
    q = clustering.soft_assign(latents)
    assert q.shape == (12, 4)
    assert torch.isfinite(q).all()
    assert torch.allclose(q.sum(dim=1), torch.ones(12), atol=1e-6)
    assert (q >= 0).all()
    p = clustering.sharpened_target(q)
    assert p.shape == q.shape
    assert torch.isfinite(p).all()
    assert torch.allclose(p.sum(dim=1), torch.ones(12), atol=1e-6)
    # Sharpening concentrates mass relative to the soft assignment.
    assert (
        float(
            (p.max(dim=1).values - q.max(dim=1).values).detach().mean()
        )
        >= 0.0
    )
    kl = clustering.kl_divergence(p, q)
    assert torch.isfinite(kl)
    assert float(kl.detach()) >= -1e-5
    nearest, squared = clustering.nearest_cluster(latents)
    assert nearest.shape == (12,)
    assert squared.shape == (12,)
    assert (squared >= 0).all()
    with pytest.raises(ValueError):
        clustering.initialize_centers(np.zeros((3, 3), dtype=np.float32))
    with pytest.raises(ValueError):
        StudentTClustering(n_clusters=1, latent_size=3)


def test_idec_collapse_detection_fails_loudly():
    healthy = np.array([0, 1, 2, 3, 0, 1, 2, 3])
    health = validate_cluster_health(healthy, 4)
    assert health["active_clusters"] == 4
    assert health["dead_clusters"] == 0
    assert health["cluster_counts"] == [2, 2, 2, 2]

    with pytest.raises(ClusterCollapseError):
        validate_cluster_health(np.zeros(100, dtype=np.int64), 4)
    with pytest.raises(ClusterCollapseError):
        validate_cluster_health(
            np.array([0] * 99 + [1], dtype=np.int64),
            4,
            max_single_cluster_share=0.95,
        )
    with pytest.raises(ValueError):
        validate_cluster_health(np.array([0, 1, 4]), 4)
    with pytest.raises(ValueError):
        validate_cluster_health(np.array([], dtype=np.int64), 4)


def test_cluster_count_selection_is_label_free_deterministic_and_support_aware():
    rng = np.random.default_rng(3)
    centers = np.array(
        [[0.0, 0.0, 0.0, 0.0], [8.0, 0.0, 0.0, 0.0], [0.0, 8.0, 0.0, 0.0]]
    )
    train = np.concatenate(
        [center + rng.normal(scale=0.3, size=(200, 4)) for center in centers]
    ).astype(np.float32)
    validation = np.concatenate(
        [center + rng.normal(scale=0.3, size=(80, 4)) for center in centers]
    ).astype(np.float32)
    result = _select_cluster_count(
        train,
        validation,
        candidates=(2, 3, 4),
        seed=42,
        min_cluster_count=20,
        silhouette_sample_size=120,
    )
    assert result["n_clusters"] == 3
    assert np.asarray(result["selected_centers"]).shape == (3, 4)
    assert "labels" not in str(result["criterion"]).lower()
    repeat = _select_cluster_count(
        train,
        validation,
        candidates=(2, 3, 4),
        seed=42,
        min_cluster_count=20,
        silhouette_sample_size=120,
    )
    assert repeat["n_clusters"] == result["n_clusters"]
    np.testing.assert_allclose(
        np.asarray(repeat["selected_centers"]),
        np.asarray(result["selected_centers"]),
    )
    unsupported = _select_cluster_count(
        train,
        validation,
        candidates=(2, 3),
        seed=42,
        min_cluster_count=500,
        silhouette_sample_size=120,
    )
    assert unsupported["required_train_cluster_support"] == 500
    assert all(not row["eligible"] for row in unsupported["candidates"])


def test_cluster_reference_is_train_derived_with_global_fallback_and_no_small_cluster_penalty():
    rng = np.random.default_rng(5)
    centers = np.array(
        [[0.0, 0.0], [10.0, 0.0], [20.0, 0.0]], dtype=np.float32
    )
    large_a = centers[0] + rng.normal(scale=0.2, size=(400, 2))
    large_c = centers[2] + rng.normal(scale=0.2, size=(400, 2))
    small_b = centers[1] + rng.normal(scale=0.2, size=(5, 2))
    train = np.concatenate([large_a, large_c, small_b]).astype(np.float32)
    reference = build_cluster_reference(train, centers, min_support=50)
    assert reference["cluster_support"] == [400, 5, 400]
    assert reference["cluster_global_fallback"] == [False, True, False]
    assert reference["cluster_medians"][1] == reference["global_median"]
    assert reference["cluster_scales"][1] == reference["global_scale"]
    assert reference["cluster_medians"][0] != reference["cluster_medians"][2]
    ids, distances, scores = score_clusters_from_latents(train, centers, reference)
    assert scores.shape == (len(train),)
    assert np.isfinite(scores).all()
    assert np.isfinite(distances).all()
    # Small-cluster windows use the global fallback and are not labelled
    # anomalous merely because their cluster is small.
    small_scores = scores[ids == 1]
    assert np.median(np.abs(small_scores)) < 1.0
    # Higher distance from the assigned center yields a higher anomaly score.
    near = centers[0] + np.array([[0.0, 0.0]], dtype=np.float32)
    far = centers[0] + np.array([[3.0, 0.0]], dtype=np.float32)
    _, _, near_score = score_clusters_from_latents(near, centers, reference)
    _, _, far_score = score_clusters_from_latents(far, centers, reference)
    assert np.isfinite(near_score).all() and np.isfinite(far_score).all()
    assert float(far_score[0]) > float(near_score[0])


def _synthetic_sequences(seed: int = 13) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    patterns = rng.normal(scale=2.0, size=(3, 7, 6)).astype(np.float32)
    train_parts = []
    validation_parts = []
    for pattern in patterns:
        train_parts.append(
            pattern[None, :, :]
            + rng.normal(scale=0.25, size=(50, 7, 6)).astype(np.float32)
        )
        validation_parts.append(
            pattern[None, :, :]
            + rng.normal(scale=0.25, size=(20, 7, 6)).astype(np.float32)
        )
    return (
        np.concatenate(train_parts, axis=0).astype(np.float32),
        np.concatenate(validation_parts, axis=0).astype(np.float32),
    )


def test_idec_synthetic_end_to_end_checkpoint_roundtrip(tmp_path):
    train_sequences, validation_sequences = _synthetic_sequences()
    torch.manual_seed(17)
    model = BiLSTMAutoencoder(
        n_features=6,
        hidden_size=8,
        latent_size=4,
        num_layers=1,
        dropout=0.0,
    )
    train_autoencoder(
        model,
        train_sequences,
        epochs=2,
        batch_size=32,
        learning_rate=1e-2,
        device="cpu",
    )
    base_state_keys = set(model.state_dict())
    result = fit_idec(
        model,
        train_sequences,
        validation_sequences,
        n_clusters=None,
        cluster_candidates=(2, 3),
        epochs=2,
        batch_size=32,
        learning_rate=1e-3,
        gamma=0.1,
        alpha=1.0,
        patience=None,
        device="cpu",
        seed=42,
        cluster_min_support=5,
        silhouette_sample_size=40,
        verbose=False,
    )
    history = result["history"]
    assert result["n_clusters"] in (2, 3)
    assert result["cluster_centers"].shape == (result["n_clusters"], 4)
    assert np.isfinite(result["cluster_centers"]).all()
    assert len(history["train_total_loss"]) == 2
    assert len(history["validation_objective"]) == 2
    assert len(history["cluster_counts"]) == 2
    assert len(history["active_clusters"]) == 2
    assert len(history["dead_clusters"]) == 2
    assert len(history["validation_cluster_counts"]) == 2
    assert history["best_epoch"] in (1, 2)
    assert math.isfinite(result["best_validation_objective"])
    assert result["best_validation_objective"] <= min(
        history["validation_objective"]
    ) + 1e-6
    assert set(model.state_dict()) == base_state_keys
    clustering = result["clustering"]
    assert set(clustering.state_dict()) == {"centers"}
    reference = result["cluster_reference"]
    assert np.isfinite(reference["global_scale"])
    assert reference["global_scale"] > 0
    train_latents = unsupervised_module.extract_latents(
        model, train_sequences, batch_size=32, device="cpu"
    )
    _, _, scores = score_clusters_from_latents(
        train_latents,
        result["cluster_centers"],
        reference,
    )
    assert scores.shape == (len(train_sequences),)
    assert np.isfinite(scores).all()

    feature_order = [f"feature_{index}" for index in range(6)]
    feature_hash = compute_feature_order_hash(feature_order)
    checkpoint_path = tmp_path / "idec_best.pt"
    model_config = {
        "n_features": 6,
        "hidden_size": 8,
        "latent_size": 4,
        "num_layers": 1,
        "dropout": 0.0,
    }
    training_config = {
        "epochs_requested": 2,
        "epochs_completed": 2,
        "batch_size": 32,
        "learning_rate": 1e-3,
        "weight_decay": 1e-5,
        "gamma": 0.1,
        "alpha": 1.0,
        "gamma_placeholder": None,
    }
    _save_idec_checkpoint(
        model,
        clustering,
        checkpoint_path,
        model_config=model_config,
        cluster_reference=reference,
        cluster_selection=result["cluster_selection"],
        training_config=training_config,
        best_epoch=int(result["best_epoch"]),
        best_validation_objective=float(result["best_validation_objective"]),
        best_validation_reconstruction_loss=float(
            result["best_validation_reconstruction_loss"]
        ),
        best_validation_cluster_loss=float(
            result["best_validation_cluster_loss"]
        ),
        feature_count=6,
        sequence_length=7,
        feature_order=feature_order,
        feature_order_hash=feature_hash,
        history=history,
        seed=42,
    )
    assert checkpoint_path.is_file()
    assert not checkpoint_path.with_name(
        checkpoint_path.name + ".partial"
    ).exists()
    payload = torch.load(
        checkpoint_path, map_location="cpu", weights_only=False
    )
    required_keys = {
        "checkpoint_type",
        "model_state_dict",
        "model_config",
        "cluster_centers",
        "cluster_count",
        "cluster_alpha",
        "clustering_loss_weight",
        "cluster_selection",
        "cluster_score_reference",
        "training_config",
        "best_epoch",
        "best_validation_objective",
        "seed",
        "feature_count",
        "sequence_length",
        "feature_order",
        "feature_order_hash",
        "software_versions",
        "history",
        "labels_used",
        "test_split_loaded_or_used",
    }
    assert required_keys.issubset(payload)
    assert payload["labels_used"] is False
    assert payload["test_split_loaded_or_used"] is False
    assert payload["feature_order_hash"] == feature_hash
    assert payload["cluster_count"] == result["n_clusters"]
    assert payload["cluster_centers"].shape == (result["n_clusters"], 4)
    assert set(payload["model_state_dict"]) == base_state_keys
    assert "centers" not in payload["model_state_dict"]
    restored = BiLSTMAutoencoder(**payload["model_config"])
    restored.load_state_dict(payload["model_state_dict"], strict=True)
    assert set(restored.state_dict()) == base_state_keys
    assert "python" in payload["software_versions"]
    assert "torch" in payload["software_versions"]


def test_idec_real_data_smoke_without_test_or_labels():
    if not CHECKPOINT_PATH.is_file() or not TRAIN_FEATURES_PATH.is_file():
        pytest.skip("Real project checkpoint/data are unavailable.")
    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=False,
    )
    checkpoint_features = int(checkpoint["model_config"]["n_features"])
    sequence_features = int(np.load(TRAIN_FEATURES_PATH, mmap_mode="r").shape[-1])
    if checkpoint_features != sequence_features:
        pytest.skip(
            "Existing baseline checkpoint expects "
            f"{checkpoint_features} features but canonical Layer 1 sequences have "
            f"{sequence_features}; real-data IDEC smoke resumes after Layer 2 "
            "retrains the BiLSTM input contract."
        )
    summary = run_idec_smoke_test(
        batch_size=64,
        seed=42,
        n_clusters=4,
        epochs=1,
    )
    assert summary["test_split_loaded"] is False
    assert summary["labels_loaded"] is False
    assert math.isfinite(summary["best_validation_objective"])
    assert summary["sequence_length"] == 7
    assert summary["feature_count"] == 115


def test_idec_training_source_never_loads_test_or_incident_labels():
    source = inspect.getsource(unsupervised_module)
    assert "evaluation.metrics" not in source
    assert "insiders.csv" not in source
    assert "SEQUENCE_ROOT / \"test\"" not in source
    assert "TEST_FEATURES" not in source
    fit_source = inspect.getsource(fit_idec)
    assert "labels" not in fit_source.lower().replace("no labels", "")
    assert "test" not in fit_source.lower().replace("no test", "")


def test_scoring_checkpoint_loader_keeps_legacy_and_idec_strict_compatibility(
    tmp_path, monkeypatch
):
    torch.manual_seed(9)
    model_config = {
        "n_features": 6,
        "hidden_size": 8,
        "latent_size": 4,
        "num_layers": 1,
        "dropout": 0.0,
    }
    model = BiLSTMAutoencoder(**model_config)
    legacy_path = tmp_path / "legacy.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_config": model_config,
            "best_epoch": 1,
            "best_validation_loss": 0.5,
        },
        legacy_path,
    )
    loaded_model, legacy_checkpoint = scoring_module._load_trained_model(
        legacy_path, torch.device("cpu")
    )
    assert set(loaded_model.state_dict()) == set(model.state_dict())
    assert scoring_module._is_idec_checkpoint(legacy_checkpoint) is False
    assert legacy_checkpoint["model_config"] == model_config

    cluster = StudentTClustering(n_clusters=3, latent_size=4, alpha=1.0)
    centers = torch.randn(3, 4)
    with torch.no_grad():
        cluster.initialize_centers(centers)
    clusters = np.concatenate(
        [
            np.zeros((50, 4), dtype=np.float32),
            np.ones((50, 4), dtype=np.float32) * 3.0,
            np.ones((50, 4), dtype=np.float32) * 6.0,
        ]
    )
    reference = build_cluster_reference(
        clusters, centers.numpy(), min_support=10
    )
    feature_order = [f"feature_{index}" for index in range(6)]
    feature_hash = compute_feature_order_hash(feature_order)
    idec_path = tmp_path / "idec.pt"
    _save_idec_checkpoint(
        model,
        cluster,
        idec_path,
        model_config=model_config,
        cluster_reference=reference,
        cluster_selection={"n_clusters": 3},
        training_config={"gamma": 0.1, "alpha": 1.0},
        best_epoch=2,
        best_validation_objective=1.0,
        best_validation_reconstruction_loss=0.5,
        best_validation_cluster_loss=0.5,
        feature_count=6,
        sequence_length=7,
        feature_order=feature_order,
        feature_order_hash=feature_hash,
        history={},
        seed=42,
    )
    idec_model, idec_checkpoint = scoring_module._load_trained_model(
        idec_path, torch.device("cpu")
    )
    assert scoring_module._is_idec_checkpoint(idec_checkpoint) is True
    assert set(idec_model.state_dict()) == set(model.state_dict())
    assert idec_checkpoint["cluster_count"] == 3

    fake_report = tmp_path / "phase2_sequence_report.json"
    fake_report.write_text(
        json.dumps(
            {
                "feature_count": 6,
                "sequence_length_days": 7,
                "feature_columns": feature_order,
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        scoring_module, "SEQUENCE_REPORT_PATH", fake_report
    )
    spec = scoring_module._validate_sequence_spec(
        idec_checkpoint, clustering_enabled=True
    )
    assert spec["feature_count"] == 6
    assert spec["feature_order_hash"] == feature_hash
    bad = dict(idec_checkpoint)
    bad["feature_order_hash"] = "wrong-hash"
    with pytest.raises(ValueError):
        scoring_module._validate_sequence_spec(
            bad, clustering_enabled=True
        )


def _bilstm_rows(
    users: list[str],
    starts: list[str],
    ends: list[str],
    anomaly: list[float],
    *,
    cluster: list[float | None] | None = None,
) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "sequence_index": list(range(len(users))),
            "user_id": users,
            "window_start_date": starts,
            "window_end_date": ends,
            "end_day_has_observed_events": True,
            "anomaly_score": anomaly,
        }
    )
    if cluster is not None:
        frame["cluster_score"] = cluster
    return frame


def _profile_rows(
    users: list[str],
    starts: list[str],
    ends: list[str],
    scores: list[float | None],
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "user_id": users,
            "window_start_date": starts,
            "window_end_date": ends,
            "profile_score": scores,
        }
    )


def test_fusion_left_join_preserves_windows_and_records_missing_channels():
    bilstm = _bilstm_rows(
        ["u1", "u1", "u2", "u2"],
        ["2024-01-01", "2024-01-08", "2024-01-01", "2024-01-08"],
        ["2024-01-07", "2024-01-14", "2024-01-07", "2024-01-14"],
        [0.1, 0.2, 0.3, 0.4],
    )
    profile = _profile_rows(
        ["u1", "u1", "u2"],
        ["2024-01-01", "2024-01-08", "2024-01-01"],
        ["2024-01-07", "2024-01-14", "2024-01-07"],
        [0.5, None, 0.8],
    )
    prepared, summary = scoring_module._prepare_channel_frame(
        bilstm,
        profile,
        split="test",
        clustering_enabled=False,
    )
    assert len(prepared) == 4
    assert prepared["bilstm_available"].tolist() == [True] * 4
    assert prepared["profile_available"].tolist() == [
        True,
        False,
        True,
        False,
    ]
    assert summary["total_windows"] == 4
    assert summary["profile_matched_rows"] == 3
    assert summary["profile_unmatched_rows"] == 1
    assert summary["profile_windows_available"] == 2
    assert summary["profile_missing_score_rows"] == 1
    assert summary["windows_with_all_channels"] == 2
    assert summary["windows_with_any_channel_missing"] == 2
    assert prepared["cluster_available"].tolist() == [False] * 4


def test_personal_profile_group_evidence_survives_layer5_merge():
    bilstm = _bilstm_rows(
        ["u1", "u1", "u2", "u2"],
        ["2024-01-01", "2024-01-08", "2024-01-01", "2024-01-08"],
        ["2024-01-07", "2024-01-14", "2024-01-07", "2024-01-14"],
        [0.1, 0.2, 0.3, 0.4],
    )
    profile = _profile_rows(
        ["u1", "u1", "u2"],
        ["2024-01-01", "2024-01-08", "2024-01-01"],
        ["2024-01-07", "2024-01-14", "2024-01-07"],
        [0.5, None, 0.8],
    )
    profile["occurrence_logon_percentile_window_score"] = [0.75, 0.25, None]
    profile["occurrence_logon_percentile_window_available"] = [
        True, True, False,
    ]
    profile["magnitude_logon_window_score"] = [0.4, 0.8, 0.1]
    profile["magnitude_logon_window_available"] = [True, False, True]
    profile["occurrence_family_count_logon_window_mean"] = [1.5, 2.0, np.nan]

    prepared, summary = scoring_module._prepare_channel_frame(
        bilstm,
        profile,
        split="test",
        clustering_enabled=False,
    )

    assert len(prepared) == 4
    np.testing.assert_allclose(
        prepared["occurrence_logon_percentile_window_score"].to_numpy(
            dtype=float
        ),
        [0.75, 0.25, np.nan, np.nan],
        equal_nan=True,
    )
    assert prepared[
        "occurrence_logon_percentile_window_available"
    ].tolist() == [True, True, False, False]
    np.testing.assert_allclose(
        prepared["magnitude_logon_window_score"].to_numpy(dtype=float),
        [0.4, 0.8, 0.1, np.nan],
        equal_nan=True,
    )
    assert prepared["magnitude_logon_window_available"].tolist() == [
        True, False, True, False,
    ]
    np.testing.assert_allclose(
        prepared["occurrence_family_count_logon_window_mean"].to_numpy(
            dtype=float
        ),
        [1.5, 2.0, np.nan, np.nan],
        equal_nan=True,
    )
    assert "profile_available" in prepared.columns
    assert summary["profile_matched_rows"] == 3


def test_load_profile_windows_preserves_group_evidence(tmp_path, monkeypatch):
    profile = _profile_rows(
        ["u1", "u2"],
        ["2024-02-01", "2024-02-01"],
        ["2024-02-07", "2024-02-07"],
        [0.3, 0.8],
    )
    profile["occurrence_logon_percentile_window_score"] = [0.6, None]
    profile["occurrence_logon_percentile_window_available"] = [True, False]
    profile["magnitude_logon_window_score"] = [0.4, 0.2]
    profile["magnitude_logon_window_available"] = [True, True]
    profile["occurrence_family_count_logon_window_mean"] = [2.0, None]
    profile = profile.rename(
        columns={"profile_score": "personal_window_score"}
    )
    profile_path = tmp_path / "profile_test.csv.gz"
    profile.to_csv(profile_path, index=False, compression="gzip")
    monkeypatch.setitem(
        scoring_module.PERSONAL_PROFILE_WINDOW_FILES,
        "test",
        profile_path,
    )

    loaded, metadata = scoring_module._load_profile_windows("test")

    assert loaded is not None
    assert metadata["profile_group_evidence_available"] is True
    assert "occurrence_logon_percentile_window_score" in metadata[
        "profile_group_evidence_columns"
    ]
    assert loaded["occurrence_logon_percentile_window_available"].tolist() == [
        True, False,
    ]
    np.testing.assert_allclose(
        loaded["occurrence_logon_percentile_window_score"].to_numpy(
            dtype=float
        ),
        [0.6, np.nan],
        equal_nan=True,
    )
    np.testing.assert_allclose(
        loaded["occurrence_family_count_logon_window_mean"].to_numpy(
            dtype=float
        ),
        [2.0, np.nan],
        equal_nan=True,
    )
    assert float(loaded["profile_score"].iloc[0]) == pytest.approx(0.3)


def test_fusion_legacy_50_50_matches_legacy_formula_and_single_threshold_system():
    validation = _bilstm_rows(
        ["u1"] * 6,
        [f"2024-01-{day:02d}" for day in (1, 2, 3, 4, 5, 6)],
        [f"2024-01-{day + 6:02d}" for day in (1, 2, 3, 4, 5, 6)],
        [0.1, 0.4, 0.2, 0.8, 0.5, 0.3],
    )
    validation_profile = _profile_rows(
        ["u1"] * 6,
        [f"2024-01-{day:02d}" for day in (1, 2, 3, 4, 5, 6)],
        [f"2024-01-{day + 6:02d}" for day in (1, 2, 3, 4, 5, 6)],
        [0.2, 0.9, 0.1, 0.4, 0.7, 0.3],
    )
    config = scoring_module._fusion_config(False)
    prepared_validation, _ = scoring_module._prepare_channel_frame(
        validation,
        validation_profile,
        split="validation",
        clustering_enabled=False,
    )
    references = scoring_module._validation_references(
        prepared_validation, clustering_enabled=False
    )
    coverage = {
        "bilstm": float(prepared_validation["bilstm_available"].mean()),
        "profile": float(prepared_validation["profile_available"].mean()),
        "cluster": 0.0,
    }
    weights = scoring_module._resolve_weights(config, coverage)
    assert weights == {"bilstm": 0.5, "profile": 0.5}
    validation_fused, _ = scoring_module._fuse_prepared_frame(
        prepared_validation,
        weights=weights,
        references=references,
        thresholds=None,
        clustering_enabled=False,
    )
    thresholds = {
        f"q{quantile * 100:g}": float(
            np.quantile(validation_fused["combined_score"], quantile)
        )
        for quantile in scoring_module.HYBRID_QUANTILES
    }
    for name, threshold in thresholds.items():
        validation_fused[f"hybrid_alert_{name}"] = (
            validation_fused["combined_score"] >= threshold
        )

    test = _bilstm_rows(
        ["u1", "u1", "u2", "u2"],
        ["2024-02-01", "2024-02-02", "2024-02-01", "2024-02-02"],
        ["2024-02-07", "2024-02-08", "2024-02-07", "2024-02-08"],
        [0.2, 0.9, 0.4, 0.7],
    )
    test_profile = _profile_rows(
        ["u1", "u1", "u2"],
        ["2024-02-01", "2024-02-02", "2024-02-01"],
        ["2024-02-07", "2024-02-08", "2024-02-07"],
        [0.3, 0.6, 0.1],
    )
    prepared_test, _ = scoring_module._prepare_channel_frame(
        test,
        test_profile,
        split="test",
        clustering_enabled=False,
    )
    fused, summary = scoring_module._fuse_prepared_frame(
        prepared_test,
        weights=weights,
        references=references,
        thresholds=thresholds,
        clustering_enabled=False,
    )
    assert len(fused) == 4
    matched = fused["profile_available"].to_numpy()
    expected_matched = (
        0.5 * fused.loc[matched, "bilstm_rank"].to_numpy()
        + 0.5 * fused.loc[matched, "profile_rank"].to_numpy()
    )
    np.testing.assert_allclose(
        fused.loc[matched, "combined_score"].to_numpy(),
        expected_matched,
    )
    missing = ~matched
    np.testing.assert_allclose(
        fused.loc[missing, "combined_score"].to_numpy(),
        fused.loc[missing, "bilstm_rank"].to_numpy(),
    )
    assert np.isfinite(fused["combined_score"]).all()
    alert_columns = [
        column
        for column in fused.columns
        if column.startswith("hybrid_alert_")
    ]
    assert set(alert_columns) == {
        "hybrid_alert_q90",
        "hybrid_alert_q95",
        "hybrid_alert_q97.5",
    }
    assert "combined_score" in fused.columns
    assert "fused_score" not in fused.columns
    assert summary["effective_weights_before_row_normalization"] == weights
    assert "combined_score_min" in summary


def test_fusion_idec_weights_are_non_equal_and_normalize_over_available_channels():
    validation = _bilstm_rows(
        ["u1"] * 4,
        [f"2024-01-{day:02d}" for day in (1, 2, 3, 4)],
        [f"2024-01-{day + 6:02d}" for day in (1, 2, 3, 4)],
        [0.1, 0.2, 0.3, 0.4],
        cluster=[1.0, 2.0, 3.0, 4.0],
    )
    validation_profile = _profile_rows(
        ["u1", "u1"],
        ["2024-01-01", "2024-01-02"],
        ["2024-01-07", "2024-01-08"],
        [0.5, 0.6],
    )
    config = scoring_module._fusion_config(True)
    prepared_validation, _ = scoring_module._prepare_channel_frame(
        validation,
        validation_profile,
        split="validation",
        clustering_enabled=True,
    )
    references = scoring_module._validation_references(
        prepared_validation, clustering_enabled=True
    )
    assert set(references) == {"bilstm", "profile", "cluster"}
    coverage = {
        "bilstm": float(prepared_validation["bilstm_available"].mean()),
        "profile": float(prepared_validation["profile_available"].mean()),
        "cluster": float(prepared_validation["cluster_available"].mean()),
    }
    assert coverage["profile"] == 0.5
    weights = scoring_module._resolve_weights(config, coverage)
    assert weights["bilstm"] == pytest.approx(0.45)
    assert weights["profile"] == pytest.approx(0.15)
    assert weights["cluster"] == pytest.approx(0.25)
    assert len(set(weights.values())) > 1
    assert weights["profile"] < config["base_weights"]["profile"]

    test = _bilstm_rows(
        ["u1", "u1", "u2"],
        ["2024-02-01", "2024-02-02", "2024-02-01"],
        ["2024-02-07", "2024-02-08", "2024-02-07"],
        [0.2, 0.9, 0.4],
        cluster=[1.5, 2.5, None],
    )
    test_profile = _profile_rows(
        ["u1"],
        ["2024-02-01"],
        ["2024-02-07"],
        [0.3],
    )
    prepared_test, _ = scoring_module._prepare_channel_frame(
        test,
        test_profile,
        split="test",
        clustering_enabled=True,
    )
    assert len(prepared_test) == 3
    fused, _ = scoring_module._fuse_prepared_frame(
        prepared_test,
        weights=weights,
        references=references,
        thresholds={"q90": 0.5},
        clustering_enabled=True,
    )
    assert np.isfinite(fused["combined_score"]).all()
    assert "cluster_rank" in fused.columns
    # Row 0: all three channels available.
    row_all = fused.iloc[0]
    expected_all = (
        weights["bilstm"] * row_all["bilstm_rank"]
        + weights["profile"] * row_all["profile_rank"]
        + weights["cluster"] * row_all["cluster_rank"]
    ) / sum(weights.values())
    assert float(row_all["combined_score"]) == pytest.approx(expected_all)
    # Row 1: profile missing -> renormalize over BiLSTM + cluster.
    row_no_profile = fused.iloc[1]
    expected_no_profile = (
        weights["bilstm"] * row_no_profile["bilstm_rank"]
        + weights["cluster"] * row_no_profile["cluster_rank"]
    ) / (weights["bilstm"] + weights["cluster"])
    assert float(row_no_profile["combined_score"]) == pytest.approx(
        expected_no_profile
    )
    # Row 2: profile and cluster missing -> BiLSTM only.
    row_bilstm_only = fused.iloc[2]
    assert float(row_bilstm_only["combined_score"]) == pytest.approx(
        float(row_bilstm_only["bilstm_rank"])
    )


def test_integrate_personal_profile_writes_without_dropping_missing_profile(
    tmp_path, monkeypatch
):
    bilstm = _bilstm_rows(
        ["u1", "u1", "u2", "u2"],
        ["2024-02-01", "2024-02-02", "2024-02-01", "2024-02-02"],
        ["2024-02-07", "2024-02-08", "2024-02-07", "2024-02-08"],
        [0.2, 0.9, 0.4, 0.7],
    )
    bilstm.to_csv(
        tmp_path / "anomaly_scores_test.csv.gz",
        index=False,
        compression="gzip",
    )
    profile = _profile_rows(
        ["u1", "u2"],
        ["2024-02-01", "2024-02-01"],
        ["2024-02-07", "2024-02-07"],
        [0.3, 0.8],
    )
    profile_path = tmp_path / "profile_test.csv.gz"
    profile.rename(
        columns={"profile_score": "personal_window_score"}
    ).to_csv(profile_path, index=False, compression="gzip")
    monkeypatch.setitem(
        scoring_module.PERSONAL_PROFILE_WINDOW_FILES,
        "test",
        profile_path,
    )
    references = {
        "bilstm": np.asarray([0.1, 0.4, 0.7], dtype=float),
        "profile": np.asarray([0.2, 0.5, 0.9], dtype=float),
    }
    thresholds = {"q90": 0.6, "q95": 0.7, "q97.5": 0.8}
    weights = {"bilstm": 0.5, "profile": 0.5}
    summary, refs, returned_thresholds, coverage = (
        scoring_module._integrate_personal_profile(
            split="test",
            output_dir=tmp_path,
            validation_bilstm_reference=references["bilstm"],
            validation_profile_reference=references["profile"],
            validation_hybrid_thresholds=thresholds,
            clustering_enabled=False,
            validation_coverage={"bilstm": 1.0, "profile": 0.5},
            validation_references=references,
            weights=weights,
        )
    )
    assert refs == references
    assert returned_thresholds == thresholds
    assert coverage == {"bilstm": 1.0, "profile": 0.5}
    output = pd.read_csv(tmp_path / "anomaly_scores_test.csv.gz")
    assert len(output) == 4
    assert summary["total_windows"] == 4
    assert summary["profile_matched_rows"] == 2
    assert summary["profile_unmatched_rows"] == 2
    assert output["profile_available"].tolist() == [
        True,
        False,
        True,
        False,
    ]
    assert np.isfinite(output["combined_score"]).all()
    for name, threshold in thresholds.items():
        column = f"hybrid_alert_{name}"
        assert column in output.columns
        np.testing.assert_array_equal(
            output[column].to_numpy(dtype=bool),
            output["combined_score"].to_numpy() >= threshold,
        )

    # A completely missing Personal Profile file must not drop windows.
    monkeypatch.setitem(
        scoring_module.PERSONAL_PROFILE_WINDOW_FILES,
        "test",
        tmp_path / "missing_profile.csv.gz",
    )
    summary_missing, _, _, _ = scoring_module._integrate_personal_profile(
        split="test",
        output_dir=tmp_path,
        validation_bilstm_reference=references["bilstm"],
        validation_profile_reference=references["profile"],
        validation_hybrid_thresholds=thresholds,
        clustering_enabled=False,
        validation_coverage={"bilstm": 1.0, "profile": 0.0},
        validation_references=references,
        weights=weights,
    )
    output_missing = pd.read_csv(tmp_path / "anomaly_scores_test.csv.gz")
    assert len(output_missing) == 4
    assert summary_missing["profile_windows_file_available"] is False
    assert output_missing["profile_available"].tolist() == [False] * 4
    np.testing.assert_allclose(
        output_missing["combined_score"].to_numpy(),
        output_missing["bilstm_rank"].to_numpy(),
    )


def test_incident_overlap_labels_are_user_specific_and_inclusive():
    windows = pd.DataFrame(
        {
            "user_id": ["u1", "u1", "u2", "u2"],
            "window_start_date": [
                "2024-01-01",
                "2024-01-08",
                "2024-01-01",
                "2024-01-08",
            ],
            "window_end_date": [
                "2024-01-07",
                "2024-01-14",
                "2024-01-07",
                "2024-01-14",
            ],
        }
    )
    incidents = pd.DataFrame(
        {
            "user": ["U1", "u1", "u2"],
            "incident_start": pd.to_datetime(
                [
                    "2024-01-07 18:00:00",
                    "2024-01-15 00:00:00",
                    "2024-01-14 00:00:00",
                ]
            ),
            "incident_end": pd.to_datetime(
                [
                    "2024-01-07 19:00:00",
                    "2024-01-16 00:00:00",
                    "2024-01-14 01:00:00",
                ]
            ),
        }
    )
    labels = metrics_module.label_windows_by_incident_overlap(
        windows, incidents
    )
    assert labels.tolist() == [True, False, False, True]
    # Same-date incident for another user must not label u1 windows.
    only_u2 = incidents.iloc[[2]].copy()
    only_u2_labels = metrics_module.label_windows_by_incident_overlap(
        windows, only_u2
    )
    assert only_u2_labels.tolist() == [False, False, False, True]


def test_load_incidents_filters_dataset_and_complete_model_metrics(tmp_path):
    labels_path = tmp_path / "insiders.csv"
    pd.DataFrame(
        {
            "dataset": ["5.2", "6.2"],
            "scenario": [1, 2],
            "details": ["x", "y"],
            "user": [" u1 ", "u2"],
            "start": ["2024-01-07 18:00:00", "2024-01-01 00:00:00"],
            "end": ["2024-01-07 19:00:00", "2024-01-02 00:00:00"],
        }
    ).to_csv(labels_path, index=False)
    incidents = metrics_module.load_incidents(labels_path, dataset="5.2")
    assert len(incidents) == 1
    assert incidents.loc[0, "user"] == "U1"

    scores = pd.DataFrame(
        {
            "user_id": ["u1", "u1", "u2", "u2"],
            "window_start_date": [
                "2024-01-01",
                "2024-01-08",
                "2024-01-01",
                "2024-01-08",
            ],
            "window_end_date": [
                "2024-01-07",
                "2024-01-14",
                "2024-01-07",
                "2024-01-14",
            ],
            "combined_score": [0.9, 0.2, 0.3, 0.8],
            "hybrid_alert_q90": [True, False, False, True],
            "hybrid_alert_q95": [True, False, False, False],
            "hybrid_alert_q97.5": [False, False, False, False],
        }
    )
    evaluation_incidents = pd.DataFrame(
        {
            "user": ["U1", "u1", "u2"],
            "incident_start": pd.to_datetime(
                ["2024-01-07", "2024-01-15", "2024-01-14"]
            ),
            "incident_end": pd.to_datetime(
                ["2024-01-07", "2024-01-16", "2024-01-14"]
            ),
        }
    )
    result = metrics_module.evaluate_complete_model_scores(
        scores, evaluation_incidents
    )
    assert result["test_windows"] == 4
    assert result["positive_windows"] == 2
    assert result["negative_windows"] == 2
    assert result["positive_users"] == 2
    assert result["total_dataset_incidents"] == 3
    assert result["incidents_overlapping_test"] == 2
    assert result["test_date_start"] == "2024-01-01"
    assert result["test_date_end"] == "2024-01-14"
    q90 = result["metrics_by_quantile"]["q90"]
    assert (q90["tp"], q90["fp"], q90["fn"], q90["tn"]) == (2, 0, 0, 2)
    assert q90["precision"] == pytest.approx(1.0)
    assert q90["recall"] == pytest.approx(1.0)
    assert q90["f1"] == pytest.approx(1.0)
    q95 = result["metrics_by_quantile"]["q95"]
    assert (q95["tp"], q95["fp"], q95["fn"], q95["tn"]) == (1, 0, 1, 2)
    assert q95["f1"] == pytest.approx(2.0 / 3.0)
    q975 = result["metrics_by_quantile"]["q97.5"]
    assert (q975["tp"], q975["fp"], q975["fn"], q975["tn"]) == (0, 0, 2, 2)
    assert q975["f1"] == pytest.approx(0.0)
    assert result["best_f1"]["quantile"] == "q90"
    assert result["best_f1"]["f1"] == pytest.approx(1.0)

    missing_alert = scores.drop(columns=["hybrid_alert_q90"])
    with pytest.raises(ValueError):
        metrics_module.evaluate_complete_model_scores(
            missing_alert, evaluation_incidents
        )
    nan_score = scores.copy()
    nan_score.loc[0, "combined_score"] = np.nan
    with pytest.raises(FloatingPointError):
        metrics_module.evaluate_complete_model_scores(
            nan_score, evaluation_incidents
        )


def test_binary_counts_and_detection_metrics_are_consistent():
    labels = np.array([1, 0, 1, 0])
    predictions = np.array([1, 1, 0, 0])
    counts = metrics_module.binary_counts(labels, predictions)
    assert counts == {"tp": 1, "fp": 1, "fn": 1, "tn": 1}
    values = metrics_module.binary_detection_metrics(
        labels, predictions.astype(float), threshold=0.5
    )
    assert values["precision"] == pytest.approx(0.5)
    assert values["recall"] == pytest.approx(0.5)
    assert values["f1"] == pytest.approx(0.5)
