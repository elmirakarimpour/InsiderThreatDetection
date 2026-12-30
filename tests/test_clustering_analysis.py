"""Tests for the approved Train-only PCA/K-means stability analysis."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from insider_threat_detection.training import clustering_analysis as clustering
from insider_threat_detection.training.autoencoder_config import sha256_file

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _canonical_layer2_hash(contract: dict) -> str:
    encoded = json.dumps(
        contract["layer2"], sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def test_idec_config_and_contract_record_approved_rules_and_preserve_layer2():
    config = clustering.load_clustering_analysis_config()
    contract = yaml.safe_load(
        (PROJECT_ROOT / "configs" / "experiment_contract.yaml").read_text(
            encoding="utf-8"
        )
    )
    idec_yaml = yaml.safe_load(
        (PROJECT_ROOT / "configs" / "idec.yaml").read_text(encoding="utf-8")
    )

    assert contract["contract_version"] == "1.4.0"
    assert contract["contract_lineage"]["previous_version"] == "1.3.0"
    assert (
        contract["contract_lineage"]["frozen_layer2_config_contract_file_version"]
        == "1.2.0"
    )
    assert (
        _canonical_layer2_hash(contract)
        == "ac1daf3c0a478409da10e76f1ae6a1a815408ae34d604c30b220e02c88e7ea89"
    )
    assert (
        sha256_file(PROJECT_ROOT / "configs" / "temporal_autoencoder.yaml")
        == config.layer2_config_sha256
        == "1e261037058aacb6b47a3d53a493a38e9f99fdfe35a2a600a25936585abf825b"
    )
    assert contract["idec"]["contract_version"] == config_idec_version(idec_yaml)
    assert contract["idec"]["status"] == "APPROVED_FOR_PCA_KMEANS_STABILITY_ONLY"
    assert contract["idec"]["implementation_allowed"] is True
    assert "idec_training" in contract["idec"]["blocked_steps"]
    assert contract["idec"]["training"]["execution_allowed"] is False
    assert contract["idec"]["training"]["weight_decay"] == "PENDING_APPROVAL"
    assert contract["idec"]["training"]["optimizer"] == "AdamW"
    assert contract["idec"]["training"]["learning_rates"] == {
        "encoder_and_decoder": 0.0001,
        "projection_and_cluster_centers": 0.001,
    }
    assert contract["idec"]["training"]["batch_size"] == 512
    assert contract["idec"]["training"]["max_epochs"] == 20
    assert contract["idec"]["training"]["gradient_clip_norm"] == 1.0
    assert contract["idec"]["training"]["assignment_change_stop"][
        "threshold_fraction"
    ] == 0.001
    assert contract["idec"]["training"]["assignment_change_stop"]["patience"] is None
    assert contract["idec"]["loss"]["kl_coefficient"] == 0.1
    assert contract["idec"]["loss"]["student_t_alpha"] == 1

    assert config.candidate_k == (5, 8, 10, 15)
    assert config.pca_input_dimension == 32
    assert config.pca_output_dimension == 16
    assert config.pca_center is True
    assert config.pca_whiten is False
    assert config.pca_solver == "full"
    assert config.pca_external_scaler is False
    assert config.pca_z_score is False
    assert config.kmeans_initialization == "k-means++"
    assert config.kmeans_n_init == 20
    assert config.kmeans_max_iter == 300
    assert config.kmeans_tol == 0.0001
    assert config.kmeans_algorithm == "lloyd"
    assert config.kmeans_copy_x is True
    assert config.kmeans_verbose == 0
    assert config.expected_sklearn_version == "1.9.1"
    assert config.number_of_subsamples == 5
    assert config.subsample_fraction == 0.8
    assert config.stability_threshold == 0.8
    assert config.minimum_cluster_fraction == 0.01
    assert config.maximum_cluster_fraction == 0.6
    assert config.downstream_seed == 42

    score_2 = contract["personalized_cluster_assignment_drift"]
    assert score_2["status"] == "REGISTERED_NOT_IMPLEMENTED"
    assert score_2["implementation_allowed"] is False
    assert score_2["jsd_log_base"] == 2
    assert score_2["current_assignment"]
    assert score_2["historical_reference"]["lookback_start_offset_days"] == -28
    assert score_2["historical_reference"]["lookback_end_offset_days"] == -7
    assert score_2["historical_reference"]["minimum_distinct_eligible_historical_active_user_days"] == 2
    assert score_2["unavailable_rules"]["insufficient_history"]
    assert idec_yaml["score_2_registered"]["status"] == "REGISTERED_NOT_IMPLEMENTED"
    assert idec_yaml["score_2_registered"]["implementation_allowed"] is False

    score_fusion = contract["score_fusion"]
    assert score_fusion["threshold_policy"]["alert_budget_status"] == (
        "PENDING_AUTHORITATIVE_ALERT_BUDGET"
    )
    assert score_fusion["threshold_policy"]["explicit_alert_budget"] is None
    assert score_fusion["score_availability"]["missing_score_policy"] == "PENDING_APPROVAL"
    assert score_fusion["implementation_allowed"] is False
    idec_fusion = idec_yaml["downstream_design_only"]["score_fusion"]
    assert idec_fusion["alert_budget_status"] == "PENDING_AUTHORITATIVE_ALERT_BUDGET"
    assert idec_fusion["explicit_alert_budget"] is None
    assert idec_fusion["missing_score_fusion_status"] == "PENDING_APPROVAL"
    assert idec_fusion["equal_weight_fusion_status"] == "PENDING_APPROVAL"
    assert idec_fusion["threshold_selection_status"] == "PENDING_APPROVAL" 


def config_idec_version(idec_yaml: dict) -> str:
    return str(idec_yaml["idec_config_version"])


def test_subsampling_is_deterministic_user_level_and_shared():
    active_users = np.array(
        [
            f"user-{user_index:03d}"
            for user_index in range(50)
            for _ in range((user_index % 4) + 1)
        ],
        dtype=str,
    )
    first = clustering.build_deterministic_user_subsamples(
        active_users,
        downstream_seed=42,
        number_of_subsamples=5,
        subsample_fraction=0.8,
    )
    second = clustering.build_deterministic_user_subsamples(
        active_users,
        downstream_seed=42,
        number_of_subsamples=5,
        subsample_fraction=0.8,
    )
    assert len(first) == 5
    assert all(item.selected_user_count == 40 for item in first)
    assert [item.derived_seed for item in first] == [
        item.derived_seed for item in second
    ]
    assert all(
        np.array_equal(left.window_mask, right.window_mask)
        for left, right in zip(first, second)
    )
    for item in first:
        assert item.seed_sequence_entropy == (42, item.index)
        seed_sequence = np.random.SeedSequence(list(item.seed_sequence_entropy))
        assert item.derived_seed == int(
            seed_sequence.generate_state(1, dtype=np.uint32)[0]
        )
        selected_users = {
            user
            for user, selected in zip(
                sorted(set(active_users.tolist())), item.selected_user_mask
            )
            if selected
        }
        assert len(selected_users) == 40
        for user in sorted(set(active_users.tolist())):
            user_windows = active_users == user
            assert bool(item.window_mask[user_windows].all()) == (
                user in selected_users
            )
            assert bool(item.window_mask[user_windows].any()) == (
                user in selected_users
            )
        assert item.selected_window_count == int(item.window_mask.sum())


def test_kmeans_random_state_is_explicit_and_deterministic():
    key = {
        "downstream_seed": 42,
        "checkpoint_seed": 44,
        "candidate_k": 8,
        "subsample_index": 3,
    }
    first = clustering.derive_kmeans_random_state(**key)
    second = clustering.derive_kmeans_random_state(**key)
    assert first == second
    assert 0 <= first < 2**32
    variants = {
        clustering.derive_kmeans_random_state(
            **{**key, field: value}
        )
        for field, value in (
            ("checkpoint_seed", 45),
            ("candidate_k", 10),
            ("subsample_index", 4),
        )
    }
    assert first not in variants


@pytest.mark.parametrize(
    ("labels", "minimum", "maximum", "expected_viable"),
    [
        (np.repeat(np.arange(4), 10), 0.01, 0.6, True),
        (np.array([0] * 60 + [1] * 10 + [2] * 29 + [3] * 1), 0.01, 0.6, True),
        (np.array([0] * 60 + [1] * 10 + [2] * 29 + [3] * 1), 0.02, 0.6, False),
        (np.array([0] * 60 + [1] * 10 + [2] * 29 + [3] * 1), 0.01, 0.5, False),
        (np.array([0] * 50 + [1] * 50), 0.01, 0.6, False),
    ],
)
def test_cluster_diagnostics_viability(labels, minimum, maximum, expected_viable):
    diagnostics = clustering.compute_cluster_diagnostics(
        labels,
        candidate_k=4,
        minimum_cluster_fraction=minimum,
        maximum_cluster_fraction=maximum,
    )
    assert diagnostics["viable"] is expected_viable
    assert sum(diagnostics["cluster_counts"]) == len(labels)
    assert len(diagnostics["cluster_percentages"]) == 4
    counts = np.asarray(diagnostics["cluster_counts"], dtype=np.int64)
    assert diagnostics["empty_cluster_count"] == int(np.count_nonzero(counts == 0))
    assert diagnostics["singleton_cluster_count"] == int(
        np.count_nonzero(counts == 1)
    )
    expected_very_small = int(
        sum(
            0 < share < minimum
            for share in (count / len(labels) for count in counts)
        )
    )
    assert diagnostics["very_small_cluster_count"] == expected_very_small
    assert diagnostics["imbalance"]["max_cluster_share"] == max(
        count / len(labels) for count in counts
    )
    assert diagnostics["cluster_size_distribution"] == sorted(
        diagnostics["cluster_counts"]
    )


def test_pairwise_stability_uses_only_exact_common_windows():
    number_of_users = 5
    windows_per_user = 2
    total_windows = number_of_users * windows_per_user
    user_masks: list[np.ndarray] = []
    window_masks: list[np.ndarray] = []
    global_labels = np.array(
        [index % 3 for index in range(total_windows)], dtype=np.int64
    )
    labels_by_subsample: list[np.ndarray] = []
    for excluded_user in range(number_of_users):
        user_mask = np.ones(number_of_users, dtype=bool)
        user_mask[excluded_user] = False
        window_mask = np.repeat(user_mask, windows_per_user)
        user_masks.append(user_mask)
        window_masks.append(window_mask)
        labels = np.full(total_windows, -1, dtype=np.int64)
        labels[window_mask] = global_labels[window_mask]
        labels_by_subsample.append(labels)
    subsamples = tuple(
        clustering.DeterministicSubsample(
            index=index,
            seed_sequence_entropy=(42, index),
            derived_seed=index,
            selected_user_mask=user_masks[index],
            window_mask=window_masks[index],
            selected_user_count=int(user_masks[index].sum()),
            selected_window_count=int(window_masks[index].sum()),
        )
        for index in range(5)
    )
    pair_records, stats = clustering.compute_pairwise_stability(
        labels_by_subsample,
        subsamples,
        threshold=0.8,
    )
    assert len(pair_records) == 10
    assert len(stats["all_10_pairwise_aris"]) == 10
    assert all(record["common_user_count"] == 3 for record in pair_records)
    assert all(record["common_window_count"] == 6 for record in pair_records)
    assert all(record["ari"] == pytest.approx(1.0) for record in pair_records)
    assert stats["arithmetic_mean"] == pytest.approx(1.0)
    assert stats["minimum"] == pytest.approx(1.0)
    assert stats["maximum"] == pytest.approx(1.0)
    assert stats["sample_std_ddof_1"] == pytest.approx(0.0, abs=1e-12)
    assert stats["all_pairs_meet_threshold"] is True


def test_per_checkpoint_pca_records_shape_variance_and_projection_hash(tmp_path):
    config = replace(
        clustering.load_clustering_analysis_config(),
        output_root=tmp_path,
    )
    rng = np.random.default_rng(11)
    active_latents = rng.normal(size=(200, 32))
    synthetic_root = config.root / "synthetic_pca_test"
    latents = clustering.CheckpointLatents(
        seed=42,
        checkpoint_path=synthetic_root / "best_checkpoint.pt",
        checkpoint_sha256="a" * 64,
        train_latents_path=synthetic_root / "train_latents.npz",
        train_latents_sha256="b" * 64,
        active_latents=active_latents,
        binding_check={"passed": True},
    )
    population = SimpleNamespace(active_windows=active_latents.shape[0])
    result = clustering.fit_pca_for_checkpoint(
        latents,
        config,
        population,  # type: ignore[arg-type]
        tmp_path,
    )
    entry = result.report_entry
    assert result.projected_active.shape == (200, 16)
    assert entry["input_shape"] == [200, 32]
    assert entry["output_shape"] == [200, 16]
    assert entry["population_size"] == 200
    settings = entry["pca_settings"]
    assert settings["centering_enabled"] is True
    assert settings["scaling_before_pca"] == "none"
    assert settings["external_standard_scaler"] is False
    assert settings["z_score"] is False
    assert settings["whitening"] is False
    assert settings["solver"] == "full"
    assert settings["random_state"] is None
    assert len(entry["explained_variance_ratios"]) == 16
    assert len(entry["cumulative_explained_variance"]) == 16
    assert entry["cumulative_explained_variance"][-1] == pytest.approx(
        sum(entry["explained_variance_ratios"])
    )
    assert entry["total_explained_variance_ratio"] == pytest.approx(
        sum(entry["explained_variance_ratios"])
    )
    assert np.max(np.abs(result.projected_active.mean(axis=0))) < 1e-10
    assert result.artifact_path.is_file()
    assert result.artifact_sha256 == sha256_file(result.artifact_path)
    assert entry["pca_artifact"]["sha256"] == result.artifact_sha256
    with np.load(result.artifact_path) as archive:
        components = np.asarray(archive["components"])
        assert components.shape == (16, 32)
        assert entry["projection_matrix_sha256"] == (
            clustering.canonical_array_sha256(components)
        )
        explained_variance = np.asarray(archive["explained_variance"])
        assert np.allclose(
            np.var(result.projected_active, axis=0, ddof=1),
            explained_variance,
        )


def _synthetic_projected_data(
    *,
    number_of_users: int = 50,
    windows_per_user: int = 3,
    dimensions: int = 16,
    clusters: int = 5,
) -> tuple[np.ndarray, np.ndarray, clustering.ClusteringAnalysisConfig]:
    config = clustering.load_clustering_analysis_config()
    rng = np.random.default_rng(123)
    centers = np.zeros((clusters, dimensions), dtype=np.float64)
    for cluster_index in range(clusters):
        centers[cluster_index, cluster_index] = 20.0
    rows: list[np.ndarray] = []
    users: list[str] = []
    for user_index in range(number_of_users):
        cluster_index = user_index % clusters
        for _ in range(windows_per_user):
            rows.append(
                centers[cluster_index]
                + rng.normal(scale=0.05, size=dimensions)
            )
            users.append(f"user-{user_index:03d}")
    return (
        np.asarray(rows, dtype=np.float64),
        np.asarray(users, dtype=str),
        config,
    )


def test_kmeans_candidate_stability_viability_and_settings():
    projected, users, config = _synthetic_projected_data()
    subsamples = clustering.build_deterministic_user_subsamples(
        users,
        downstream_seed=config.downstream_seed,
        number_of_subsamples=config.number_of_subsamples,
        subsample_fraction=config.subsample_fraction,
    )
    result = clustering.analyze_kmeans_candidate(
        projected,
        subsamples,
        checkpoint_seed=42,
        candidate_k=5,
        config=config,
    )
    assert len(result["fits"]) == 5
    assert result["viability_acceptance"] is True
    assert result["stability_acceptance"] is True
    assert result["candidate_k_acceptable"] is True
    assert len(result["pairwise_comparisons"]) == 10
    assert result["stability"]["all_pairs_meet_threshold"] is True
    assert result["stability"]["sample_std_ddof_1"] == pytest.approx(
        np.std(result["stability"]["all_10_pairwise_aris"], ddof=1)
    )
    settings = result["kmeans_settings"]
    assert settings["initialization"] == "k-means++"
    assert settings["restart_count_n_init"] == 20
    assert settings["max_iter"] == 300
    assert settings["tolerance_tol"] == 0.0001
    assert settings["algorithm"] == "lloyd"
    assert settings["copy_x"] is True
    assert settings["verbose"] == 0
    assert settings["scikit_learn_version"] == "1.9.1"
    for fit, subsample in zip(result["fits"], subsamples):
        assert fit["subsample_index"] == subsample.index
        assert fit["subsample_derived_seed"] == subsample.derived_seed
        assert fit["kmeans_random_state"] == clustering.derive_kmeans_random_state(
            downstream_seed=config.downstream_seed,
            checkpoint_seed=42,
            candidate_k=5,
            subsample_index=subsample.index,
        )
        assert fit["diagnostics"]["viable"] is True
    summary = clustering.summarize_candidate_k(
        5,
        [result] * 5,
        stability_threshold=config.stability_threshold,
    )
    assert summary["acceptable_for_common_k"] is True
    assert summary["all_checkpoint_pairwise_ari_count"] == 50
    assert summary["passed_pairwise_ari_count"] == 50
    assert summary["viable_fitted_subsamples"] == 25
    assert summary["total_fitted_subsamples"] == 25
    aggregate = summary["aggregate_cluster_diagnostics"]
    assert aggregate["total_clusters_across_fits"] == 125
    assert aggregate["empty_cluster_count_total"] == 0
    assert aggregate["minimum_cluster_share"] > 0.0
    assert aggregate["maximum_cluster_share"] <= 0.6
    assert len(aggregate["cluster_size_distribution_across_fits"]) == 125


def test_common_k_selection_picks_smallest_valid_or_reports_no_acceptable_k():
    all_valid = {
        "5": {"acceptable_for_common_k": True},
        "8": {"acceptable_for_common_k": True},
        "10": {"acceptable_for_common_k": False},
        "15": {"acceptable_for_common_k": True},
    }
    assert clustering.select_common_k((5, 8, 10, 15), all_valid) == (
        5,
        "SELECTED",
    )
    only_larger = {
        "5": {"acceptable_for_common_k": False},
        "8": {"acceptable_for_common_k": True},
        "10": {"acceptable_for_common_k": True},
        "15": {"acceptable_for_common_k": True},
    }
    assert clustering.select_common_k((5, 8, 10, 15), only_larger) == (
        8,
        "SELECTED",
    )
    none_valid = {
        str(candidate_k): {"acceptable_for_common_k": False}
        for candidate_k in (5, 8, 10, 15)
    }
    assert clustering.select_common_k((5, 8, 10, 15), none_valid) == (
        None,
        "NO_ACCEPTABLE_K",
    )


def test_aggregate_reports_reject_user_id_keys():
    payload = {
        "population": {"unique_active_users": 2000},
        "subsamples": [{"index": 0, "derived_seed": 123}],
    }
    assert clustering.payload_has_no_user_id_keys(payload) is True
    assert (
        clustering.payload_has_no_user_id_keys(
            {"nested": {"user_ids": ["not-allowed"]}}
        )
        is False
    )
    assert (
        clustering.payload_has_no_user_id_keys(
            {"items": [{"user_id": "not-allowed"}]}
        )
        is False
    )
    subsample_reports = clustering.subsample_report(
        (
            clustering.DeterministicSubsample(
                index=0,
                seed_sequence_entropy=(42, 0),
                derived_seed=7,
                selected_user_mask=np.array([True, False]),
                window_mask=np.array([True, False, True]),
                selected_user_count=1,
                selected_window_count=2,
            ),
        )
    )
    assert clustering.payload_has_no_user_id_keys(
        {"subsamples": subsample_reports}
    )
