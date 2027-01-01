from __future__ import annotations

import copy
import hashlib
import inspect
import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from insider_threat_detection.models.temporal_autoencoder import (
    Decoder,
    Encoder,
    TemporalAutoencoder,
    load_autoencoder_checkpoint,
    save_autoencoder_checkpoint,
)
from insider_threat_detection.data import window_dataset
from insider_threat_detection.training.autoencoder_config import (
    AutoencoderConfig,
    load_autoencoder_config,
    validate_autoencoder_config_document,
)
from insider_threat_detection.data.window_dataset import (
    DAY_MASK_ACTIVE,
    DAY_MASK_INACTIVE,
    DAY_MASK_INVALID,
    WindowDataset,
    PreparedWindowData,
    load_selection_metadata,
    load_split_metadata,
    sequence_split_paths,
    verify_preprocessing_artifact_hashes,
)
from insider_threat_detection.losses.reconstruction import (
    SCORE_1_LIMITATION,
    group_balanced_huber_loss,
    group_balanced_huber_weighted_terms,
    score1_from_reconstruction,
    seven_day_weighted_diagnostic,
)
from insider_threat_detection.training.pretrain_autoencoder import (
    SeedAcceptanceEvidence,
    _write_summary_markdown,
    build_score1_frame,
    compute_zero_baseline,
    configure_determinism,
    create_fresh_run_directory,
    evaluate_acceptance_criteria,
    resolve_device,
    spearman_correlation,
    train_seed_run,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIG = load_autoencoder_config(ROOT / "configs/temporal_autoencoder.yaml", root=ROOT)


def _huber(value: float, delta: float = 1.0) -> float:
    absolute = abs(value)
    if absolute <= delta:
        return 0.5 * absolute * absolute
    return delta * (absolute - 0.5 * delta)


def _constant_group_target(values: list[list[list[float]]]) -> torch.Tensor:
    target = torch.zeros(len(values), len(values[0]), 115)
    for row, row_values in enumerate(values):
        for day, day_values in enumerate(row_values):
            for group, value in zip(CONFIG.feature_groups, day_values):
                for feature_index in group.feature_indices:
                    target[row, day, feature_index] = float(value)
            for context_index in CONFIG.context_feature_indices:
                target[row, day, context_index] = 99.0
    return target


def _write_npy_split(
    split_dir: Path,
    features: np.ndarray,
    indices: np.ndarray,
    masks: np.ndarray,
) -> None:
    split_dir.mkdir(parents=True, exist_ok=True)
    np.save(split_dir / "features.npy", features)
    np.save(split_dir / "window_indices.npy", indices)
    np.save(split_dir / "day_mask.npy", masks)


def _make_tiny_prepared_data(
    tmp_path: Path,
    config: AutoencoderConfig,
) -> PreparedWindowData:
    rng = np.random.default_rng(1234)
    train_features = rng.normal(size=(48, 115)).astype(np.float32)
    train_indices = np.stack([np.arange(i, i + 7) for i in range(10)]).astype(np.int64)
    train_masks = np.full((10, 7), DAY_MASK_ACTIVE, dtype=np.uint8)
    train_masks[0, 0] = DAY_MASK_INACTIVE
    train_masks[4, -1] = DAY_MASK_INACTIVE

    validation_features = rng.normal(size=(40, 115)).astype(np.float32)
    validation_indices = np.stack(
        [np.arange(i, i + 7) for i in range(32)]
    ).astype(np.int64)
    validation_masks = np.full((32, 7), DAY_MASK_ACTIVE, dtype=np.uint8)
    selection_indices = np.array([2, 5, 9, 12, 16, 20], dtype=np.int64)
    selection_final_codes = np.array([2, 1, 2, 0, 2, 1], dtype=np.uint8)
    validation_masks[selection_indices, -1] = selection_final_codes
    validation_masks[selection_indices[0], 0] = DAY_MASK_INACTIVE

    _write_npy_split(tmp_path / "train", train_features, train_indices, train_masks)
    _write_npy_split(
        tmp_path / "validation",
        validation_features,
        validation_indices,
        validation_masks,
    )

    train_metadata = pd.DataFrame(
        {
            "sequence_index": np.arange(len(train_indices), dtype=np.int64),
            "user_id": pd.Series([f"train_user_{i}" for i in range(len(train_indices))], dtype="string"),
            "window_end_date": ["2010-01-08"] * len(train_indices),
            "end_day_has_observed_events": train_masks[:, -1] == DAY_MASK_ACTIVE,
        }
    )
    selection_metadata = pd.DataFrame(
        {
            "sequence_index": selection_indices,
            "user_id": pd.Series(
                [f"selection_user_{i}" for i in range(len(selection_indices))],
                dtype="string",
            ),
            "window_end_date": ["2010-11-15"] * len(selection_indices),
            "end_day_has_observed_events": selection_final_codes == DAY_MASK_ACTIVE,
        }
    )
    train_dataset = WindowDataset(
        tmp_path / "train" / "features.npy",
        tmp_path / "train" / "window_indices.npy",
        tmp_path / "train" / "day_mask.npy",
        feature_count=config.feature_count,
        sequence_length=config.sequence_length,
        name="train",
    )
    selection_dataset = WindowDataset(
        tmp_path / "validation" / "features.npy",
        tmp_path / "validation" / "window_indices.npy",
        tmp_path / "validation" / "day_mask.npy",
        feature_count=config.feature_count,
        sequence_length=config.sequence_length,
        subset_indices=selection_indices,
        name="selection",
    )
    active_local_positions = np.flatnonzero(selection_final_codes == DAY_MASK_ACTIVE)
    active_dataset = WindowDataset(
        tmp_path / "validation" / "features.npy",
        tmp_path / "validation" / "window_indices.npy",
        tmp_path / "validation" / "day_mask.npy",
        feature_count=config.feature_count,
        sequence_length=config.sequence_length,
        subset_indices=selection_indices[active_local_positions],
        name="selection_active_final_day",
    )
    selection_summary = {
        "selection_window_count": int(len(selection_indices)),
        "active_final_day_window_count": int((selection_final_codes == DAY_MASK_ACTIVE).sum()),
        "inactive_final_day_window_count": int((selection_final_codes == DAY_MASK_INACTIVE).sum()),
        "invalid_final_day_window_count": int((selection_final_codes == DAY_MASK_INVALID).sum()),
    }
    return PreparedWindowData(
        train_dataset=train_dataset,
        selection_dataset=selection_dataset,
        active_selection_dataset=active_dataset,
        train_metadata=train_metadata,
        selection_metadata=selection_metadata,
        selection_active_local_positions=active_local_positions,
        selection_summary=selection_summary,
        verified_artifact_hashes={},
        report_hashes={},
    )


def test_encoder_returns_batch_by_32_latent_with_one_bidirectional_layer():
    torch.manual_seed(0)
    encoder = Encoder(input_size=115, hidden_size=64, latent_size=32)
    inputs = torch.randn(4, 7, 115)
    latent = encoder(inputs)
    assert latent.shape == (4, 32)
    assert encoder.lstm.num_layers == 1
    assert encoder.lstm.bidirectional is True
    assert encoder.lstm.hidden_size == 64
    assert encoder.latent_projection.in_features == 128
    assert encoder.latent_projection.out_features == 32


def test_decoder_repeats_latent_with_day_embedding_and_returns_7_by_115():
    torch.manual_seed(1)
    decoder = Decoder(
        latent_size=32,
        positional_embedding_size=8,
        sequence_length=7,
        hidden_size=64,
        out_features=115,
    )
    latent = torch.randn(3, 32)
    captured: dict[str, torch.Tensor] = {}

    def capture_input(module, inputs, output):
        captured["decoder_input"] = inputs[0].detach()

    handle = decoder.lstm.register_forward_hook(capture_input)
    try:
        reconstruction = decoder(latent)
    finally:
        handle.remove()
    assert reconstruction.shape == (3, 7, 115)
    assert decoder.per_day_input_size == 40
    assert decoder.positional_embedding.num_embeddings == 7
    assert decoder.positional_embedding.embedding_dim == 8
    assert decoder.lstm.num_layers == 1
    assert decoder.lstm.bidirectional is False
    assert decoder.lstm.hidden_size == 64
    assert isinstance(decoder.head, nn.Linear)
    assert decoder.head.in_features == 64
    assert decoder.head.out_features == 115
    decoder_input = captured["decoder_input"]
    assert decoder_input.shape == (3, 7, 40)
    assert torch.allclose(decoder_input[:, :, :32], latent.unsqueeze(1).expand(-1, 7, -1))


def test_full_model_forward_shapes_and_exact_architecture_only():
    torch.manual_seed(2)
    model = TemporalAutoencoder()
    inputs = torch.randn(2, 7, 115)
    reconstruction, latent = model(inputs)
    assert reconstruction.shape == (2, 7, 115)
    assert latent.shape == (2, 32)
    assert isinstance(model.encoder, Encoder)
    assert isinstance(model.decoder, Decoder)
    lstm_modules = [module for module in model.modules() if isinstance(module, nn.LSTM)]
    linear_modules = [module for module in model.modules() if isinstance(module, nn.Linear)]
    embedding_modules = [
        module for module in model.modules() if isinstance(module, nn.Embedding)
    ]
    assert len(lstm_modules) == 2
    assert len(linear_modules) == 2
    assert len(embedding_modules) == 1
    assert not any(
        forbidden in type(module).__name__.lower()
        for module in model.modules()
        for forbidden in ("attention", "dropout", "batchnorm")
    )
    assert not any(
        "user" in key.lower() or "label" in key.lower()
        for key in model.state_dict().keys()
    )


def test_config_has_exact_seven_groups_covering_112_and_three_context_features():
    config = load_autoencoder_config(ROOT / "configs/temporal_autoencoder.yaml", root=ROOT)
    expected_counts = {
        "general": 7,
        "hourly_pattern": 12,
        "logon": 12,
        "device": 17,
        "file": 25,
        "email": 25,
        "http": 14,
    }
    assert [group.name for group in config.feature_groups] == list(expected_counts)
    assert {
        group.name: len(group.features) for group in config.feature_groups
    } == expected_counts
    flattened = [feature for group in config.feature_groups for feature in group.features]
    assert len(flattened) == 112
    assert len(set(flattened)) == 112
    assert config.context_features == ("is_weekend", "day_of_week_sin", "day_of_week_cos")
    assert config.context_feature_indices == (9, 10, 11)
    assert len(config.feature_columns) == 115
    assert set(flattened).isdisjoint(config.context_features)
    assert set(flattened) | set(config.context_features) == set(config.feature_columns)
    assert list(config.feature_columns) == list(
        config.contract["layer1_representation"]["retained_feature_columns"]
    )


def test_config_validation_rejects_wrong_counts_partition_context_order_or_names():
    contract = CONFIG.contract
    base_document = copy.deepcopy(CONFIG.raw)

    variants = []
    wrong_count = copy.deepcopy(base_document)
    wrong_count["input"]["feature_groups"]["general"]["features"].pop()
    variants.append(wrong_count)

    context_in_group = copy.deepcopy(base_document)
    context_in_group["input"]["feature_groups"]["general"]["features"][0] = "is_weekend"
    variants.append(context_in_group)

    duplicate_feature = copy.deepcopy(base_document)
    duplicate_feature["input"]["feature_groups"]["hourly_pattern"]["features"][0] = (
        base_document["input"]["feature_groups"]["general"]["features"][0]
    )
    variants.append(duplicate_feature)

    wrong_order = copy.deepcopy(base_document)
    general_features = wrong_order["input"]["feature_groups"]["general"]["features"]
    general_features[0], general_features[1] = general_features[1], general_features[0]
    variants.append(wrong_order)

    wrong_group_name = copy.deepcopy(base_document)
    wrong_group_name["input"]["feature_groups"]["general_renamed"] = (
        wrong_group_name["input"]["feature_groups"].pop("general")
    )
    variants.append(wrong_group_name)

    for document in variants:
        with pytest.raises(ValueError):
            validate_autoencoder_config_document(document, contract)


def test_frozen_config_accepts_only_explicitly_pinned_historical_contract_version():
    assert CONFIG.raw["contract"]["contract_file_version"] == "1.2.0"
    assert CONFIG.contract["contract_version"] == "1.6.0"
    assert CONFIG.contract["contract_lineage"]["previous_version"] == "1.5.0"
    assert (
        CONFIG.contract["contract_lineage"]["frozen_layer2_config_contract_file_version"]
        == "1.2.0"
    )

    unsupported = copy.deepcopy(CONFIG.raw)
    unsupported["contract"]["contract_file_version"] = "1.1.0"
    with pytest.raises(ValueError, match="contract.contract_file_version"):
        validate_autoencoder_config_document(unsupported, CONFIG.contract)

    mismatched_lineage = copy.deepcopy(CONFIG.contract)
    mismatched_lineage["contract_lineage"][
        "frozen_layer2_config_contract_file_version"
    ] = "1.1.0"
    with pytest.raises(ValueError, match="contract.contract_file_version"):
        validate_autoencoder_config_document(CONFIG.raw, mismatched_lineage)


def test_contract_registers_design_only_v2_without_modifying_frozen_v1():
    contract = CONFIG.contract
    v2 = contract["layer2_v2_design"]
    assert v2["status"] == "DESIGN_ONLY_NOT_IMPLEMENTED_AWAITING_APPROVAL"
    assert v2["implementation_allowed"] is False
    assert v2["training_allowed"] is False
    assert v2["proposed_config_path"] == "configs/temporal_autoencoder_v2.yaml"
    assert v2["proposal_type"] == "ARCHITECTURAL_HYPOTHESIS_NOT_ESTABLISHED_IMPROVEMENT"
    assert v2["architecture_proposal"]["hypothesis_is_not_guarantee"] is True

    architecture = v2["architecture_proposal"]
    assert architecture["encoder"]["input_size"] == 112
    assert architecture["encoder"]["excluded_calendar_feature_indices"] == [9, 10, 11]
    assert architecture["calendar_conditioning"]["tensor_shape"] == ["B", 7, 3]
    assert architecture["calendar_conditioning"]["feature_count"] == 3
    assert architecture["calendar_conditioning"]["features"] == [
        {"name": "is_weekend", "canonical_input_feature_index_zero_based": 9},
        {"name": "day_of_week_sin", "canonical_input_feature_index_zero_based": 10},
        {"name": "day_of_week_cos", "canonical_input_feature_index_zero_based": 11},
    ]
    assert architecture["decoder"]["per_day_input_size"] == 43
    assert architecture["output_head"]["out_features"] == 112
    assert "latent_representation_path" in architecture["information_flow"]
    assert "Calendar conditioning is not a feature directly used by clustering" in (
        architecture["information_flow"]["clustering_and_scoring_guard"]
    )

    protocol = v2["reproducibility_and_evaluation_protocol"]
    assert protocol["seeds"] == [42, 43, 44, 45, 46]
    assert protocol["development_diagnostics"]["no_supervised_metrics"] is True
    assert protocol["development_diagnostics"]["validation_or_test_access_allowed"] is False
    clustering = protocol["clustering_evaluation"]
    assert clustering["candidate_k"] == [5, 8, 10, 15]
    assert clustering["pairwise_subsample_ari_threshold"] == 0.8
    assert clustering["cluster_size_minimum_fraction"] == 0.01
    assert clustering["cluster_size_maximum_fraction"] == 0.60
    assert clustering["direct_v1_vs_v2_comparison"]["required"] is True

    criteria = protocol["acceptance_criteria"]
    assert criteria["preserve_all_existing_criteria"] is True
    assert criteria["reconstruction_acceptance"]["minimum_relative_improvement_vs_all_zero"] == 0.20
    assert criteria["latent_collapse"]["dimension_std_min"] == 0.0001
    assert criteria["cross_seed_latent_stability"]["minimum_pairwise_spearman"] == 0.8
    assert criteria["clustering_stability_criteria"]["minimum_pairwise_subsample_ari"] == 0.8
    assert criteria["cluster_size_viability_criteria"]["minimum_cluster_fraction"] == 0.01
    assert criteria["cluster_size_viability_criteria"]["maximum_cluster_fraction"] == 0.60
    weekday = criteria["weekday_association_criterion"]
    assert weekday["threshold"] == 0.3
    assert weekday["strict_inequality"] is True
    assert weekday["applied_before_post_hoc_weekday_mean_residualization"] is True
    assert criteria["candidate_k_acceptance_rule"]["no_acceptable_k_label"] == "NO_ACCEPTABLE_K"
    assert v2["approval_gate"]["design_approved_for_implementation"] is False

    preservation = v2["v1_preservation"]
    assert preservation["frozen_config_path"] == "configs/temporal_autoencoder.yaml"
    assert preservation["frozen_config_sha256"] == CONFIG.sha256
    assert preservation["v2_outputs_must_not_overwrite_v1_outputs"] is True


def test_context_features_excluded_from_loss_and_score1_and_gradients():
    torch.manual_seed(3)
    reconstruction = torch.randn(2, 7, 115, requires_grad=True)
    target = torch.randn(2, 7, 115)
    mask = torch.tensor(
        [
            [2, 1, 2, 2, 2, 2, 2],
            [1, 2, 2, 2, 2, 1, 2],
        ],
        dtype=torch.uint8,
    )
    loss_before, denominator_before = group_balanced_huber_loss(
        reconstruction,
        target,
        mask,
        CONFIG.group_feature_indices,
        delta=1.0,
        return_denominator=True,
    )
    scores_before, available_before = score1_from_reconstruction(
        reconstruction,
        target,
        mask,
        CONFIG.group_feature_indices,
        delta=1.0,
    )

    modified_reconstruction = reconstruction.detach().clone()
    modified_target = target.clone()
    modified_reconstruction[:, :, list(CONFIG.context_feature_indices)] += 123.0
    modified_target[:, :, list(CONFIG.context_feature_indices)] -= 456.0
    loss_after, denominator_after = group_balanced_huber_loss(
        modified_reconstruction,
        modified_target,
        mask,
        CONFIG.group_feature_indices,
        delta=1.0,
        return_denominator=True,
    )
    scores_after, available_after = score1_from_reconstruction(
        modified_reconstruction,
        modified_target,
        mask,
        CONFIG.group_feature_indices,
        delta=1.0,
    )
    assert torch.allclose(loss_before, loss_after)
    assert torch.allclose(denominator_before, denominator_after)
    assert torch.equal(available_before, available_after)
    assert torch.allclose(scores_before, scores_after, equal_nan=True)

    loss_before.backward()
    assert reconstruction.grad is not None
    assert torch.equal(
        reconstruction.grad[:, :, list(CONFIG.context_feature_indices)],
        torch.zeros_like(reconstruction.grad[:, :, list(CONFIG.context_feature_indices)]),
    )


def test_manual_group_balanced_huber_example_matches_hand_calculation():
    values = [
        [[0.2, 0.4, 0.6, 0.8, 1.0, 1.5, 2.0], [1.2, 0.1, 0.9, 1.4, 0.3, 0.7, 0.5]],
        [[0.3, 0.6, 0.9, 1.2, 1.5, 0.25, 0.75], [0.0, 0.5, 1.0, 1.5, 2.0, 0.4, 0.8]],
    ]
    target = _constant_group_target(values)
    reconstruction = torch.zeros_like(target)
    mask = torch.tensor([[2, 1], [1, 0]], dtype=torch.uint8)

    per_day_errors = []
    for row in range(2):
        row_errors = []
        for day in range(2):
            row_errors.append(
                sum(_huber(value) for value in values[row][day]) / 7.0
            )
        per_day_errors.append(row_errors)
    weights = [[1.0, 0.25], [0.25, 0.0]]
    numerator = sum(
        weights[row][day] * per_day_errors[row][day]
        for row in range(2)
        for day in range(2)
    )
    denominator = sum(weights[row][day] for row in range(2) for day in range(2))
    expected = numerator / denominator

    actual, actual_denominator = group_balanced_huber_loss(
        reconstruction,
        target,
        mask,
        CONFIG.group_feature_indices,
        delta=1.0,
        return_denominator=True,
    )
    assert actual_denominator.item() == pytest.approx(denominator)
    assert actual.item() == pytest.approx(expected, rel=1e-6, abs=1e-7)

    # A flat 112-feature average would weight the 25-feature groups more heavily.
    elementwise = torch.nn.functional.huber_loss(
        reconstruction, target, delta=1.0, reduction="none"
    )
    behavioral_indices = [
        index
        for group in CONFIG.feature_groups
        for index in group.feature_indices
    ]
    flat_per_day = elementwise[:, :, behavioral_indices].mean(dim=-1)
    flat_expected = (
        sum(
            weights[row][day] * flat_per_day[row, day].item()
            for row in range(2)
            for day in range(2)
        )
        / denominator
    )
    assert not math.isclose(actual.item(), flat_expected, rel_tol=1e-3)


def test_day_weights_active_inactive_invalid_and_zero_denominator_error():
    reconstruction = torch.zeros(1, 2, 115)
    target = torch.zeros(1, 2, 115)
    for group in CONFIG.feature_groups:
        for index in group.feature_indices:
            target[0, 0, index] = 0.2
            target[0, 1, index] = 1.5
    for context_index in CONFIG.context_feature_indices:
        target[0, :, context_index] = 99.0
    low_error = _huber(0.2)
    high_error = _huber(1.5)

    loss_active_inactive = group_balanced_huber_loss(
        reconstruction,
        target,
        torch.tensor([[2, 1]], dtype=torch.uint8),
        CONFIG.group_feature_indices,
        delta=1.0,
    )
    expected_active_inactive = (1.0 * low_error + 0.25 * high_error) / 1.25
    assert loss_active_inactive.item() == pytest.approx(expected_active_inactive, rel=1e-6)

    loss_active_invalid = group_balanced_huber_loss(
        reconstruction,
        target,
        torch.tensor([[2, 0]], dtype=torch.uint8),
        CONFIG.group_feature_indices,
        delta=1.0,
    )
    assert loss_active_invalid.item() == pytest.approx(low_error, rel=1e-6)

    loss_inactive_only = group_balanced_huber_loss(
        reconstruction,
        target,
        torch.tensor([[0, 1]], dtype=torch.uint8),
        CONFIG.group_feature_indices,
        delta=1.0,
    )
    assert loss_inactive_only.item() == pytest.approx(high_error, rel=1e-6)

    with pytest.raises(ValueError, match="denominator is zero"):
        group_balanced_huber_loss(
            reconstruction,
            target,
            torch.tensor([[0, 0]], dtype=torch.uint8),
            CONFIG.group_feature_indices,
            delta=1.0,
        )


def test_score1_scores_active_final_day_only():
    target = torch.zeros(1, 2, 115)
    for group in CONFIG.feature_groups:
        for index in group.feature_indices:
            target[0, 0, index] = 0.2
            target[0, 1, index] = 0.5
    for context_index in CONFIG.context_feature_indices:
        target[0, 1, context_index] = 99.0
    reconstruction = torch.zeros_like(target)
    mask = torch.tensor([[1, 2]], dtype=torch.uint8)
    scores, available = score1_from_reconstruction(
        reconstruction,
        target,
        mask,
        CONFIG.group_feature_indices,
        delta=1.0,
    )
    assert available.tolist() == [True]
    assert scores[0].item() == pytest.approx(_huber(0.5), rel=1e-6)


def test_score1_returns_nan_and_unavailable_for_inactive_or_invalid_final_day():
    target = torch.zeros(3, 2, 115)
    for group in CONFIG.feature_groups:
        for index in group.feature_indices:
            target[0, -1, index] = 0.5
            target[1, -1, index] = 2.0
            target[2, -1, index] = 2.0
    for context_index in CONFIG.context_feature_indices:
        target[:, -1, context_index] = 100.0
    reconstruction = torch.zeros_like(target)
    mask = torch.tensor(
        [
            [1, 2],
            [2, 1],
            [2, 0],
        ],
        dtype=torch.uint8,
    )
    scores, available = score1_from_reconstruction(
        reconstruction,
        target,
        mask,
        CONFIG.group_feature_indices,
        delta=1.0,
    )
    assert available.tolist() == [True, False, False]
    assert scores[0].item() == pytest.approx(_huber(0.5), rel=1e-6)
    assert torch.isnan(scores[1])
    assert torch.isnan(scores[2])
    assert scores[1].item() != 0.0
    assert scores[2].item() != 0.0


def test_seven_day_weighted_diagnostic_is_separate_and_nan_without_weight():
    target = torch.zeros(2, 2, 115)
    for group in CONFIG.feature_groups:
        for index in group.feature_indices:
            target[0, 0, index] = 0.2
            target[0, 1, index] = 1.5
            target[1, :, index] = 0.5
    for context_index in CONFIG.context_feature_indices:
        target[:, :, context_index] = 99.0
    reconstruction = torch.zeros_like(target)
    mask = torch.tensor([[2, 1], [0, 0]], dtype=torch.uint8)
    diagnostic = seven_day_weighted_diagnostic(
        reconstruction,
        target,
        mask,
        CONFIG.group_feature_indices,
        delta=1.0,
    )
    expected = (1.0 * _huber(0.2) + 0.25 * _huber(1.5)) / 1.25
    assert diagnostic[0].item() == pytest.approx(expected, rel=1e-6)
    assert torch.isnan(diagnostic[1])


def test_memmap_batch_preserves_exact_indices_masks_and_dtypes(tmp_path):
    features = (
        np.arange(20 * 115, dtype=np.float32).reshape(20, 115) + 1.0
    )
    indices = np.array(
        [
            [3, 4, 5, 6, 7, 8, 9],
            [11, 12, 13, 14, 15, 16, 17],
            [12, 11, 10, 9, 8, 7, 6],
        ],
        dtype=np.int64,
    )
    masks = np.array(
        [
            [2, 2, 1, 1, 2, 2, 2],
            [0, 1, 2, 2, 2, 1, 0],
            [2, 0, 1, 2, 1, 0, 2],
        ],
        dtype=np.uint8,
    )
    _write_npy_split(tmp_path / "split", features, indices, masks)

    dataset = WindowDataset(
        tmp_path / "split" / "features.npy",
        tmp_path / "split" / "window_indices.npy",
        tmp_path / "split" / "day_mask.npy",
        subset_indices=[0, 2],
        name="test_split",
    )
    assert isinstance(dataset._features, np.memmap)
    assert len(dataset) == 2
    loader = torch.utils.data.DataLoader(dataset, batch_size=2, shuffle=False)
    batch = next(iter(loader))
    assert tuple(batch["sequence"].shape) == (2, 7, 115)
    assert batch["sequence"].dtype == torch.float32
    assert batch["day_mask"].dtype == torch.uint8
    assert batch["sequence_index"].tolist() == [0, 2]
    for local_position, global_row in enumerate([0, 2]):
        expected_sequence = features[indices[global_row]]
        expected_mask = masks[global_row]
        np.testing.assert_array_equal(
            batch["sequence"][local_position].numpy(),
            expected_sequence,
        )
        np.testing.assert_array_equal(
            batch["day_mask"][local_position].numpy(),
            expected_mask,
        )


def test_dataset_validation_rejects_bad_shapes_dtypes_masks_and_nonfinite_values(
    tmp_path,
):
    features = np.zeros((10, 115), dtype=np.float32)
    indices = np.stack([np.arange(i, i + 7) for i in range(3)]).astype(np.int64)
    masks = np.full((3, 7), DAY_MASK_ACTIVE, dtype=np.uint8)

    cases = []
    bad_features = features[:, :114].copy()
    cases.append((bad_features, indices, masks, "shape"))

    wrong_dtype_features = features.astype(np.float64)
    cases.append((wrong_dtype_features, indices, masks, "dtype"))

    bad_indices_dtype = indices.astype(np.int32)
    cases.append((features, bad_indices_dtype, masks, "dtype"))

    bad_masks = masks.copy()
    bad_masks[0, 0] = 3
    cases.append((features, indices, bad_masks, "mask"))

    nonfinite_features = features.copy()
    nonfinite_features[3, 7] = np.nan
    cases.append((nonfinite_features, indices, masks, "finite"))

    for case_number, (case_features, case_indices, case_masks, _) in enumerate(cases):
        case_dir = tmp_path / f"case_{case_number}"
        _write_npy_split(case_dir, case_features, case_indices, case_masks)
        with pytest.raises(ValueError):
            WindowDataset(
                case_dir / "features.npy",
                case_dir / "window_indices.npy",
                case_dir / "day_mask.npy",
                name=f"bad_case_{case_number}",
            )


def test_selection_subset_does_not_inspect_unreferenced_feature_rows(tmp_path):
    features = np.ones((20, 115), dtype=np.float32)
    features[19, 0] = np.nan  # Unreferenced row outside the selected windows.
    indices = np.stack([np.arange(i, i + 7) for i in range(8)]).astype(np.int64)
    masks = np.full((8, 7), DAY_MASK_ACTIVE, dtype=np.uint8)
    _write_npy_split(tmp_path / "validation", features, indices, masks)
    dataset = WindowDataset(
        tmp_path / "validation" / "features.npy",
        tmp_path / "validation" / "window_indices.npy",
        tmp_path / "validation" / "day_mask.npy",
        subset_indices=[0, 1],
        name="selection_subset",
    )
    assert len(dataset) == 2
    batch = dataset.__getitems__([0, 1])
    assert len(batch) == 2


def test_one_batch_overfit_reduces_frozen_loss():
    torch.manual_seed(7)
    np.random.seed(7)
    torch.use_deterministic_algorithms(True)
    model = TemporalAutoencoder()
    inputs = torch.randn(4, 7, 115)
    mask = torch.full((4, 7), DAY_MASK_ACTIVE, dtype=torch.uint8)
    mask[0, 0] = DAY_MASK_INACTIVE
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.001,
        weight_decay=0.00001,
    )
    initial_loss = None
    final_loss = None
    for _ in range(120):
        optimizer.zero_grad(set_to_none=True)
        reconstruction, _ = model(inputs)
        loss = group_balanced_huber_loss(
            reconstruction,
            inputs,
            mask,
            CONFIG.group_feature_indices,
            delta=1.0,
        )
        if initial_loss is None:
            initial_loss = float(loss.detach())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        final_loss = float(loss.detach())
    assert initial_loss is not None and final_loss is not None
    assert final_loss < 0.5 * initial_loss
    assert final_loss < 0.25
    assert torch.isfinite(torch.tensor(final_loss))


def test_checkpoint_save_load_identical_outputs_and_refuses_overwrite(tmp_path):
    torch.manual_seed(11)
    model = TemporalAutoencoder()
    model.eval()
    inputs = torch.randn(3, 7, 115)
    with torch.no_grad():
        reconstruction, latent = model(inputs)
    checkpoint_path = tmp_path / "best_checkpoint.pt"
    save_autoencoder_checkpoint(
        checkpoint_path,
        model,
        epoch=4,
        seed=42,
        run_id="checkpoint-test",
        metadata={"note": "test"},
    )
    restored, payload = load_autoencoder_checkpoint(checkpoint_path, map_location="cpu")
    restored.eval()
    with torch.no_grad():
        restored_reconstruction, restored_latent = restored(inputs)
    assert torch.equal(reconstruction, restored_reconstruction)
    assert torch.equal(latent, restored_latent)
    assert payload["epoch"] == 4
    assert payload["seed"] == 42
    assert payload["run_id"] == "checkpoint-test"
    assert payload["checkpoint_format_version"] == "layer2_bilstm_autoencoder_checkpoint_v1"
    with pytest.raises(FileExistsError):
        save_autoencoder_checkpoint(
            checkpoint_path,
            model,
            epoch=5,
            seed=42,
            run_id="checkpoint-test",
        )
    save_autoencoder_checkpoint(
        checkpoint_path,
        model,
        epoch=5,
        seed=42,
        run_id="checkpoint-test",
        overwrite=True,
    )
    _, overwritten_payload = load_autoencoder_checkpoint(checkpoint_path, map_location="cpu")
    assert overwritten_payload["epoch"] == 5


def test_deterministic_frozen_checkpoint_inference_repeats_identically(tmp_path):
    torch.manual_seed(21)
    model = TemporalAutoencoder()
    model.eval()
    checkpoint_path = tmp_path / "frozen.pt"
    save_autoencoder_checkpoint(
        checkpoint_path,
        model,
        epoch=2,
        seed=43,
        run_id="deterministic-inference",
    )
    model_a, _ = load_autoencoder_checkpoint(checkpoint_path, map_location="cpu")
    model_b, _ = load_autoencoder_checkpoint(checkpoint_path, map_location="cpu")
    model_a.eval()
    model_b.eval()
    inputs = torch.randn(5, 7, 115)
    with torch.no_grad():
        first_reconstruction, first_latent = model_a(inputs)
        second_reconstruction, second_latent = model_a(inputs)
        third_reconstruction, third_latent = model_b(inputs)
    assert torch.equal(first_reconstruction, second_reconstruction)
    assert torch.equal(first_latent, second_latent)
    assert torch.equal(first_reconstruction, third_reconstruction)
    assert torch.equal(first_latent, third_latent)


def test_model_loss_score_and_training_interfaces_need_no_labels_or_answers():
    forbidden = ("label", "answer", "attack", "ground_truth")
    for function in (
        TemporalAutoencoder.forward,
        Encoder.forward,
        Decoder.forward,
        group_balanced_huber_loss,
        group_balanced_huber_weighted_terms,
        score1_from_reconstruction,
        compute_zero_baseline,
        train_seed_run,
    ):
        parameter_names = " ".join(inspect.signature(function).parameters).lower()
        for token in forbidden:
            assert token not in parameter_names
    torch.manual_seed(0)
    model = TemporalAutoencoder()
    inputs = torch.randn(2, 7, 115)
    mask = torch.full((2, 7), DAY_MASK_ACTIVE, dtype=torch.uint8)
    reconstruction, latent = model(inputs)
    loss = group_balanced_huber_loss(
        reconstruction,
        inputs,
        mask,
        CONFIG.group_feature_indices,
    )
    assert torch.isfinite(loss)
    assert latent.shape == (2, 32)


def test_future_data_does_not_change_earlier_scores(tmp_path):
    rng = np.random.default_rng(99)
    features = rng.normal(size=(24, 115)).astype(np.float32)
    indices = np.stack([np.arange(i, i + 7) for i in range(5)]).astype(np.int64)
    masks = np.full((5, 7), DAY_MASK_ACTIVE, dtype=np.uint8)
    _write_npy_split(tmp_path / "original", features, indices, masks)
    modified_features = features.copy()
    modified_features[7:] += 25.0
    _write_npy_split(tmp_path / "modified", modified_features, indices, masks)

    original_dataset = WindowDataset(
        tmp_path / "original" / "features.npy",
        tmp_path / "original" / "window_indices.npy",
        tmp_path / "original" / "day_mask.npy",
        name="original",
    )
    modified_dataset = WindowDataset(
        tmp_path / "modified" / "features.npy",
        tmp_path / "modified" / "window_indices.npy",
        tmp_path / "modified" / "day_mask.npy",
        name="modified",
    )
    torch.manual_seed(5)
    torch.use_deterministic_algorithms(True)
    model = TemporalAutoencoder().eval()
    first_original = original_dataset[0]
    first_modified = modified_dataset[0]
    with torch.no_grad():
        recon_original, _ = model(first_original["sequence"].unsqueeze(0))
        recon_modified, _ = model(first_modified["sequence"].unsqueeze(0))
        score_original, available_original = score1_from_reconstruction(
            recon_original,
            first_original["sequence"].unsqueeze(0),
            first_original["day_mask"].unsqueeze(0),
            CONFIG.group_feature_indices,
        )
        score_modified, available_modified = score1_from_reconstruction(
            recon_modified,
            first_modified["sequence"].unsqueeze(0),
            first_modified["day_mask"].unsqueeze(0),
            CONFIG.group_feature_indices,
        )
    assert torch.equal(score_original, score_modified)
    assert torch.equal(available_original, available_modified)
    # The modified future rows do affect later windows, proving the probe changed
    # data that earlier window scores must not depend on.
    later_modified = modified_dataset[1]
    assert not np.array_equal(later_modified["sequence"].numpy(), original_dataset[1]["sequence"].numpy())


def test_no_test_loading_during_training_or_selection_paths(tmp_path):
    with pytest.raises(ValueError):
        sequence_split_paths(CONFIG, "test", root=tmp_path)

    relative_report_preprocessing = CONFIG.preprocessing["preprocessing_report"]
    relative_report_sequence = CONFIG.preprocessing["sequence_report"]
    relative_train = "data/processed/sequences_v2/train/features.npy"
    relative_validation = "data/processed/sequences_v2/validation/features.npy"
    relative_test = "data/processed/sequences_v2/test/features.npy"
    files = {
        relative_report_preprocessing: b"preprocessing-report",
        relative_report_sequence: b"sequence-report",
        relative_train: b"train-artifact",
        relative_validation: b"validation-artifact",
    }
    hashes: dict[str, str] = {}
    for relative_path, content in files.items():
        target = tmp_path / relative_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
        hashes[relative_path] = hashlib.sha256(content).hexdigest()
    # Deliberately absent and wrong-hashed: touching Test would fail the call.
    hashes[relative_test] = "0" * 64

    verified = verify_preprocessing_artifact_hashes(
        CONFIG,
        root=tmp_path,
        artifact_hashes=hashes,
    )
    assert set(verified) == set(files)
    assert all("/test/" not in path for path in verified)

    metadata_path = tmp_path / "validation_metadata.csv.gz"
    pd.DataFrame(
        {
            "sequence_index": [0, 1, 2],
            "user_id": pd.Series(["u0", "u1", "u2"], dtype="string"),
            "window_start_date": ["2010-11-08"] * 3,
            "window_end_date": ["2010-11-13", "2010-11-14", "2010-12-17"],
            "end_day_has_observed_events": [True, True, False],
        }
    ).to_csv(metadata_path, index=False, compression="gzip")
    filtered = load_split_metadata(
        metadata_path,
        selection_bounds=("2010-11-14", "2010-12-17"),
    )
    assert filtered["sequence_index"].tolist() == [1, 2]


def test_selection_metadata_loader_uses_frozen_interval_and_validation_report(
    tmp_path,
):
    # Exercise the loader's chunk/filter behavior directly with a synthetic gz.
    metadata_path = tmp_path / "metadata.csv.gz"
    pd.DataFrame(
        {
            "sequence_index": [0, 1, 2, 3],
            "user_id": pd.Series(["a", "b", "c", "d"], dtype="string"),
            "window_start_date": ["2010-11-07"] * 4,
            "window_end_date": ["2010-11-13", "2010-11-14", "2010-12-17", "2010-12-18"],
            "end_day_has_observed_events": [True, False, True, True],
        }
    ).to_csv(metadata_path, index=False, compression="gzip")
    filtered = load_split_metadata(
        metadata_path,
        selection_bounds=(
            CONFIG.selection["window_end_start"],
            CONFIG.selection["window_end_end"],
        ),
        chunksize=2,
    )
    assert filtered["sequence_index"].tolist() == [1, 2]
    assert filtered["window_end_date"].astype(str).tolist() == [
        "2010-11-14",
        "2010-12-17",
    ]


def test_seed_run_outputs_required_artifacts_and_restores_best_checkpoint(tmp_path):
    document = copy.deepcopy(CONFIG.raw)
    document["training"]["max_epochs"] = 2
    document["training"]["early_stopping_patience"] = 1
    document["training"]["batch_size"] = 2
    test_config = replace(CONFIG, raw=document)
    data = _make_tiny_prepared_data(tmp_path, test_config)
    device = resolve_device("cpu")
    configure_determinism(42)
    baseline = compute_zero_baseline(
        test_config,
        data.selection_dataset,
        device=device,
        batch_size=2,
    )
    seed_dir = tmp_path / "run" / "seed_42"
    outcome = train_seed_run(
        test_config,
        42,
        data,
        seed_dir=seed_dir,
        root_run_id="tiny-run",
        run_id="tiny-run-seed-42",
        baseline=baseline,
        device=device,
    )
    for filename in (
        "best_checkpoint.pt",
        "frozen_config.yaml",
        "training_history.json",
        "selection_diagnostics.json",
        "train_latents.npz",
        "selection_latents.npz",
        "train_score1.csv.gz",
        "selection_score1.csv.gz",
        "run_manifest.json",
    ):
        assert (seed_dir / filename).is_file(), filename
    diagnostics = json.loads((seed_dir / "selection_diagnostics.json").read_text())
    assert diagnostics["seed"] == 42
    assert diagnostics["best_epoch"] in (1, 2)
    assert diagnostics["epochs_completed"] in (1, 2)
    assert diagnostics["active_final_day_selection_window_count"] == 3
    assert diagnostics["unavailable_score1_count_selection"] == 3
    assert len(diagnostics["latent_collapse"]["latent_std_per_dimension"]) == 32
    assert diagnostics["score_1_limitation"] == SCORE_1_LIMITATION
    assert "selection_user_" not in (seed_dir / "selection_diagnostics.json").read_text()

    selection_scores = pd.read_csv(seed_dir / "selection_score1.csv.gz")
    assert list(selection_scores.columns) == [
        "user_id",
        "date",
        "score1",
        "score1_available",
        "seed",
        "run_id",
    ]
    unavailable = selection_scores.loc[~selection_scores["score1_available"]]
    assert len(unavailable) == 3
    assert unavailable["score1"].isna().all()

    restored_model, payload = load_autoencoder_checkpoint(seed_dir / "best_checkpoint.pt")
    assert payload["seed"] == 42
    restored_model.eval()
    batch = data.selection_dataset.__getitems__([0])[0]
    with torch.no_grad():
        reconstruction, latent = restored_model(batch["sequence"].unsqueeze(0))
    assert reconstruction.shape == (1, 7, 115)
    assert latent.shape == (1, 32)
    assert outcome.evidence.seed == 42


def test_all_five_seeds_present_and_acceptance_report_has_10_pairwise_spearman():
    active_indices = np.arange(200, dtype=np.int64)
    base_scores = np.linspace(0.1, 3.0, len(active_indices))
    evidence_by_seed: dict[int, SeedAcceptanceEvidence] = {}
    for seed in CONFIG.seeds:
        scores = base_scores + 0.0001 * seed
        evidence_by_seed[int(seed)] = SeedAcceptanceEvidence(
            seed=int(seed),
            active_sequence_indices=active_indices.copy(),
            active_scores=scores,
            latent_std=[0.5] * 32,
            collapsed_dimensions=[],
            active_model_loss=0.4,
            active_zero_baseline_error=1.0,
            all_window_model_loss=0.5,
            all_window_zero_baseline_error=1.0,
        )
    report = evaluate_acceptance_criteria(CONFIG, evidence_by_seed)
    assert report["all_five_seeds_present"] is True
    assert report["present_seeds"] == [42, 43, 44, 45, 46]
    assert report["missing_seeds"] == []
    criteria_c = report["criteria"]["C_cross_seed_stability"]
    assert criteria_c["common_active_final_day_selection_window_indices_count"] == 200
    assert criteria_c["identical_active_window_indices_all_seeds"] is True
    assert len(criteria_c["pairwise_spearman_all_10_pairs"]) == 10
    assert np.asarray(criteria_c["spearman_5x5_matrix"]).shape == (5, 5)
    assert all(pair["passed"] for pair in criteria_c["pairwise_spearman_all_10_pairs"])
    assert criteria_c["minimum_observed_pairwise_spearman"] >= 0.8
    assert report["criteria"]["A_selection_reconstruction_improvement"]["passed"] is True
    assert report["criteria"]["B_latent_collapse"]["passed"] is True
    assert report["overall_passed"] is True

    missing_seed = dict(evidence_by_seed)
    missing_seed.pop(46)
    failed_report = evaluate_acceptance_criteria(CONFIG, missing_seed)
    assert failed_report["all_five_seeds_present"] is False
    assert failed_report["missing_seeds"] == [46]
    assert failed_report["overall_passed"] is False

    collapsed = copy.deepcopy(evidence_by_seed)
    collapsed[42].latent_std[7] = 0.0
    collapsed_report = evaluate_acceptance_criteria(CONFIG, collapsed)
    assert collapsed_report["criteria"]["B_latent_collapse"]["passed"] is False
    assert collapsed_report["criteria"]["B_latent_collapse"]["per_seed"]["42"][
        "collapsed_dimensions"
    ] == [7]
    assert collapsed_report["overall_passed"] is False

    low_improvement = copy.deepcopy(evidence_by_seed)
    low_improvement[42].active_model_loss = 0.9
    low_report = evaluate_acceptance_criteria(CONFIG, low_improvement)
    assert low_report["criteria"]["A_selection_reconstruction_improvement"]["passed"] is False
    assert low_report["overall_passed"] is False


def test_score1_output_columns_and_no_zero_fill_in_frame():
    metadata = pd.DataFrame(
        {
            "user_id": pd.Series(["u1", "u2", "u3"], dtype="string"),
            "window_end_date": pd.Series(["2010-11-14", "2010-11-15", "2010-11-16"], dtype="string"),
        }
    )
    frame = build_score1_frame(
        metadata,
        score1=np.array([0.75, np.nan, np.nan], dtype=np.float64),
        available=np.array([True, False, False], dtype=bool),
        seed=42,
        run_id="run-seed-42",
        columns=CONFIG.raw["score_1"]["score_output_columns"],
    )
    assert list(frame.columns) == [
        "user_id",
        "date",
        "score1",
        "score1_available",
        "seed",
        "run_id",
    ]
    assert frame.loc[0, "score1"] == pytest.approx(0.75)
    assert frame["score1_available"].tolist() == [True, False, False]
    assert frame.loc[1:2, "score1"].isna().all()
    assert (frame["seed"] == 42).all()
    assert (frame["run_id"] == "run-seed-42").all()


def test_fresh_run_directory_refuses_overwrite_and_is_unique(tmp_path):
    first_dir, first_id = create_fresh_run_directory(tmp_path, run_id="fixed")
    assert first_dir.is_dir()
    assert first_id == "fixed"
    with pytest.raises(FileExistsError):
        create_fresh_run_directory(tmp_path, run_id="fixed")
    auto_dir, auto_id = create_fresh_run_directory(tmp_path)
    assert auto_dir.is_dir()
    assert auto_id != "fixed"
    with pytest.raises(FileExistsError):
        create_fresh_run_directory(tmp_path, run_id=auto_id)


def test_spearman_correlation_handles_ties_and_length_mismatch():
    left = np.array([1.0, 2.0, 2.0, 4.0])
    right = np.array([10.0, 20.0, 20.0, 40.0])
    assert spearman_correlation(left, right) == pytest.approx(1.0)
    reverse = np.array([4.0, 2.0, 2.0, 1.0])
    assert spearman_correlation(left, reverse) == pytest.approx(-1.0)
    assert math.isnan(spearman_correlation(np.array([1.0, 1.0, 1.0]), np.array([1.0, 2.0, 3.0])))
    with pytest.raises(ValueError):
        spearman_correlation(np.array([1.0, 2.0]), np.array([1.0]))


def test_summary_writer_accepts_full_acceptance_report_and_root_manifest_shape(
    tmp_path,
):
    active_indices = np.arange(50, dtype=np.int64)
    base_scores = np.linspace(0.1, 2.0, len(active_indices))
    evidence_by_seed: dict[int, SeedAcceptanceEvidence] = {}
    for seed in CONFIG.seeds:
        evidence_by_seed[int(seed)] = SeedAcceptanceEvidence(
            seed=int(seed),
            active_sequence_indices=active_indices.copy(),
            active_scores=base_scores + 0.0001 * seed,
            latent_std=[0.5] * 32,
            collapsed_dimensions=[],
            active_model_loss=0.4,
            active_zero_baseline_error=1.0,
            all_window_model_loss=0.5,
            all_window_zero_baseline_error=1.0,
        )
    acceptance = evaluate_acceptance_criteria(CONFIG, evidence_by_seed)
    full_report = {"acceptance": acceptance}
    seed_diagnostics = {
        int(seed): {
            "best_epoch": 1,
            "epochs_completed": 2,
            "final_train_weighted_loss": 0.4,
            "restored_best_checkpoint_train_weighted_loss": 0.41,
            "selection_active_endpoint_loss": 0.4,
            "selection_all_window_weighted_loss": 0.5,
            "active_endpoint_improvement_vs_zero": 0.6,
            "all_window_improvement_vs_zero": 0.5,
            "latent_collapse": {"collapsed_dimension_count": 0},
            "active_final_day_selection_window_count": 50,
            "unavailable_score1_count_selection": 0,
        }
        for seed in CONFIG.seeds
    }
    root_manifest = {
        "run_id": "summary-test",
        "git": {"commit": "abc123", "branch": "research/improvements"},
        "environment": {
            "device": "cpu",
            "determinism": {"limitations": ["example limitation"]},
        },
        "config": {"sha256": CONFIG.sha256},
        "data": {
            "all_zero_baseline": {
                "active_endpoint_group_balanced_huber_error": 1.0,
                "all_window_weighted_group_balanced_huber_error": 1.0,
            }
        },
    }
    summary_path = tmp_path / "layer2_summary.md"
    _write_summary_markdown(
        summary_path,
        acceptance_report=full_report,
        root_manifest=root_manifest,
        seed_diagnostics=seed_diagnostics,
    )
    text = summary_path.read_text(encoding="utf-8")
    assert "Overall acceptance: **PASS**" in text
    assert "summary-test" in text
    assert "abc123" in text
    assert "example limitation" in text
    assert "42 vs 43" in text
    assert text.count(" vs ") == 10
