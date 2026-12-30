from __future__ import annotations

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
import yaml

from insider_threat_detection.data.preprocessing import (
    ALREADY_LOG_TRANSFORMED_FEATURES,
    LOG1P_FEATURES,
    FeaturePreprocessor,
    _reject_label_columns,
    apply_log1p_transform,
    layer1_retained_features_from_contract,
    validate_explicit_log1p_features,
)

ROOT = Path(__file__).resolve().parents[1]
CONTRACT_PATH = ROOT / "configs" / "experiment_contract.yaml"


def _contract() -> dict:
    return yaml.safe_load(CONTRACT_PATH.read_text(encoding="utf-8"))


def test_explicit_log1p_list_matches_frozen_contract_and_schema():
    contract = _contract()
    frozen = contract["layer2"]["input_preprocessing"]
    assert tuple(frozen["log1p_features"]) == LOG1P_FEATURES
    assert len(LOG1P_FEATURES) == len(set(LOG1P_FEATURES))
    retained = contract["layer1_representation"]["retained_feature_columns"]
    assert set(LOG1P_FEATURES).issubset(set(retained))
    assert set(LOG1P_FEATURES).isdisjoint(
        set(ALREADY_LOG_TRANSFORMED_FEATURES)
    )
    assert set(LOG1P_FEATURES).isdisjoint(
        set(frozen["already_log_transformed_features_excluded"])
    )
    validate_explicit_log1p_features(retained, LOG1P_FEATURES)
    # The list is explicit; forbidden derived/ratio/context names never enter.
    for name in LOG1P_FEATURES:
        assert not name.endswith(("_log1p", "_deviation", "_share", "_sin", "_cos"))
        assert name not in {"is_weekend", "day_of_week_sin", "day_of_week_cos"}


def test_apply_log1p_only_to_listed_features_and_leave_others_unchanged():
    frame = pd.DataFrame(
        {
            "total_event_count": [0.0, 3.0, 15.0],
            "logon_event_count": [0.0, 1.0, 8.0],
            "first_event_hour_sin": [-0.75, 0.0, 0.5],
            "logon_event_count_deviation": [-1.5, 0.0, 2.25],
            "is_weekend": [0, 1, 0],
        }
    )
    original = frame.copy(deep=True)
    listed = ("total_event_count", "logon_event_count")
    transformed = apply_log1p_transform(
        frame,
        listed,
        canonical_feature_columns=frame.columns.tolist(),
    )
    np.testing.assert_allclose(
        transformed["total_event_count"].to_numpy(),
        np.log1p(frame["total_event_count"].to_numpy()),
    )
    np.testing.assert_allclose(
        transformed["logon_event_count"].to_numpy(),
        np.log1p(frame["logon_event_count"].to_numpy()),
    )
    for column in (
        "first_event_hour_sin",
        "logon_event_count_deviation",
        "is_weekend",
    ):
        np.testing.assert_array_equal(
            transformed[column].to_numpy(),
            frame[column].to_numpy(),
        )
    pd.testing.assert_frame_equal(frame, original)


def test_apply_log1p_rejects_double_transform_evidence():
    frame = pd.DataFrame(
        {
            "total_event_count": [1.0, 5.0],
            "logon_event_count": [0.0, 2.0],
        }
    )
    listed = ("total_event_count", "logon_event_count")
    once = apply_log1p_transform(
        frame,
        listed,
        canonical_feature_columns=frame.columns.tolist(),
    )
    with pytest.raises(ValueError, match="Double log1p transform"):
        apply_log1p_transform(
            once,
            listed,
            canonical_feature_columns=frame.columns.tolist(),
        )
    with pytest.raises(ValueError, match="log-transformed"):
        validate_explicit_log1p_features(
            ["email_sent_size_total_log1p"],
            ["email_sent_size_total_log1p"],
        )


@pytest.mark.parametrize(
    "bad_values",
    [
        [-1.0, 2.0],
        [np.nan, 2.0],
        [np.inf, 2.0],
    ],
)
def test_apply_log1p_rejects_negative_or_nonfinite_listed_values(bad_values):
    frame = pd.DataFrame(
        {
            "total_event_count": bad_values,
            "first_event_hour_sin": [0.0, 0.0],
        }
    )
    with pytest.raises(ValueError):
        apply_log1p_transform(
            frame,
            ("total_event_count",),
            canonical_feature_columns=frame.columns.tolist(),
        )


def test_train_only_scaler_fit_uses_train_statistics():
    train = np.array([[1.0, 10.0], [3.0, 30.0]])
    processor = FeaturePreprocessor().fit(train)
    assert np.allclose(processor.mean_, [2.0, 20.0])
    assert np.allclose(processor.scale_, [1.0, 10.0])
    assert np.allclose(processor.variance_, [1.0, 100.0])
    # Partial fitting with more Train rows is allowed; no other split fits.
    processor.partial_fit(np.array([[5.0, 50.0]]))
    assert processor.mean_[0] == pytest.approx(3.0)
    assert processor.mean_[1] == pytest.approx(30.0)


def test_selection_uses_frozen_train_scaler_parameters():
    train = np.array([[1.0, 10.0], [3.0, 30.0]])
    selection = np.array([[1000.0, -500.0]])
    processor = FeaturePreprocessor().fit(train)
    train_mean = processor.mean_.copy()
    train_scale = processor.scale_.copy()
    transformed = processor.transform(selection)
    assert np.allclose(processor.mean_, train_mean)
    assert np.allclose(processor.scale_, train_scale)
    expected = (selection - train_mean) / train_scale
    assert np.allclose(transformed, expected, rtol=1e-5, atol=1e-5)


def test_local_versioned_scaler_artifacts_use_frozen_train_parameters():
    scaled_path = ROOT / "data" / "interim" / "cert_r52_validation_scaled_v2.csv.gz"
    panel_path = ROOT / "data" / "interim" / "cert_r52_validation_panel.csv.gz"
    scaler_path = ROOT / "data" / "interim" / "cert_r52_standard_scaler_v2.joblib"
    report_path = ROOT / "data" / "interim" / "phase2_preprocessing_report_v2.json"
    missing = [
        path.relative_to(ROOT).as_posix()
        for path in (scaled_path, panel_path, scaler_path, report_path)
        if not path.is_file()
    ]
    if missing:
        pytest.skip(
            "Local generated Layer 2 preprocessing artifacts are absent: "
            + ", ".join(missing)
        )

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["fit_split"] == "train"
    assert report["scaler_fit_rows"] == 616_268
    assert report["selection_uses_frozen_train_scaler"] is True
    assert report["validation_scaler_fit_calls"] == 0
    assert report["test_scaler_fit_calls"] == 0

    panel = pd.read_csv(panel_path, nrows=50_000)
    scaled = pd.read_csv(scaled_path, nrows=50_000)
    dates = pd.to_datetime(panel["date"])
    selection_mask = dates.between(
        pd.Timestamp("2010-11-14"), pd.Timestamp("2010-12-17")
    )
    assert selection_mask.any()
    selected_panel = panel.loc[selection_mask].reset_index(drop=True)
    selected_scaled = scaled.loc[selection_mask].reset_index(drop=True)
    feature_columns = [
        c for c in selected_panel.columns
        if c not in report["metadata_columns_not_scaled"]
    ]
    transformed_frame = apply_log1p_transform(
        selected_panel,
        report["log1p_features"],
        canonical_feature_columns=[c for c in panel.columns if c in feature_columns],
    )
    scaler = joblib.load(scaler_path)
    transformed = scaler.transform(
        transformed_frame[feature_columns].to_numpy(dtype=np.float64)
    )
    kept_indices = [
        index for index, name in enumerate(feature_columns)
        if name != "file_other_count"
    ]
    expected_scaled = transformed[:, kept_indices]
    actual_scaled = selected_scaled[report["retained_features"]].to_numpy()
    assert np.allclose(actual_scaled, expected_scaled, rtol=1e-5, atol=1e-4)


def test_versioned_log1p_artifacts_match_canonical_without_modifying_it():
    daily_raw = ROOT / "data" / "interim" / "cert_r52_daily_user_features.csv.gz"
    daily_v2 = ROOT / "data" / "interim" / "cert_r52_daily_user_features_v2.csv.gz"
    panel_raw = ROOT / "data" / "interim" / "cert_r52_daily_user_panel.csv.gz"
    panel_v2 = ROOT / "data" / "interim" / "cert_r52_daily_user_panel_v2.csv.gz"
    missing = [
        path.relative_to(ROOT).as_posix()
        for path in (daily_raw, daily_v2, panel_raw, panel_v2)
        if not path.is_file()
    ]
    if missing:
        pytest.skip(
            "Local generated Layer 2 preprocessing artifacts are absent: "
            + ", ".join(missing)
        )

    raw = pd.read_csv(daily_raw, nrows=2000)
    transformed = pd.read_csv(daily_v2, nrows=2000)
    assert raw.columns.tolist() == transformed.columns.tolist()
    for column in LOG1P_FEATURES:
        np.testing.assert_allclose(
            transformed[column].to_numpy(dtype=np.float64),
            np.log1p(raw[column].to_numpy(dtype=np.float64)),
            rtol=1e-12,
            atol=1e-12,
        )
    non_listed = [
        column for column in raw.columns
        if column not in LOG1P_FEATURES
        and column not in {
            "user_id", "date", "total_event_count",
        }
    ]
    # Non-listed numeric features are numerically unchanged.
    metadata = set(_contract()["layer1_representation"]["metadata_columns_not_scaled"])
    for column in non_listed:
        if column in metadata:
            continue
        np.testing.assert_allclose(
            transformed[column].to_numpy(dtype=np.float64),
            raw[column].to_numpy(dtype=np.float64),
        )

    raw_panel = pd.read_csv(panel_raw, nrows=2000)
    panel = pd.read_csv(panel_v2, nrows=2000)
    assert raw_panel.columns.tolist() == panel.columns.tolist()
    for column in LOG1P_FEATURES:
        np.testing.assert_allclose(
            panel[column].to_numpy(dtype=np.float64),
            np.log1p(raw_panel[column].to_numpy(dtype=np.float64)),
            rtol=1e-12,
            atol=1e-12,
        )


def test_preprocessing_requires_no_labels_or_answers_and_rejects_label_columns():
    contract = _contract()
    output = contract["layer2"]["input_preprocessing"]
    assert contract["layer2"]["input"]["labels_input"] is False
    assert contract["layer2"]["input"]["user_id_input"] is False
    assert output["labels_or_answers_used"] is False
    with pytest.raises(ValueError, match="Label-related columns"):
        _reject_label_columns(["user_id", "label", "total_event_count"])
    frame = pd.DataFrame(
        {
            "total_event_count": [0.0, 1.0],
            "first_event_hour_sin": [0.0, 0.0],
        }
    )
    # Transform works from numeric columns only; no answer/label input exists.
    transformed = apply_log1p_transform(
        frame,
        ("total_event_count",),
        canonical_feature_columns=frame.columns.tolist(),
    )
    assert transformed.shape == frame.shape


def test_canonical_outputs_and_checkpoints_unchanged():
    contract = _contract()
    preserved = contract["layer2"]["input_preprocessing"].get(
        "legacy_preserved_sha256", {}
    )
    assert preserved, "Contract must record legacy artifact hashes."
    # Verify every locally present preserved artifact against its frozen hash.
    for relative_path, expected_hash in preserved.items():
        path = ROOT / relative_path
        if not path.is_file():
            continue
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        assert digest.hexdigest() == expected_hash, relative_path

    checkpoints = contract["reproducibility"]["checkpoints"]
    for key in ("baseline_bilstm_autoencoder", "bilstm_idec"):
        checkpoint = checkpoints[key]
        path = ROOT / checkpoint["path"]
        if not path.is_file():
            continue
        assert hashlib.sha256(path.read_bytes()).hexdigest() == checkpoint["sha256"]
        history_path = ROOT / checkpoint["history_path"]
        if history_path.is_file():
            assert (
                hashlib.sha256(history_path.read_bytes()).hexdigest()
                == checkpoint["history_sha256"]
            )

    new_paths = set(contract["layer2"]["input_preprocessing"]["output_paths"].values())
    legacy_paths = {
        "data/interim/cert_r52_daily_user_features.csv.gz",
        "data/interim/cert_r52_daily_user_panel.csv.gz",
        "data/interim/cert_r52_train_panel.csv.gz",
        "data/interim/cert_r52_validation_panel.csv.gz",
        "data/interim/cert_r52_test_panel.csv.gz",
        "data/interim/cert_r52_train_scaled.csv.gz",
        "data/interim/cert_r52_validation_scaled.csv.gz",
        "data/interim/cert_r52_test_scaled.csv.gz",
        "data/interim/cert_r52_standard_scaler.joblib",
        "data/processed/sequences",
    }
    assert new_paths.isdisjoint(legacy_paths)


def test_layer2_frozen_architecture_training_and_acceptance_config():
    contract = _contract()["layer2"]
    assert contract["input"]["input_shape"] == ["B", 7, 115]
    arch = contract["architecture"]
    assert arch["encoder"]["num_layers"] == 1
    assert arch["encoder"]["hidden_size_per_direction"] == 64
    assert arch["encoder"]["concatenated_hidden_size"] == 128
    assert arch["latent"]["in_features"] == 128
    assert arch["latent"]["out_features"] == 32
    assert arch["decoder"]["per_day_input_size"] == 40
    assert arch["decoder"]["positional_day_embedding_size"] == 8
    assert arch["decoder"]["hidden_size"] == 64
    assert arch["decoder"]["bidirectional"] is False
    assert arch["head"]["in_features"] == 64
    assert arch["head"]["out_features"] == 115
    assert arch["user_identity_input"] is False
    assert arch["label_input"] is False

    loss = contract["loss"]
    assert loss["huber_delta"] == 1.0
    assert loss["activity_weighting"]["active_observed_day_weight"] == 1.0
    assert loss["activity_weighting"]["observed_zero_activity_day_weight"] == 0.25
    assert loss["context_features_excluded"] is True
    score = contract["score_1"]
    assert score["endpoint_day_only"] is True
    assert score["active_day_scored"] is True
    assert score["inactive_day_available"] is False
    assert score["zero_fill_inactive"] is False
    assert score["seven_day_average_is_score_1"] is False

    training = contract["training"]
    assert training["optimizer"] == "AdamW"
    assert training["learning_rate"] == 0.001
    assert training["weight_decay"] == 0.00001
    assert training["batch_size"] == 512
    assert training["max_epochs"] == 30
    assert training["early_stopping_patience"] == 5
    assert training["gradient_clip_norm"] == 1.0
    assert training["seeds"] == [42, 43, 44, 45, 46]
    assert training["downstream_seed"]["value"] == 42

    acceptance = contract["acceptance_criteria"]
    assert acceptance["selection_reconstruction_improvement"][
        "minimum_relative_improvement_vs_all_zero"
    ] == 0.20
    assert acceptance["latent_collapse"]["dimension_std_min"] == 0.0001
    stability = acceptance["cross_seed_stability"]
    assert stability["seeds"] == [42, 43, 44, 45, 46]
    assert stability["minimum_pairwise_spearman"] == 0.8
    assert acceptance["all_zero_baseline"]["identical_across_seeds"] is True
    assert contract["threshold_dependency"]["explicit_alert_budget"] is None
    assert (
        contract["threshold_dependency"]["alert_budget_status"]
        == "PENDING_AUTHORITATIVE_ALERT_BUDGET"
    )
