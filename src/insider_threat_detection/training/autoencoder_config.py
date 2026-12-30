from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from ..data.preprocessing import compute_layer2_schema_hash

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_AUTOENCODER_CONFIG_PATH = "configs/temporal_autoencoder.yaml"

EXPECTED_GROUP_COUNTS: dict[str, int] = {
    "general": 7,
    "hourly_pattern": 12,
    "logon": 12,
    "device": 17,
    "file": 25,
    "email": 25,
    "http": 14,
}
EXPECTED_CONTEXT_FEATURES: tuple[str, ...] = (
    "is_weekend",
    "day_of_week_sin",
    "day_of_week_cos",
)
EXPECTED_INPUT_FEATURE_COUNT = 115
EXPECTED_BEHAVIORAL_FEATURE_COUNT = 112
EXPECTED_SEQUENCE_LENGTH = 7
EXPECTED_SEEDS: tuple[int, ...] = (42, 43, 44, 45, 46)
EXPECTED_DOWNSTREAM_SEED = 42


@dataclass(frozen=True)
class FeatureGroupSpec:
    name: str
    expected_count: int
    features: tuple[str, ...]
    feature_indices: tuple[int, ...]


@dataclass(frozen=True)
class AutoencoderConfig:
    root: Path
    path: Path
    sha256: str
    raw: dict[str, Any]
    contract: dict[str, Any]
    contract_path: Path
    feature_columns: tuple[str, ...]
    context_features: tuple[str, ...]
    feature_groups: tuple[FeatureGroupSpec, ...]
    group_feature_indices: tuple[tuple[int, ...], ...]
    context_feature_indices: tuple[int, ...]

    @property
    def sequence_length(self) -> int:
        return int(self.raw["input"]["sequence_length_days"])

    @property
    def feature_count(self) -> int:
        return len(self.feature_columns)

    @property
    def behavioral_feature_count(self) -> int:
        return sum(len(group.features) for group in self.feature_groups)

    @property
    def training(self) -> dict[str, Any]:
        return dict(self.raw["training"])

    @property
    def architecture(self) -> dict[str, Any]:
        return dict(self.raw["architecture"])

    @property
    def loss(self) -> dict[str, Any]:
        return dict(self.raw["loss"])

    @property
    def selection(self) -> dict[str, Any]:
        return dict(self.raw["selection"])

    @property
    def acceptance_criteria(self) -> dict[str, Any]:
        return dict(self.raw["acceptance_criteria"])

    @property
    def preprocessing(self) -> dict[str, Any]:
        return dict(self.raw["preprocessing"])

    @property
    def outputs(self) -> dict[str, Any]:
        return dict(self.raw["outputs"])

    @property
    def seeds(self) -> tuple[int, ...]:
        return tuple(int(seed) for seed in self.raw["training"]["seeds"])

    @property
    def downstream_seed(self) -> int:
        return int(self.raw["training"]["downstream_seed"])


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def feature_order_hash(feature_columns: list[str] | tuple[str, ...]) -> str:
    return hashlib.sha256("\n".join(feature_columns).encode("utf-8")).hexdigest()


def _require_equal(actual: Any, expected: Any, description: str) -> None:
    if actual != expected:
        raise ValueError(
            f"Layer 2 configuration mismatch for {description}: "
            f"expected {expected!r}, got {actual!r}."
        )


def _validate_frozen_contract_file_version(
    contract_section: dict[str, Any],
    contract: dict[str, Any],
) -> None:
    """Accept the current contract version or its pinned historical Layer 2 version."""
    frozen_version = contract_section.get("contract_file_version")
    current_version = contract.get("contract_version")
    allowed_versions = {current_version}
    lineage = contract.get("contract_lineage")
    if isinstance(lineage, dict):
        historical_version = lineage.get("frozen_layer2_config_contract_file_version")
        if historical_version is not None:
            _require_equal(
                lineage.get("previous_version"),
                historical_version,
                "contract_lineage.previous_version",
            )
            _require_equal(
                lineage.get("frozen_layer2_config_path"),
                DEFAULT_AUTOENCODER_CONFIG_PATH,
                "contract_lineage.frozen_layer2_config_path",
            )
            allowed_versions.add(historical_version)
    if frozen_version not in allowed_versions:
        raise ValueError(
            "Layer 2 configuration mismatch for contract.contract_file_version: "
            f"expected one of {sorted(allowed_versions)!r}, got {frozen_version!r}."
        )


def validate_feature_schema(
    input_section: dict[str, Any],
    contract: dict[str, Any],
) -> tuple[
    tuple[str, ...],
    tuple[str, ...],
    tuple[FeatureGroupSpec, ...],
    tuple[tuple[int, ...], ...],
    tuple[int, ...],
]:
    """Strictly validate the seven explicit groups and three context features."""
    if not isinstance(input_section, dict):
        raise ValueError("Layer 2 input configuration must be a mapping.")
    retained = list(
        contract["layer1_representation"]["retained_feature_columns"]
    )
    if len(retained) != EXPECTED_INPUT_FEATURE_COUNT:
        raise ValueError(
            f"Canonical feature manifest must contain 115 features; got {len(retained)}."
        )
    if len(set(retained)) != len(retained):
        raise ValueError("Canonical feature manifest contains duplicate features.")
    feature_columns = tuple(retained)
    index_by_name = {name: index for index, name in enumerate(feature_columns)}

    _require_equal(
        input_section.get("input_feature_count"),
        EXPECTED_INPUT_FEATURE_COUNT,
        "input.input_feature_count",
    )
    _require_equal(
        input_section.get("behavioral_feature_count"),
        EXPECTED_BEHAVIORAL_FEATURE_COUNT,
        "input.behavioral_feature_count",
    )
    _require_equal(
        input_section.get("context_feature_count"),
        len(EXPECTED_CONTEXT_FEATURES),
        "input.context_feature_count",
    )
    context = tuple(input_section.get("context_features", ()))
    _require_equal(context, EXPECTED_CONTEXT_FEATURES, "input.context_features")
    missing_context = [name for name in context if name not in index_by_name]
    if missing_context:
        raise ValueError(
            f"Context features absent from canonical input schema: {missing_context}"
        )
    _require_equal(
        input_section.get("context_features_are_input_only"),
        True,
        "input.context_features_are_input_only",
    )
    _require_equal(
        input_section.get("context_features_excluded_from_loss"),
        True,
        "input.context_features_excluded_from_loss",
    )
    _require_equal(
        input_section.get("context_features_excluded_from_score_1"),
        True,
        "input.context_features_excluded_from_score_1",
    )
    _require_equal(input_section.get("user_id_input"), False, "input.user_id_input")
    _require_equal(input_section.get("labels_input"), False, "input.labels_input")

    configured_groups = input_section.get("feature_groups")
    if not isinstance(configured_groups, dict):
        raise ValueError("input.feature_groups must be a mapping.")
    if set(configured_groups) != set(EXPECTED_GROUP_COUNTS):
        raise ValueError(
            "input.feature_groups must contain exactly the seven frozen groups; "
            f"got {sorted(configured_groups)}."
        )

    contract_groups = contract["layer2"]["input"]["feature_groups"]
    if set(contract_groups) != set(EXPECTED_GROUP_COUNTS):
        raise ValueError("Contract feature groups do not match the frozen group set.")

    group_specs: list[FeatureGroupSpec] = []
    flattened: list[str] = []
    for group_name, expected_count in EXPECTED_GROUP_COUNTS.items():
        group_config = configured_groups[group_name]
        if not isinstance(group_config, dict):
            raise ValueError(f"Group {group_name!r} must be a mapping.")
        expected_count_value = group_config.get("expected_count")
        _require_equal(
            expected_count_value,
            expected_count,
            f"input.feature_groups.{group_name}.expected_count",
        )
        features = group_config.get("features")
        if not isinstance(features, list) or not all(
            isinstance(feature, str) for feature in features
        ):
            raise ValueError(
                f"Group {group_name!r} features must be an explicit string list."
            )
        if len(features) != expected_count:
            raise ValueError(
                f"Group {group_name!r} must have exactly {expected_count} features; "
                f"got {len(features)}."
            )
        if len(set(features)) != len(features):
            raise ValueError(f"Group {group_name!r} contains duplicate features.")
        missing = [feature for feature in features if feature not in index_by_name]
        if missing:
            raise ValueError(
                f"Group {group_name!r} contains features absent from canonical "
                f"schema: {missing}"
            )
        contract_group = contract_groups[group_name]
        _require_equal(
            int(contract_group.get("expected_count", -1)),
            expected_count,
            f"contract input.feature_groups.{group_name}.expected_count",
        )
        _require_equal(
            list(features),
            list(contract_group["features"]),
            f"input.feature_groups.{group_name}.features",
        )
        flattened.extend(features)
        indices = tuple(index_by_name[feature] for feature in features)
        group_specs.append(
            FeatureGroupSpec(
                name=group_name,
                expected_count=expected_count,
                features=tuple(features),
                feature_indices=indices,
            )
        )

    if len(flattened) != EXPECTED_BEHAVIORAL_FEATURE_COUNT:
        raise ValueError(
            "Behavioral groups must cover exactly 112 features; "
            f"got {len(flattened)}."
        )
    if len(set(flattened)) != len(flattened):
        duplicates = sorted(
            {feature for feature in flattened if flattened.count(feature) > 1}
        )
        raise ValueError(f"Features assigned to multiple groups: {duplicates}")
    context_set = set(context)
    group_set = set(flattened)
    context_in_groups = sorted(context_set & group_set)
    if context_in_groups:
        raise ValueError(
            f"Context features must not appear in loss groups: {context_in_groups}"
        )
    expected_behavioral = set(feature_columns) - context_set
    missing_behavioral = sorted(expected_behavioral - group_set)
    extra_group_features = sorted(group_set - set(feature_columns))
    if missing_behavioral:
        raise ValueError(
            f"Behavioral features missing from groups: {missing_behavioral}"
        )
    if extra_group_features:
        raise ValueError(
            f"Group features absent from canonical schema: {extra_group_features}"
        )
    if group_set | context_set != set(feature_columns):
        raise ValueError(
            "Behavioral groups plus context features must cover all 115 input features."
        )
    context_indices = tuple(index_by_name[name] for name in context)
    group_indices = tuple(group.feature_indices for group in group_specs)
    return (
        feature_columns,
        context,
        tuple(group_specs),
        group_indices,
        context_indices,
    )


def _validate_architecture(
    architecture: dict[str, Any],
    contract: dict[str, Any],
) -> None:
    expected = contract["layer2"]["architecture"]
    _require_equal(
        architecture.get("input_size"),
        expected["encoder"]["input_size"],
        "architecture.input_size",
    )
    _require_equal(
        architecture.get("sequence_length"),
        contract["layer2"]["input"]["sequence_length_days"],
        "architecture.sequence_length",
    )
    encoder = architecture.get("encoder", {})
    expected_encoder = expected["encoder"]
    _require_equal(encoder.get("type"), "BiLSTM", "architecture.encoder.type")
    _require_equal(
        encoder.get("input_size"),
        expected_encoder["input_size"],
        "architecture.encoder.input_size",
    )
    _require_equal(
        encoder.get("num_layers"),
        expected_encoder["num_layers"],
        "architecture.encoder.num_layers",
    )
    _require_equal(
        encoder.get("hidden_size"),
        expected_encoder["hidden_size_per_direction"],
        "architecture.encoder.hidden_size",
    )
    _require_equal(
        encoder.get("hidden_size_per_direction"),
        expected_encoder["hidden_size_per_direction"],
        "architecture.encoder.hidden_size_per_direction",
    )
    _require_equal(
        encoder.get("bidirectional"),
        expected_encoder["bidirectional"],
        "architecture.encoder.bidirectional",
    )
    _require_equal(
        encoder.get("concatenated_hidden_size"),
        expected_encoder["concatenated_hidden_size"],
        "architecture.encoder.concatenated_hidden_size",
    )
    _require_equal(
        encoder.get("dropout"),
        expected_encoder["dropout"],
        "architecture.encoder.dropout",
    )
    latent = architecture.get("latent", {})
    expected_latent = expected["latent"]
    _require_equal(
        latent.get("type"),
        expected_latent["type"],
        "architecture.latent.type",
    )
    _require_equal(
        latent.get("in_features"),
        expected_latent["in_features"],
        "architecture.latent.in_features",
    )
    _require_equal(
        latent.get("out_features"),
        expected_latent["out_features"],
        "architecture.latent.out_features",
    )
    _require_equal(
        latent.get("latent_size"),
        expected_latent["latent_size"],
        "architecture.latent.latent_size",
    )
    decoder = architecture.get("decoder", {})
    expected_decoder = expected["decoder"]
    _require_equal(
        decoder.get("type"),
        expected_decoder["type"],
        "architecture.decoder.type",
    )
    _require_equal(
        decoder.get("num_layers"),
        expected_decoder["num_layers"],
        "architecture.decoder.num_layers",
    )
    _require_equal(
        decoder.get("hidden_size"),
        expected_decoder["hidden_size"],
        "architecture.decoder.hidden_size",
    )
    _require_equal(
        decoder.get("bidirectional"),
        expected_decoder["bidirectional"],
        "architecture.decoder.bidirectional",
    )
    _require_equal(
        decoder.get("latent_repeated_across_days"),
        True,
        "architecture.decoder.latent_repeated_across_days",
    )
    _require_equal(
        decoder.get("positional_day_embedding_size"),
        expected_decoder["positional_day_embedding_size"],
        "architecture.decoder.positional_day_embedding_size",
    )
    _require_equal(
        decoder.get("positional_day_embedding_count"),
        contract["layer2"]["input"]["sequence_length_days"],
        "architecture.decoder.positional_day_embedding_count",
    )
    _require_equal(
        decoder.get("per_day_input_size"),
        expected_decoder["per_day_input_size"],
        "architecture.decoder.per_day_input_size",
    )
    head = architecture.get("head", {})
    expected_head = expected["head"]
    _require_equal(head.get("type"), "Linear", "architecture.head.type")
    _require_equal(
        head.get("in_features"),
        expected_head["in_features"],
        "architecture.head.in_features",
    )
    _require_equal(
        head.get("out_features"),
        expected_head["out_features"],
        "architecture.head.out_features",
    )
    _require_equal(
        architecture.get("user_identity_input"),
        False,
        "architecture.user_identity_input",
    )
    _require_equal(
        architecture.get("label_input"),
        False,
        "architecture.label_input",
    )


def _validate_loss(loss: dict[str, Any], contract: dict[str, Any]) -> None:
    expected = contract["layer2"]["loss"]
    _require_equal(loss.get("type"), "group_balanced_huber", "loss.type")
    _require_equal(
        loss.get("huber_delta"),
        expected["huber_delta"],
        "loss.huber_delta",
    )
    _require_equal(
        loss.get("group_combination"),
        "arithmetic_mean_of_seven_group_means",
        "loss.group_combination",
    )
    _require_equal(loss.get("group_balance"), True, "loss.group_balance")
    _require_equal(
        loss.get("context_features_excluded"),
        True,
        "loss.context_features_excluded",
    )
    _require_equal(
        loss.get("context_features_weight"),
        0.0,
        "loss.context_features_weight",
    )
    _require_equal(
        loss.get("day_mask_codes"),
        {
            0: "invalid_or_unavailable_position",
            1: "observed_zero_activity_day",
            2: "observed_active_day",
        },
        "loss.day_mask_codes",
    )
    _require_equal(
        loss.get("day_weights"),
        {
            0: expected["activity_weighting"]["unavailable_or_missing_position_weight"],
            1: expected["activity_weighting"]["observed_zero_activity_day_weight"],
            2: expected["activity_weighting"]["active_observed_day_weight"],
        },
        "loss.day_weights",
    )
    _require_equal(
        loss.get("aggregation"),
        "L = sum(w[b,t] * e[b,t]) / sum(w[b,t])",
        "loss.aggregation",
    )


def _validate_training(training: dict[str, Any], contract: dict[str, Any]) -> None:
    expected = contract["layer2"]["training"]
    for key in (
        "optimizer",
        "learning_rate",
        "weight_decay",
        "batch_size",
        "max_epochs",
        "early_stopping_patience",
        "gradient_clip_norm",
        "huber_delta",
        "inactive_day_weight",
        "latent_size",
        "positional_embedding_size",
    ):
        _require_equal(training.get(key), expected[key], f"training.{key}")
    _require_equal(tuple(training.get("seeds", ())), EXPECTED_SEEDS, "training.seeds")
    _require_equal(
        training.get("downstream_seed"),
        EXPECTED_DOWNSTREAM_SEED,
        "training.downstream_seed",
    )
    _require_equal(training.get("deterministic"), True, "training.deterministic")
    dataloader = training.get("dataloader", {})
    _require_equal(
        dataloader.get("batch_size"),
        expected["batch_size"],
        "training.dataloader.batch_size",
    )
    _require_equal(
        dataloader.get("drop_last"),
        False,
        "training.dataloader.drop_last",
    )
    _require_equal(
        dataloader.get("memory_mapped_features"),
        True,
        "training.dataloader.memory_mapped_features",
    )


def _validate_selection(selection: dict[str, Any], contract: dict[str, Any]) -> None:
    expected = contract["temporal_splits"]["validation_subperiods"]["selection"]
    _require_equal(selection.get("split"), "validation", "selection.split")
    _require_equal(
        selection.get("window_end_start"),
        expected["window_end_start"],
        "selection.window_end_start",
    )
    _require_equal(
        selection.get("window_end_end"),
        expected["window_end_end"],
        "selection.window_end_end",
    )
    _require_equal(
        selection.get("early_stopping_population"),
        "active_final_day_only",
        "selection.early_stopping_population",
    )
    _require_equal(
        selection.get("primary_metric"),
        "active_final_day_group_balanced_huber_loss",
        "selection.primary_metric",
    )
    _require_equal(
        selection.get("forbidden_splits"),
        ["test"],
        "selection.forbidden_splits",
    )
    _require_equal(
        selection.get("forbidden_blocks"),
        ["calibration", "threshold"],
        "selection.forbidden_blocks",
    )


def _validate_acceptance(
    acceptance: dict[str, Any],
    contract: dict[str, Any],
) -> None:
    expected = contract["layer2"]["acceptance_criteria"]
    _require_equal(
        acceptance.get("frozen_before_training"),
        True,
        "acceptance_criteria.frozen_before_training",
    )
    improvement = acceptance.get("selection_reconstruction_improvement", {})
    expected_improvement = expected["selection_reconstruction_improvement"]
    _require_equal(
        improvement.get("metric"),
        "group_balanced_huber_reconstruction_error",
        "acceptance_criteria.selection_reconstruction_improvement.metric",
    )
    _require_equal(
        improvement.get("minimum_relative_improvement_vs_all_zero"),
        expected_improvement["minimum_relative_improvement_vs_all_zero"],
        "acceptance_criteria.selection_reconstruction_improvement.minimum",
    )
    _require_equal(
        improvement.get("primary_population"),
        "selection_active_final_day_windows",
        "acceptance_criteria.selection_reconstruction_improvement.primary_population",
    )
    _require_equal(
        improvement.get("secondary_report"),
        "all_window_diagnostics_reported_separately",
        "acceptance_criteria.selection_reconstruction_improvement.secondary_report",
    )
    _require_equal(
        improvement.get("all_window_uses_day_weights"),
        True,
        "acceptance_criteria.selection_reconstruction_improvement.all_window_uses_day_weights",
    )
    _require_equal(
        improvement.get("all_window_does_not_replace_primary"),
        True,
        "acceptance_criteria.selection_reconstruction_improvement.all_window_does_not_replace_primary",
    )
    collapse = acceptance.get("latent_collapse", {})
    expected_collapse = expected["latent_collapse"]
    _require_equal(
        collapse.get("latent_dimensions"),
        32,
        "acceptance_criteria.latent_collapse.latent_dimensions",
    )
    _require_equal(
        collapse.get("dimension_std_min"),
        expected_collapse["dimension_std_min"],
        "acceptance_criteria.latent_collapse.dimension_std_min",
    )
    _require_equal(
        collapse.get("report_each_dimension"),
        True,
        "acceptance_criteria.latent_collapse.report_each_dimension",
    )
    _require_equal(
        collapse.get("fail_if_any_dimension_collapsed"),
        True,
        "acceptance_criteria.latent_collapse.fail_if_any_dimension_collapsed",
    )
    _require_equal(
        collapse.get("population"),
        "selection_active_final_day_windows",
        "acceptance_criteria.latent_collapse.population",
    )
    stability = acceptance.get("cross_seed_stability", {})
    expected_stability = expected["cross_seed_stability"]
    _require_equal(
        tuple(stability.get("seeds", ())),
        EXPECTED_SEEDS,
        "acceptance_criteria.cross_seed_stability.seeds",
    )
    _require_equal(
        stability.get("population"),
        "common_selection_active_final_day_window_indices",
        "acceptance_criteria.cross_seed_stability.population",
    )
    _require_equal(
        stability.get("report_all_five_losses"),
        True,
        "acceptance_criteria.cross_seed_stability.report_all_five_losses",
    )
    _require_equal(
        stability.get("report_all_ten_pairwise_spearman"),
        True,
        "acceptance_criteria.cross_seed_stability.report_all_ten_pairwise_spearman",
    )
    _require_equal(
        stability.get("report_full_5x5_matrix"),
        True,
        "acceptance_criteria.cross_seed_stability.report_full_5x5_matrix",
    )
    _require_equal(
        stability.get("minimum_pairwise_spearman"),
        expected_stability["minimum_pairwise_spearman"],
        "acceptance_criteria.cross_seed_stability.minimum_pairwise_spearman",
    )
    _require_equal(
        stability.get("require_every_pair_at_least"),
        expected_stability["require_every_pair_at_least"],
        "acceptance_criteria.cross_seed_stability.require_every_pair_at_least",
    )
    _require_equal(
        stability.get("all_window_diagnostics_separate"),
        True,
        "acceptance_criteria.cross_seed_stability.all_window_diagnostics_separate",
    )
    baseline = acceptance.get("all_zero_baseline", {})
    _require_equal(
        baseline.get("input"),
        "zero_tensor_in_exact_scaled_model_input_space",
        "acceptance_criteria.all_zero_baseline.input",
    )
    _require_equal(
        baseline.get("same_groups_features_huber_endpoint_eligibility_and_aggregation"),
        True,
        "acceptance_criteria.all_zero_baseline.same_groups_features_huber_endpoint_eligibility_and_aggregation",
    )
    _require_equal(
        baseline.get("identical_across_seeds"),
        True,
        "acceptance_criteria.all_zero_baseline.identical_across_seeds",
    )


def validate_autoencoder_config_document(
    document: dict[str, Any],
    contract: dict[str, Any],
) -> tuple[
    tuple[str, ...],
    tuple[str, ...],
    tuple[FeatureGroupSpec, ...],
    tuple[tuple[int, ...], ...],
    tuple[int, ...],
]:
    """Validate a parsed Layer 2 config against the tracked frozen contract."""
    if not isinstance(document, dict):
        raise ValueError("Layer 2 configuration must be a YAML mapping.")
    _require_equal(
        document.get("layer2_config_version"),
        "layer2_bilstm_autoencoder_config_v1",
        "layer2_config_version",
    )
    _require_equal(document.get("status"), "frozen_before_training", "status")
    contract_section = document.get("contract", {})
    _require_equal(
        contract_section.get("path"),
        "configs/experiment_contract.yaml",
        "contract.path",
    )
    _require_equal(
        contract_section.get("layer2_section"),
        "layer2",
        "contract.layer2_section",
    )
    _require_equal(
        contract_section.get("frozen_contract_version"),
        contract["layer2"]["contract_version"],
        "contract.frozen_contract_version",
    )
    _validate_frozen_contract_file_version(contract_section, contract)

    preprocessing = document.get("preprocessing", {})
    frozen_preprocessing = contract["layer2"]["input_preprocessing"]
    for key in (
        "input_dataset_version",
        "transform_implementation_version",
        "schema_hash",
        "feature_order_hash",
    ):
        _require_equal(
            preprocessing.get(key),
            frozen_preprocessing[key],
            f"preprocessing.{key}",
        )
    _require_equal(
        preprocessing.get("feature_order_source"),
        "configs/experiment_contract.yaml#layer1_representation.retained_feature_columns",
        "preprocessing.feature_order_source",
    )
    expected_sequences_root = frozen_preprocessing["output_paths"]["sequences_dir"]
    expected_sequence_report = frozen_preprocessing["output_paths"]["sequence_report"]
    expected_preprocessing_report = frozen_preprocessing["output_paths"][
        "preprocessing_report"
    ]
    _require_equal(
        preprocessing.get("sequences_root"),
        expected_sequences_root,
        "preprocessing.sequences_root",
    )
    _require_equal(
        preprocessing.get("sequence_report"),
        expected_sequence_report,
        "preprocessing.sequence_report",
    )
    _require_equal(
        preprocessing.get("preprocessing_report"),
        expected_preprocessing_report,
        "preprocessing.preprocessing_report",
    )

    feature_columns, context, groups, group_indices, context_indices = (
        validate_feature_schema(document.get("input", {}), contract)
    )
    if feature_order_hash(feature_columns) != preprocessing["feature_order_hash"]:
        raise ValueError("Feature order hash does not match canonical manifest.")
    if compute_layer2_schema_hash(feature_columns) != preprocessing["schema_hash"]:
        raise ValueError("Schema hash does not match canonical preprocessing contract.")

    input_section = document.get("input", {})
    _require_equal(
        input_section.get("input_shape"),
        ["B", EXPECTED_SEQUENCE_LENGTH, EXPECTED_INPUT_FEATURE_COUNT],
        "input.input_shape",
    )
    _require_equal(
        input_section.get("sequence_length_days"),
        EXPECTED_SEQUENCE_LENGTH,
        "input.sequence_length_days",
    )

    _validate_architecture(document.get("architecture", {}), contract)
    _validate_loss(document.get("loss", {}), contract)
    _validate_training(document.get("training", {}), contract)
    _validate_selection(document.get("selection", {}), contract)
    _validate_acceptance(document.get("acceptance_criteria", {}), contract)

    score_1 = document.get("score_1", {})
    _require_equal(score_1.get("endpoint_day_only"), True, "score_1.endpoint_day_only")
    _require_equal(score_1.get("active_day_scored"), True, "score_1.active_day_scored")
    _require_equal(score_1.get("inactive_day_score"), None, "score_1.inactive_day_score")
    _require_equal(
        score_1.get("inactive_day_available"),
        False,
        "score_1.inactive_day_available",
    )
    _require_equal(score_1.get("zero_fill_inactive"), False, "score_1.zero_fill_inactive")
    _require_equal(
        score_1.get("seven_day_average_diagnostic_only"),
        True,
        "score_1.seven_day_average_diagnostic_only",
    )
    _require_equal(
        score_1.get("seven_day_average_is_score_1"),
        False,
        "score_1.seven_day_average_is_score_1",
    )
    _require_equal(
        score_1.get("context_features_excluded"),
        True,
        "score_1.context_features_excluded",
    )
    _require_equal(
        score_1.get("limitation"),
        "Score 1 measures reconstruction deviation on active days only. "
        "It does not directly score inactivity.",
        "score_1.limitation",
    )
    _require_equal(
        score_1.get("score_output_columns"),
        [
            "user_id",
            "date",
            "score1",
            "score1_available",
            "seed",
            "run_id",
        ],
        "score_1.score_output_columns",
    )

    threshold = document.get("threshold_dependency", {})
    contract_threshold = contract["layer2"]["threshold_dependency"]
    _require_equal(
        threshold.get("alert_budget_status"),
        contract_threshold["alert_budget_status"],
        "threshold_dependency.alert_budget_status",
    )
    _require_equal(
        threshold.get("explicit_alert_budget"),
        contract_threshold["explicit_alert_budget"],
        "threshold_dependency.explicit_alert_budget",
    )
    _require_equal(
        threshold.get("layer2_training_blocked"),
        False,
        "threshold_dependency.layer2_training_blocked",
    )

    outputs = document.get("outputs", {})
    _require_equal(
        outputs.get("root"),
        "data/processed/layer2_bilstm_autoencoder",
        "outputs.root",
    )
    _require_equal(
        outputs.get("require_fresh_run_directory"),
        True,
        "outputs.require_fresh_run_directory",
    )
    _require_equal(
        outputs.get("overwrite_existing_outputs"),
        False,
        "outputs.overwrite_existing_outputs",
    )
    return feature_columns, context, groups, group_indices, context_indices


def load_autoencoder_config(
    config_path: str | Path = DEFAULT_AUTOENCODER_CONFIG_PATH,
    *,
    root: str | Path | None = None,
    contract_path: str | Path | None = None,
) -> AutoencoderConfig:
    """Load and strictly validate the frozen Layer 2 YAML configuration."""
    base = Path(root).resolve() if root is not None else PROJECT_ROOT
    path = Path(config_path)
    if not path.is_absolute():
        path = base / path
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Layer 2 config not found: {path}")

    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise ValueError("Layer 2 config must be a mapping.")
    configured_contract = document.get("contract", {}).get(
        "path", "configs/experiment_contract.yaml"
    )
    contract_file = (
        Path(contract_path)
        if contract_path is not None
        else Path(configured_contract)
    )
    if not contract_file.is_absolute():
        contract_file = base / contract_file
    contract_file = contract_file.resolve()
    if not contract_file.is_file():
        raise FileNotFoundError(f"Experiment contract not found: {contract_file}")
    contract = yaml.safe_load(contract_file.read_text(encoding="utf-8"))
    if not isinstance(contract, dict) or "layer2" not in contract:
        raise ValueError("Experiment contract does not contain a layer2 section.")

    (
        feature_columns,
        context,
        groups,
        group_indices,
        context_indices,
    ) = validate_autoencoder_config_document(document, contract)

    return AutoencoderConfig(
        root=base,
        path=path,
        sha256=sha256_file(path),
        raw=document,
        contract=contract,
        contract_path=contract_file,
        feature_columns=feature_columns,
        context_features=context,
        feature_groups=groups,
        group_feature_indices=group_indices,
        context_feature_indices=context_indices,
    )


def validate_preprocessing_reports(
    config: AutoencoderConfig,
    *,
    root: str | Path | None = None,
) -> dict[str, Any]:
    """Validate tracked v2 reports and schema order against the Layer 2 config."""
    base = config.root if root is None else Path(root).resolve()
    preprocessing_path = base / config.preprocessing["preprocessing_report"]
    sequence_report_path = base / config.preprocessing["sequence_report"]
    if not preprocessing_path.is_file():
        raise FileNotFoundError(
            f"v2 preprocessing report not found: {preprocessing_path}"
        )
    if not sequence_report_path.is_file():
        raise FileNotFoundError(f"v2 sequence report not found: {sequence_report_path}")

    preprocessing_report = json.loads(preprocessing_path.read_text(encoding="utf-8"))
    sequence_report = json.loads(sequence_report_path.read_text(encoding="utf-8"))
    retained = list(config.feature_columns)
    frozen = config.preprocessing
    if preprocessing_report.get("input_dataset_version") != frozen[
        "input_dataset_version"
    ]:
        raise ValueError("v2 preprocessing report dataset version mismatch.")
    if preprocessing_report.get("transform_implementation_version") != frozen[
        "transform_implementation_version"
    ]:
        raise ValueError("v2 preprocessing report transform version mismatch.")
    if preprocessing_report.get("schema_hash") != frozen["schema_hash"]:
        raise ValueError("v2 preprocessing report schema hash mismatch.")
    if preprocessing_report.get("retained_features") != retained:
        raise ValueError("v2 preprocessing report feature order mismatch.")
    if preprocessing_report.get("retained_feature_count") != len(retained):
        raise ValueError("v2 preprocessing report feature count mismatch.")
    if preprocessing_report.get("validation_passed") is not True:
        raise ValueError("v2 preprocessing report did not pass validation.")
    if preprocessing_report.get("fit_split") != "train":
        raise ValueError("v2 preprocessing scaler was not fitted on Train only.")
    if preprocessing_report.get("labels_used") is not False:
        raise ValueError("v2 preprocessing report indicates labels were used.")
    if preprocessing_report.get("answers_directory_accessed") is not False:
        raise ValueError("v2 preprocessing accessed the answers directory.")

    if sequence_report.get("input_dataset_version") != frozen[
        "input_dataset_version"
    ]:
        raise ValueError("v2 sequence report dataset version mismatch.")
    if sequence_report.get("transform_implementation_version") != frozen[
        "transform_implementation_version"
    ]:
        raise ValueError("v2 sequence report transform version mismatch.")
    if sequence_report.get("feature_count") != len(retained):
        raise ValueError("v2 sequence report feature count mismatch.")
    if sequence_report.get("feature_columns") != retained:
        raise ValueError("v2 sequence report feature order mismatch.")
    if sequence_report.get("validation_passed") is not True:
        raise ValueError("v2 sequence report did not pass validation.")
    if sequence_report.get("labels_used") is not False:
        raise ValueError("v2 sequence report indicates labels were used.")
    if sequence_report.get("answers_directory_accessed") is not False:
        raise ValueError("v2 sequence report accessed the answers directory.")
    if sequence_report.get("windows_cross_split_boundaries") is not False:
        raise ValueError("v2 sequence report indicates split crossing.")
    if sequence_report.get("windows_bridge_missing_calendar_days") is not False:
        raise ValueError("v2 sequence report indicates gap bridging.")
    day_mask = sequence_report.get("day_mask", {})
    if day_mask.get("enabled") is not True:
        raise ValueError("v2 sequence report does not enable day masks.")
    if day_mask.get("shape") != ["N", config.sequence_length]:
        raise ValueError("v2 sequence report day-mask shape mismatch.")
    expected_mask_codes = {
        name: int(code) for code, name in config.loss["day_mask_codes"].items()
    }
    if day_mask.get("codes") != expected_mask_codes:
        raise ValueError("v2 sequence report day-mask codes mismatch.")
    return {
        "preprocessing_report": str(preprocessing_path),
        "sequence_report": str(sequence_report_path),
        "preprocessing_report_sha256": sha256_file(preprocessing_path),
        "sequence_report_sha256": sha256_file(sequence_report_path),
    }
