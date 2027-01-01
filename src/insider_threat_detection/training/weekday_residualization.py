"""Train-only weekday-mean latent residualization diagnostic experiment.

This module evaluates endpoint-weekday mean residualization of the frozen
32-dimensional Train latents for each checkpoint independently. It never reads
labels, answers, Validation, or Test data; it never trains IDEC or modifies
frozen Autoencoder artifacts.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import statistics
import time
import warnings
from collections import Counter
from collections.abc import Sequence
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
import yaml
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score

from ..data.window_dataset import load_split_metadata, sequence_split_paths
from .autoencoder_config import load_autoencoder_config, sha256_file
from .clustering_analysis import (
    ClusteringAnalysisConfig,
    TrainActivePopulation,
    analyze_kmeans_candidate,
    build_deterministic_user_subsamples,
    canonical_array_sha256,
    collect_environment,
    collect_git_state,
    compute_cluster_diagnostics,
    compute_cramers_v_diagnostics,
    create_fresh_run_directory,
    derive_full_population_kmeans_random_state,
    load_checkpoint_latents,
    load_clustering_analysis_config,
    load_registered_pca_projection,
    load_train_active_population,
    payload_has_no_user_id_keys,
    population_report,
    project_with_registered_pca,
    subsample_report,
    write_json,
)

DEFAULT_EXPERIMENT_CONFIG_PATH = "configs/weekday_residualization.yaml"
WEEKDAY_NAMES = (
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
)
WEEKDAY_CODES = tuple(range(7))
FORBIDDEN_REPORT_KEYS = {
    "user_id",
    "user_ids",
    "active_user_ids",
    "selected_user_ids",
}


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _resolve_path(root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def _array_json_list(array: np.ndarray) -> list[Any]:
    return np.asarray(array).tolist()


def load_experiment_configuration(
    *,
    root: str | Path | None = None,
    experiment_config_path: str | Path = DEFAULT_EXPERIMENT_CONFIG_PATH,
) -> tuple[Path, dict[str, Any], str, ClusteringAnalysisConfig]:
    """Load and validate the pre-registered experiment config."""
    clustering_config = load_clustering_analysis_config(root=root)
    root_path = clustering_config.root
    path = _resolve_path(root_path, experiment_config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Experiment configuration not found: {path}")
    raw_bytes = path.read_bytes()
    config_hash = hashlib.sha256(raw_bytes).hexdigest()
    document = yaml.safe_load(raw_bytes.decode("utf-8"))
    _require(isinstance(document, dict), "Experiment config must be a mapping.")
    _require(
        document.get("experiment_config_version")
        == "weekday_residualization_train_only_v1",
        "Unexpected experiment config version.",
    )
    _require(
        document.get("status") == "APPROVED_FOR_TRAIN_ONLY_DIAGNOSTIC_EXPERIMENT",
        "Experiment config is not approved for execution.",
    )
    _require(
        document.get("execution_scope")
        == (
            "train_only_weekday_residualization_pca_kmeans_stability_and_"
            "original_partition_comparison"
        ),
        "Unexpected experiment execution scope.",
    )
    input_section = document["input"]
    _require(input_section.get("split") == "train", "Only Train split is allowed.")
    _require(
        input_section.get("active_final_day_rule") == "day_mask[:, -1] == 2",
        "Active-final-day rule changed.",
    )
    _require(
        list(input_section["frozen_checkpoint_seeds"])
        == [spec.seed for spec in clustering_config.checkpoints],
        "Frozen checkpoint seeds disagree with the registered config.",
    )
    _require(
        int(input_section["latent_dimension"])
        == clustering_config.pca_input_dimension,
        "Latent dimension mismatch.",
    )
    weekday_section = document["weekday_definition"]
    _require(
        list(weekday_section["weekday_codes"]) == list(WEEKDAY_CODES)
        and list(weekday_section["weekday_names"]) == list(WEEKDAY_NAMES),
        "Weekday codes/names must be Monday=0 through Sunday=6.",
    )
    _require(
        weekday_section.get("source") == "window_end_date",
        "Weekday source must be window_end_date.",
    )
    residual_section = document["residualization"]
    _require(
        residual_section.get("formula")
        == "z_residual[i] = z[i] - mean_latent[endpoint_weekday[i]]",
        "Residualization formula changed.",
    )
    _require(residual_section.get("train_only") is True, "Residualization must be Train-only.")
    _require(
        residual_section.get("use_validation_test_labels_or_answers") is False,
        "Validation/Test/labels/answers are forbidden.",
    )
    pca_section = document["pca"]
    _require(
        int(pca_section["input_dimensions"]) == clustering_config.pca_input_dimension
        and int(pca_section["output_dimensions"])
        == clustering_config.pca_output_dimension
        and pca_section["solver"] == clustering_config.pca_solver
        and pca_section["centering"] is clustering_config.pca_center
        and pca_section["whitening"] is clustering_config.pca_whiten
        and pca_section["scaling"] == clustering_config.pca_scaling
        and pca_section["z_score"] is clustering_config.pca_z_score
        and pca_section["random_state"] is None,
        "PCA settings must preserve the registered settings.",
    )
    kmeans_section = document["kmeans"]
    _require(
        list(kmeans_section["candidate_k"]) == list(clustering_config.candidate_k)
        and kmeans_section["initialization"] == clustering_config.kmeans_initialization
        and int(kmeans_section["restart_count_n_init"]) == clustering_config.kmeans_n_init
        and int(kmeans_section["max_iter"]) == clustering_config.kmeans_max_iter
        and float(kmeans_section["tolerance_tol"]) == clustering_config.kmeans_tol
        and kmeans_section["algorithm"] == clustering_config.kmeans_algorithm
        and kmeans_section["copy_x"] is clustering_config.kmeans_copy_x
        and int(kmeans_section["verbose"]) == clustering_config.kmeans_verbose,
        "K-means settings must preserve the registered settings.",
    )
    stability_section = document["stability"]
    _require(
        int(stability_section["downstream_seed"]) == clustering_config.downstream_seed
        and int(stability_section["full_train_fit_id"])
        == clustering_config.full_train_fit_id
        and int(stability_section["number_of_subsamples"])
        == clustering_config.number_of_subsamples
        and float(stability_section["subsample_fraction_of_users"])
        == clustering_config.subsample_fraction
        and float(stability_section["acceptance_threshold"])
        == clustering_config.stability_threshold
        and stability_section["require_every_pair_at_least_threshold"] is True
        and int(stability_section["number_of_pairwise_comparisons"]) == 10
        and stability_section["reuse_previously_registered_user_subsamples"] is True,
        "Stability protocol must preserve the registered user-level protocol.",
    )
    viability_section = document["cluster_viability"]
    _require(
        float(viability_section["minimum_cluster_fraction"])
        == clustering_config.minimum_cluster_fraction
        and float(viability_section["maximum_cluster_fraction"])
        == clustering_config.maximum_cluster_fraction
        and viability_section["empty_clusters_valid"] is False,
        "Cluster viability thresholds must preserve registered settings.",
    )
    criteria_section = document["pre_registered_criteria"]
    _require(
        list(criteria_section["preserve_candidate_k"])
        == list(clustering_config.candidate_k)
        and criteria_section["stability_criterion"]
        == "all ten pairwise ARIs >= 0.8"
        and criteria_section["viability_criterion"]
        == "no empty clusters and every cluster share in [0.01, 0.60]"
        and criteria_section["weekday_association_criterion"]
        == "Cramer's V < 0.3 for every checkpoint and candidate K"
        and criteria_section["weekday_association_strict_inequality"] is True
        and criteria_section["no_criteria_changes_after_results"] is True,
        "Pre-registered criteria changed.",
    )
    restrictions = document["restrictions"]
    _require(
        restrictions.get("train_only") is True
        and restrictions.get("labels_or_answers_allowed") is False
        and restrictions.get("validation_or_test_access_allowed") is False
        and restrictions.get("idec_training_allowed") is False
        and restrictions.get("autoencoder_retraining_allowed") is False
        and restrictions.get("frozen_artifact_modification_allowed") is False
        and restrictions.get("score_2_implementation_allowed") is False
        and restrictions.get("threshold_selection_allowed") is False,
        "Restrictions are not preserved.",
    )
    output_section = document["output"]
    _require(
        output_section["output_root_requires_fresh_run_directory"] is True
        and output_section["overwrite_existing_artifacts"] is False
        and output_section["preserve_original_and_residualized_outputs_separately"] is True,
        "Output policy must use fresh separate outputs.",
    )
    return clustering_config.root, document, config_hash, clustering_config


def endpoint_weekdays(
    population: TrainActivePopulation,
    layer2_config: Any,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Load active Train metadata and verify Monday=0..Sunday=6 weekdays."""
    paths = sequence_split_paths(layer2_config, "train", root=layer2_config.root)
    metadata = load_split_metadata(paths.metadata)
    active_metadata = metadata.iloc[population.active_window_positions]
    metadata_users = active_metadata["user_id"].astype(str).to_numpy(dtype=str)
    _require(
        np.array_equal(metadata_users, population.active_user_ids),
        "Active metadata users disagree with population users.",
    )
    raw_dates = active_metadata["window_end_date"].astype(str).to_numpy(dtype=str)
    parsed = pd.to_datetime(pd.Series(raw_dates), format="%Y-%m-%d", errors="raise")
    _require(not parsed.isna().any(), "Invalid endpoint dates.")
    weekdays = parsed.dt.day_of_week.to_numpy(dtype=np.int64)
    _require(
        weekdays.shape == (population.active_windows,)
        and int(weekdays.min()) == 0
        and int(weekdays.max()) == 6
        and set(np.unique(weekdays).tolist()) == set(WEEKDAY_CODES),
        "Endpoint weekdays must cover all seven Monday=0..Sunday=6 codes.",
    )
    unique_dates = sorted(set(raw_dates.tolist()))
    date_check_count = 0
    for value in unique_dates:
        python_weekday = date.fromisoformat(value).weekday()
        matches = np.flatnonzero(raw_dates == value)
        if matches.size:
            _require(
                bool((weekdays[matches] == python_weekday).all()),
                f"Weekday mismatch for date {value}.",
            )
            date_check_count += 1
    counts = np.bincount(weekdays, minlength=7)
    verification = {
        "weekday_source": "window_end_date",
        "weekday_order": [
            {"code": code, "name": WEEKDAY_NAMES[code]} for code in WEEKDAY_CODES
        ],
        "weekday_counts": [int(value) for value in counts],
        "weekday_percentages": [
            float(value) / float(weekdays.size) * 100.0 for value in counts
        ],
        "unique_dates_verified_against_python_date_weekday": date_check_count,
        "all_weekdays_present": bool(np.all(counts > 0)),
        "monday_0_through_sunday_6_verified": True,
    }
    return weekdays, verification


def compute_weekday_means(
    latents: np.ndarray,
    weekdays: np.ndarray,
    *,
    expected_dimension: int = 32,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact per-weekday mean latent vectors (7 x dimension)."""
    values = np.asarray(latents, dtype=np.float64)
    day_array = np.asarray(weekdays, dtype=np.int64)
    _require(
        values.ndim == 2 and values.shape[1] == expected_dimension,
        "Latents must have shape (N, 32).",
    )
    _require(day_array.shape == (values.shape[0],), "Weekday shape mismatch.")
    _require(np.isfinite(values).all(), "Latents contain non-finite values.")
    counts = np.bincount(day_array, minlength=7).astype(np.int64)
    _require(counts.shape == (7,) and np.all(counts > 0), "Each weekday must be present.")
    sums = np.zeros((7, expected_dimension), dtype=np.float64)
    np.add.at(sums, day_array, values)
    means = sums / counts.astype(np.float64)[:, None]
    residual = values - means[day_array]
    return means, residual, counts


def verify_weekday_means_and_residualization(
    latents: np.ndarray,
    weekdays: np.ndarray,
    means: np.ndarray,
    residual: np.ndarray,
    counts: np.ndarray,
) -> dict[str, Any]:
    """Independently verify mean formula, reconstruction, and residual balance."""
    values = np.asarray(latents, dtype=np.float64)
    _require(means.shape == (7, values.shape[1]), "Weekday mean shape mismatch.")
    independent_means = np.vstack(
        [values[weekdays == code].mean(axis=0) for code in WEEKDAY_CODES]
    )
    max_mean_diff = float(np.max(np.abs(independent_means - means)))
    reconstructed = residual + means[weekdays]
    reconstruction_max_abs = float(np.max(np.abs(reconstructed - values)))
    residual_weekday_means = np.vstack(
        [residual[weekdays == code].mean(axis=0) for code in WEEKDAY_CODES]
    )
    residual_mean_max_abs = float(np.max(np.abs(residual_weekday_means)))
    recalculated_residual = values - means[weekdays]
    residual_formula_max_abs = float(np.max(np.abs(recalculated_residual - residual)))
    _require(max_mean_diff <= 1e-12, "Weekday mean verification failed.")
    _require(reconstruction_max_abs <= 1e-12, "Residual reconstruction failed.")
    _require(residual_formula_max_abs <= 1e-12, "Residual formula verification failed.")
    _require(residual_mean_max_abs <= 1e-12, "Residual weekday means are not zero.")
    return {
        "weekday_count_sum_matches_population": bool(int(counts.sum()) == values.shape[0]),
        "weekday_means_shape": list(means.shape),
        "weekday_counts": [int(value) for value in counts],
        "weekday_means_independent_max_abs_diff": max_mean_diff,
        "residual_formula_max_abs_diff": residual_formula_max_abs,
        "reconstruction_max_abs_diff": reconstruction_max_abs,
        "residual_weekday_mean_max_abs": residual_mean_max_abs,
        "weekday_mean_formula_verified": True,
        "residual_formula_verified": True,
        "weekday_order_verified": True,
    }


def detailed_weekday_table(
    labels: np.ndarray,
    weekdays: np.ndarray,
    *,
    k: int,
    cramers_v_threshold: float = 0.3,
) -> dict[str, Any]:
    """Build complete K x 7 counts, row/column percentages, and Cramer's V."""
    label_array = np.asarray(labels, dtype=np.int64)
    day_array = np.asarray(weekdays, dtype=np.int64)
    _require(label_array.ndim == 1 and label_array.size > 0, "Labels must be 1D.")
    _require(day_array.shape == label_array.shape, "Weekday shape mismatch.")
    _require(
        int(label_array.min()) >= 0 and int(label_array.max()) < int(k),
        "Labels outside [0, K).",
    )
    _require(
        int(day_array.min()) >= 0 and int(day_array.max()) < 7,
        "Weekdays outside [0, 7).",
    )
    counts = np.zeros((int(k), 7), dtype=np.int64)
    np.add.at(counts, (label_array, day_array), 1)
    population_size = int(counts.sum())
    _require(population_size == label_array.size, "Contingency table count mismatch.")
    row_totals = counts.sum(axis=1)
    column_totals = counts.sum(axis=0)
    row_percentages: list[list[float | None]] = []
    for row_index in range(int(k)):
        total = int(row_totals[row_index])
        if total == 0:
            row_percentages.append([None] * 7)
        else:
            row_percentages.append(
                [float(value) / float(total) * 100.0 for value in counts[row_index]]
            )
    column_percentages: list[list[float | None]] = []
    for row_index in range(int(k)):
        row_values: list[float | None] = []
        for day_index in range(7):
            total = int(column_totals[day_index])
            if total == 0:
                row_values.append(None)
            else:
                row_values.append(
                    float(counts[row_index, day_index]) / float(total) * 100.0
                )
        column_percentages.append(row_values)
    base = compute_cramers_v_diagnostics(
        label_array,
        day_array,
        k=int(k),
        weekday_count=7,
    )
    table_list = counts.tolist()
    _require(
        table_list == base["contingency_table"],
        "Detailed table disagrees with shared Cramer's V implementation.",
    )
    cramers_v = base["cramers_v"]
    pass_criterion = bool(
        cramers_v is not None and float(cramers_v) < float(cramers_v_threshold)
    )
    return {
        "cluster_axis": "rows cluster 0 through K-1",
        "weekday_axis": "columns Monday=0 through Sunday=6",
        "weekday_codes": list(WEEKDAY_CODES),
        "weekday_names": list(WEEKDAY_NAMES),
        "contingency_table_counts": table_list,
        "row_totals_cluster_sizes": [int(value) for value in row_totals],
        "row_percentages_within_cluster": row_percentages,
        "column_totals_weekday_sizes": [int(value) for value in column_totals],
        "column_percentages_within_weekday": column_percentages,
        "cluster_sizes": [int(value) for value in row_totals],
        "cluster_percentages": [
            float(value) / float(population_size) * 100.0 for value in row_totals
        ],
        "population_size": population_size,
        "chi_square": float(base["chi_square"]),
        "degrees_of_freedom": int(base["degrees_of_freedom"]),
        "minimum_dimension": int(base["minimum_dimension"]),
        "cramers_v": None if cramers_v is None else float(cramers_v),
        "cramers_v_threshold": float(cramers_v_threshold),
        "cramers_v_strict_less_than_threshold": True,
        "weekday_association_criterion_pass": pass_criterion,
    }


def format_weekday_table_text(seed: int, table: dict[str, Any]) -> str:
    """Format one complete table with all requested normalized views."""
    k = len(table["contingency_table_counts"])
    summary_line = (
        f"Checkpoint seed {seed} | K={k} | population={table['population_size']} | "
        f"Cramer's V={table['cramers_v']:.6f} (< {table['cramers_v_threshold']} pass="
        f"{table['weekday_association_criterion_pass']})"
    )
    weekday_line = (
        "Weekday order: Monday(0), Tuesday(1), Wednesday(2), Thursday(3), "
        "Friday(4), Saturday(5), Sunday(6)"
    )
    lines = [summary_line, weekday_line]
    header = "cluster | " + " | ".join(
        f"{name}({code})" for code, name in enumerate(WEEKDAY_NAMES)
    ) + " | cluster_size"
    lines.append("Counts:")
    lines.append(header)
    for cluster in range(k):
        values = " | ".join(
            str(int(value)) for value in table["contingency_table_counts"][cluster]
        )
        lines.append(
            f"{cluster} | {values} | {table['row_totals_cluster_sizes'][cluster]}"
        )
    lines.append(
        "column_totals | "
        + " | ".join(str(int(v)) for v in table["column_totals_weekday_sizes"])
        + f" | {table['population_size']}"
    )
    lines.append("Row-normalized percentages (within cluster):")
    lines.append(header)
    for cluster in range(k):
        values = " | ".join(
            "NA" if value is None else f"{float(value):.4f}%"
            for value in table["row_percentages_within_cluster"][cluster]
        )
        lines.append(
            f"{cluster} | {values} | "
            f"{table['cluster_percentages'][cluster]:.4f}%"
        )
    lines.append("Column-normalized percentages (within endpoint weekday):")
    lines.append(header)
    for cluster in range(k):
        values = " | ".join(
            "NA" if value is None else f"{float(value):.4f}%"
            for value in table["column_percentages_within_weekday"][cluster]
        )
        lines.append(
            f"{cluster} | {values} | {table['row_totals_cluster_sizes'][cluster]}"
        )
    lines.append("Cluster sizes / percentages:")
    for cluster in range(k):
        lines.append(
            f"cluster {cluster}: {table['row_totals_cluster_sizes'][cluster]} "
            f"({table['cluster_percentages'][cluster]:.4f}%)"
        )
    return "\n".join(lines)


def fit_pca_on_residualized_latents(
    residual: np.ndarray,
    *,
    seed: int,
    config: ClusteringAnalysisConfig,
    output_dir: Path,
) -> tuple[np.ndarray, dict[str, Any], Path, str]:
    """Fit registered full-SVD PCA on the full residualized Train population."""
    values = np.asarray(residual, dtype=np.float64)
    _require(
        values.ndim == 2
        and values.shape[1] == config.pca_input_dimension
        and np.isfinite(values).all(),
        "Residualized latent matrix has invalid shape/values.",
    )
    pca = PCA(
        n_components=config.pca_output_dimension,
        copy=True,
        whiten=config.pca_whiten,
        svd_solver=config.pca_solver,
        random_state=None,
    )
    projected = np.asarray(pca.fit_transform(values), dtype=np.float64)
    expected_shape = (values.shape[0], config.pca_output_dimension)
    _require(projected.shape == expected_shape, "PCA projected shape mismatch.")
    _require(np.isfinite(projected).all(), "PCA projected values are non-finite.")
    _require(
        pca.components_.shape
        == (config.pca_output_dimension, config.pca_input_dimension),
        "PCA components shape mismatch.",
    )
    artifact_path = output_dir / f"residualized_pca_seed_{seed}.npz"
    if artifact_path.exists():
        raise FileExistsError(f"Refusing to overwrite PCA artifact: {artifact_path}")
    ratios = np.asarray(pca.explained_variance_ratio_, dtype=np.float64)
    np.savez_compressed(
        artifact_path,
        components=pca.components_,
        mean=pca.mean_,
        explained_variance=pca.explained_variance_,
        explained_variance_ratio=ratios,
        singular_values=pca.singular_values_,
        n_samples=np.asarray([values.shape[0]], dtype=np.int64),
        input_dimension=np.asarray([config.pca_input_dimension], dtype=np.int64),
        output_dimension=np.asarray([config.pca_output_dimension], dtype=np.int64),
    )
    artifact_sha = sha256_file(artifact_path)
    metadata = {
        "seed": int(seed),
        "population_size": int(values.shape[0]),
        "input_shape": [int(values.shape[0]), config.pca_input_dimension],
        "output_shape": list(projected.shape),
        "pca_settings": {
            "method": "PCA",
            "input_dimensions": config.pca_input_dimension,
            "output_dimensions": config.pca_output_dimension,
            "centering_enabled": config.pca_center,
            "centering_implementation": "scikit-learn PCA internal full-population mean subtraction",
            "scaling_before_pca": config.pca_scaling,
            "external_standard_scaler": config.pca_external_scaler,
            "z_score": config.pca_z_score,
            "whitening": config.pca_whiten,
            "solver": config.pca_solver,
            "random_state": None,
            "random_state_rule": "Not used; full SVD PCA is deterministic.",
            "copy": True,
        },
        "explained_variance": [float(v) for v in pca.explained_variance_],
        "explained_variance_ratios": [float(v) for v in ratios],
        "cumulative_explained_variance": [float(v) for v in np.cumsum(ratios)],
        "total_explained_variance_ratio": float(np.sum(ratios)),
        "singular_values": [float(v) for v in pca.singular_values_],
        "components_shape": list(pca.components_.shape),
        "components_dtype": str(pca.components_.dtype),
        "mean_shape": list(pca.mean_.shape),
        "projection_matrix_sha256": canonical_array_sha256(pca.components_),
        "projection_mean_sha256": canonical_array_sha256(pca.mean_),
        "artifact": {
            "path": artifact_path.name,
            "sha256": artifact_sha,
            "bytes": artifact_path.stat().st_size,
        },
    }
    return projected, metadata, artifact_path, artifact_sha


def fit_full_population_kmeans_for_k(
    projected: np.ndarray,
    *,
    seed: int,
    candidate_k: int,
    config: ClusteringAnalysisConfig,
    output_dir: Path,
    artifact_filename: str | None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any], dict[str, Any]]:
    """Fit full-population K-means with registered settings and seed rule."""
    values = np.asarray(projected, dtype=np.float64)
    _require(
        values.ndim == 2
        and values.shape[1] == config.pca_output_dimension
        and values.shape[0] >= int(candidate_k)
        and np.isfinite(values).all(),
        "Projected matrix is invalid for K-means.",
    )
    random_state = derive_full_population_kmeans_random_state(
        downstream_seed=config.downstream_seed,
        checkpoint_seed=seed,
        k=int(candidate_k),
        full_train_fit_id=config.full_train_fit_id,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = KMeans(
            n_clusters=int(candidate_k),
            init=config.kmeans_initialization,
            n_init=config.kmeans_n_init,
            max_iter=config.kmeans_max_iter,
            tol=config.kmeans_tol,
            verbose=config.kmeans_verbose,
            random_state=random_state,
            copy_x=config.kmeans_copy_x,
            algorithm=config.kmeans_algorithm,
        )
        model.fit(values)
    warning_messages = [
        f"{item.category.__name__}: {item.message}" for item in caught
    ]
    labels = np.asarray(model.labels_, dtype=np.int64)
    centers = np.asarray(model.cluster_centers_, dtype=np.float64)
    _require(labels.shape == (values.shape[0],), "K-means labels shape mismatch.")
    _require(
        centers.shape == (int(candidate_k), config.pca_output_dimension),
        "K-means centers shape mismatch.",
    )
    _require(
        np.isfinite(labels).all() and np.isfinite(centers).all(),
        "K-means output is non-finite.",
    )
    cluster_diagnostics = compute_cluster_diagnostics(
        labels,
        candidate_k=int(candidate_k),
        minimum_cluster_fraction=config.minimum_cluster_fraction,
        maximum_cluster_fraction=config.maximum_cluster_fraction,
    )
    cluster_diagnostics["convergence_warnings"] = warning_messages
    artifact_path: Path | None = None
    artifact_sha: str | None = None
    if artifact_filename is not None:
        artifact_path = output_dir / artifact_filename
        if artifact_path.exists():
            raise FileExistsError(
                f"Refusing to overwrite K-means artifact: {artifact_path}"
            )
        np.savez_compressed(
            artifact_path,
            centers=centers,
            labels=labels.astype(np.int32),
            kmeans_random_state=np.asarray([random_state], dtype=np.uint32),
            full_train_fit_id=np.asarray([config.full_train_fit_id], dtype=np.int32),
            k=np.asarray([int(candidate_k)], dtype=np.int32),
            inertia=np.asarray([float(model.inertia_)], dtype=np.float64),
            n_iter=np.asarray([int(model.n_iter_)], dtype=np.int32),
            population_size=np.asarray([values.shape[0]], dtype=np.int64),
        )
        artifact_sha = sha256_file(artifact_path)
    entry = {
        "checkpoint_seed": int(seed),
        "k": int(candidate_k),
        "kmeans_random_state": int(random_state),
        "full_train_fit_id": int(config.full_train_fit_id),
        "random_state_rule": (
            "SeedSequence([downstream_seed, checkpoint_seed, K, "
            "full_train_fit_id]).generate_state(1, dtype=uint32)[0]"
        ),
        "population_size": int(values.shape[0]),
        "inertia": float(model.inertia_),
        "n_iter": int(model.n_iter_),
        "centers_shape": list(centers.shape),
        "centers_sha256": canonical_array_sha256(centers),
        "labels_sha256": canonical_array_sha256(labels.astype(np.float64)),
        "cluster_diagnostics": cluster_diagnostics,
        "artifact": None
        if artifact_path is None
        else {
            "path": artifact_path.name,
            "sha256": artifact_sha,
            "bytes": artifact_path.stat().st_size,
        },
    }
    return labels, centers, entry, cluster_diagnostics


def load_existing_k5_assignments(
    diagnostics_root: Path,
    seed: int,
    *,
    expected_population: int,
    expected_random_state: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Load and verify the committed original K=5 full-population artifact."""
    manifest_path = diagnostics_root / "run_manifest.json"
    _require(manifest_path.is_file(), "Original diagnostics manifest missing.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    artifact_path = diagnostics_root / f"full_population_kmeans_seed_{seed}.npz"
    _require(artifact_path.is_file(), "Original K=5 assignment artifact missing.")
    matching = [
        item
        for item in manifest["artifacts"]
        if item["path"] == artifact_path.name
    ]
    _require(len(matching) == 1, "Original artifact not uniquely listed in manifest.")
    actual_sha = sha256_file(artifact_path)
    _require(
        actual_sha == matching[0]["sha256"],
        "Original K=5 artifact SHA-256 disagrees with manifest.",
    )
    with np.load(artifact_path, allow_pickle=False) as archive:
        labels = np.asarray(archive["labels"], dtype=np.int64)
        centers = np.asarray(archive["centers"], dtype=np.float64)
        recorded_random_state = int(archive["kmeans_random_state"][0])
        recorded_fit_id = int(archive["full_train_fit_id"][0])
        recorded_k = int(archive["k"][0])
        recorded_population = int(archive["population_size"][0])
    _require(labels.shape == (expected_population,), "Original labels shape mismatch.")
    _require(centers.shape[0] == 5 and recorded_k == 5, "Original K mismatch.")
    _require(recorded_fit_id == 5, "Original fit id is not 5.")
    _require(
        recorded_random_state == expected_random_state,
        "Original K=5 random state mismatch.",
    )
    _require(recorded_population == expected_population, "Original population mismatch.")
    metadata = {
        "path": artifact_path.relative_to(diagnostics_root).as_posix(),
        "full_path": artifact_path.as_posix(),
        "sha256": actual_sha,
        "manifest_sha256": sha256_file(manifest_path),
        "k": 5,
        "kmeans_random_state": recorded_random_state,
        "population_size": recorded_population,
    }
    return labels, centers, metadata


def audit_dominant_share_from_raw_assignments(
    labels_by_seed: dict[int, np.ndarray],
    user_ids: np.ndarray,
    *,
    reported_by_seed: dict[int, dict[str, Any]],
    k: int = 5,
) -> dict[str, Any]:
    """Recompute per-user dominant-cluster shares directly from raw labels."""
    users = np.asarray(user_ids, dtype=str)
    _require(users.ndim == 1 and users.size > 0, "User grouping array is empty.")
    per_seed: dict[str, Any] = {}
    all_medians: list[float] = []
    for seed in sorted(labels_by_seed):
        labels = np.asarray(labels_by_seed[seed], dtype=np.int64)
        _require(labels.shape == users.shape, "Raw labels/users shape mismatch.")
        _require(
            int(labels.min()) >= 0 and int(labels.max()) < k,
            "Raw cluster assignment out of range.",
        )
        counts_by_user: dict[str, list[int]] = {}
        for user, cluster in zip(users.tolist(), labels.tolist()):
            bucket = counts_by_user.get(user)
            if bucket is None:
                bucket = [0] * k
                counts_by_user[user] = bucket
            bucket[int(cluster)] += 1
        shares: list[float] = []
        dominant_counts: list[int] = []
        total_counts: list[int] = []
        ratios: list[tuple[int, int]] = []
        for bucket in counts_by_user.values():
            total = int(sum(bucket))
            dominant = int(max(bucket))
            if total <= 0:
                raise RuntimeError("User has no assigned windows.")
            shares.append(float(dominant) / float(total))
            dominant_counts.append(dominant)
            total_counts.append(total)
            ratios.append((dominant, total))
        shares_array = np.asarray(shares, dtype=np.float64)
        recomputed = {
            "recomputed_eligible_user_count": len(shares),
            "recomputed_mean": float(np.mean(shares_array)),
            "recomputed_minimum": float(np.min(shares_array)),
            "recomputed_maximum": float(np.max(shares_array)),
            "recomputed_q05": float(np.percentile(shares_array, 5, method="linear")),
            "recomputed_q1": float(np.percentile(shares_array, 25, method="linear")),
            "recomputed_median_numpy": float(
                np.percentile(shares_array, 50, method="linear")
            ),
            "recomputed_median_python_statistics": float(statistics.median(shares)),
            "recomputed_q3": float(np.percentile(shares_array, 75, method="linear")),
            "recomputed_q95": float(np.percentile(shares_array, 95, method="linear")),
        }
        reported = reported_by_seed[int(seed)]
        fields = {
            "mean": "recomputed_mean",
            "minimum": "recomputed_minimum",
            "maximum": "recomputed_maximum",
            "q05": "recomputed_q05",
            "q1": "recomputed_q1",
            "median": "recomputed_median_numpy",
            "q3": "recomputed_q3",
            "q95": "recomputed_q95",
        }
        comparisons: dict[str, Any] = {}
        for reported_key, recomputed_key in fields.items():
            reported_value = float(reported[reported_key])
            recomputed_value = float(recomputed[recomputed_key])
            comparisons[reported_key] = {
                "reported": reported_value,
                "recomputed": recomputed_value,
                "absolute_difference": abs(reported_value - recomputed_value),
                "matches_within_1e-12": abs(reported_value - recomputed_value) <= 1e-12,
            }
        _require(
            all(item["matches_within_1e-12"] for item in comparisons.values()),
            f"Recomputed dominant-share statistics disagree for seed {seed}.",
        )
        share_float_counts = Counter(round(value, 15) for value in shares)
        top_shares = share_float_counts.most_common(8)
        ratio_counts = Counter(
            f"{dominant}/{total}" for dominant, total in ratios
        )
        window_total_counts = Counter(int(value) for value in total_counts)
        dominant_count_counts = Counter(int(value) for value in dominant_counts)
        sorted_pairs = sorted(ratios, key=lambda item: item[0] / item[1])
        if len(sorted_pairs) % 2 == 0:
            middle_left = sorted_pairs[len(sorted_pairs) // 2 - 1]
            middle_right = sorted_pairs[len(sorted_pairs) // 2]
            median_pair_fraction = {
                "middle_left": f"{middle_left[0]}/{middle_left[1]}",
                "middle_right": f"{middle_right[0]}/{middle_right[1]}",
            }
        else:
            middle = sorted_pairs[len(sorted_pairs) // 2]
            median_pair_fraction = {"middle": f"{middle[0]}/{middle[1]}"}
        per_seed[str(seed)] = {
            **recomputed,
            "reported_vs_recomputed": comparisons,
            "all_reported_statistics_match_recomputed": True,
            "reported_median_equals_recomputed_median": bool(
                abs(
                    float(reported["median"])
                    - float(recomputed["recomputed_median_numpy"])
                )
                <= 1e-15
            ),
            "distinct_share_value_count": len(share_float_counts),
            "top_share_values": [
                {
                    "share": float(value),
                    "user_count": int(count),
                    "percent_of_users": float(count) / float(len(shares)) * 100.0,
                }
                for value, count in top_shares
            ],
            "top_dominant_over_total_ratios": [
                {
                    "fraction": fraction,
                    "user_count": int(count),
                    "percent_of_users": float(count) / float(len(shares)) * 100.0,
                }
                for fraction, count in ratio_counts.most_common(8)
            ],
            "user_total_window_count_distribution": {
                str(key): int(value)
                for key, value in sorted(window_total_counts.items())
            },
            "dominant_window_count_distribution": {
                str(key): int(value)
                for key, value in sorted(dominant_count_counts.items())
            },
            "median_user_ratio_candidates": median_pair_fraction,
        }
        all_medians.append(float(recomputed["recomputed_median_numpy"]))
    medians_equal = bool(
        len(all_medians) == 5
        and all(abs(value - all_medians[0]) <= 1e-15 for value in all_medians)
    )
    return {
        "audit_type": "direct_raw_assignment_dominant_share_audit_v1",
        "method": (
            "Per-user raw hard-assignment counts recomputed directly from the "
            "committed full-population K-means labels and Train metadata user "
            "grouping; dominant share = max cluster count / user total active "
            "Train windows; no user identifiers exported."
        ),
        "eligible_user_count": len(set(users.tolist())),
        "all_five_recomputed_medians_equal": medians_equal,
        "recomputed_medians_by_seed": {
            str(seed): float(value)
            for seed, value in zip(sorted(labels_by_seed), all_medians)
        },
        "reported_medians_by_seed": {
            str(seed): float(reported_by_seed[seed]["median"])
            for seed in sorted(labels_by_seed)
        },
        "equality_is_genuine_recomputed_from_raw_assignments": bool(
            medians_equal
            and all(
                abs(
                    float(reported_by_seed[seed]["median"])
                    - float(
                        per_seed[str(seed)]["recomputed_median_numpy"]
                    )
                )
                <= 1e-15
                for seed in sorted(labels_by_seed)
            )
        ),
        "no_user_identifiers_exported": True,
        "per_checkpoint": per_seed,
    }


def _stability_with_median(
    projected_residualized: np.ndarray,
    subsamples: Sequence[Any],
    *,
    seed: int,
    candidate_k: int,
    config: ClusteringAnalysisConfig,
) -> dict[str, Any]:
    """Run the registered subsample stability protocol and add the median."""
    result = analyze_kmeans_candidate(
        projected_residualized,
        subsamples,
        checkpoint_seed=seed,
        candidate_k=candidate_k,
        config=config,
    )
    aris = np.asarray(result["stability"]["all_10_pairwise_aris"], dtype=np.float64)
    result["stability"]["median"] = float(np.median(aris))
    result["stability"]["minimum"] = float(np.min(aris))
    result["stability"]["maximum"] = float(np.max(aris))
    _require(aris.size == 10, "Expected exactly ten pairwise stability ARIs.")
    _require(bool(np.isfinite(aris).all()), "Non-finite pairwise ARI.")
    result["stability"]["all_ten_aris_ge_threshold"] = bool(
        np.all(aris >= float(config.stability_threshold))
    )
    _require(
        result["stability"]["all_ten_aris_ge_threshold"]
        == result["stability_acceptance"],
        "Stability acceptance disagrees with pairwise threshold check.",
    )
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Run Train-only weekday-mean latent residualization, PCA/K-means "
            "evaluation for K={5,8,10,15}, stability, and comparison diagnostics."
        )
    )
    parser.add_argument("--root", default=None)
    parser.add_argument(
        "--experiment-config",
        default=DEFAULT_EXPERIMENT_CONFIG_PATH,
    )
    arguments = parser.parse_args(argv)
    manifest_path = run_weekday_residualization_experiment(
        root=arguments.root,
        experiment_config_path=arguments.experiment_config,
    )
    print(manifest_path)
    return 0


def run_weekday_residualization_experiment(
    *,
    root: str | Path | None = None,
    experiment_config_path: str | Path = DEFAULT_EXPERIMENT_CONFIG_PATH,
) -> Path:
    """Execute the complete pre-registered Train-only diagnostic experiment."""
    started_at = datetime.now(timezone.utc)
    started_monotonic = time.monotonic()
    root_path, experiment_config, experiment_config_sha, config = (
        load_experiment_configuration(
            root=root,
            experiment_config_path=experiment_config_path,
        )
    )
    if sklearn.__version__ != config.expected_sklearn_version:
        raise RuntimeError(
            "Pinned scikit-learn version mismatch: expected "
            f"{config.expected_sklearn_version}, found {sklearn.__version__}."
        )
    git_before = collect_git_state(root_path)
    layer2_config = load_autoencoder_config(
        config.layer2_config_path,
        root=root_path,
        contract_path=config.contract_path,
    )
    _require(
        layer2_config.sha256 == config.layer2_config_sha256,
        "Frozen Layer 2 config hash changed.",
    )
    population = load_train_active_population(
        layer2_config,
        config.inactive_endpoint_limitation,
    )
    weekdays, weekday_verification = endpoint_weekdays(population, layer2_config)
    subsamples = build_deterministic_user_subsamples(
        population.active_user_ids,
        downstream_seed=config.downstream_seed,
        number_of_subsamples=config.number_of_subsamples,
        subsample_fraction=config.subsample_fraction,
    )
    _require(len(subsamples) == 5, "Expected five registered user subsamples.")

    input_section = experiment_config["input"]
    diagnostics_root = _resolve_path(
        root_path,
        str(input_section["original_full_population_diagnostics_run"]),
    )
    diagnostics_manifest_path = diagnostics_root / "run_manifest.json"
    diagnostics_report_path = diagnostics_root / "cluster_diagnostics_report.json"
    diagnostics_manifest = json.loads(
        diagnostics_manifest_path.read_text(encoding="utf-8")
    )
    prior_diagnostics_report = json.loads(
        diagnostics_report_path.read_text(encoding="utf-8")
    )
    prior_diagnostics_hashes = {
        str(path.name): sha256_file(path)
        for path in (
            diagnostics_manifest_path,
            diagnostics_report_path,
            diagnostics_root / "full_population_kmeans_report.json",
        )
    }
    for item in diagnostics_manifest["artifacts"]:
        target = diagnostics_root / item["path"]
        _require(
            target.is_file() and sha256_file(target) == item["sha256"],
            f"Historical diagnostics artifact changed: {item['path']}",
        )

    output_root = _resolve_path(
        root_path,
        str(experiment_config["output"]["output_root"]),
    )
    output_dir, run_id = create_fresh_run_directory(output_root)
    output_records: list[dict[str, Any]] = []

    def record_output(path: Path, kind: str, seed: int | None = None) -> str:
        digest = sha256_file(path)
        output_records.append(
            {
                "path": path.name,
                "kind": kind,
                "seed": seed,
                "sha256": digest,
                "bytes": path.stat().st_size,
            }
        )
        return digest

    original_tables_by_seed: dict[str, Any] = {}
    original_labels_k5_by_seed: dict[int, np.ndarray] = {}
    original_k5_artifact_metadata: dict[str, Any] = {}
    table_text_sections: list[str] = []
    for spec in config.checkpoints:
        expected_random_state = derive_full_population_kmeans_random_state(
            downstream_seed=config.downstream_seed,
            checkpoint_seed=spec.seed,
            k=5,
            full_train_fit_id=config.full_train_fit_id,
        )
        labels, _centers, metadata = load_existing_k5_assignments(
            diagnostics_root,
            spec.seed,
            expected_population=population.active_windows,
            expected_random_state=expected_random_state,
        )
        original_labels_k5_by_seed[spec.seed] = labels
        original_k5_artifact_metadata[str(spec.seed)] = metadata
        original_table = detailed_weekday_table(
            labels,
            weekdays,
            k=5,
            cramers_v_threshold=0.3,
        )
        prior_table = prior_diagnostics_report["checkpoints"][str(spec.seed)][
            "cramers_v"
        ]
        _require(
            original_table["contingency_table_counts"]
            == prior_table["contingency_table"]
            and abs(
                float(original_table["cramers_v"]) - float(prior_table["cramers_v"])
            )
            <= 1e-15,
            f"Original weekday table disagrees with prior report for seed {spec.seed}.",
        )
        original_tables_by_seed[str(spec.seed)] = original_table
        table_text_sections.append(format_weekday_table_text(spec.seed, original_table))

    print("\n\n".join(table_text_sections), flush=True)
    tables_json_path = output_dir / "original_weekday_tables.json"
    tables_json = {
        "report_type": "original_full_population_weekday_tables_v1",
        "weekday_order": [
            {"code": code, "name": WEEKDAY_NAMES[code]} for code in WEEKDAY_CODES
        ],
        "original_k": 5,
        "source_diagnostics_run": str(
            diagnostics_root.relative_to(root_path).as_posix()
        ),
        "checkpoints": original_tables_by_seed,
        "no_user_identifiers_exported": True,
    }
    write_json(tables_json_path, tables_json)
    record_output(tables_json_path, "original_weekday_tables_json")
    tables_txt_path = output_dir / "original_weekday_tables.txt"
    tables_txt_path.write_text(
        "\n\n".join(table_text_sections) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    record_output(tables_txt_path, "original_weekday_tables_text")

    reported_dominant = {
        int(seed): prior_diagnostics_report["checkpoints"][str(seed)][
            "dominant_cluster_share"
        ]
        for seed in original_labels_k5_by_seed
    }
    dominant_audit = audit_dominant_share_from_raw_assignments(
        original_labels_k5_by_seed,
        population.active_user_ids,
        reported_by_seed=reported_dominant,
        k=5,
    )
    dominant_audit_path = output_dir / "dominant_share_audit.json"
    write_json(dominant_audit_path, dominant_audit)
    record_output(dominant_audit_path, "dominant_share_audit")
    print(
        "Dominant-share audit: computed medians="
        + json.dumps(dominant_audit["recomputed_medians_by_seed"])
        + " genuine_equality="
        + str(dominant_audit["equality_is_genuine_recomputed_from_raw_assignments"]),
        flush=True,
    )

    candidate_k_values = [int(value) for value in experiment_config["kmeans"]["candidate_k"]]
    pca_specs_by_seed = {
        spec.seed: spec for spec in config.full_population_pca_artifacts
    }
    checkpoint_results: dict[str, Any] = {}
    verification_by_seed: dict[str, Any] = {}
    original_extra_artifacts: list[dict[str, Any]] = []

    for spec in config.checkpoints:
        seed = int(spec.seed)
        print(f"Processing checkpoint seed {seed}...", flush=True)
        latents = load_checkpoint_latents(spec, config, population)
        original_projection = load_registered_pca_projection(
            pca_specs_by_seed[seed],
            config,
        )
        original_projected = project_with_registered_pca(
            latents.active_latents,
            original_projection,
            expected_input_dimension=config.pca_input_dimension,
            expected_output_dimension=config.pca_output_dimension,
        )
        recomputed_original_k5_labels, _recomputed_k5_centers, recomputed_k5_entry, _ = (
            fit_full_population_kmeans_for_k(
                original_projected,
                seed=seed,
                candidate_k=5,
                config=config,
                output_dir=output_dir,
                artifact_filename=None,
            )
        )
        existing_k5_labels = original_labels_k5_by_seed[seed]
        _require(
            np.array_equal(existing_k5_labels, recomputed_original_k5_labels),
            f"Recomputed original K=5 labels disagree with committed artifact for seed {seed}.",
        )
        _require(
            original_k5_artifact_metadata[str(seed)]["kmeans_random_state"]
            == recomputed_k5_entry["kmeans_random_state"],
            "Original K=5 random state verification failed.",
        )

        weekday_means, residual_latents, weekday_counts = compute_weekday_means(
            latents.active_latents,
            weekdays,
            expected_dimension=config.pca_input_dimension,
        )
        weekday_verification = verify_weekday_means_and_residualization(
            latents.active_latents,
            weekdays,
            weekday_means,
            residual_latents,
            weekday_counts,
        )
        weekday_means_path = output_dir / f"weekday_means_seed_{seed}.npz"
        if weekday_means_path.exists():
            raise FileExistsError(f"Refusing to overwrite: {weekday_means_path}")
        np.savez(
            weekday_means_path,
            weekday_means=weekday_means,
            weekday_counts=weekday_counts,
            weekday_codes=np.asarray(WEEKDAY_CODES, dtype=np.int64),
            weekday_names=np.asarray(WEEKDAY_NAMES, dtype="U9"),
        )
        weekday_means_sha = record_output(
            weekday_means_path,
            "weekday_latent_means",
            seed,
        )
        residual_projected, residual_pca_metadata, pca_path, _pca_sha = (
            fit_pca_on_residualized_latents(
                residual_latents,
                seed=seed,
                config=config,
                output_dir=output_dir,
            )
        )
        record_output(pca_path, "residualized_pca", seed)

        existing_k5_artifact_path = (
            diagnostics_root / f"full_population_kmeans_seed_{seed}.npz"
        )
        original_k5_entry = {
            **recomputed_k5_entry,
            "artifact": {
                "path": existing_k5_artifact_path.relative_to(root_path).as_posix(),
                "sha256": original_k5_artifact_metadata[str(seed)]["sha256"],
                "bytes": existing_k5_artifact_path.stat().st_size,
                "source": "committed_original_full_population_diagnostics",
            },
        }
        original_labels_for_k: dict[int, np.ndarray] = {5: existing_k5_labels}
        original_entries_for_k: dict[int, dict[str, Any]] = {5: original_k5_entry}
        for candidate_k in candidate_k_values:
            if candidate_k == 5:
                continue
            original_labels, _centers, original_entry, _diag = (
                fit_full_population_kmeans_for_k(
                    original_projected,
                    seed=seed,
                    candidate_k=candidate_k,
                    config=config,
                    output_dir=output_dir,
                    artifact_filename=(
                        f"original_full_population_kmeans_seed_{seed}_k_{candidate_k}.npz"
                    ),
                )
            )
            original_labels_for_k[candidate_k] = original_labels
            original_entries_for_k[candidate_k] = original_entry
            original_extra_artifacts.append(
                {
                    "seed": seed,
                    "k": candidate_k,
                    **original_entry["artifact"],
                }
            )
            record_output(
                output_dir
                / f"original_full_population_kmeans_seed_{seed}_k_{candidate_k}.npz",
                "original_full_population_kmeans",
                seed,
            )

        k_results: dict[str, Any] = {}
        for candidate_k in candidate_k_values:
            residual_labels, _residual_centers, residual_full_entry, residual_full_diag = (
                fit_full_population_kmeans_for_k(
                    residual_projected,
                    seed=seed,
                    candidate_k=candidate_k,
                    config=config,
                    output_dir=output_dir,
                    artifact_filename=(
                        f"residualized_full_population_kmeans_seed_{seed}_k_{candidate_k}.npz"
                    ),
                )
            )
            residual_artifact_sha = record_output(
                output_dir
                / f"residualized_full_population_kmeans_seed_{seed}_k_{candidate_k}.npz",
                "residualized_full_population_kmeans",
                seed,
            )
            residual_table = detailed_weekday_table(
                residual_labels,
                weekdays,
                k=candidate_k,
                cramers_v_threshold=0.3,
            )
            stability_result = _stability_with_median(
                residual_projected,
                subsamples,
                seed=seed,
                candidate_k=candidate_k,
                config=config,
            )
            original_labels = original_labels_for_k[candidate_k]
            _require(
                original_labels.shape == residual_labels.shape
                == (population.active_windows,),
                "Original/residualized full-population window mismatch.",
            )
            original_vs_residual_ari = float(
                adjusted_rand_score(original_labels, residual_labels)
            )
            _require(
                math.isfinite(original_vs_residual_ari),
                "Original-versus-residualized ARI is non-finite.",
            )
            stability_pass = bool(
                stability_result["stability"]["all_ten_aris_ge_threshold"]
            )
            full_pop_viability_pass = bool(
                residual_full_diag["viable"]
                and residual_full_diag["empty_cluster_count"] == 0
            )
            subsample_viability_pass = bool(
                stability_result["viability_acceptance"]
            )
            viability_pass = bool(
                full_pop_viability_pass and subsample_viability_pass
            )
            weekday_pass = bool(
                residual_table["weekday_association_criterion_pass"]
            )
            overall_pass = bool(
                stability_pass and viability_pass and weekday_pass
            )
            k_results[str(candidate_k)] = {
                "candidate_k": candidate_k,
                "full_population_residualized": {
                    **residual_full_entry,
                    "artifact": {
                        **residual_full_entry["artifact"],
                        "sha256": residual_artifact_sha,
                    },
                    "cluster_sizes": residual_table["row_totals_cluster_sizes"],
                    "cluster_percentages": residual_table["cluster_percentages"],
                    "weekday_table": residual_table,
                },
                "subsample_stability_residualized": {
                    "protocol": {
                        "reused_registered_user_subsamples": True,
                        "subsamples": subsample_report(subsamples),
                        "comparison_population": (
                            "exact common active Train windows between each pair "
                            "of the five registered user subsamples"
                        ),
                        "acceptance_threshold": config.stability_threshold,
                        "number_of_pairs": 10,
                        "metric": "adjusted_rand_score",
                    },
                    "all_10_pairwise_aris": stability_result["stability"][
                        "all_10_pairwise_aris"
                    ],
                    "minimum": stability_result["stability"]["minimum"],
                    "median": stability_result["stability"]["median"],
                    "maximum": stability_result["stability"]["maximum"],
                    "arithmetic_mean": stability_result["stability"][
                        "arithmetic_mean"
                    ],
                    "sample_std_ddof_1": stability_result["stability"][
                        "sample_std_ddof_1"
                    ],
                    "pairwise_comparisons": stability_result[
                        "pairwise_comparisons"
                    ],
                    "fits": stability_result["fits"],
                    "subsample_viability_acceptance": stability_result[
                        "viability_acceptance"
                    ],
                    "stability_acceptance": stability_result[
                        "stability_acceptance"
                    ],
                },
                "original_vs_residualized_full_population_ari": (
                    original_vs_residual_ari
                ),
                "original_partition_reference": {
                    "candidate_k": candidate_k,
                    "labels_source": (
                        "committed original full-population K=5 artifact"
                        if candidate_k == 5
                        else "fresh original registered-PCA full-population K-means fit for this K"
                    ),
                    "kmeans_random_state": original_entries_for_k[candidate_k][
                        "kmeans_random_state"
                    ],
                    "cluster_diagnostics": original_entries_for_k[candidate_k][
                        "cluster_diagnostics"
                    ],
                    "artifact": original_entries_for_k[candidate_k]["artifact"],
                },
                "criteria": {
                    "stability_criterion": "all ten pairwise ARIs >= 0.8",
                    "stability_criterion_pass": stability_pass,
                    "full_population_viability_criterion": (
                        "no empty clusters and every cluster share in [0.01, 0.60]"
                    ),
                    "full_population_viability_criterion_pass": full_pop_viability_pass,
                    "subsample_fits_viability_criterion_pass": subsample_viability_pass,
                    "combined_viability_criterion_pass": viability_pass,
                    "weekday_association_criterion": "Cramer's V < 0.3",
                    "weekday_association_criterion_pass": weekday_pass,
                    "all_preregistered_criteria_pass": overall_pass,
                },
            }
            print(
                f"  seed={seed} K={candidate_k}: full_viable={full_pop_viability_pass} "
                f"stab_pass={stability_pass} minARI={stability_result['stability']['minimum']:.4f} "
                f"medianARI={stability_result['stability']['median']:.4f} "
                f"V={residual_table['cramers_v']:.4f} weekday_pass={weekday_pass} "
                f"orig_vs_resid_ARI={original_vs_residual_ari:.4f}",
                flush=True,
            )

        checkpoint_results[str(seed)] = {
            "seed": seed,
            "checkpoint": {
                "path": spec.path,
                "sha256": latents.checkpoint_sha256,
                "train_latents_path": latents.train_latents_path.relative_to(
                    root_path
                ).as_posix(),
                "train_latents_sha256": latents.train_latents_sha256,
                "binding_check": latents.binding_check,
            },
            "weekday_residualization": {
                "weekday_means_artifact": {
                    "path": weekday_means_path.name,
                    "sha256": weekday_means_sha,
                },
                "verification": weekday_verification,
                "train_only_weekday_means_reused_within_checkpoint": True,
            },
            "residualized_pca": residual_pca_metadata,
            "candidate_k_results": k_results,
        }
        verification_by_seed[str(seed)] = {
            "weekday_means_and_residualization": weekday_verification,
            "original_k5_recomputed_exactly_matches_committed_labels": True,
            "original_k5_random_state_verified": True,
            "original_k5_artifact_sha256": original_k5_artifact_metadata[str(seed)][
                "sha256"
            ],
            "assignments": {
                str(candidate_k): {
                    "original_assigned_count": int(
                        original_labels_for_k[candidate_k].size
                    ),
                    "residualized_assigned_count": int(
                        k_results[str(candidate_k)]["full_population_residualized"][
                            "population_size"
                        ]
                    ),
                    "expected_eligible_count": int(population.active_windows),
                    "all_assigned_exactly_once": bool(
                        original_labels_for_k[candidate_k].size
                        == population.active_windows
                        and k_results[str(candidate_k)][
                            "full_population_residualized"
                        ]["population_size"]
                        == population.active_windows
                    ),
                    "original_labels_in_range": bool(
                        int(original_labels_for_k[candidate_k].min()) >= 0
                        and int(original_labels_for_k[candidate_k].max())
                        < candidate_k
                    ),
                    "residualized_labels_in_range": bool(
                        len(
                            k_results[str(candidate_k)][
                                "full_population_residualized"
                            ]["cluster_diagnostics"]["cluster_counts"]
                        )
                        == candidate_k
                        and sum(
                            k_results[str(candidate_k)][
                                "full_population_residualized"
                            ]["cluster_diagnostics"]["cluster_counts"]
                        )
                        == population.active_windows
                    ),
                }
                for candidate_k in candidate_k_values
            },
        }
        del latents
        del weekday_means
        del residual_latents
        del residual_projected
        del original_projected
        gc.collect()

    aggregate_by_k: dict[str, Any] = {}
    for candidate_k in candidate_k_values:
        per_seed = {
            seed: checkpoint_results[seed]["candidate_k_results"][str(candidate_k)]
            for seed in sorted(checkpoint_results, key=lambda value: int(value))
        }
        all_aris = [
            float(ari)
            for result in per_seed.values()
            for ari in result["subsample_stability_residualized"][
                "all_10_pairwise_aris"
            ]
        ]
        cramers_values = [
            float(
                result["full_population_residualized"]["weekday_table"][
                    "cramers_v"
                ]
            )
            for result in per_seed.values()
        ]
        stability_all = all(
            result["criteria"]["stability_criterion_pass"]
            for result in per_seed.values()
        )
        viability_all = all(
            result["criteria"]["combined_viability_criterion_pass"]
            for result in per_seed.values()
        )
        weekday_all = all(
            result["criteria"]["weekday_association_criterion_pass"]
            for result in per_seed.values()
        )
        aggregate_by_k[str(candidate_k)] = {
            "candidate_k": candidate_k,
            "checkpoint_count": len(per_seed),
            "all_50_pairwise_stability_aris": all_aris,
            "minimum_stability_ari": float(np.min(all_aris)),
            "median_stability_ari": float(np.median(all_aris)),
            "maximum_stability_ari": float(np.max(all_aris)),
            "minimum_cramers_v": float(np.min(cramers_values)),
            "maximum_cramers_v": float(np.max(cramers_values)),
            "all_checkpoints_stability_criterion_pass": stability_all,
            "all_checkpoints_viability_criterion_pass": viability_all,
            "all_checkpoints_weekday_association_criterion_pass": weekday_all,
            "all_checkpoints_all_preregistered_criteria_pass": bool(
                stability_all and viability_all and weekday_all
            ),
        }

    results_report = {
        "report_type": "train_only_weekday_residualization_experiment_results_v1",
        "created_at_utc": started_at.isoformat(),
        "run_id": run_id,
        "experiment_config": {
            "path": experiment_config_path
            if isinstance(experiment_config_path, str)
            else experiment_config_path.as_posix(),
            "sha256": experiment_config_sha,
            "document": experiment_config,
        },
        "config_hashes": {
            "idec_config": config.idec_config_sha256,
            "contract": config.contract_sha256,
            "layer2_config": config.layer2_config_sha256,
            "experiment_config": experiment_config_sha,
            "feature_order_hash": population.feature_order_hash,
        },
        "population": population_report(population),
        "weekday_verification": weekday_verification,
        "subsamples": subsample_report(subsamples),
        "source_inputs": {
            "original_diagnostics_run": diagnostics_root.relative_to(
                root_path
            ).as_posix(),
            "original_diagnostics_hashes": prior_diagnostics_hashes,
            "original_k5_artifacts": original_k5_artifact_metadata,
            "original_pca_projection_source_run": config.full_population_pca_source_run,
            "original_pca_projection_report_sha256": config.full_population_pca_report_sha256,
            "original_pca_projection_artifacts": [
                {
                    "seed": item.seed,
                    "path": item.path,
                    "sha256": item.sha256,
                }
                for item in config.full_population_pca_artifacts
            ],
            "new_original_k_gt_5_artifacts": original_extra_artifacts,
        },
        "original_k5_weekday_tables_reference": {
            "json_path": tables_json_path.name,
            "text_path": tables_txt_path.name,
            "included_in_report": False,
        },
        "dominant_share_audit_reference": {
            "path": dominant_audit_path.name,
            "all_five_recomputed_medians_equal": dominant_audit[
                "all_five_recomputed_medians_equal"
            ],
            "equality_is_genuine_recomputed_from_raw_assignments": dominant_audit[
                "equality_is_genuine_recomputed_from_raw_assignments"
            ],
        },
        "checkpoints": checkpoint_results,
        "aggregate_by_candidate_k": aggregate_by_k,
        "no_labels_or_answers_used": True,
        "no_validation_or_test_accessed": True,
        "no_idec_or_autoencoder_training": True,
        "no_frozen_artifacts_modified": True,
        "no_user_identifiers_exported": True,
    }
    _require(
        payload_has_no_user_id_keys(results_report),
        "Results report contains forbidden user ID keys.",
    )
    results_path = output_dir / "results_report.json"
    write_json(results_path, results_report)
    record_output(results_path, "experiment_results_report")

    verification_report = {
        "report_type": "weekday_residualization_verification_report_v1",
        "run_id": run_id,
        "population_size": population.active_windows,
        "weekday_order_and_source": weekday_verification,
        "residualization_formula": experiment_config["residualization"],
        "per_checkpoint_verification": verification_by_seed,
        "dominant_share_audit": dominant_audit,
        "original_k5_tables_match_prior_report": True,
        "original_k5_artifacts_hashes_verified": True,
        "all_expected_eligible_observations_assigned_exactly_once": all(
            item["all_assigned_exactly_once"]
            for seed_data in verification_by_seed.values()
            for item in seed_data["assignments"].values()
        ),
        "residualization_formula_and_weekday_order_verified": True,
        "criteria_unchanged_after_results": True,
        "train_only_and_no_labels_or_answers": True,
        "no_validation_or_test_accessed": True,
        "no_user_identifiers_exported": True,
    }
    _require(
        payload_has_no_user_id_keys(verification_report),
        "Verification report contains forbidden user ID keys.",
    )
    verification_path = output_dir / "verification_report.json"
    write_json(verification_path, verification_report)
    record_output(verification_path, "verification_report")

    # Re-verify every recorded output hash before writing the manifest.
    for record in output_records:
        target = output_dir / record["path"]
        _require(
            target.is_file() and sha256_file(target) == record["sha256"],
            f"Output hash verification failed: {record['path']}",
        )
    git_after = collect_git_state(root_path)
    completed_at = datetime.now(timezone.utc)
    software_versions, hardware = collect_environment()
    manifest = {
        "manifest_type": "weekday_residualization_train_only_manifest_v1",
        "run_id": run_id,
        "status": "COMPLETED",
        "execution_scope": experiment_config["execution_scope"],
        "started_at_utc": started_at.isoformat(),
        "completed_at_utc": completed_at.isoformat(),
        "elapsed_seconds": float(time.monotonic() - started_monotonic),
        "git": {
            "before": git_before,
            "after": git_after,
        },
        "experiment_config": {
            "path": str(experiment_config_path),
            "sha256": experiment_config_sha,
            "pre_registered_criteria": experiment_config[
                "pre_registered_criteria"
            ],
        },
        "config_hashes": results_report["config_hashes"],
        "input_artifact_hashes": {
            "train_artifacts": population.train_artifact_hashes,
            "checkpoint_and_latent_hashes": {
                str(seed): {
                    "checkpoint_path": checkpoint_results[str(seed)]["checkpoint"][
                        "path"
                    ],
                    "checkpoint_sha256": checkpoint_results[str(seed)][
                        "checkpoint"
                    ]["sha256"],
                    "train_latents_path": checkpoint_results[str(seed)][
                        "checkpoint"
                    ]["train_latents_path"],
                    "train_latents_sha256": checkpoint_results[str(seed)][
                        "checkpoint"
                    ]["train_latents_sha256"],
                }
                for seed in sorted(checkpoint_results, key=lambda value: int(value))
            },
            "original_diagnostics_hashes": prior_diagnostics_hashes,
            "original_k5_artifact_hashes": {
                seed: metadata["sha256"]
                for seed, metadata in original_k5_artifact_metadata.items()
            },
            "original_pca_projection_artifacts": results_report["source_inputs"][
                "original_pca_projection_artifacts"
            ],
        },
        "summary_by_candidate_k": aggregate_by_k,
        "dominant_share_audit_summary": {
            "all_five_recomputed_medians_equal": dominant_audit[
                "all_five_recomputed_medians_equal"
            ],
            "equality_is_genuine_recomputed_from_raw_assignments": dominant_audit[
                "equality_is_genuine_recomputed_from_raw_assignments"
            ],
            "recomputed_medians_by_seed": dominant_audit[
                "recomputed_medians_by_seed"
            ],
        },
        "reports": {
            "results_report": {
                "path": results_path.name,
                "sha256": sha256_file(results_path),
            },
            "verification_report": {
                "path": verification_path.name,
                "sha256": sha256_file(verification_path),
            },
            "dominant_share_audit": {
                "path": dominant_audit_path.name,
                "sha256": sha256_file(dominant_audit_path),
            },
            "original_weekday_tables_json": {
                "path": tables_json_path.name,
                "sha256": sha256_file(tables_json_path),
            },
            "original_weekday_tables_text": {
                "path": tables_txt_path.name,
                "sha256": sha256_file(tables_txt_path),
            },
        },
        "artifacts": output_records,
        "software_versions": software_versions,
        "hardware": hardware,
        "privacy_and_restrictions_audit": {
            "train_only": True,
            "labels_or_answers_accessed": False,
            "validation_split_accessed": False,
            "test_split_accessed": False,
            "supervised_metrics_computed": False,
            "label_based_ari_computed": False,
            "idec_training_started": False,
            "autoencoder_retraining_started": False,
            "frozen_artifacts_modified": False,
            "score_2_implemented": False,
            "threshold_selection_performed": False,
            "user_identifiers_in_aggregate_outputs": False,
            "user_ids_used_only_for_registered_subsampling_and_dominant_share_grouping": True,
        },
    }
    _require(
        payload_has_no_user_id_keys(manifest),
        "Experiment manifest contains forbidden user ID keys.",
    )
    manifest_path = output_dir / "run_manifest.json"
    if manifest_path.exists():
        raise FileExistsError(f"Refusing to overwrite manifest: {manifest_path}")
    write_json(manifest_path, manifest)
    return manifest_path


if __name__ == "__main__":
    raise SystemExit(main())
