"""Train-only PCA and K-means clustering-stability analysis.

This module implements only the approved downstream analysis stage:
per-checkpoint PCA on Train active-final-day encoder latents and deterministic
user-level subsampled K-means stability checks. It never reads labels, answers,
Validation, or Test data and never executes IDEC training.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import time
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy
import scipy.stats
import sklearn
import torch
import yaml
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score

from ..data.window_dataset import (
    load_split_metadata,
    sequence_split_paths,
)
from ..models.temporal_autoencoder import load_autoencoder_checkpoint
from .autoencoder_config import (
    AutoencoderConfig,
    feature_order_hash,
    load_autoencoder_config,
    sha256_file,
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_IDEC_CONFIG_PATH = "configs/idec.yaml"
DEFAULT_LAYER2_CONFIG_PATH = "configs/temporal_autoencoder.yaml"
DAY_MASK_INVALID = 0
DAY_MASK_INACTIVE = 1
DAY_MASK_ACTIVE = 2


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _require_mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise TypeError(f"{name} must be a mapping.")
    return value


def canonical_array_sha256(array: np.ndarray) -> str:
    """Hash an array using canonical little-endian float64 C-order bytes.

    Shape and dtype are included in the digest so distinct shapes cannot
    collide even when their raw byte strings match.
    """
    canonical = np.ascontiguousarray(array, dtype="<f8")
    digest = hashlib.sha256()
    digest.update(str(canonical.shape).encode("ascii"))
    digest.update(b"|")
    digest.update(canonical.dtype.str.encode("ascii"))
    digest.update(b"|")
    digest.update(canonical.tobytes(order="C"))
    return digest.hexdigest()


def _json_default(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Unsupported JSON type: {type(value).__name__}")


def write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write strict JSON without NaN/Infinity tokens."""
    path.write_text(
        json.dumps(
            payload,
            indent=2,
            sort_keys=True,
            default=_json_default,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )


@dataclass(frozen=True)
class CheckpointSpec:
    """Frozen Layer 2 checkpoint identity."""

    seed: int
    path: str
    sha256: str


@dataclass(frozen=True)
class PcaProjectionSpec:
    """Registered historical per-checkpoint PCA projection artifact."""

    seed: int
    path: str
    sha256: str


@dataclass(frozen=True)
class ClusteringAnalysisConfig:
    """Immutable configuration read from the committed YAML files."""

    root: Path
    idec_config_path: Path
    contract_path: Path
    layer2_config_path: Path
    output_root: Path
    idec_config_sha256: str
    contract_sha256: str
    layer2_config_sha256: str
    downstream_seed: int
    candidate_k: tuple[int, ...]
    pca_input_dimension: int
    pca_output_dimension: int
    pca_center: bool
    pca_whiten: bool
    pca_solver: str
    pca_scaling: str
    pca_external_scaler: bool
    pca_z_score: bool
    kmeans_initialization: str
    kmeans_n_init: int
    kmeans_max_iter: int
    kmeans_tol: float
    kmeans_algorithm: str
    kmeans_copy_x: bool
    kmeans_verbose: int
    expected_sklearn_version: str
    number_of_subsamples: int
    subsample_fraction: float
    stability_threshold: float
    minimum_cluster_fraction: float
    maximum_cluster_fraction: float
    latent_binding_sample_count: int
    latent_binding_max_abs_diff: float
    inactive_endpoint_limitation: str
    selected_k: int
    full_train_fit_id: int
    full_population_pca_source_run: str
    full_population_pca_report_sha256: str
    full_population_pca_artifacts: tuple[PcaProjectionSpec, ...]
    full_population_diagnostics_output_root: Path
    checkpoints: tuple[CheckpointSpec, ...]


def _resolve_path(base: Path, value: str) -> Path:
    path = Path(str(value))
    if not path.is_absolute():
        path = base / path
    return path.resolve()


def load_clustering_analysis_config(
    *,
    root: str | Path | None = None,
    idec_config_path: str | Path = DEFAULT_IDEC_CONFIG_PATH,
    layer2_config_path: str | Path = DEFAULT_LAYER2_CONFIG_PATH,
    contract_path: str | Path | None = None,
) -> ClusteringAnalysisConfig:
    """Load and strictly validate the approved downstream analysis config."""
    base = Path(root).resolve() if root is not None else PROJECT_ROOT
    idec_file = _resolve_path(base, str(idec_config_path))
    if not idec_file.is_file():
        raise FileNotFoundError(f"IDEC config not found: {idec_file}")
    layer2_file = _resolve_path(base, str(layer2_config_path))
    if not layer2_file.is_file():
        raise FileNotFoundError(f"Layer 2 config not found: {layer2_file}")
    idec_document = _require_mapping(
        yaml.safe_load(idec_file.read_text(encoding="utf-8")),
        "IDEC config",
    )
    contract_section = _require_mapping(
        idec_document.get("contract"), "IDEC config contract"
    )
    contract_file = (
        _resolve_path(base, str(contract_path))
        if contract_path is not None
        else _resolve_path(base, str(contract_section.get("path")))
    )
    if not contract_file.is_file():
        raise FileNotFoundError(f"Contract not found: {contract_file}")
    contract = _require_mapping(
        yaml.safe_load(contract_file.read_text(encoding="utf-8")),
        "experiment contract",
    )
    contract_idec = _require_mapping(contract.get("idec"), "contract.idec")

    _require(
        idec_document.get("implementation_allowed") is True,
        "IDEC config must authorize the PCA/K-means/stability analysis stage.",
    )
    authorized = idec_document.get("authorized_steps")
    required_authorized = {
        "pca_fitting",
        "kmeans",
        "stability_analysis",
        "full_population_kmeans_initialization",
        "label_free_cluster_diagnostics",
    }
    _require(
        isinstance(authorized, list)
        and required_authorized.issubset(set(authorized)),
        "IDEC config is missing authorized PCA/K-means/stability/diagnostic steps.",
    )
    blocked = idec_document.get("blocked_steps")
    _require(
        isinstance(blocked, list) and "idec_training" in blocked,
        "IDEC config must keep IDEC training blocked.",
    )
    _require(
        contract_idec.get("status") == idec_document.get("status"),
        "Contract and IDEC config status disagree.",
    )
    _require(
        contract_section.get("contract_version") == contract.get("contract_version"),
        "IDEC config contract version disagrees with the experiment contract.",
    )
    _require(
        str(idec_document.get("execution_scope"))
        == "train_only_pca_kmeans_stability_and_full_population_diagnostics",
        "Unexpected IDEC execution scope.",
    )
    _require(
        idec_document.get("idec_config_version") == contract_idec.get("contract_version"),
        "IDEC config and contract IDEC section versions disagree.",
    )

    layer2_dependency = _require_mapping(
        idec_document.get("layer2_dependency"), "IDEC layer2_dependency"
    )
    layer2_sha = sha256_file(layer2_file)
    _require(
        layer2_dependency.get("config_sha256") == layer2_sha,
        "Frozen Layer 2 config SHA-256 mismatch.",
    )
    lineage = _require_mapping(contract.get("contract_lineage"), "contract_lineage")
    _require(
        lineage.get("frozen_layer2_config_sha256") == layer2_sha,
        "Contract frozen Layer 2 config SHA-256 mismatch.",
    )

    population_section = _require_mapping(
        idec_document.get("clustering_population"), "clustering_population"
    )
    pca_section = _require_mapping(
        idec_document.get("pca_projection"), "pca_projection"
    )
    stability_section = _require_mapping(
        idec_document.get("stability_ari"), "stability_ari"
    )
    k_selection = _require_mapping(
        idec_document.get("k_selection"), "k_selection"
    )
    kmeans_section = _require_mapping(k_selection.get("kmeans"), "k_selection.kmeans")
    viability_section = _require_mapping(
        idec_document.get("cluster_viability"), "cluster_viability"
    )
    reproducibility = _require_mapping(
        idec_document.get("reproducibility"), "reproducibility"
    )
    binding_section = _require_mapping(
        reproducibility.get("latent_binding_check"),
        "reproducibility.latent_binding_check",
    )
    checkpoint_section = _require_mapping(
        idec_document.get("checkpoints"), "checkpoints"
    )
    entries = checkpoint_section.get("entries")
    _require(
        isinstance(entries, list) and len(entries) == 5,
        "Exactly five frozen checkpoint entries are required.",
    )
    checkpoints: list[CheckpointSpec] = []
    for entry in entries:
        item = _require_mapping(entry, "checkpoint entry")
        seed = int(item["seed"])
        path = str(item["path"])
        digest = str(item["sha256"])
        _require(
            len(digest) == 64
            and all(character in "0123456789abcdef" for character in digest),
            f"Invalid checkpoint SHA-256 for seed {seed}.",
        )
        checkpoints.append(CheckpointSpec(seed=seed, path=path, sha256=digest))
    _require(
        tuple(spec.seed for spec in checkpoints) == (42, 43, 44, 45, 46),
        "Frozen checkpoint seeds must be ordered [42, 43, 44, 45, 46].",
    )
    contract_entries = {
        int(entry["seed"]): (str(entry["path"]), str(entry["sha256"]))
        for entry in contract_idec["checkpoints"]["entries"]
    }
    for spec in checkpoints:
        _require(
            contract_entries.get(spec.seed) == (spec.path, spec.sha256),
            f"Contract checkpoint entry differs for seed {spec.seed}.",
        )

    candidate_k_raw = idec_document.get("candidate_k")
    _require(
        isinstance(candidate_k_raw, list) and len(candidate_k_raw) > 0,
        "candidate_k must be a non-empty list.",
    )
    candidate_k = tuple(int(value) for value in candidate_k_raw)
    _require(
        list(candidate_k) == sorted(set(candidate_k))
        and all(value >= 2 for value in candidate_k),
        "candidate_k must contain unique ordered integers >= 2.",
    )

    _require(pca_section.get("centering_enabled") is True, "PCA centering is required.")
    _require(
        pca_section.get("scaling_before_pca") == "none",
        "PCA scaling must be none.",
    )
    _require(
        pca_section.get("external_standard_scaler") is False
        and pca_section.get("z_score") is False,
        "External scaling or z-score is forbidden.",
    )
    _require(pca_section.get("whitening") is False, "PCA whitening must be disabled.")
    _require(pca_section.get("solver") == "full", "PCA solver must be full.")
    _require(
        pca_section.get("per_checkpoint_independent_fit") is True
        and pca_section.get("no_parameter_reuse_across_checkpoints") is True,
        "PCA must be independently fit per checkpoint.",
    )
    input_dimension = int(pca_section["input_dimension"])
    output_dimension = int(pca_section["output_dimension"])
    _require(
        0 < output_dimension < input_dimension,
        "PCA output dimension must be smaller than input dimension.",
    )
    _require(
        int(contract_idec["pca_projection"]["input_dimension"]) == input_dimension
        and int(contract_idec["pca_projection"]["output_dimension"]) == output_dimension
        and contract_idec["pca_projection"].get("whitening") is False
        and contract_idec["pca_projection"].get("solver") == "full"
        and contract_idec["pca_projection"].get("centering_enabled") is True,
        "Contract PCA settings disagree with IDEC config.",
    )

    _require(
        population_section.get("split") == "train"
        and population_section.get("active_final_day_only") is True
        and int(population_section.get("final_day_day_mask_code", -1))
        == DAY_MASK_ACTIVE
        and int(population_section.get("exclude_zero_activity_final_day_code", -1))
        == DAY_MASK_INACTIVE
        and int(
            population_section.get("exclude_invalid_or_unavailable_final_day_code", -1)
        )
        == DAY_MASK_INVALID,
        "Clustering population must be Train active-final-day windows only.",
    )
    _require(
        population_section.get(
            "same_eligible_train_user_population_across_all_five_checkpoints"
        )
        is True,
        "The same eligible Train user population is required across checkpoints.",
    )

    number_of_subsamples = int(stability_section["number_of_subsamples"])
    subsample_fraction = float(stability_section["subsample_fraction_of_users"])
    stability_threshold = float(stability_section["acceptance_threshold"])
    _require(
        number_of_subsamples == 5
        and int(stability_section["number_of_partitions"]) == number_of_subsamples
        and int(stability_section["number_of_pairwise_comparisons"]) == 10
        and 0.0 < subsample_fraction <= 1.0
        and 0.0 <= stability_threshold <= 1.0,
        "Invalid stability subsampling or threshold settings.",
    )
    _require(
        float(contract_idec["stability_ari"]["acceptance_threshold"])
        == stability_threshold
        and int(contract_idec["stability_ari"]["number_of_subsamples"])
        == number_of_subsamples
        and float(contract_idec["stability_ari"]["subsample_fraction_of_users"])
        == subsample_fraction,
        "Contract stability settings disagree with IDEC config.",
    )

    kmeans_initialization = str(kmeans_section["initialization"])
    kmeans_n_init = int(kmeans_section["restart_count_n_init"])
    kmeans_max_iter = int(kmeans_section["max_iter"])
    kmeans_tol = float(kmeans_section["tolerance_tol"])
    kmeans_algorithm = str(kmeans_section["algorithm"])
    kmeans_copy_x = kmeans_section.get("copy_x")
    kmeans_verbose = kmeans_section.get("verbose")
    expected_sklearn = str(kmeans_section["scikit_learn_version"])
    _require(
        kmeans_initialization == "k-means++"
        and kmeans_n_init == 20
        and kmeans_max_iter > 0
        and kmeans_tol > 0.0
        and kmeans_algorithm == "lloyd"
        and kmeans_copy_x is True
        and kmeans_verbose == 0
        and isinstance(kmeans_verbose, int)
        and not isinstance(kmeans_verbose, bool),
        "Unexpected K-means settings.",
    )
    _require(
        contract_idec["k_selection"]["kmeans"]["restart_count_n_init"]
        == kmeans_n_init
        and contract_idec["k_selection"]["kmeans"]["max_iter"] == kmeans_max_iter
        and contract_idec["k_selection"]["kmeans"]["tolerance_tol"] == kmeans_tol
        and contract_idec["k_selection"]["kmeans"]["algorithm"] == kmeans_algorithm
        and contract_idec["k_selection"]["kmeans"].get("copy_x") is True
        and contract_idec["k_selection"]["kmeans"].get("verbose") == 0,
        "Contract K-means settings disagree with IDEC config.",
    )

    minimum_fraction = float(viability_section["minimum_cluster_size_fraction"])
    maximum_fraction = float(viability_section["maximum_cluster_size_fraction"])
    _require(
        0.0 < minimum_fraction <= maximum_fraction < 1.0,
        "Invalid cluster viability fractions.",
    )
    _require(
        float(contract_idec["cluster_viability"]["minimum_cluster_size_fraction"])
        == minimum_fraction
        and float(
            contract_idec["cluster_viability"]["maximum_cluster_size_fraction"]
        )
        == maximum_fraction
        and contract_idec["cluster_viability"].get(
            "constraints_pre_registered_and_immutable"
        )
        is True,
        "Contract cluster viability settings disagree with IDEC config.",
    )

    selected_k = int(idec_document.get("selected_k", -1))
    _require(selected_k == 5, "Selected K must be fixed at 5 for registered diagnostics.")
    full_initialization = _require_mapping(
        idec_document.get("full_population_kmeans_initialization"),
        "full_population_kmeans_initialization",
    )
    diagnostics_section = _require_mapping(
        idec_document.get("full_population_cluster_diagnostics"),
        "full_population_cluster_diagnostics",
    )
    contract_full = _require_mapping(
        contract_idec.get("full_population_kmeans_initialization"),
        "contract.idec.full_population_kmeans_initialization",
    )
    contract_diagnostics = _require_mapping(
        contract_idec.get("full_population_cluster_diagnostics"),
        "contract.idec.full_population_cluster_diagnostics",
    )
    _require(
        full_initialization.get("status") == "APPROVED_FOR_EXECUTION"
        and contract_full.get("status") == "APPROVED_FOR_EXECUTION"
        and diagnostics_section.get("status") == "APPROVED_FOR_EXECUTION"
        and contract_diagnostics.get("status") == "APPROVED_FOR_EXECUTION",
        "Full-population initialization and diagnostics must be approved.",
    )
    _require(
        int(contract_idec.get("selected_k", -1)) == selected_k
        and int(full_initialization.get("k", -1)) == selected_k
        and int(contract_full.get("k", -1)) == selected_k,
        "Contract and IDEC config selected K disagree.",
    )
    full_train_fit_id = int(full_initialization.get("full_train_fit_id", -1))
    _require(
        full_train_fit_id == 5
        and full_initialization.get("full_train_fit_id_reserved") is True
        and int(contract_full.get("full_train_fit_id", -1)) == full_train_fit_id
        and contract_full.get("full_train_fit_id_reserved") is True,
        "full_train_fit_id must be reserved as 5.",
    )
    _require(
        full_initialization.get("do_not_reuse_stability_subsample_centers") is True
        and full_initialization.get("uses_frozen_latent_representations") is True
        and full_initialization.get("uses_registered_pca_projection") is True
        and full_initialization.get("fit_split") == "train",
        "Full-population initialization must use frozen Train latents and PCA.",
    )
    for key in (
        "initialization",
        "restart_count_n_init",
        "max_iter",
        "tolerance_tol",
        "algorithm",
        "copy_x",
        "verbose",
        "scikit_learn_version",
    ):
        _require(
            full_initialization.get(key) == contract_full.get(key),
            f"Contract full-population K-means setting disagrees: {key}.",
        )
    _require(
        full_initialization.get("initialization") == kmeans_initialization
        and int(full_initialization.get("restart_count_n_init", -1)) == kmeans_n_init
        and int(full_initialization.get("max_iter", -1)) == kmeans_max_iter
        and float(full_initialization.get("tolerance_tol", -1.0)) == kmeans_tol
        and full_initialization.get("algorithm") == kmeans_algorithm
        and full_initialization.get("copy_x") is kmeans_copy_x
        and full_initialization.get("verbose") == kmeans_verbose
        and str(full_initialization.get("scikit_learn_version")) == expected_sklearn,
        "Full-population K-means settings must match registered K-means settings.",
    )
    pca_source_run = str(full_initialization.get("pca_projection_source_run"))
    pca_report_sha = str(full_initialization.get("pca_projection_report_sha256"))
    _require(
        pca_source_run == str(contract_full.get("pca_projection_source_run"))
        and pca_report_sha == str(contract_full.get("pca_projection_report_sha256"))
        and len(pca_report_sha) == 64,
        "PCA projection source run/report hash must match contract.",
    )
    pca_entries_raw = full_initialization.get("pca_projection_artifacts")
    contract_pca_entries_raw = contract_full.get("pca_projection_artifacts")
    _require(
        isinstance(pca_entries_raw, list)
        and isinstance(contract_pca_entries_raw, list)
        and len(pca_entries_raw) == 5
        and len(contract_pca_entries_raw) == 5,
        "Exactly five registered PCA artifacts are required.",
    )
    pca_specs: list[PcaProjectionSpec] = []
    contract_pca_map = {
        int(item["seed"]): (str(item["path"]), str(item["sha256"]))
        for item in contract_pca_entries_raw
    }
    for item in pca_entries_raw:
        entry = _require_mapping(item, "PCA artifact entry")
        seed = int(entry["seed"])
        path = str(entry["path"])
        digest = str(entry["sha256"])
        _require(
            path == f"pca_seed_{seed}.npz"
            and len(digest) == 64
            and all(character in "0123456789abcdef" for character in digest)
            and contract_pca_map.get(seed) == (path, digest),
            f"Registered PCA artifact mismatch for seed {seed}.",
        )
        pca_specs.append(PcaProjectionSpec(seed=seed, path=path, sha256=digest))
    _require(
        tuple(spec.seed for spec in pca_specs) == (42, 43, 44, 45, 46),
        "Registered PCA artifacts must be ordered by seeds [42, 43, 44, 45, 46].",
    )
    _require(
        diagnostics_section.get("independent_per_checkpoint") is True
        and diagnostics_section.get("train_only") is True
        and diagnostics_section.get("labels_and_answers_forbidden") is True
        and diagnostics_section.get("uses_fresh_full_population_kmeans_assignments") is True
        and diagnostics_section.get("never_select_single_checkpoint") is True
        and contract_diagnostics.get("independent_per_checkpoint") is True
        and contract_diagnostics.get("train_only") is True
        and contract_diagnostics.get("labels_and_answers_forbidden") is True
        and contract_diagnostics.get("uses_fresh_full_population_kmeans_assignments") is True
        and contract_diagnostics.get("never_select_single_checkpoint") is True,
        "Diagnostics must remain Train-only, label-free, and per-checkpoint.",
    )
    diagnostics_output_root = _resolve_path(
        base,
        str(diagnostics_section.get("output_root", contract_diagnostics.get("output_root", ""))),
    )
    _require(
        str(diagnostics_section.get("output_root"))
        == str(contract_diagnostics.get("output_root"))
        and diagnostics_section.get("output_root_requires_fresh_run_directory") is True
        and diagnostics_section.get("overwrite_existing_artifacts") is False
        and contract_diagnostics.get("output_root_requires_fresh_run_directory") is True
        and contract_diagnostics.get("overwrite_existing_artifacts") is False,
        "Diagnostics output root must be fresh-run-only and match contract.",
    )

    downstream_seed = int(idec_document["downstream_seed"])
    _require(
        downstream_seed == int(contract_idec["downstream_seed"]["value"]),
        "Downstream seed disagrees between config and contract.",
    )
    binding_count = int(binding_section["sample_count"])
    binding_tolerance = float(binding_section["max_abs_diff_tolerance"])
    _require(
        binding_count > 0 and binding_tolerance > 0.0,
        "Invalid latent binding check settings.",
    )
    output_root = _resolve_path(base, str(reproducibility["output_root"]))
    limitation = str(population_section["inactive_endpoint_limitation"])

    return ClusteringAnalysisConfig(
        root=base,
        idec_config_path=idec_file,
        contract_path=contract_file,
        layer2_config_path=layer2_file,
        output_root=output_root,
        idec_config_sha256=sha256_file(idec_file),
        contract_sha256=sha256_file(contract_file),
        layer2_config_sha256=layer2_sha,
        downstream_seed=downstream_seed,
        candidate_k=candidate_k,
        pca_input_dimension=input_dimension,
        pca_output_dimension=output_dimension,
        pca_center=True,
        pca_whiten=False,
        pca_solver="full",
        pca_scaling="none",
        pca_external_scaler=False,
        pca_z_score=False,
        kmeans_initialization=kmeans_initialization,
        kmeans_n_init=kmeans_n_init,
        kmeans_max_iter=kmeans_max_iter,
        kmeans_tol=kmeans_tol,
        kmeans_algorithm=kmeans_algorithm,
        kmeans_copy_x=True,
        kmeans_verbose=0,
        expected_sklearn_version=expected_sklearn,
        number_of_subsamples=number_of_subsamples,
        subsample_fraction=subsample_fraction,
        stability_threshold=stability_threshold,
        minimum_cluster_fraction=minimum_fraction,
        maximum_cluster_fraction=maximum_fraction,
        latent_binding_sample_count=binding_count,
        latent_binding_max_abs_diff=binding_tolerance,
        inactive_endpoint_limitation=limitation,
        selected_k=selected_k,
        full_train_fit_id=full_train_fit_id,
        full_population_pca_source_run=pca_source_run,
        full_population_pca_report_sha256=pca_report_sha,
        full_population_pca_artifacts=tuple(pca_specs),
        full_population_diagnostics_output_root=diagnostics_output_root,
        checkpoints=tuple(checkpoints),
    )


@dataclass(frozen=True)
class TrainActivePopulation:
    """Read-only Train active-final-day window population."""

    total_windows: int
    active_windows: int
    excluded_zero_activity: int
    excluded_invalid: int
    unique_active_users: int
    active_window_positions: np.ndarray
    active_user_ids: np.ndarray
    final_day_codes: np.ndarray
    features_path: Path
    window_indices_path: Path
    day_mask_path: Path
    train_artifact_hashes: dict[str, str]
    feature_order_hash: str
    inactive_endpoint_limitation: str


def load_train_active_population(
    layer2_config: AutoencoderConfig,
    inactive_endpoint_limitation: str,
) -> TrainActivePopulation:
    """Verify Train artifacts and select active-final-day windows only."""
    contract_layer2 = layer2_config.contract["layer2"]
    dataset_hashes = _require_mapping(
        contract_layer2["input_preprocessing"]["dataset_hashes"],
        "layer2.input_preprocessing.dataset_hashes",
    )
    sequences_root = str(layer2_config.preprocessing["sequences_root"]).rstrip("/")
    train_prefix = f"{sequences_root}/train/"
    selected_hashes = {
        str(path).replace("\\", "/"): str(expected)
        for path, expected in dataset_hashes.items()
        if str(path).replace("\\", "/").startswith(train_prefix)
    }
    required_files = {
        f"{train_prefix}features.npy",
        f"{train_prefix}window_indices.npy",
        f"{train_prefix}day_mask.npy",
        f"{train_prefix}metadata.csv.gz",
    }
    missing_contract_hashes = sorted(required_files - set(selected_hashes))
    if missing_contract_hashes:
        raise ValueError(
            "Contract is missing Train artifact hashes: "
            + ", ".join(missing_contract_hashes)
        )
    verified_hashes: dict[str, str] = {}
    mismatches: list[str] = []
    for relative_path, expected in sorted(selected_hashes.items()):
        target = layer2_config.root / relative_path
        if not target.is_file():
            raise FileNotFoundError(f"Required Train artifact missing: {target}")
        actual = sha256_file(target)
        if actual != expected:
            mismatches.append(
                f"{relative_path}: expected {expected}, got {actual}"
            )
        verified_hashes[relative_path] = actual
    if mismatches:
        raise ValueError(
            "Train artifact hash mismatch against the frozen contract:\n"
            + "\n".join(mismatches)
        )

    computed_feature_hash = feature_order_hash(layer2_config.feature_columns)
    frozen_feature_hash = str(
        layer2_config.preprocessing["feature_order_hash"]
    )
    if computed_feature_hash != frozen_feature_hash:
        raise ValueError("Canonical feature order hash mismatch.")

    paths = sequence_split_paths(layer2_config, "train", root=layer2_config.root)
    mask = np.load(paths.day_mask, mmap_mode="r")
    if mask.ndim != 2 or mask.shape[1] != layer2_config.sequence_length:
        raise ValueError("Train day_mask has an unexpected shape.")
    if mask.dtype != np.uint8:
        raise ValueError("Train day_mask must have dtype uint8.")
    final_codes = np.asarray(mask[:, -1], dtype=np.uint8)
    if not np.isin(
        final_codes,
        (DAY_MASK_INVALID, DAY_MASK_INACTIVE, DAY_MASK_ACTIVE),
    ).all():
        raise ValueError("Train day_mask contains codes outside {0, 1, 2}.")
    metadata = load_split_metadata(paths.metadata)
    if len(metadata) != len(final_codes):
        raise ValueError("Train metadata row count disagrees with day_mask.")
    observed = metadata["end_day_has_observed_events"].to_numpy(dtype=bool)
    if not np.array_equal(final_codes == DAY_MASK_ACTIVE, observed):
        raise ValueError(
            "Train metadata end-day activity disagrees with day_mask[:, -1] == 2."
        )
    active_mask = final_codes == DAY_MASK_ACTIVE
    active_positions = np.flatnonzero(active_mask).astype(np.int64)
    active_users = (
        metadata.loc[active_mask, "user_id"].astype(str).to_numpy(dtype=str)
    )
    if len(active_positions) == 0:
        raise ValueError("Train has no active-final-day windows.")
    if any(not value.strip() for value in active_users):
        raise ValueError("Train metadata contains empty user identifiers.")
    total = len(final_codes)
    active = int(np.count_nonzero(active_mask))
    excluded_zero = int(np.count_nonzero(final_codes == DAY_MASK_INACTIVE))
    excluded_invalid = int(np.count_nonzero(final_codes == DAY_MASK_INVALID))
    if total != active + excluded_zero + excluded_invalid:
        raise ValueError("Train day mask counts do not sum to the total.")

    return TrainActivePopulation(
        total_windows=total,
        active_windows=active,
        excluded_zero_activity=excluded_zero,
        excluded_invalid=excluded_invalid,
        unique_active_users=int(np.unique(active_users).size),
        active_window_positions=active_positions,
        active_user_ids=active_users,
        final_day_codes=final_codes,
        features_path=paths.features,
        window_indices_path=paths.window_indices,
        day_mask_path=paths.day_mask,
        train_artifact_hashes=verified_hashes,
        feature_order_hash=computed_feature_hash,
        inactive_endpoint_limitation=inactive_endpoint_limitation,
    )


def population_report(population: TrainActivePopulation) -> dict[str, Any]:
    """Serialize aggregate population counts without user identifiers."""
    fraction = (
        float(population.excluded_zero_activity) / float(population.total_windows)
    )
    active_fraction = float(population.active_windows) / float(
        population.total_windows
    )
    return {
        "split": "train",
        "selection_rule": "day_mask[:, -1] == 2",
        "total_train_windows": population.total_windows,
        "active_final_day_windows": population.active_windows,
        "excluded_zero_activity_final_day_windows": population.excluded_zero_activity,
        "excluded_invalid_or_unavailable_final_day_windows": population.excluded_invalid,
        "active_final_day_fraction": active_fraction,
        "excluded_zero_activity_fraction": fraction,
        "inactive_endpoint_fraction": fraction,
        "unique_active_users": population.unique_active_users,
        "inactive_endpoint_limitation": population.inactive_endpoint_limitation,
    }


@dataclass(frozen=True)
class DeterministicSubsample:
    """One deterministic user-level subsample of active windows."""

    index: int
    seed_sequence_entropy: tuple[int, int]
    derived_seed: int
    selected_user_mask: np.ndarray
    window_mask: np.ndarray
    selected_user_count: int
    selected_window_count: int


def derive_kmeans_random_state(
    *,
    downstream_seed: int,
    checkpoint_seed: int,
    candidate_k: int,
    subsample_index: int,
) -> int:
    """Derive the explicit per-fit K-means random state from SeedSequence."""
    seed_sequence = np.random.SeedSequence(
        [
            int(downstream_seed),
            int(checkpoint_seed),
            int(candidate_k),
            int(subsample_index),
        ]
    )
    return int(seed_sequence.generate_state(1, dtype=np.uint32)[0])


def build_deterministic_user_subsamples(
    active_user_ids: np.ndarray,
    *,
    downstream_seed: int,
    number_of_subsamples: int,
    subsample_fraction: float,
) -> tuple[DeterministicSubsample, ...]:
    """Build the shared deterministic 80%-user subsamples."""
    users_array = np.asarray(active_user_ids, dtype=str)
    if users_array.ndim != 1 or users_array.size == 0:
        raise ValueError("active_user_ids must be a non-empty 1D array.")
    unique_users = np.array(sorted(set(users_array.tolist())), dtype=object)
    user_count = len(unique_users)
    selected_count = int(np.floor(subsample_fraction * user_count))
    if selected_count < 2 or selected_count > user_count:
        raise ValueError("Subsample fraction yields an invalid user count.")
    index_by_user = {str(user): index for index, user in enumerate(unique_users)}
    window_user_positions = np.array(
        [index_by_user[str(user)] for user in users_array.tolist()],
        dtype=np.int64,
    )
    subsamples: list[DeterministicSubsample] = []
    for index in range(number_of_subsamples):
        entropy = (int(downstream_seed), int(index))
        seed_sequence = np.random.SeedSequence(list(entropy))
        derived_seed = int(
            seed_sequence.generate_state(1, dtype=np.uint32)[0]
        )
        rng = np.random.default_rng(
            np.random.SeedSequence(list(entropy))
        )
        selected_positions = np.sort(
            rng.choice(user_count, size=selected_count, replace=False).astype(
                np.int64
            )
        )
        user_mask = np.zeros(user_count, dtype=bool)
        user_mask[selected_positions] = True
        window_mask = user_mask[window_user_positions]
        window_count = int(np.count_nonzero(window_mask))
        if window_count == 0:
            raise ValueError("Subsample selected no eligible windows.")
        subsamples.append(
            DeterministicSubsample(
                index=int(index),
                seed_sequence_entropy=entropy,
                derived_seed=derived_seed,
                selected_user_mask=user_mask,
                window_mask=window_mask,
                selected_user_count=selected_count,
                selected_window_count=window_count,
            )
        )
    return tuple(subsamples)


def subsample_report(
    subsamples: Sequence[DeterministicSubsample],
) -> list[dict[str, Any]]:
    """Serialize subsample metadata without user identifiers."""
    return [
        {
            "index": int(subsample.index),
            "seed_sequence_entropy": list(subsample.seed_sequence_entropy),
            "derived_seed": int(subsample.derived_seed),
            "selected_user_count": int(subsample.selected_user_count),
            "selected_window_count": int(subsample.selected_window_count),
        }
        for subsample in subsamples
    ]


@dataclass(frozen=True)
class CheckpointLatents:
    """Verified latent artifact tied to one frozen checkpoint."""

    seed: int
    checkpoint_path: Path
    checkpoint_sha256: str
    train_latents_path: Path
    train_latents_sha256: str
    active_latents: np.ndarray
    binding_check: dict[str, Any]


def load_checkpoint_latents(
    spec: CheckpointSpec,
    config: ClusteringAnalysisConfig,
    population: TrainActivePopulation,
) -> CheckpointLatents:
    """Verify a checkpoint/latent artifact pair without touching labels."""
    checkpoint_path = _resolve_path(config.root, spec.path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Frozen checkpoint not found: {checkpoint_path}")
    actual_checkpoint_sha = sha256_file(checkpoint_path)
    if actual_checkpoint_sha != spec.sha256:
        raise ValueError(
            f"Checkpoint SHA-256 mismatch for seed {spec.seed}: "
            f"expected {spec.sha256}, got {actual_checkpoint_sha}."
        )
    latents_path = checkpoint_path.parent / "train_latents.npz"
    if not latents_path.is_file():
        raise FileNotFoundError(
            f"Historical Train latents not found: {latents_path}"
        )
    latents_sha = sha256_file(latents_path)
    with np.load(latents_path, allow_pickle=False) as archive:
        required_keys = {"latents", "sequence_indices", "final_day_mask"}
        if set(archive.files) != required_keys:
            raise ValueError(
                f"Unexpected train_latents.npz keys for seed {spec.seed}: "
                f"{archive.files}."
            )
        latents = np.asarray(archive["latents"])
        sequence_indices = np.asarray(archive["sequence_indices"])
        final_day_mask = np.asarray(archive["final_day_mask"])
    if latents.ndim != 2 or latents.shape != (
        population.total_windows,
        config.pca_input_dimension,
    ):
        raise ValueError(
            f"Unexpected Train latent shape for seed {spec.seed}: {latents.shape}."
        )
    if not np.issubdtype(latents.dtype, np.floating):
        raise ValueError("Train latents must use a floating dtype.")
    if not np.isfinite(latents).all():
        raise ValueError(f"Train latents contain non-finite values (seed {spec.seed}).")
    expected_indices = np.arange(population.total_windows, dtype=np.int64)
    if not np.array_equal(sequence_indices, expected_indices):
        raise ValueError("Train latent sequence indices are not contiguous/aligned.")
    if not np.array_equal(final_day_mask, population.final_day_codes):
        raise ValueError(
            "Train latent final_day_mask disagrees with Train day_mask[:, -1]."
        )

    active_latents = np.asarray(
        latents[population.active_window_positions],
        dtype=np.float64,
    )
    if active_latents.shape != (population.active_windows, config.pca_input_dimension):
        raise ValueError("Active latent selection shape mismatch.")
    if not np.isfinite(active_latents).all():
        raise ValueError("Active Train latents contain non-finite values.")

    features = np.load(population.features_path, mmap_mode="r")
    window_indices = np.load(population.window_indices_path, mmap_mode="r")
    sample_count = min(
        config.latent_binding_sample_count,
        population.active_windows,
    )
    sample_offsets = np.unique(
        np.linspace(
            0,
            population.active_windows - 1,
            num=sample_count,
            dtype=np.int64,
        )
    )
    sample_rows = population.active_window_positions[sample_offsets]
    sample_sequences = np.asarray(
        features[np.asarray(window_indices[sample_rows], dtype=np.int64)],
        dtype=np.float32,
    )
    model, payload = load_autoencoder_checkpoint(
        checkpoint_path,
        map_location="cpu",
    )
    if int(payload.get("seed", -1)) != spec.seed:
        raise ValueError(
            f"Checkpoint payload seed mismatch for seed {spec.seed}."
        )
    model.eval()
    with torch.no_grad():
        encoded = (
            model.encode(torch.from_numpy(sample_sequences))
            .cpu()
            .numpy()
            .astype(np.float64)
        )
    saved_sample = np.asarray(latents[sample_rows], dtype=np.float64)
    max_abs_diff = float(np.max(np.abs(encoded - saved_sample)))
    if not np.isfinite(max_abs_diff) or (
        max_abs_diff > config.latent_binding_max_abs_diff
    ):
        raise RuntimeError(
            f"Checkpoint/latent binding check failed for seed {spec.seed}: "
            f"max_abs_diff={max_abs_diff}."
        )
    binding_check = {
        "sample_count": len(sample_offsets),
        "max_abs_diff": max_abs_diff,
        "max_abs_diff_tolerance": config.latent_binding_max_abs_diff,
        "passed": True,
    }
    return CheckpointLatents(
        seed=spec.seed,
        checkpoint_path=checkpoint_path,
        checkpoint_sha256=actual_checkpoint_sha,
        train_latents_path=latents_path,
        train_latents_sha256=latents_sha,
        active_latents=active_latents,
        binding_check=binding_check,
    )


@dataclass(frozen=True)
class PcaFitResult:
    """Per-checkpoint PCA output and aggregate report entry."""

    seed: int
    projected_active: np.ndarray
    report_entry: dict[str, Any]
    artifact_path: Path
    artifact_sha256: str


def fit_pca_for_checkpoint(
    latents: CheckpointLatents,
    config: ClusteringAnalysisConfig,
    population: TrainActivePopulation,
    output_dir: Path,
) -> PcaFitResult:
    """Fit one deterministic full-SVD PCA on one checkpoint's Train latents."""
    pca = PCA(
        n_components=config.pca_output_dimension,
        copy=True,
        whiten=config.pca_whiten,
        svd_solver=config.pca_solver,
        random_state=None,
    )
    projected = np.asarray(
        pca.fit_transform(latents.active_latents),
        dtype=np.float64,
    )
    expected_shape = (
        population.active_windows,
        config.pca_output_dimension,
    )
    if projected.shape != expected_shape:
        raise RuntimeError(
            f"Unexpected PCA projected shape: {projected.shape}, expected {expected_shape}."
        )
    if not np.isfinite(projected).all():
        raise RuntimeError("PCA projected latents contain non-finite values.")
    if pca.components_.shape != (
        config.pca_output_dimension,
        config.pca_input_dimension,
    ):
        raise RuntimeError("Unexpected PCA projection matrix shape.")
    explained_ratios = np.asarray(pca.explained_variance_ratio_, dtype=np.float64)
    cumulative = np.cumsum(explained_ratios)
    artifact_path = output_dir / f"pca_seed_{latents.seed}.npz"
    if artifact_path.exists():
        raise FileExistsError(f"Refusing to overwrite PCA artifact: {artifact_path}")
    np.savez(
        artifact_path,
        components=pca.components_,
        mean=pca.mean_,
        explained_variance=pca.explained_variance_,
        explained_variance_ratio=explained_ratios,
        singular_values=pca.singular_values_,
        n_samples=np.asarray([population.active_windows], dtype=np.int64),
        input_dimension=np.asarray([config.pca_input_dimension], dtype=np.int64),
        output_dimension=np.asarray([config.pca_output_dimension], dtype=np.int64),
    )
    artifact_sha = sha256_file(artifact_path)
    entry = {
        "seed": latents.seed,
        "latent_source": {
            "checkpoint_path": latents.checkpoint_path.relative_to(
                config.root
            ).as_posix(),
            "checkpoint_sha256": latents.checkpoint_sha256,
            "train_latents_path": latents.train_latents_path.relative_to(
                config.root
            ).as_posix(),
            "train_latents_sha256": latents.train_latents_sha256,
            "binding_check": latents.binding_check,
        },
        "population_size": population.active_windows,
        "input_shape": [population.active_windows, config.pca_input_dimension],
        "output_shape": [population.active_windows, config.pca_output_dimension],
        "pca_settings": {
            "method": "PCA",
            "centering_enabled": config.pca_center,
            "centering_implementation": (
                "scikit-learn PCA internal per-checkpoint mean subtraction"
            ),
            "scaling_before_pca": config.pca_scaling,
            "external_standard_scaler": config.pca_external_scaler,
            "z_score": config.pca_z_score,
            "whitening": config.pca_whiten,
            "solver": config.pca_solver,
            "random_state": None,
            "random_state_rule": "Not used; full SVD PCA is deterministic.",
            "copy": True,
        },
        "explained_variance": [float(value) for value in pca.explained_variance_],
        "explained_variance_ratios": [
            float(value) for value in explained_ratios
        ],
        "cumulative_explained_variance": [
            float(value) for value in cumulative
        ],
        "total_explained_variance_ratio": float(np.sum(explained_ratios)),
        "singular_values": [float(value) for value in pca.singular_values_],
        "components_shape": list(pca.components_.shape),
        "components_dtype": str(pca.components_.dtype),
        "mean_shape": list(pca.mean_.shape),
        "projection_matrix_sha256": canonical_array_sha256(pca.components_),
        "projection_mean_sha256": canonical_array_sha256(pca.mean_),
        "pca_artifact": {
            "path": artifact_path.name,
            "sha256": artifact_sha,
            "bytes": artifact_path.stat().st_size,
        },
    }
    return PcaFitResult(
        seed=latents.seed,
        projected_active=projected,
        report_entry=entry,
        artifact_path=artifact_path,
        artifact_sha256=artifact_sha,
    )


def compute_cluster_diagnostics(
    labels: np.ndarray,
    *,
    candidate_k: int,
    minimum_cluster_fraction: float,
    maximum_cluster_fraction: float,
) -> dict[str, Any]:
    """Compute complete pre-registered cluster-size diagnostics and viability."""
    label_array = np.asarray(labels, dtype=np.int64)
    if label_array.ndim != 1 or label_array.size == 0:
        raise ValueError("Cluster labels must be a non-empty 1D array.")
    if int(label_array.min()) < 0 or int(label_array.max()) >= candidate_k:
        raise ValueError("Cluster labels are outside [0, candidate_k).")
    population = int(label_array.size)
    counts = np.bincount(label_array, minlength=candidate_k).astype(np.int64)
    shares = counts.astype(np.float64) / float(population)
    percentages = shares * 100.0
    minimum_threshold = float(minimum_cluster_fraction * population)
    maximum_threshold = float(maximum_cluster_fraction * population)
    empty_count = int(np.count_nonzero(counts == 0))
    singleton_count = int(np.count_nonzero(counts == 1))
    very_small_count = int(
        np.count_nonzero(
            (counts > 0) & (shares < minimum_cluster_fraction)
        )
    )
    below_minimum_count = int(
        np.count_nonzero(shares < minimum_cluster_fraction)
    )
    above_maximum_count = int(
        np.count_nonzero(shares > maximum_cluster_fraction)
    )
    smallest = int(counts.min())
    largest = int(counts.max())
    reasons: list[str] = []
    if empty_count > 0:
        reasons.append("empty_cluster_present")
    if int(np.count_nonzero((counts > 0) & (shares < minimum_cluster_fraction))) > 0:
        reasons.append("cluster_below_minimum_fraction")
    if int(np.count_nonzero(shares > maximum_cluster_fraction)) > 0:
        reasons.append("cluster_above_maximum_fraction")
    viable = bool(empty_count == 0 and not reasons)
    return {
        "candidate_k": int(candidate_k),
        "fitting_population": population,
        "cluster_counts": [int(value) for value in counts],
        "cluster_shares": [float(value) for value in shares],
        "cluster_percentages": [float(value) for value in percentages],
        "cluster_size_distribution": sorted(int(value) for value in counts),
        "smallest_cluster_size": smallest,
        "largest_cluster_size": largest,
        "mean_cluster_size": float(population / candidate_k),
        "empty_cluster_count": empty_count,
        "singleton_cluster_count": singleton_count,
        "very_small_cluster_count": very_small_count,
        "below_minimum_threshold_cluster_count": below_minimum_count,
        "above_maximum_threshold_cluster_count": above_maximum_count,
        "minimum_cluster_size_fraction": minimum_cluster_fraction,
        "maximum_cluster_size_fraction": maximum_cluster_fraction,
        "minimum_cluster_size_threshold": minimum_threshold,
        "maximum_cluster_size_threshold": maximum_threshold,
        "smallest_cluster_share": float(shares.min()),
        "largest_cluster_share": float(shares.max()),
        "largest_to_smallest_ratio": (
            float(largest / smallest) if smallest > 0 else None
        ),
        "max_cluster_share": float(shares.max()),
        "imbalance": {
            "largest_to_smallest_ratio": (
                float(largest / smallest) if smallest > 0 else None
            ),
            "max_cluster_share": float(shares.max()),
            "min_cluster_share": float(shares.min()),
        },
        "viable": viable,
        "ineligibility_reasons": reasons,
    }


def compute_pairwise_stability(
    labels_by_subsample: Sequence[np.ndarray],
    subsamples: Sequence[DeterministicSubsample],
    *,
    threshold: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Compute all pairwise ARIs on exact windows from shared users."""
    if len(labels_by_subsample) != len(subsamples):
        raise ValueError("Labels and subsamples must have equal length.")
    pair_records: list[dict[str, Any]] = []
    for first_index, second_index in combinations(range(len(subsamples)), 2):
        first_subsample = subsamples[first_index]
        second_subsample = subsamples[second_index]
        first_labels = np.asarray(labels_by_subsample[first_index], dtype=np.int64)
        second_labels = np.asarray(labels_by_subsample[second_index], dtype=np.int64)
        if first_labels.ndim != 1 or second_labels.ndim != 1:
            raise ValueError("Subsample label arrays must be one-dimensional.")
        if len(first_labels) != len(first_subsample.window_mask) or len(
            second_labels
        ) != len(second_subsample.window_mask):
            raise ValueError("Subsample labels are not aligned with window masks.")
        common_window_mask = (
            first_subsample.window_mask & second_subsample.window_mask
        )
        common_user_count = int(
            np.count_nonzero(
                first_subsample.selected_user_mask
                & second_subsample.selected_user_mask
            )
        )
        common_window_count = int(np.count_nonzero(common_window_mask))
        if common_user_count < 2 or common_window_count < 2:
            raise ValueError("Insufficient common users/windows for ARI.")
        first_common = first_labels[common_window_mask]
        second_common = second_labels[common_window_mask]
        if (first_common < 0).any() or (second_common < 0).any():
            raise ValueError("Common windows are missing fitted labels.")
        ari = float(adjusted_rand_score(first_common, second_common))
        if not np.isfinite(ari):
            raise ValueError("Adjusted Rand Index is non-finite.")
        pair_records.append(
            {
                "subsample_a": int(first_index),
                "subsample_b": int(second_index),
                "ari": ari,
                "passes_threshold": bool(ari >= threshold),
                "common_user_count": common_user_count,
                "common_window_count": common_window_count,
            }
        )
    aris = np.asarray([record["ari"] for record in pair_records], dtype=np.float64)
    if len(aris) != 10:
        raise ValueError(f"Expected 10 pairwise ARIs, got {len(aris)}.")
    stats = {
        "number_of_pairs": len(aris),
        "all_10_pairwise_aris": [float(value) for value in aris],
        "arithmetic_mean": float(np.mean(aris)),
        "minimum": float(np.min(aris)),
        "maximum": float(np.max(aris)),
        "sample_std_ddof_1": float(np.std(aris, ddof=1)),
        "acceptance_threshold": float(threshold),
        "all_pairs_meet_threshold": bool(
            np.isfinite(aris).all() and np.all(aris >= threshold)
        ),
    }
    return pair_records, stats


def analyze_kmeans_candidate(
    projected_active: np.ndarray,
    subsamples: Sequence[DeterministicSubsample],
    *,
    checkpoint_seed: int,
    candidate_k: int,
    config: ClusteringAnalysisConfig,
) -> dict[str, Any]:
    """Fit K-means on every deterministic subsample and evaluate stability."""
    projected = np.asarray(projected_active, dtype=np.float64)
    if projected.ndim != 2 or projected.shape[1] != config.pca_output_dimension:
        raise ValueError("Projected active matrix has an unexpected shape.")
    fits: list[dict[str, Any]] = []
    full_labels_by_subsample: list[np.ndarray] = []
    for subsample in subsamples:
        fit_mask = subsample.window_mask
        x_fit = projected[fit_mask]
        if x_fit.shape != (subsample.selected_window_count, config.pca_output_dimension):
            raise ValueError("Subsample fitting matrix shape mismatch.")
        random_state = derive_kmeans_random_state(
            downstream_seed=config.downstream_seed,
            checkpoint_seed=checkpoint_seed,
            candidate_k=candidate_k,
            subsample_index=subsample.index,
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model = KMeans(
                n_clusters=candidate_k,
                init=config.kmeans_initialization,
                n_init=config.kmeans_n_init,
                max_iter=config.kmeans_max_iter,
                tol=config.kmeans_tol,
                verbose=config.kmeans_verbose,
                random_state=random_state,
                copy_x=config.kmeans_copy_x,
                algorithm=config.kmeans_algorithm,
            )
            model.fit(x_fit)
        warning_messages = [
            f"{item.category.__name__}: {item.message}" for item in caught
        ]
        labels = np.asarray(model.labels_, dtype=np.int64)
        if labels.shape != (x_fit.shape[0],):
            raise RuntimeError("KMeans returned labels with an unexpected shape.")
        diagnostics = compute_cluster_diagnostics(
            labels,
            candidate_k=candidate_k,
            minimum_cluster_fraction=config.minimum_cluster_fraction,
            maximum_cluster_fraction=config.maximum_cluster_fraction,
        )
        full_labels = np.full(projected.shape[0], -1, dtype=np.int64)
        full_labels[fit_mask] = labels
        full_labels_by_subsample.append(full_labels)
        fits.append(
            {
                "subsample_index": int(subsample.index),
                "subsample_derived_seed": int(subsample.derived_seed),
                "kmeans_random_state": int(random_state),
                "fitting_population": int(x_fit.shape[0]),
                "selected_user_count": int(subsample.selected_user_count),
                "inertia": float(model.inertia_),
                "n_iter": int(model.n_iter_),
                "convergence_warnings": warning_messages,
                "diagnostics": diagnostics,
            }
        )

    pair_records, stability = compute_pairwise_stability(
        full_labels_by_subsample,
        subsamples,
        threshold=config.stability_threshold,
    )
    viability_acceptance = bool(
        all(fit["diagnostics"]["viable"] for fit in fits)
    )
    stability_acceptance = bool(stability["all_pairs_meet_threshold"])
    candidate_acceptable = bool(
        viability_acceptance and stability_acceptance
    )
    return {
        "checkpoint_seed": int(checkpoint_seed),
        "candidate_k": int(candidate_k),
        "kmeans_settings": {
            "initialization": config.kmeans_initialization,
            "restart_count_n_init": config.kmeans_n_init,
            "max_iter": config.kmeans_max_iter,
            "tolerance_tol": config.kmeans_tol,
            "algorithm": config.kmeans_algorithm,
            "copy_x": config.kmeans_copy_x,
            "verbose": config.kmeans_verbose,
            "random_state_rule": (
                "SeedSequence([downstream_seed, checkpoint_seed, "
                "candidate_k, subsample_index]).generate_state("
                "1, dtype=uint32)[0]"
            ),
            "scikit_learn_version": config.expected_sklearn_version,
        },
        "fits": fits,
        "viability_acceptance": viability_acceptance,
        "pairwise_comparisons": pair_records,
        "stability": stability,
        "stability_acceptance": stability_acceptance,
        "candidate_k_acceptable": candidate_acceptable,
    }


def summarize_candidate_k(
    candidate_k: int,
    checkpoint_results: Sequence[dict[str, Any]],
    *,
    stability_threshold: float,
) -> dict[str, Any]:
    """Aggregate one candidate K across all five checkpoints."""
    if not checkpoint_results:
        raise ValueError("checkpoint_results must not be empty.")
    all_pairwise_aris = [
        comparison["ari"]
        for result in checkpoint_results
        for comparison in result["pairwise_comparisons"]
    ]
    all_fits = [
        fit for result in checkpoint_results for fit in result["fits"]
    ]
    all_diagnostics = [fit["diagnostics"] for fit in all_fits]
    all_cluster_counts = [
        int(count)
        for diagnostics in all_diagnostics
        for count in diagnostics["cluster_counts"]
    ]
    all_cluster_shares = [
        float(share)
        for diagnostics in all_diagnostics
        for share in diagnostics["cluster_shares"]
    ]
    all_ratio_values = [
        float(diagnostics["largest_to_smallest_ratio"])
        for diagnostics in all_diagnostics
        if diagnostics["largest_to_smallest_ratio"] is not None
    ]
    aggregate_cluster_diagnostics = {
        "total_fitted_subsamples": len(all_fits),
        "total_clusters_across_fits": len(all_cluster_counts),
        "empty_cluster_count_total": int(
            sum(d["empty_cluster_count"] for d in all_diagnostics)
        ),
        "singleton_cluster_count_total": int(
            sum(d["singleton_cluster_count"] for d in all_diagnostics)
        ),
        "very_small_cluster_count_total": int(
            sum(d["very_small_cluster_count"] for d in all_diagnostics)
        ),
        "below_minimum_threshold_cluster_count_total": int(
            sum(d["below_minimum_threshold_cluster_count"] for d in all_diagnostics)
        ),
        "above_maximum_threshold_cluster_count_total": int(
            sum(d["above_maximum_threshold_cluster_count"] for d in all_diagnostics)
        ),
        "minimum_cluster_share": float(np.min(all_cluster_shares)),
        "maximum_cluster_share": float(np.max(all_cluster_shares)),
        "mean_cluster_share": float(np.mean(all_cluster_shares)),
        "cluster_size_distribution_across_fits": sorted(all_cluster_counts),
        "imbalance": {
            "largest_to_smallest_ratio_min": (
                float(np.min(all_ratio_values)) if all_ratio_values else None
            ),
            "largest_to_smallest_ratio_mean": (
                float(np.mean(all_ratio_values)) if all_ratio_values else None
            ),
            "largest_to_smallest_ratio_max": (
                float(np.max(all_ratio_values)) if all_ratio_values else None
            ),
            "max_cluster_share": float(np.max(all_cluster_shares)),
        },
    }
    per_checkpoint_means = np.asarray(
        [
            float(result["stability"]["arithmetic_mean"])
            for result in checkpoint_results
        ],
        dtype=np.float64,
    )
    passed_ari_count = int(
        sum(
            value >= stability_threshold
            for value in all_pairwise_aris
        )
    )
    stability_all = bool(
        len(all_pairwise_aris) == 50
        and all(
            np.isfinite(value) and value >= stability_threshold
            for value in all_pairwise_aris
        )
    )
    viability_all = bool(
        all(result["viability_acceptance"] for result in checkpoint_results)
    )
    viable_fit_count = int(
        sum(
            fit["diagnostics"]["viable"]
            for result in checkpoint_results
            for fit in result["fits"]
        )
    )
    total_fit_count = int(
        sum(len(result["fits"]) for result in checkpoint_results)
    )
    rejection_reasons: list[str] = []
    if not stability_all:
        rejection_reasons.append("stability_ari_threshold_not_met")
    if not viability_all:
        rejection_reasons.append("cluster_viability_constraint_not_met")
    return {
        "candidate_k": int(candidate_k),
        "checkpoint_count": len(checkpoint_results),
        "checkpoint_seeds": [int(result["checkpoint_seed"]) for result in checkpoint_results],
        "all_checkpoint_pairwise_ari_count": len(all_pairwise_aris),
        "passed_pairwise_ari_count": passed_ari_count,
        "minimum_pairwise_ari_across_all_checkpoints": float(
            np.min(all_pairwise_aris)
        ),
        "maximum_pairwise_ari_across_all_checkpoints": float(
            np.max(all_pairwise_aris)
        ),
        "per_checkpoint_ari_mean": float(np.mean(per_checkpoint_means)),
        "per_checkpoint_ari_mean_sample_std_ddof_1": float(
            np.std(per_checkpoint_means, ddof=1)
        ),
        "per_checkpoint_ari_mean_min": float(np.min(per_checkpoint_means)),
        "per_checkpoint_ari_mean_max": float(np.max(per_checkpoint_means)),
        "total_fitted_subsamples": total_fit_count,
        "viable_fitted_subsamples": viable_fit_count,
        "all_fitted_subsamples_viable": viability_all,
        "all_clusters_min_share": float(np.min(all_cluster_shares)),
        "all_clusters_max_share": float(np.max(all_cluster_shares)),
        "aggregate_cluster_diagnostics": aggregate_cluster_diagnostics,
        "all_stability_requirements_met": stability_all,
        "all_viability_requirements_met": viability_all,
        "acceptable_for_common_k": bool(stability_all and viability_all),
        "rejection_reasons": rejection_reasons,
    }


def select_common_k(
    candidate_k: Sequence[int],
    candidate_k_summary: dict[str, Any],
) -> tuple[int | None, str]:
    """Select the smallest acceptable K or report NO_ACCEPTABLE_K."""
    acceptable = [
        int(value)
        for value in sorted(candidate_k)
        if candidate_k_summary[str(int(value))][
            "acceptable_for_common_k"
        ]
    ]
    if acceptable:
        return acceptable[0], "SELECTED"
    return None, "NO_ACCEPTABLE_K"


FULL_TRAIN_FIT_ID = 5
BEHAVIORAL_FEATURE_COUNT = 112
CONTEXT_FEATURE_NAMES = (
    "is_weekend",
    "day_of_week_sin",
    "day_of_week_cos",
)


def derive_full_population_kmeans_random_state(
    *,
    downstream_seed: int,
    checkpoint_seed: int,
    k: int,
    full_train_fit_id: int = FULL_TRAIN_FIT_ID,
) -> int:
    """Derive the reserved full-population K-means random state."""
    if int(full_train_fit_id) != FULL_TRAIN_FIT_ID:
        raise ValueError(
            f"full_train_fit_id is reserved as {FULL_TRAIN_FIT_ID}; "
            f"got {full_train_fit_id}."
        )
    seed_sequence = np.random.SeedSequence(
        [
            int(downstream_seed),
            int(checkpoint_seed),
            int(k),
            int(full_train_fit_id),
        ]
    )
    return int(seed_sequence.generate_state(1, dtype=np.uint32)[0])


@dataclass(frozen=True)
class RegisteredPcaProjection:
    """Verified historical PCA projection usable for full-population fits."""

    seed: int
    artifact_path: Path
    artifact_sha256: str
    components: np.ndarray
    mean: np.ndarray


def load_registered_pca_projection(
    spec: PcaProjectionSpec,
    config: ClusteringAnalysisConfig,
) -> RegisteredPcaProjection:
    """Verify and load one registered per-checkpoint PCA projection."""
    source_dir = _resolve_path(config.root, config.full_population_pca_source_run)
    report_path = source_dir / "pca_report.json"
    if not report_path.is_file():
        raise FileNotFoundError(f"Registered PCA report not found: {report_path}")
    actual_report_sha = sha256_file(report_path)
    if actual_report_sha != config.full_population_pca_report_sha256:
        raise ValueError(
            "Registered PCA report SHA-256 mismatch: expected "
            f"{config.full_population_pca_report_sha256}, got {actual_report_sha}."
        )
    artifact_path = source_dir / spec.path
    if not artifact_path.is_file():
        raise FileNotFoundError(
            f"Registered PCA projection artifact not found: {artifact_path}"
        )
    actual_artifact_sha = sha256_file(artifact_path)
    if actual_artifact_sha != spec.sha256:
        raise ValueError(
            f"Registered PCA artifact SHA-256 mismatch for seed {spec.seed}: "
            f"expected {spec.sha256}, got {actual_artifact_sha}."
        )
    with np.load(artifact_path, allow_pickle=False) as archive:
        required = {"components", "mean"}
        if not required.issubset(set(archive.files)):
            raise ValueError(
                f"PCA artifact {artifact_path.name} is missing keys: "
                f"{sorted(required - set(archive.files))}."
            )
        components = np.asarray(archive["components"], dtype=np.float64)
        mean = np.asarray(archive["mean"], dtype=np.float64)
    expected_components = (
        config.pca_output_dimension,
        config.pca_input_dimension,
    )
    if components.shape != expected_components:
        raise ValueError(
            f"Unexpected PCA components shape for seed {spec.seed}: "
            f"{components.shape}."
        )
    if mean.shape != (config.pca_input_dimension,):
        raise ValueError(
            f"Unexpected PCA mean shape for seed {spec.seed}: {mean.shape}."
        )
    if not (np.isfinite(components).all() and np.isfinite(mean).all()):
        raise ValueError(
            f"Registered PCA projection for seed {spec.seed} is non-finite."
        )
    return RegisteredPcaProjection(
        seed=spec.seed,
        artifact_path=artifact_path,
        artifact_sha256=actual_artifact_sha,
        components=components,
        mean=mean,
    )


def project_with_registered_pca(
    active_latents: np.ndarray,
    projection: RegisteredPcaProjection,
    *,
    expected_input_dimension: int,
    expected_output_dimension: int,
) -> np.ndarray:
    """Apply the frozen per-checkpoint PCA projection without refitting."""
    values = np.asarray(active_latents, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != expected_input_dimension:
        raise ValueError("Active latent matrix has an unexpected shape.")
    if projection.components.shape != (
        expected_output_dimension,
        expected_input_dimension,
    ) or projection.mean.shape != (expected_input_dimension,):
        raise ValueError("Registered PCA projection dimensions disagree.")
    if not np.isfinite(values).all():
        raise ValueError("Active latents contain non-finite values.")
    projected = (values - projection.mean) @ projection.components.T
    if projected.shape != (values.shape[0], expected_output_dimension):
        raise ValueError("Projected matrix has an unexpected shape.")
    if not np.isfinite(projected).all():
        raise FloatingPointError("Projected matrix contains non-finite values.")
    return projected


@dataclass(frozen=True)
class FullPopulationKMeansFit:
    """Fresh full-population K-means fit for one checkpoint."""

    seed: int
    random_state: int
    centers: np.ndarray
    labels: np.ndarray
    inertia: float
    n_iter: int
    population_size: int
    centers_sha256: str
    artifact_path: Path
    artifact_sha256: str
    diagnostics: dict[str, Any]

    def report_entry(self) -> dict[str, Any]:
        return {
            "checkpoint_seed": int(self.seed),
            "k": int(self.centers.shape[0]),
            "centers_shape": list(self.centers.shape),
            "centers_sha256": self.centers_sha256,
            "kmeans_random_state": int(self.random_state),
            "full_train_fit_id": FULL_TRAIN_FIT_ID,
            "population_size": int(self.population_size),
            "inertia": float(self.inertia),
            "n_iter": int(self.n_iter),
            "artifact": {
                "path": self.artifact_path.name,
                "sha256": self.artifact_sha256,
            },
            "cluster_diagnostics": self.diagnostics,
        }


def fit_full_population_kmeans(
    projected_active: np.ndarray,
    *,
    checkpoint_seed: int,
    config: ClusteringAnalysisConfig,
    output_dir: Path,
) -> FullPopulationKMeansFit:
    """Fit fresh full-population K-means with K=5 and reserved fit id 5."""
    projected = np.asarray(projected_active, dtype=np.float64)
    if projected.ndim != 2 or projected.shape[1] != config.pca_output_dimension:
        raise ValueError("Projected active matrix has an unexpected shape.")
    if projected.shape[0] < config.selected_k:
        raise ValueError("Not enough full-population windows for K-means.")
    if not np.isfinite(projected).all():
        raise ValueError("Projected active matrix contains non-finite values.")
    random_state = derive_full_population_kmeans_random_state(
        downstream_seed=config.downstream_seed,
        checkpoint_seed=checkpoint_seed,
        k=config.selected_k,
        full_train_fit_id=config.full_train_fit_id,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = KMeans(
            n_clusters=config.selected_k,
            init=config.kmeans_initialization,
            n_init=config.kmeans_n_init,
            max_iter=config.kmeans_max_iter,
            tol=config.kmeans_tol,
            verbose=config.kmeans_verbose,
            random_state=random_state,
            copy_x=config.kmeans_copy_x,
            algorithm=config.kmeans_algorithm,
        )
        model.fit(projected)
    warning_messages = [
        f"{item.category.__name__}: {item.message}" for item in caught
    ]
    labels = np.asarray(model.labels_, dtype=np.int64)
    centers = np.asarray(model.cluster_centers_, dtype=np.float64)
    if labels.shape != (projected.shape[0],):
        raise RuntimeError("Full-population KMeans returned unexpected labels shape.")
    if centers.shape != (config.selected_k, config.pca_output_dimension):
        raise RuntimeError("Full-population KMeans returned unexpected centers shape.")
    if not (np.isfinite(labels).all() and np.isfinite(centers).all()):
        raise FloatingPointError("Full-population KMeans produced non-finite output.")
    diagnostics = compute_cluster_diagnostics(
        labels,
        candidate_k=config.selected_k,
        minimum_cluster_fraction=config.minimum_cluster_fraction,
        maximum_cluster_fraction=config.maximum_cluster_fraction,
    )
    diagnostics["convergence_warnings"] = warning_messages
    artifact_path = output_dir / f"full_population_kmeans_seed_{checkpoint_seed}.npz"
    if artifact_path.exists():
        raise FileExistsError(
            f"Refusing to overwrite full-population K-means artifact: {artifact_path}"
        )
    np.savez(
        artifact_path,
        centers=centers,
        labels=labels.astype(np.int32),
        kmeans_random_state=np.asarray([random_state], dtype=np.uint32),
        full_train_fit_id=np.asarray([config.full_train_fit_id], dtype=np.int32),
        k=np.asarray([config.selected_k], dtype=np.int32),
        inertia=np.asarray([float(model.inertia_)], dtype=np.float64),
        n_iter=np.asarray([int(model.n_iter_)], dtype=np.int32),
        population_size=np.asarray([projected.shape[0]], dtype=np.int64),
    )
    artifact_sha = sha256_file(artifact_path)
    return FullPopulationKMeansFit(
        seed=int(checkpoint_seed),
        random_state=int(random_state),
        centers=centers,
        labels=labels,
        inertia=float(model.inertia_),
        n_iter=int(model.n_iter_),
        population_size=int(projected.shape[0]),
        centers_sha256=canonical_array_sha256(centers),
        artifact_path=artifact_path,
        artifact_sha256=artifact_sha,
        diagnostics=diagnostics,
    )


def _validate_label_vector(labels: np.ndarray, k: int) -> np.ndarray:
    values = np.asarray(labels, dtype=np.int64)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("Cluster labels must be a non-empty 1D array.")
    if int(values.min()) < 0 or int(values.max()) >= int(k):
        raise ValueError("Cluster labels are outside [0, k).")
    return values


def compute_dominant_cluster_share_diagnostics(
    labels: np.ndarray,
    user_ids: np.ndarray,
    *,
    k: int,
) -> dict[str, Any]:
    """Aggregate per-user dominant-cluster share without exposing user IDs."""
    label_array = _validate_label_vector(labels, k)
    users = np.asarray(user_ids, dtype=str)
    if users.shape != label_array.shape:
        raise ValueError("labels and user_ids must have identical shapes.")
    if any(not value.strip() for value in users.tolist()):
        raise ValueError("user_ids contains an empty identifier.")
    unique_users, user_codes = np.unique(users, return_inverse=True)
    counts = np.zeros((len(unique_users), int(k)), dtype=np.int64)
    np.add.at(counts, (user_codes, label_array), 1)
    totals = counts.sum(axis=1)
    if np.any(totals <= 0):
        raise RuntimeError("Dominant-cluster aggregation found an empty user.")
    dominant_counts = counts.max(axis=1)
    shares = dominant_counts.astype(np.float64) / totals.astype(np.float64)
    quantiles = np.percentile(shares, [5, 25, 50, 75, 95], method="linear")
    return {
        "eligible_user_count": len(unique_users),
        "quantile_method": "numpy.percentile linear interpolation",
        "mean": float(np.mean(shares)),
        "minimum": float(np.min(shares)),
        "maximum": float(np.max(shares)),
        "q05": float(quantiles[0]),
        "q1": float(quantiles[1]),
        "median": float(quantiles[2]),
        "q3": float(quantiles[3]),
        "q95": float(quantiles[4]),
        "no_user_id_feature_or_export": True,
    }


def iso_week_ordinals(window_end_dates: Sequence[str] | np.ndarray) -> np.ndarray:
    """Map ISO calendar dates to integer Monday-based week ordinals."""
    dates = pd.to_datetime(
        pd.Series(window_end_dates),
        format="%Y-%m-%d",
        errors="raise",
    )
    if dates.isna().any():
        raise ValueError("window_end_dates contains missing or invalid dates.")
    mondays = dates - pd.to_timedelta(dates.dt.day_of_week, unit="D")
    epoch_monday = pd.Timestamp("1970-01-05")
    ordinals = ((mondays - epoch_monday).dt.days // 7).to_numpy(dtype=np.int64)
    return ordinals


def compute_weekly_cluster_switch_diagnostics(
    labels: np.ndarray,
    user_ids: np.ndarray,
    week_ordinals: np.ndarray,
    *,
    k: int,
) -> dict[str, Any]:
    """Compute consecutive-week cluster switch rate without bridging gaps."""
    label_array = _validate_label_vector(labels, k)
    users = np.asarray(user_ids, dtype=str)
    weeks = np.asarray(week_ordinals, dtype=np.int64)
    if users.shape != label_array.shape or weeks.shape != label_array.shape:
        raise ValueError("labels, user_ids, and week_ordinals must align.")
    if any(not value.strip() for value in users.tolist()):
        raise ValueError("user_ids contains an empty identifier.")
    unique_users, user_codes = np.unique(users, return_inverse=True)
    order = np.lexsort((weeks, user_codes))
    sorted_users = user_codes[order]
    sorted_weeks = weeks[order]
    sorted_labels = label_array[order]
    boundary = np.r_[
        True,
        (sorted_users[1:] != sorted_users[:-1])
        | (sorted_weeks[1:] != sorted_weeks[:-1]),
    ]
    starts = np.flatnonzero(boundary)
    ends = np.r_[starts[1:], len(sorted_labels)]
    pair_users = sorted_users[starts]
    pair_weeks = sorted_weeks[starts]
    dominant = np.empty(len(starts), dtype=np.int64)
    for index, (start, stop) in enumerate(zip(starts, ends)):
        dominant[index] = int(
            np.bincount(sorted_labels[start:stop], minlength=int(k)).argmax()
        )
    same_user = pair_users[1:] == pair_users[:-1]
    week_difference = pair_weeks[1:] - pair_weeks[:-1]
    consecutive = same_user & (week_difference == 1)
    gap_events = same_user & (week_difference > 1)
    eligible_pair_count = int(np.count_nonzero(consecutive))
    switch_count = int(
        np.count_nonzero(consecutive & (dominant[1:] != dominant[:-1]))
    )
    users_with_pair = int(
        len(np.unique(pair_users[1:][consecutive]))
        if eligible_pair_count
        else 0
    )
    eligible_user_count = len(unique_users)
    return {
        "eligible_user_count": eligible_user_count,
        "eligible_user_week_count": len(pair_weeks),
        "eligible_consecutive_week_pair_count": eligible_pair_count,
        "switch_count": switch_count,
        "switch_rate": (
            float(switch_count) / float(eligible_pair_count)
            if eligible_pair_count > 0
            else None
        ),
        "users_with_at_least_one_eligible_pair": users_with_pair,
        "coverage_fraction_of_eligible_users": (
            float(users_with_pair) / float(eligible_user_count)
            if eligible_user_count > 0
            else None
        ),
        "excluded_missing_week_gap_event_count": int(np.count_nonzero(gap_events)),
        "excluded_missing_week_total_gap_count": int(
            np.sum(week_difference[gap_events] - 1)
        ),
        "no_bridging_missing_weeks": True,
        "no_user_id_feature_or_export": True,
    }


def compute_cramers_v_diagnostics(
    labels: np.ndarray,
    weekdays: np.ndarray,
    *,
    k: int,
    weekday_count: int = 7,
) -> dict[str, Any]:
    """Compute Cramer's V on hard-cluster versus endpoint-weekday counts."""
    label_array = _validate_label_vector(labels, k)
    day_array = np.asarray(weekdays, dtype=np.int64)
    if day_array.shape != label_array.shape:
        raise ValueError("labels and weekdays must have identical shapes.")
    if int(day_array.min()) < 0 or int(day_array.max()) >= int(weekday_count):
        raise ValueError("weekdays are outside [0, weekday_count).")
    table = np.zeros((int(k), int(weekday_count)), dtype=np.int64)
    np.add.at(table, (label_array, day_array), 1)
    population_size = int(table.sum())
    if population_size <= 0:
        raise ValueError("Contingency table is empty.")
    row_sums = table.sum(axis=1, keepdims=True)
    column_sums = table.sum(axis=0, keepdims=True)
    expected = (
        row_sums.astype(np.float64) @ column_sums.astype(np.float64)
    ) / float(population_size)
    positive = expected > 0.0
    chi_square = float(
        np.sum(
            (table.astype(np.float64)[positive] - expected[positive]) ** 2
            / expected[positive]
        )
    )
    degrees_of_freedom = int((int(k) - 1) * (int(weekday_count) - 1))
    minimum_dimension = min(int(k) - 1, int(weekday_count) - 1)
    cramers_v = (
        float(np.sqrt(chi_square / (float(population_size) * minimum_dimension)))
        if minimum_dimension > 0
        else None
    )
    return {
        "contingency_table": [[int(value) for value in row] for row in table],
        "cluster_axis": "rows_0_to_k_minus_1",
        "weekday_axis": "columns_monday_0_to_sunday_6",
        "chi_square": chi_square,
        "degrees_of_freedom": degrees_of_freedom,
        "population_size": population_size,
        "minimum_dimension": minimum_dimension,
        "cramers_v": cramers_v,
    }


def select_behavioral_feature_indices(
    feature_columns: Sequence[str],
    *,
    context_features: Sequence[str] = CONTEXT_FEATURE_NAMES,
) -> tuple[tuple[int, ...], tuple[str, ...]]:
    """Select the 112 behavioral features, excluding context and user IDs."""
    columns = [str(name) for name in feature_columns]
    if len(set(columns)) != len(columns):
        raise ValueError("feature_columns contains duplicates.")
    excluded = {str(name) for name in context_features} | {"user_id"}
    missing_context = {str(name) for name in context_features} - set(columns)
    if missing_context:
        raise ValueError(
            "Context features missing from retained feature columns: "
            f"{sorted(missing_context)}."
        )
    indices: list[int] = []
    names: list[str] = []
    for index, name in enumerate(columns):
        if name in excluded:
            continue
        indices.append(index)
        names.append(name)
    if len(names) != BEHAVIORAL_FEATURE_COUNT:
        raise ValueError(
            f"Expected {BEHAVIORAL_FEATURE_COUNT} behavioral features; "
            f"got {len(names)}."
        )
    if any(name in excluded for name in names):
        raise ValueError("Context or user_id feature leaked into behavioral selection.")
    return tuple(indices), tuple(names)


def build_feature_group_local_indices(
    feature_names: Sequence[str],
    feature_groups: Sequence[Any],
) -> dict[str, list[int]]:
    """Map frozen feature groups onto selected behavioral feature indices."""
    names = [str(name) for name in feature_names]
    index_by_name = {name: index for index, name in enumerate(names)}
    result: dict[str, list[int]] = {}
    used: set[int] = set()
    for group in feature_groups:
        group_name = str(group.name)
        group_features = [str(name) for name in group.features]
        missing = [name for name in group_features if name not in index_by_name]
        if missing:
            raise ValueError(
                f"Feature group {group_name!r} references non-behavioral "
                f"features: {missing}."
            )
        indices = [index_by_name[name] for name in group_features]
        overlap = used.intersection(indices)
        if overlap:
            raise ValueError(
                f"Feature groups overlap on behavioral indices: {sorted(overlap)}."
            )
        used.update(indices)
        result[group_name] = indices
    if used != set(range(len(names))):
        raise ValueError("Feature groups do not partition all behavioral features.")
    return result


def compute_feature_profile_diagnostics(
    behavioral_features: np.ndarray,
    labels: np.ndarray,
    *,
    k: int,
    feature_names: Sequence[str],
    group_local_indices: dict[str, list[int]],
    context_features_excluded: Sequence[str] = CONTEXT_FEATURE_NAMES,
) -> dict[str, Any]:
    """Summarize original behavioral feature values per cluster unchanged."""
    values = np.asarray(behavioral_features, dtype=np.float64)
    label_array = _validate_label_vector(labels, k)
    names = [str(name) for name in feature_names]
    if values.ndim != 2 or values.shape[0] != label_array.size:
        raise ValueError("behavioral_features must have shape (N, n_features).")
    if values.shape[1] != len(names) or len(names) != BEHAVIORAL_FEATURE_COUNT:
        raise ValueError("Behavioral feature matrix/name count must equal 112.")
    forbidden = {str(name) for name in context_features_excluded} | {"user_id"}
    if any(name in forbidden for name in names):
        raise ValueError("Context features or user_id are forbidden in feature profiles.")
    if not np.isfinite(values).all():
        raise ValueError("Behavioral feature values contain non-finite values.")
    flattened_groups = [
        index for indices in group_local_indices.values() for index in indices
    ]
    if sorted(flattened_groups) != list(range(len(names))):
        raise ValueError("Feature group indices do not partition behavioral features.")
    population_feature_means = np.mean(values, axis=0)
    clusters: list[dict[str, Any]] = []
    for cluster in range(int(k)):
        cluster_values = values[label_array == cluster]
        size = int(cluster_values.shape[0])
        if size == 0:
            raise ValueError(f"Cluster {cluster} has no observations for profiles.")
        means = np.mean(cluster_values, axis=0)
        stds = (
            np.std(cluster_values, axis=0, ddof=1)
            if size > 1
            else np.zeros(len(names), dtype=np.float64)
        )
        group_means = {
            group_name: float(np.mean(means[indices]))
            for group_name, indices in group_local_indices.items()
        }
        clusters.append(
            {
                "cluster": int(cluster),
                "size": size,
                "fraction": float(size) / float(label_array.size),
                "feature_means": {
                    name: float(means[index]) for index, name in enumerate(names)
                },
                "feature_std_ddof_1": {
                    name: float(stds[index]) for index, name in enumerate(names)
                },
                "group_means": group_means,
            }
        )
    return {
        "feature_count": len(names),
        "feature_names": names,
        "context_features_excluded": [
            str(name) for name in context_features_excluded
        ],
        "user_id_excluded": True,
        "preprocessing_policy": (
            "Stored Layer 2 input values used unchanged; no new scaling or transforms."
        ),
        "population_feature_means": {
            name: float(population_feature_means[index])
            for index, name in enumerate(names)
        },
        "population_group_means": {
            group_name: float(np.mean(population_feature_means[indices]))
            for group_name, indices in group_local_indices.items()
        },
        "clusters": clusters,
    }


def load_active_endpoint_behavioral_features(
    population: TrainActivePopulation,
    layer2_config: AutoencoderConfig,
    *,
    config: ClusteringAnalysisConfig,
) -> tuple[np.ndarray, tuple[str, ...], dict[str, list[int]]]:
    """Read unchanged endpoint-day behavioral features for active Train windows."""
    feature_indices, feature_names = select_behavioral_feature_indices(
        layer2_config.feature_columns,
        context_features=layer2_config.context_features,
    )
    group_local = build_feature_group_local_indices(
        feature_names,
        layer2_config.feature_groups,
    )
    features = np.load(population.features_path, mmap_mode="r")
    window_indices = np.load(population.window_indices_path, mmap_mode="r")
    if features.ndim != 2 or features.shape[1] != len(layer2_config.feature_columns):
        raise ValueError("Train features array has an unexpected shape.")
    if (
        window_indices.ndim != 2
        or window_indices.shape[0] != population.total_windows
    ):
        raise ValueError("Train window_indices array has an unexpected shape.")
    active_positions = np.asarray(population.active_window_positions, dtype=np.int64)
    endpoint_rows = np.asarray(window_indices[active_positions, -1], dtype=np.int64)
    if endpoint_rows.size != population.active_windows:
        raise ValueError("Endpoint row selection shape mismatch.")
    if int(endpoint_rows.min()) < 0 or int(endpoint_rows.max()) >= features.shape[0]:
        raise ValueError("Endpoint rows are outside the Train feature array.")
    selected = np.asarray(
        features[
            np.ix_(
                endpoint_rows,
                np.asarray(feature_indices, dtype=np.int64),
            )
        ],
        dtype=np.float64,
    )
    expected_shape = (population.active_windows, BEHAVIORAL_FEATURE_COUNT)
    if selected.shape != expected_shape:
        raise ValueError(
            f"Behavioral feature selection shape mismatch: {selected.shape}."
        )
    if not np.isfinite(selected).all():
        raise ValueError("Selected behavioral features contain non-finite values.")
    return selected, feature_names, group_local


def run_full_population_diagnostics(
    *,
    root: str | Path | None = None,
    idec_config_path: str | Path = DEFAULT_IDEC_CONFIG_PATH,
    layer2_config_path: str | Path = DEFAULT_LAYER2_CONFIG_PATH,
    contract_path: str | Path | None = None,
) -> Path:
    """Run Train-only full-population K-means and label-free diagnostics."""
    started_at = datetime.now(timezone.utc)
    started_monotonic = time.monotonic()
    config = load_clustering_analysis_config(
        root=root,
        idec_config_path=idec_config_path,
        layer2_config_path=layer2_config_path,
        contract_path=contract_path,
    )
    if sklearn.__version__ != config.expected_sklearn_version:
        raise RuntimeError(
            "Pinned scikit-learn version mismatch: expected "
            f"{config.expected_sklearn_version}, found {sklearn.__version__}."
        )
    git_before = collect_git_state(config.root)
    layer2_config = load_autoencoder_config(
        config.layer2_config_path,
        root=config.root,
        contract_path=config.contract_path,
    )
    if layer2_config.sha256 != config.layer2_config_sha256:
        raise RuntimeError("Frozen Layer 2 config hash changed during loading.")
    population = load_train_active_population(
        layer2_config,
        config.inactive_endpoint_limitation,
    )
    population_payload = population_report(population)
    paths = sequence_split_paths(layer2_config, "train", root=layer2_config.root)
    metadata = load_split_metadata(paths.metadata)
    active_metadata = metadata.iloc[population.active_window_positions]
    metadata_users = active_metadata["user_id"].astype(str).to_numpy(dtype=str)
    if not np.array_equal(metadata_users, population.active_user_ids):
        raise ValueError("Active metadata users disagree with population users.")
    parsed_end_dates = pd.to_datetime(
        active_metadata["window_end_date"],
        format="%Y-%m-%d",
        errors="raise",
    )
    if parsed_end_dates.isna().any():
        raise ValueError("Active window_end_date contains invalid dates.")
    weekdays = parsed_end_dates.dt.weekday.to_numpy(dtype=np.int64)
    week_ordinals = iso_week_ordinals(active_metadata["window_end_date"])
    behavioral_features, feature_names, group_local_indices = (
        load_active_endpoint_behavioral_features(
            population,
            layer2_config,
            config=config,
        )
    )

    output_dir, run_id = create_fresh_run_directory(
        config.full_population_diagnostics_output_root
    )
    pca_specs_by_seed = {
        spec.seed: spec for spec in config.full_population_pca_artifacts
    }
    checkpoint_entries: list[dict[str, Any]] = []
    artifact_records: list[dict[str, Any]] = []
    for spec in config.checkpoints:
        latents = load_checkpoint_latents(spec, config, population)
        pca_spec = pca_specs_by_seed[spec.seed]
        projection = load_registered_pca_projection(pca_spec, config)
        projected = project_with_registered_pca(
            latents.active_latents,
            projection,
            expected_input_dimension=config.pca_input_dimension,
            expected_output_dimension=config.pca_output_dimension,
        )
        fit = fit_full_population_kmeans(
            projected,
            checkpoint_seed=spec.seed,
            config=config,
            output_dir=output_dir,
        )
        artifact_records.append(
            {
                "path": fit.artifact_path.name,
                "sha256": fit.artifact_sha256,
                "seed": int(spec.seed),
                "kind": "full_population_kmeans_npz",
            }
        )
        dominant_share = compute_dominant_cluster_share_diagnostics(
            fit.labels,
            population.active_user_ids,
            k=config.selected_k,
        )
        weekly_switch = compute_weekly_cluster_switch_diagnostics(
            fit.labels,
            population.active_user_ids,
            week_ordinals,
            k=config.selected_k,
        )
        cramers_v = compute_cramers_v_diagnostics(
            fit.labels,
            weekdays,
            k=config.selected_k,
            weekday_count=7,
        )
        feature_profiles = compute_feature_profile_diagnostics(
            behavioral_features,
            fit.labels,
            k=config.selected_k,
            feature_names=feature_names,
            group_local_indices=group_local_indices,
            context_features_excluded=layer2_config.context_features,
        )
        checkpoint_entries.append(
            {
                "seed": int(spec.seed),
                "checkpoint_path": spec.path,
                "checkpoint_sha256": latents.checkpoint_sha256,
                "train_latents_path": latents.train_latents_path.relative_to(
                    config.root
                ).as_posix(),
                "train_latents_sha256": latents.train_latents_sha256,
                "latent_binding_check": latents.binding_check,
                "pca_projection": {
                    "seed": int(pca_spec.seed),
                    "path": pca_spec.path,
                    "sha256": pca_spec.sha256,
                    "source_run": config.full_population_pca_source_run,
                    "pca_report_sha256": config.full_population_pca_report_sha256,
                },
                "full_population_kmeans": fit.report_entry(),
                "diagnostics": {
                    "dominant_cluster_share": dominant_share,
                    "weekly_cluster_switch_rate": weekly_switch,
                    "cramers_v": cramers_v,
                    "feature_profiles": feature_profiles,
                },
            }
        )

    kmeans_report = {
        "report_type": "train_only_full_population_kmeans_initialization_v1",
        "created_at_utc": started_at.isoformat(),
        "config_sha256": {
            "idec_config": config.idec_config_sha256,
            "contract": config.contract_sha256,
            "layer2_config": config.layer2_config_sha256,
        },
        "feature_order_hash": population.feature_order_hash,
        "population": population_payload,
        "pca_projection_source": {
            "source_run": config.full_population_pca_source_run,
            "pca_report_sha256": config.full_population_pca_report_sha256,
            "artifacts": [
                {"seed": item.seed, "path": item.path, "sha256": item.sha256}
                for item in config.full_population_pca_artifacts
            ],
        },
        "settings": {
            "k": config.selected_k,
            "k_selection_status": "SELECTED",
            "initialization": config.kmeans_initialization,
            "restart_count_n_init": config.kmeans_n_init,
            "max_iter": config.kmeans_max_iter,
            "tolerance_tol": config.kmeans_tol,
            "algorithm": config.kmeans_algorithm,
            "copy_x": config.kmeans_copy_x,
            "verbose": config.kmeans_verbose,
            "scikit_learn_version": config.expected_sklearn_version,
            "full_train_fit_id": config.full_train_fit_id,
            "random_state_rule": (
                "SeedSequence([downstream_seed, checkpoint_seed, K, "
                "full_train_fit_id]).generate_state(1, dtype=uint32)[0] "
                "with reserved full_train_fit_id = 5."
            ),
            "fit_population": "full_eligible_train_active_final_day_population",
            "do_not_reuse_stability_subsample_centers": True,
            "all_parameters_explicit": True,
        },
        "checkpoints": [
            {
                "seed": entry["seed"],
                "full_population_kmeans": entry["full_population_kmeans"],
                "pca_projection": entry["pca_projection"],
            }
            for entry in checkpoint_entries
        ],
        "no_user_ids_in_aggregate_report": True,
    }
    if not payload_has_no_user_id_keys(kmeans_report):
        raise RuntimeError("Full-population K-means report contains user ID keys.")
    kmeans_report_path = output_dir / "full_population_kmeans_report.json"
    write_json(kmeans_report_path, kmeans_report)
    kmeans_report_sha = sha256_file(kmeans_report_path)
    artifact_records.append(
        {
            "path": kmeans_report_path.name,
            "sha256": kmeans_report_sha,
            "seed": None,
            "kind": "full_population_kmeans_report",
        }
    )

    diagnostics_report = {
        "report_type": "train_only_full_population_label_free_cluster_diagnostics_v1",
        "created_at_utc": started_at.isoformat(),
        "config_sha256": {
            "idec_config": config.idec_config_sha256,
            "contract": config.contract_sha256,
            "layer2_config": config.layer2_config_sha256,
        },
        "feature_order_hash": population.feature_order_hash,
        "population": population_payload,
        "diagnostic_scope": {
            "split": "train",
            "active_final_day_only": True,
            "independent_per_checkpoint": True,
            "never_select_single_checkpoint": True,
            "uses_fresh_full_population_kmeans_assignments": True,
            "labels_and_answers_forbidden": True,
            "user_id_policy": (
                "User IDs group windows for aggregate user and calendar-week "
                "diagnostics only; never model features and never exported."
            ),
        },
        "checkpoints": {
            str(entry["seed"]): entry["diagnostics"] for entry in checkpoint_entries
        },
        "checkpoint_context": {
            str(entry["seed"]): {
                "checkpoint_sha256": entry["checkpoint_sha256"],
                "train_latents_sha256": entry["train_latents_sha256"],
                "pca_projection": entry["pca_projection"],
                "full_population_kmeans": {
                    "kmeans_random_state": entry["full_population_kmeans"][
                        "kmeans_random_state"
                    ],
                    "centers_sha256": entry["full_population_kmeans"][
                        "centers_sha256"
                    ],
                    "artifact": entry["full_population_kmeans"]["artifact"],
                    "population_size": entry["full_population_kmeans"][
                        "population_size"
                    ],
                },
            }
            for entry in checkpoint_entries
        },
        "no_user_ids_in_aggregate_report": True,
    }
    if not payload_has_no_user_id_keys(diagnostics_report):
        raise RuntimeError("Diagnostics report contains user ID keys.")
    diagnostics_report_path = output_dir / "cluster_diagnostics_report.json"
    write_json(diagnostics_report_path, diagnostics_report)
    diagnostics_report_sha = sha256_file(diagnostics_report_path)
    artifact_records.append(
        {
            "path": diagnostics_report_path.name,
            "sha256": diagnostics_report_sha,
            "seed": None,
            "kind": "full_population_cluster_diagnostics_report",
        }
    )

    git_after = collect_git_state(config.root)
    completed_at = datetime.now(timezone.utc)
    software_versions, hardware = collect_environment()
    manifest = {
        "manifest_type": "idec_full_population_diagnostics_manifest_v1",
        "run_id": run_id,
        "status": "COMPLETED",
        "execution_scope": (
            "train_only_full_population_kmeans_initialization_and_label_free_diagnostics"
        ),
        "started_at_utc": started_at.isoformat(),
        "completed_at_utc": completed_at.isoformat(),
        "elapsed_seconds": float(time.monotonic() - started_monotonic),
        "git": {
            "before": git_before,
            "after": git_after,
            "dirty_working_tree_allowed_for_uncommitted_approved_work": True,
        },
        "config_hashes": {
            "idec_config": {
                "path": config.idec_config_path.relative_to(config.root).as_posix(),
                "sha256": config.idec_config_sha256,
            },
            "contract": {
                "path": config.contract_path.relative_to(config.root).as_posix(),
                "sha256": config.contract_sha256,
            },
            "layer2_config": {
                "path": config.layer2_config_path.relative_to(
                    config.root
                ).as_posix(),
                "sha256": config.layer2_config_sha256,
            },
            "feature_order_hash": population.feature_order_hash,
        },
        "train_artifacts": population.train_artifact_hashes,
        "pca_projection_source": kmeans_report["pca_projection_source"],
        "checkpoints": checkpoint_entries,
        "population": population_payload,
        "reports": {
            "full_population_kmeans_report": {
                "path": kmeans_report_path.name,
                "sha256": kmeans_report_sha,
            },
            "cluster_diagnostics_report": {
                "path": diagnostics_report_path.name,
                "sha256": diagnostics_report_sha,
            },
        },
        "artifacts": artifact_records,
        "software_versions": software_versions,
        "hardware": hardware,
        "privacy_and_leakage_audit": {
            "labels_accessed": False,
            "answers_directory_accessed": False,
            "validation_split_accessed": False,
            "test_split_accessed": False,
            "label_based_metrics_computed": False,
            "supervised_metrics_computed": False,
            "label_based_ari_computed": False,
            "f1_precision_recall_pr_auc_computed": False,
            "user_ids_present_in_aggregate_outputs": False,
            "user_ids_used_only_for_chronological_grouping": True,
            "user_ids_never_model_features": True,
            "idec_training_started": False,
            "metrics_computed": [
                "dominant_cluster_share",
                "weekly_cluster_switch_rate",
                "cramers_v",
                "behavioral_feature_cluster_profiles",
            ],
        },
    }
    if not payload_has_no_user_id_keys(manifest):
        raise RuntimeError("Full-population diagnostics manifest contains user ID keys.")
    manifest_path = output_dir / "run_manifest.json"
    write_json(manifest_path, manifest)
    return manifest_path


def main_full_population_diagnostics(
    argv: Sequence[str] | None = None,
) -> int:
    """CLI for full-population K-means initialization and label-free diagnostics."""
    parser = argparse.ArgumentParser(
        description=(
            "Run Train-only full-population K-means center initialization and "
            "label-free cluster diagnostics for all five frozen checkpoints."
        )
    )
    parser.add_argument("--root", default=None)
    parser.add_argument("--idec-config", default=DEFAULT_IDEC_CONFIG_PATH)
    parser.add_argument("--layer2-config", default=DEFAULT_LAYER2_CONFIG_PATH)
    parser.add_argument("--contract", default=None)
    arguments = parser.parse_args(argv)
    manifest_path = run_full_population_diagnostics(
        root=arguments.root,
        idec_config_path=arguments.idec_config,
        layer2_config_path=arguments.layer2_config,
        contract_path=arguments.contract,
    )
    print(manifest_path)
    return 0


def collect_git_state(root: Path) -> dict[str, Any]:
    """Collect repository state and require a clean working tree."""
    def run_git(*arguments: str) -> str:
        result = subprocess.run(
            ["git", *arguments],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        return result.stdout

    branch = run_git("branch", "--show-current").strip()
    commit = run_git("rev-parse", "HEAD").strip()
    status_lines = [
        line
        for line in run_git("status", "--porcelain=v1").splitlines()
        if line.strip()
    ]
    return {
        "branch": branch or None,
        "commit": commit,
        "status_porcelain": status_lines,
        "clean": len(status_lines) == 0,
    }


def collect_environment() -> tuple[dict[str, Any], dict[str, Any]]:
    """Record software and hardware metadata for reproducibility."""
    software = {
        "python": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "scipy": scipy.__version__,
        "pyyaml": yaml.__version__,
    }
    cuda_device_names = [
        torch.cuda.get_device_name(index)
        for index in range(torch.cuda.device_count())
    ]
    hardware = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "torch_num_threads": int(torch.get_num_threads()),
        "torch_cuda_available": bool(torch.cuda.is_available()),
        "torch_cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "cuda_device_count": int(torch.cuda.device_count()),
        "cuda_device_names": cuda_device_names,
    }
    return software, hardware


def create_fresh_run_directory(output_root: Path) -> tuple[Path, str]:
    """Create a unique output directory; refuse to overwrite artifacts."""
    output_root.mkdir(parents=True, exist_ok=True)
    base_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    suffix = 0
    while True:
        run_id = base_id if suffix == 0 else f"{base_id}_{suffix}"
        candidate = output_root / run_id
        if not candidate.exists():
            candidate.mkdir(parents=False, exist_ok=False)
            return candidate, run_id
        suffix += 1


def payload_has_no_user_id_keys(payload: dict[str, Any]) -> bool:
    """Check that aggregate JSON keys never expose user-identifier fields."""
    forbidden_keys = {
        "user_id",
        "user_ids",
        "active_user_ids",
        "selected_user_ids",
    }

    def visit(value: Any) -> bool:
        if isinstance(value, dict):
            return all(
                str(key) not in forbidden_keys and visit(item)
                for key, item in value.items()
            )
        if isinstance(value, list):
            return all(visit(item) for item in value)
        return True

    return visit(payload)


def run_clustering_analysis(
    *,
    root: str | Path | None = None,
    idec_config_path: str | Path = DEFAULT_IDEC_CONFIG_PATH,
    layer2_config_path: str | Path = DEFAULT_LAYER2_CONFIG_PATH,
    contract_path: str | Path | None = None,
) -> Path:
    """Execute approved Train-only PCA and K-means stability analysis."""
    started_at = datetime.now(timezone.utc)
    started_monotonic = time.monotonic()
    config = load_clustering_analysis_config(
        root=root,
        idec_config_path=idec_config_path,
        layer2_config_path=layer2_config_path,
        contract_path=contract_path,
    )
    if sklearn.__version__ != config.expected_sklearn_version:
        raise RuntimeError(
            "Pinned scikit-learn version mismatch: expected "
            f"{config.expected_sklearn_version}, found {sklearn.__version__}."
        )
    git_before = collect_git_state(config.root)
    if not git_before["clean"]:
        raise RuntimeError(
            "Working tree must be clean before running clustering analysis: "
            + "; ".join(git_before["status_porcelain"])
        )
    layer2_config = load_autoencoder_config(
        config.layer2_config_path,
        root=config.root,
        contract_path=config.contract_path,
    )
    if layer2_config.sha256 != config.layer2_config_sha256:
        raise RuntimeError("Frozen Layer 2 config hash changed during loading.")
    population = load_train_active_population(
        layer2_config,
        config.inactive_endpoint_limitation,
    )
    subsamples = build_deterministic_user_subsamples(
        population.active_user_ids,
        downstream_seed=config.downstream_seed,
        number_of_subsamples=config.number_of_subsamples,
        subsample_fraction=config.subsample_fraction,
    )
    pairwise_count = len(list(combinations(range(len(subsamples)), 2)))
    if len(subsamples) != 5 or pairwise_count != 10:
        raise RuntimeError("Expected exactly five subsamples and 10 pairs.")

    output_dir, run_id = create_fresh_run_directory(config.output_root)
    population_payload = population_report(population)
    pca_entries: dict[str, Any] = {}
    stability_entries: dict[str, Any] = {}
    checkpoint_entries: list[dict[str, Any]] = []
    pca_artifacts: list[dict[str, Any]] = []

    for spec in config.checkpoints:
        latents = load_checkpoint_latents(spec, config, population)
        checkpoint_entries.append(
            {
                "seed": latents.seed,
                "checkpoint_path": spec.path,
                "checkpoint_sha256": latents.checkpoint_sha256,
                "train_latents_path": latents.train_latents_path.relative_to(
                    config.root
                ).as_posix(),
                "train_latents_sha256": latents.train_latents_sha256,
                "binding_check": latents.binding_check,
            }
        )
        pca_result = fit_pca_for_checkpoint(
            latents,
            config,
            population,
            output_dir,
        )
        pca_entries[str(spec.seed)] = pca_result.report_entry
        pca_artifacts.append(
            {
                "path": pca_result.artifact_path.name,
                "sha256": pca_result.artifact_sha256,
                "seed": spec.seed,
            }
        )
        candidate_results: dict[str, Any] = {}
        for candidate_k in config.candidate_k:
            candidate_results[str(candidate_k)] = analyze_kmeans_candidate(
                pca_result.projected_active,
                subsamples,
                checkpoint_seed=spec.seed,
                candidate_k=candidate_k,
                config=config,
            )
        stability_entries[str(spec.seed)] = {
            "checkpoint_seed": spec.seed,
            "candidate_k": candidate_results,
        }

    candidate_k_summary = {
        str(candidate_k): summarize_candidate_k(
            candidate_k,
            [
                stability_entries[str(spec.seed)]["candidate_k"][
                    str(candidate_k)
                ]
                for spec in config.checkpoints
            ],
            stability_threshold=config.stability_threshold,
        )
        for candidate_k in config.candidate_k
    }
    selected_k, selection_status = select_common_k(
        config.candidate_k,
        candidate_k_summary,
    )

    pca_report = {
        "report_type": "train_only_pca_active_final_day_v1",
        "created_at_utc": started_at.isoformat(),
        "config_sha256": {
            "idec_config": config.idec_config_sha256,
            "contract": config.contract_sha256,
            "layer2_config": config.layer2_config_sha256,
        },
        "feature_order_hash": population.feature_order_hash,
        "population": population_payload,
        "settings": {
            "method": "PCA",
            "input_dimension": config.pca_input_dimension,
            "output_dimension": config.pca_output_dimension,
            "centering_enabled": config.pca_center,
            "scaling_before_pca": config.pca_scaling,
            "external_standard_scaler": config.pca_external_scaler,
            "z_score": config.pca_z_score,
            "whitening": config.pca_whiten,
            "solver": config.pca_solver,
            "random_state_rule": "Not used; full SVD PCA is deterministic.",
            "fit_scope": "per_checkpoint_train_active_final_day_latents_only",
            "per_checkpoint_independent_fit": True,
            "no_parameter_reuse_across_checkpoints": True,
        },
        "checkpoints": pca_entries,
        "artifacts": pca_artifacts,
        "no_user_ids_in_aggregate_manifest": True,
    }
    if not payload_has_no_user_id_keys(pca_report):
        raise RuntimeError("Aggregate PCA report contains user identifier keys.")
    pca_report_path = output_dir / "pca_report.json"
    if pca_report_path.exists():
        raise FileExistsError(f"Refusing to overwrite: {pca_report_path}")
    write_json(pca_report_path, pca_report)
    pca_report_sha = sha256_file(pca_report_path)

    stability_report = {
        "report_type": "kmeans_clustering_stability_v1",
        "created_at_utc": started_at.isoformat(),
        "config_sha256": {
            "idec_config": config.idec_config_sha256,
            "contract": config.contract_sha256,
            "layer2_config": config.layer2_config_sha256,
        },
        "feature_order_hash": population.feature_order_hash,
        "population": population_payload,
        "pca_report": {
            "path": pca_report_path.name,
            "sha256": pca_report_sha,
            "projection_matrix_sha256_by_seed": {
                seed: entry["projection_matrix_sha256"]
                for seed, entry in pca_entries.items()
            },
        },
        "kmeans_settings": {
            "initialization": config.kmeans_initialization,
            "restart_count_n_init": config.kmeans_n_init,
            "max_iter": config.kmeans_max_iter,
            "tolerance_tol": config.kmeans_tol,
            "algorithm": config.kmeans_algorithm,
            "copy_x": config.kmeans_copy_x,
            "verbose": config.kmeans_verbose,
            "scikit_learn_version": config.expected_sklearn_version,
            "random_state_rule": (
                "SeedSequence([downstream_seed, checkpoint_seed, "
                "candidate_k, subsample_index]).generate_state("
                "1, dtype=uint32)[0]"
            ),
            "all_parameters_explicit": True,
        },
        "stability_settings": {
            "metric": "adjusted_rand_score",
            "number_of_subsamples": config.number_of_subsamples,
            "number_of_pairwise_comparisons": 10,
            "subsample_fraction_of_users": config.subsample_fraction,
            "sampling_protocol": (
                "Sorted eligible Train active users; SeedSequence(["
                "downstream_seed, subsample_index]); draw floor("
                "subsample_fraction * n_users) users without replacement; "
                "include every eligible active window of selected users."
            ),
            "comparison_population": (
                "exact common eligible active windows belonging to users "
                "present in both subsamples"
            ),
            "acceptance_threshold": config.stability_threshold,
            "require_every_pair_at_least_threshold": True,
        },
        "cluster_viability_settings": {
            "applied_to": "every cluster in every fitted subsample",
            "minimum_cluster_size_fraction": config.minimum_cluster_fraction,
            "maximum_cluster_size_fraction": config.maximum_cluster_fraction,
            "empty_clusters_valid": False,
            "very_small_cluster_definition": (
                "non-empty cluster with size < minimum fraction of the "
                "corresponding fitting population"
            ),
        },
        "subsamples": subsample_report(subsamples),
        "candidate_k": list(config.candidate_k),
        "checkpoints": stability_entries,
        "candidate_k_summary": candidate_k_summary,
        "common_k_selection": {
            "rule": (
                "Smallest candidate K satisfying every pairwise ARI >= "
                f"{config.stability_threshold} and every fitted-subsample "
                "cluster viability constraint across all five checkpoints."
            ),
            "candidate_k_order": list(config.candidate_k),
            "acceptable_k_across_all_five_checkpoints": [
                int(candidate_k)
                for candidate_k in config.candidate_k
                if candidate_k_summary[str(candidate_k)][
                    "acceptable_for_common_k"
                ]
            ],
            "selected_k": selected_k,
            "status": selection_status,
            "no_acceptable_k_label": "NO_ACCEPTABLE_K",
            "idec_training_started": False,
        },
        "no_user_ids_in_aggregate_manifest": True,
    }
    if not payload_has_no_user_id_keys(stability_report):
        raise RuntimeError("Aggregate stability report contains user identifier keys.")
    stability_report_path = output_dir / "stability_report.json"
    if stability_report_path.exists():
        raise FileExistsError(f"Refusing to overwrite: {stability_report_path}")
    write_json(stability_report_path, stability_report)
    stability_report_sha = sha256_file(stability_report_path)

    git_after = collect_git_state(config.root)
    if not git_after["clean"]:
        raise RuntimeError(
            "Working tree became dirty during clustering analysis: "
            + "; ".join(git_after["status_porcelain"])
        )
    completed_at = datetime.now(timezone.utc)
    software_versions, hardware = collect_environment()
    artifact_records = [
        *pca_artifacts,
        {
            "path": pca_report_path.name,
            "sha256": pca_report_sha,
            "seed": None,
        },
        {
            "path": stability_report_path.name,
            "sha256": stability_report_sha,
            "seed": None,
        },
    ]
    manifest = {
        "manifest_type": "idec_pca_kmeans_stability_manifest_v1",
        "run_id": run_id,
        "status": "COMPLETED",
        "execution_scope": "train_only_pca_kmeans_stability_analysis",
        "started_at_utc": started_at.isoformat(),
        "completed_at_utc": completed_at.isoformat(),
        "elapsed_seconds": float(time.monotonic() - started_monotonic),
        "git": {
            "before": git_before,
            "after": git_after,
        },
        "config_hashes": {
            "idec_config": {
                "path": config.idec_config_path.relative_to(config.root).as_posix(),
                "sha256": config.idec_config_sha256,
            },
            "contract": {
                "path": config.contract_path.relative_to(config.root).as_posix(),
                "sha256": config.contract_sha256,
            },
            "layer2_config": {
                "path": config.layer2_config_path.relative_to(
                    config.root
                ).as_posix(),
                "sha256": config.layer2_config_sha256,
            },
            "feature_order_hash": population.feature_order_hash,
        },
        "train_artifacts": population.train_artifact_hashes,
        "checkpoints": checkpoint_entries,
        "population": population_payload,
        "pca": {
            "settings": pca_report["settings"],
            "projection_matrix_sha256_by_seed": {
                seed: entry["projection_matrix_sha256"]
                for seed, entry in pca_entries.items()
            },
            "report": {
                "path": pca_report_path.name,
                "sha256": pca_report_sha,
            },
            "artifacts": pca_artifacts,
        },
        "kmeans": {
            "settings": stability_report["kmeans_settings"],
            "candidate_k": list(config.candidate_k),
            "stability_settings": stability_report["stability_settings"],
            "cluster_viability_settings": stability_report[
                "cluster_viability_settings"
            ],
            "subsamples": subsample_report(subsamples),
        },
        "results": {
            "stability_report": {
                "path": stability_report_path.name,
                "sha256": stability_report_sha,
            },
            "candidate_k_summary": candidate_k_summary,
            "selected_k": selected_k,
            "k_selection_status": selection_status,
        },
        "software_versions": software_versions,
        "hardware": hardware,
        "privacy_and_leakage_audit": {
            "labels_accessed": False,
            "answers_directory_accessed": False,
            "validation_split_accessed": False,
            "test_split_accessed": False,
            "user_ids_present_in_aggregate_manifests": False,
            "user_ids_used_only_for_chronological_grouping_and_subsampling": True,
            "idec_training_started": False,
        },
        "artifacts": artifact_records,
    }
    if not payload_has_no_user_id_keys(manifest):
        raise RuntimeError("Aggregate manifest contains user identifier keys.")
    manifest_path = output_dir / "run_manifest.json"
    if manifest_path.exists():
        raise FileExistsError(f"Refusing to overwrite: {manifest_path}")
    write_json(manifest_path, manifest)
    return manifest_path


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point for the approved downstream analysis."""
    parser = argparse.ArgumentParser(
        description=(
            "Run Train-only per-checkpoint PCA and K-means clustering-stability "
            "analysis for all five frozen Layer 2 checkpoints."
        )
    )
    parser.add_argument("--root", default=None)
    parser.add_argument("--idec-config", default=DEFAULT_IDEC_CONFIG_PATH)
    parser.add_argument("--layer2-config", default=DEFAULT_LAYER2_CONFIG_PATH)
    parser.add_argument("--contract", default=None)
    arguments = parser.parse_args(argv)
    manifest_path = run_clustering_analysis(
        root=arguments.root,
        idec_config_path=arguments.idec_config,
        layer2_config_path=arguments.layer2_config,
        contract_path=arguments.contract,
    )
    print(manifest_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
