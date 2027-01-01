"""Focused tests for the Train-only weekday-residualization experiment helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from insider_threat_detection.training import weekday_residualization as weekday


def test_weekday_means_and_residualization_formula_are_verified():
    rng = np.random.default_rng(7)
    weekdays = np.repeat(np.arange(7, dtype=np.int64), 4)
    latents = rng.normal(size=(28, 32))
    means, residual, counts = weekday.compute_weekday_means(
        latents,
        weekdays,
        expected_dimension=32,
    )
    assert counts.tolist() == [4] * 7
    assert means.shape == (7, 32)
    assert residual.shape == latents.shape
    for code in range(7):
        mask = weekdays == code
        assert np.allclose(means[code], latents[mask].mean(axis=0), atol=1e-12)
        assert np.allclose(residual[mask], latents[mask] - means[code], atol=1e-12)
        assert np.allclose(residual[mask].mean(axis=0), 0.0, atol=1e-12)
    verification = weekday.verify_weekday_means_and_residualization(
        latents,
        weekdays,
        means,
        residual,
        counts,
    )
    assert verification["weekday_mean_formula_verified"] is True
    assert verification["residual_formula_verified"] is True
    assert verification["weekday_order_verified"] is True
    assert verification["weekday_count_sum_matches_population"] is True


def test_detailed_weekday_table_normalization_and_ordering():
    labels = np.array([0, 0, 1, 1, 1, 0, 1, 0, 0, 1], dtype=np.int64)
    weekdays = np.array([0, 0, 0, 1, 2, 3, 4, 5, 6, 6], dtype=np.int64)
    table = weekday.detailed_weekday_table(
        labels,
        weekdays,
        k=2,
        cramers_v_threshold=0.3,
    )
    assert table["weekday_codes"] == [0, 1, 2, 3, 4, 5, 6]
    assert table["weekday_names"] == [
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday",
    ]
    assert table["contingency_table_counts"] == [
        [2, 0, 0, 1, 0, 1, 1],
        [1, 1, 1, 0, 1, 0, 1],
    ]
    assert table["row_totals_cluster_sizes"] == [5, 5]
    assert table["column_totals_weekday_sizes"] == [3, 1, 1, 1, 1, 1, 2]
    for row in table["row_percentages_within_cluster"]:
        assert sum(value for value in row if value is not None) == pytest.approx(100.0)
    for row in table["column_percentages_within_weekday"]:
        for value in row:
            assert value is not None and value >= 0.0
    for day_index in range(7):
        column_sum = sum(
            table["column_percentages_within_weekday"][cluster][day_index]
            for cluster in range(2)
        )
        assert column_sum == pytest.approx(100.0)
    assert table["population_size"] == 10


def test_detailed_weekday_table_threshold_is_strict_less_than():
    labels = np.array([0, 0, 1, 1], dtype=np.int64)
    weekdays = np.array([0, 0, 0, 0], dtype=np.int64)
    independent_v = weekday.compute_cramers_v_diagnostics(
        labels,
        weekdays,
        k=2,
        weekday_count=7,
    )["cramers_v"]
    table_exact = weekday.detailed_weekday_table(
        labels,
        weekdays,
        k=2,
        cramers_v_threshold=float(independent_v),
    )
    assert table_exact["cramers_v"] == pytest.approx(0.0)
    assert table_exact["weekday_association_criterion_pass"] is False
    table_positive_threshold = weekday.detailed_weekday_table(
        labels,
        weekdays,
        k=2,
        cramers_v_threshold=0.001,
    )
    assert table_positive_threshold["weekday_association_criterion_pass"] is True

    labels_day_dependent = np.array([0, 0, 1, 1], dtype=np.int64)
    weekdays_day_dependent = np.array([0, 0, 1, 1], dtype=np.int64)
    v = weekday.detailed_weekday_table(
        labels_day_dependent,
        weekdays_day_dependent,
        k=2,
    )["cramers_v"]
    exact_threshold = weekday.detailed_weekday_table(
        labels_day_dependent,
        weekdays_day_dependent,
        k=2,
        cramers_v_threshold=float(v),
    )
    assert exact_threshold["weekday_association_criterion_pass"] is False


def test_dominant_share_audit_recomputes_raw_assignments_without_identifiers():
    users = np.array(
        ["user-a", "user-a", "user-a", "user-a", "user-b", "user-b", "user-b"],
        dtype=str,
    )
    labels = np.array([0, 0, 1, 2, 1, 1, 1], dtype=np.int64)
    shares = np.array([0.5, 1.0], dtype=np.float64)
    reported = {
        "mean": float(shares.mean()),
        "minimum": float(shares.min()),
        "maximum": float(shares.max()),
        "q05": float(np.percentile(shares, 5, method="linear")),
        "q1": float(np.percentile(shares, 25, method="linear")),
        "median": float(np.percentile(shares, 50, method="linear")),
        "q3": float(np.percentile(shares, 75, method="linear")),
        "q95": float(np.percentile(shares, 95, method="linear")),
    }
    labels_by_seed = {seed: labels for seed in (42, 43, 44, 45, 46)}
    reported_by_seed = {seed: reported for seed in labels_by_seed}
    audit = weekday.audit_dominant_share_from_raw_assignments(
        labels_by_seed,
        users,
        reported_by_seed=reported_by_seed,
        k=3,
    )
    assert audit["per_checkpoint"]["42"]["recomputed_median_numpy"] == pytest.approx(0.75)
    assert audit["per_checkpoint"]["42"]["reported_vs_recomputed"]["median"][
        "matches_within_1e-12"
    ]
    assert audit["all_five_recomputed_medians_equal"] is True
    assert audit["equality_is_genuine_recomputed_from_raw_assignments"] is True
    assert "user-a" not in str(audit)
    assert "user-b" not in str(audit)


def test_experiment_configuration_matches_registered_protocol():
    root, document, digest, config = weekday.load_experiment_configuration()
    assert root.resolve() == Path(__file__).resolve().parents[1]
    assert len(digest) == 64
    assert tuple(document["kmeans"]["candidate_k"]) == (5, 8, 10, 15)
    assert tuple(document["pre_registered_criteria"]["preserve_candidate_k"]) == (
        5,
        8,
        10,
        15,
    )
    assert document["stability"]["acceptance_threshold"] == config.stability_threshold
    assert document["restrictions"]["train_only"] is True
    assert document["restrictions"]["labels_or_answers_allowed"] is False
