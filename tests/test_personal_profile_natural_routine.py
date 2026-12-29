"""Synthetic tests: habitual night/weekend work must not look unusual."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from insider_threat_detection.training import personal_profile as pp


FEATURES = [
    "logon_event_count",
    "logon_active_hours_count",
    "logon_weekend_event_count",
    "weekend_event_count",
    "email_event_count",
]


def build_train_panel() -> pd.DataFrame:
    dates = pd.date_range("2020-01-06", periods=56, freq="D")
    rows = []

    for user in ("night_routine", "day_routine"):
        for date in dates:
            weekday = date.dayofweek < 5

            if user == "night_routine":
                values = {
                    "logon_event_count": 10 if weekday else 0,
                    "logon_active_hours_count": 8 if weekday else 0,
                    "logon_weekend_event_count": 0 if weekday else 6,
                    "weekend_event_count": 0 if weekday else 6,
                    "email_event_count": 4 if weekday else 0,
                }
            else:
                values = {feature: 0 for feature in FEATURES}

            rows.append({
                "user_id": user,
                "date": date,
                "has_observed_events": True,
                "has_prior_active_history": True,
                **{
                    f"{source}_source_available": 1
                    for source in pp.SOURCE_ORDER
                },
                **values,
            })

    return pd.DataFrame(rows)


def score_feature(profiles, user, feature, date, value):
    """Score a single feature day through the current daily-scoring API."""

    row = pd.DataFrame([{
        "user_id": user,
        "date": pd.Timestamp(date),
        "has_observed_events": True,
        "has_prior_active_history": True,
        **{
            f"{source}_source_available": 1
            for source in pp.SOURCE_ORDER
        },
        feature: value,
    }])

    feature_profiles = profiles.loc[
        profiles["feature"] == feature
    ].reset_index(drop=True)

    assert (feature_profiles["user_id"] == user).any()

    scored = pp.calculate_daily_scores(
        row,
        feature_profiles,
        [feature],
    )

    occurrence = float(scored.loc[0, "occurrence_raw"])
    magnitude = float(scored.loc[0, "magnitude_raw"])

    assert np.isfinite(occurrence)
    assert np.isfinite(magnitude)

    return occurrence, magnitude


def test_habitual_night_and_weekend_work_is_personalized():
    profiles = pp.build_personal_profiles(
        build_train_panel(),
        FEATURES,
    )

    cases = [
        ("logon_event_count", "2020-03-02", 10),
        ("logon_active_hours_count", "2020-03-02", 8),
        ("email_event_count", "2020-03-02", 4),
        ("logon_weekend_event_count", "2020-03-08", 6),
        ("weekend_event_count", "2020-03-08", 6),
    ]

    for feature, date, value in cases:
        date = pd.Timestamp(date)

        night = score_feature(
            profiles, "night_routine", feature, date, value
        )

        day = score_feature(
            profiles, "day_routine", feature, date, value
        )

        assert night[0] < day[0], (
            f"Occurrence surprise not personalized: {feature}"
        )

        # The habitual value sits at the user's own median, so its robust
        # magnitude deviation is minimal/non-negative while still finite.
        assert night[1] >= 0.0
        assert np.isfinite(day[1])
        atypical = score_feature(
            profiles, "night_routine", feature, date, value * 4 + 10
        )
        assert atypical[1] > night[1], (
            f"Magnitude deviation does not react to atypical value: {feature}"
        )


def test_weekday_and_weekend_applicability_masks():
    panel = pd.DataFrame({
        "date": pd.to_datetime([
            "2020-03-02",
            "2020-03-07",
            "2020-03-08",
        ]),
        "has_observed_events": [True, True, True],
        "has_prior_active_history": [True, True, True],
        **{
            f"{source}_source_available": [1, 1, 1]
            for source in pp.SOURCE_ORDER
        },
    })

    everyday_occ, everyday_mag = pp.feature_applicability_masks(
        panel,
        "logon_event_count",
        values=np.ones(len(panel), dtype=float),
    )

    weekend_occ, weekend_mag = pp.feature_applicability_masks(
        panel,
        "weekend_event_count",
        values=np.ones(len(panel), dtype=float),
    )

    np.testing.assert_array_equal(
        everyday_occ, [True, True, True]
    )

    np.testing.assert_array_equal(
        everyday_mag, [True, True, True]
    )

    np.testing.assert_array_equal(
        weekend_occ, [False, True, True]
    )

    np.testing.assert_array_equal(
        weekend_mag, [False, True, True]
    )


def test_weekend_occurrence_distinguishes_zero_unavailable_and_history():
    panel = pd.DataFrame({
        "user_id": ["u1"] * 5,
        "date": pd.to_datetime([
            "2020-03-07",  # Saturday: explicit inactive zero
            "2020-03-08",  # Sunday: observed positive
            "2020-03-14",  # Saturday: Logon unavailable
            "2020-03-15",  # Sunday: outside observation history
            "2020-03-16",  # Monday: outside weekend stratum
        ]),
        "has_observed_events": [False, True, True, False, True],
        "has_prior_active_history": [True, True, True, False, True],
        "logon_source_available": [1, 1, 0, 1, 1],
        "device_source_available": [1, 1, 1, 1, 1],
        "file_source_available": [1, 1, 1, 1, 1],
        "email_source_available": [1, 1, 1, 1, 1],
        "http_source_available": [1, 1, 1, 1, 1],
        "weekend_event_count": [0.0, 2.0, 0.0, 0.0, 0.0],
        "logon_weekend_event_count": [0.0, 2.0, 0.0, 0.0, 0.0],
        "file_weekend_event_count": [0.0, 2.0, 0.0, 0.0, 0.0],
    })

    aggregate_status = pp.weekend_occurrence_status(
        panel, "weekend_event_count"
    )
    logon_status = pp.weekend_occurrence_status(
        panel, "logon_weekend_event_count"
    )
    file_status = pp.weekend_occurrence_status(
        panel, "file_weekend_event_count"
    )

    np.testing.assert_array_equal(
        aggregate_status,
        [
            "observable_zero",
            "observable_positive",
            "unavailable_source",
            "outside_observation_history",
            "not_weekend",
        ],
    )
    assert logon_status[2] == "unavailable_source"
    # Source-specific behavior is governed by that source's availability.
    assert file_status[2] == "observable_zero"

    occurrence, magnitude = pp.feature_applicability_masks(
        panel,
        "weekend_event_count",
    )
    np.testing.assert_array_equal(
        occurrence, [True, True, False, False, False]
    )
    np.testing.assert_array_equal(
        magnitude, [False, True, False, False, False]
    )

    profiles = pp.build_personal_profiles(
        panel,
        ["weekend_event_count", "logon_weekend_event_count"],
    ).set_index("feature")
    aggregate = profiles.loc["weekend_event_count"]
    assert aggregate["personal_occurrence_days"] == 2
    assert aggregate["personal_occurrence_events"] == 1
    assert aggregate["personal_occurrence_rate"] == 0.5

    # The unavailable Logon row is not a fabricated zero; only the first two
    # eligible weekends contribute to the Logon occurrence domain.
    logon = profiles.loc["logon_weekend_event_count"]
    assert logon["personal_occurrence_days"] == 2
    assert logon["personal_occurrence_events"] == 1
    assert logon["personal_occurrence_rate"] == 0.5

    incomplete = panel.drop(columns=["http_source_available"])
    try:
        pp.feature_applicability_masks(incomplete, "weekend_event_count")
    except ValueError as error:
        assert "source_available" in str(error)
    else:
        raise AssertionError(
            "Missing weekend source-availability metadata must fail loudly."
        )