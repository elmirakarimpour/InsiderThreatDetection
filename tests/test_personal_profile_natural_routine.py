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
    "weekday_off_hours_event_count",
    "weekday_before_work_hours_event_count",
    "weekday_after_work_hours_event_count",
    "weekend_event_count",
    "hour_23_count",
]


def build_train_panel() -> pd.DataFrame:
    dates = pd.date_range("2020-01-06", periods=56, freq="D")
    rows = []

    for user in ("night_routine", "day_routine"):
        for date in dates:
            weekday = date.dayofweek < 5

            if user == "night_routine":
                values = {
                    "weekday_off_hours_event_count": 10 if weekday else 0,
                    "weekday_before_work_hours_event_count": 2 if weekday else 0,
                    "weekday_after_work_hours_event_count": 8 if weekday else 0,
                    "weekend_event_count": 0 if weekday else 6,
                    "hour_23_count": 4,
                }
            else:
                values = {feature: 0 for feature in FEATURES}

            rows.append({
                "user_id": user,
                "date": date,
                "has_observed_events": True,
                **values,
            })

    return pd.DataFrame(rows)


def score_feature(profiles, user, feature, date, value):
    """Score a single feature day through the current daily-scoring API."""

    row = pd.DataFrame([{
        "user_id": user,
        "date": pd.Timestamp(date),
        "has_observed_events": True,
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
        ("weekday_off_hours_event_count", "2020-03-02", 10),
        ("weekday_before_work_hours_event_count", "2020-03-02", 2),
        ("weekday_after_work_hours_event_count", "2020-03-02", 8),
        ("hour_23_count", "2020-03-02", 4),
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
    })

    weekday_occ, weekday_mag = pp.feature_applicability_masks(
        panel,
        "weekday_off_hours_event_count",
        values=np.ones(len(panel), dtype=float),
    )

    weekend_occ, weekend_mag = pp.feature_applicability_masks(
        panel,
        "weekend_event_count",
        values=np.ones(len(panel), dtype=float),
    )

    np.testing.assert_array_equal(
        weekday_occ, [True, False, False]
    )

    np.testing.assert_array_equal(
        weekday_mag, [True, False, False]
    )

    np.testing.assert_array_equal(
        weekend_occ, [False, True, True]
    )

    np.testing.assert_array_equal(
        weekend_mag, [False, True, True]
    )