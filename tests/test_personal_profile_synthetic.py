from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

# ============================================================
# PROJECT IMPORT
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from insider_threat_detection.data.feature_engineering import FEATURE_COLUMNS
from insider_threat_detection.training import personal_profile as pp


# ============================================================
# SYNTHETIC TEST CONFIGURATION
# ============================================================

USERS = ["NIGHT_USER", "DAY_USER", "COLD_DEVICE_USER"]

FEATURES = [
    "logon_event_count",
    "weekend_event_count",
    "hour_bin_08_11_share",
    "hour_bin_20_23_share",
    "first_event_hour_sin",
    "logon_weekend_event_count",
    "device_event_count",
    "device_unique_pc_count",
    "file_event_count",
    "file_open_count",
    "http_event_count",
    "http_unique_host_count",
    "http_top_host_share",
    "email_event_count",
    "email_send_count",
]

DEVICE_FEATURES = [
    "device_event_count",
    "device_unique_pc_count",
]

COUNT_FEATURE = "logon_event_count"
WEEKEND_FEATURE = "weekend_event_count"
NIGHT_FEATURE = "hour_bin_20_23_share"
RATIO_FEATURE = "http_top_host_share"
CHILD_DEVICE_FEATURE = "device_unique_pc_count"

PROFILE_REQUIRED_COLUMNS = {
    "user_id",
    "feature",
    "personal_occurrence_days",
    "personal_occurrence_events",
    "personal_occurrence_rate",
    "personal_magnitude_days",
    "personal_median",
    "population_occurrence_days",
    "population_magnitude_days",
    "effective_occurrence_probability",
    "occurrence_source",
    "magnitude_source",
    "profile_source",
    "profile_confidence",
}


# ============================================================
# API VALIDATION
# ============================================================

def validate_api():
    required_functions = [
        "feature_applicability_masks",
        "build_personal_profiles",
        "calculate_daily_scores",
        "calculate_magnitude_deviation",
        "calibrate_daily_scores",
    ]

    missing = [
        name for name in required_functions
        if not hasattr(pp, name)
    ]

    if missing:
        raise RuntimeError(
            "The current Personal Profile module does not expose "
            f"the required testing API: {missing}"
        )


# ============================================================
# SYNTHETIC DATA GENERATION
# ============================================================

def create_synthetic_train() -> pd.DataFrame:

    dates = pd.date_range(
        start="2010-01-04",
        periods=84,
        freq="D",
    )

    rows = []

    for user_id in USERS:

        for i, date in enumerate(dates):

            observed = (i % 19 != 0)
            weekday = date.dayofweek < 5
            weekend = not weekday

            row = {
                "user_id": user_id,
                "date": date,
                "has_observed_events": observed,
                "has_prior_active_history": True,
                **{
                    f"{source}_source_available": 1
                    for source in pp.SOURCE_ORDER
                },
            }

            for feature in FEATURES:
                row[feature] = 0.0

            row["http_top_host_share"] = -1.0
            row["first_event_hour_sin"] = 0.0

            if observed:

                # --------------------------------------------
                # USER A: NIGHTTIME / WEEKEND ROUTINE
                # --------------------------------------------

                if user_id == "NIGHT_USER":

                    row["weekend_event_count"] = (
                        2.0 if weekend else 0.0
                    )

                    row["hour_bin_20_23_share"] = 0.20
                    row["hour_bin_08_11_share"] = 0.00
                    row["first_event_hour_sin"] = np.sin(
                        2.0 * np.pi * 21.0 / 24.0
                    )

                    row["logon_event_count"] = (
                        1.0 if i % 3 != 0 else 0.0
                    )

                    row["logon_weekend_event_count"] = (
                        1.0
                        if weekend and row["logon_event_count"] > 0
                        else 0.0
                    )

                    row["device_event_count"] = (
                        1.0 if i % 2 == 0 else 0.0
                    )

                    row["device_unique_pc_count"] = (
                        1.0 if row["device_event_count"] > 0 else 0.0
                    )

                    row["file_event_count"] = (
                        1.0 if i % 3 == 0 else 0.0
                    )

                    row["file_open_count"] = (
                        1.0 if row["file_event_count"] > 0 else 0.0
                    )

                    row["http_event_count"] = (
                        2.0 if i % 3 != 0 else 0.0
                    )

                    row["http_unique_host_count"] = (
                        1.0 if row["http_event_count"] > 0 else 0.0
                    )

                    row["http_top_host_share"] = (
                        0.25 if row["http_event_count"] > 0 else -1.0
                    )

                    row["email_event_count"] = (
                        1.0 if i % 2 == 0 else 0.0
                    )

                    row["email_send_count"] = (
                        1.0 if row["email_event_count"] > 0 else 0.0
                    )

                # --------------------------------------------
                # USER B: DAYTIME / LIMITED WEEKEND ROUTINE
                # --------------------------------------------

                elif user_id == "DAY_USER":

                    row["weekend_event_count"] = (
                        1.0 if weekend and i % 4 == 0 else 0.0
                    )

                    row["hour_bin_20_23_share"] = 0.80
                    row["hour_bin_08_11_share"] = 0.40
                    row["first_event_hour_sin"] = np.sin(
                        2.0 * np.pi * 9.0 / 24.0
                    )

                    row["logon_event_count"] = (
                        1.0 if i % 3 == 0 else 0.0
                    )

                    row["logon_weekend_event_count"] = (
                        1.0
                        if weekend
                        and row["logon_event_count"] > 0
                        and i % 2 == 0
                        else 0.0
                    )

                    row["device_event_count"] = (
                        1.0 if i % 10 == 0 else 0.0
                    )

                    row["device_unique_pc_count"] = (
                        3.0 if row["device_event_count"] > 0 else 0.0
                    )

                    row["file_event_count"] = (
                        1.0 if i % 5 == 0 else 0.0
                    )

                    row["file_open_count"] = (
                        1.0 if row["file_event_count"] > 0 else 0.0
                    )

                    row["http_event_count"] = (
                        1.0 if i % 4 == 0 else 0.0
                    )

                    row["http_unique_host_count"] = (
                        1.0 if row["http_event_count"] > 0 else 0.0
                    )

                    row["http_top_host_share"] = (
                        0.80 if row["http_event_count"] > 0 else -1.0
                    )

                    row["email_event_count"] = (
                        1.0 if i % 5 == 0 else 0.0
                    )

                    row["email_send_count"] = (
                        1.0 if row["email_event_count"] > 0 else 0.0
                    )

                # --------------------------------------------
                # USER C: DEVICE COLD START
                # --------------------------------------------

                else:

                    row["weekend_event_count"] = (
                        1.0 if weekend and i % 3 == 0 else 0.0
                    )

                    row["hour_bin_20_23_share"] = 0.50
                    row["hour_bin_08_11_share"] = 0.32
                    row["first_event_hour_sin"] = np.sin(
                        2.0 * np.pi * 11.0 / 24.0
                    )

                    row["logon_event_count"] = (
                        1.0 if i % 4 == 0 else 0.0
                    )

                    row["logon_weekend_event_count"] = 0.0

                    # No Device history in Train.
                    row["device_event_count"] = 0.0
                    row["device_unique_pc_count"] = 0.0

                    row["file_event_count"] = (
                        1.0 if i % 6 == 0 else 0.0
                    )

                    row["file_open_count"] = (
                        1.0 if row["file_event_count"] > 0 else 0.0
                    )

                    row["http_event_count"] = (
                        1.0 if i % 3 == 0 else 0.0
                    )

                    row["http_unique_host_count"] = (
                        1.0 if row["http_event_count"] > 0 else 0.0
                    )

                    row["http_top_host_share"] = (
                        0.50 if row["http_event_count"] > 0 else -1.0
                    )

                    row["email_event_count"] = (
                        1.0 if i % 4 == 0 else 0.0
                    )

                    row["email_send_count"] = (
                        1.0 if row["email_event_count"] > 0 else 0.0
                    )

            rows.append(row)

    return (
        pd.DataFrame(rows)
        .sort_values(["user_id", "date"])
        .reset_index(drop=True)
    )


def get_profile(
    profiles: pd.DataFrame,
    user_id: str,
    feature: str,
) -> pd.Series:

    result = profiles.loc[
        (profiles["user_id"].astype(str) == user_id)
        & (profiles["feature"].astype(str) == feature)
    ]

    if len(result) != 1:
        raise AssertionError(
            f"Expected one profile row for {user_id}/{feature}, "
            f"found {len(result)}."
        )

    return result.iloc[0]


# ============================================================
# TEST SUITE
# ============================================================

class TestPersonalProfileSynthetic(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        validate_api()

        cls.train = create_synthetic_train()

        cls.profiles = pp.build_personal_profiles(
            cls.train,
            FEATURES,
        )

        missing = PROFILE_REQUIRED_COLUMNS - set(cls.profiles.columns)

        if missing:
            raise RuntimeError(
                "The generated profiles are missing required fields: "
                f"{sorted(missing)}"
            )

    # --------------------------------------------------------
    # TEST 1: PROFILE COVERAGE
    # --------------------------------------------------------

    def test_01_every_user_has_behavioral_profiles(self):

        expected = len(USERS) * len(FEATURES)

        self.assertEqual(len(self.profiles), expected)

        self.assertEqual(
            self.profiles["user_id"].nunique(),
            len(USERS),
        )

        self.assertFalse(
            self.profiles.duplicated(["user_id", "feature"]).any()
        )

    # --------------------------------------------------------
    # TEST 2: PERSONAL WEEKDAY HABITS
    # --------------------------------------------------------

    def test_02_weekday_habits_are_user_specific(self):

        night = get_profile(
            self.profiles,
            "NIGHT_USER",
            COUNT_FEATURE,
        )

        day = get_profile(
            self.profiles,
            "DAY_USER",
            COUNT_FEATURE,
        )

        self.assertGreater(
            float(night["personal_occurrence_rate"]),
            float(day["personal_occurrence_rate"]),
        )

    # --------------------------------------------------------
    # TEST 3: PERSONAL WEEKEND HABITS
    # --------------------------------------------------------

    def test_03_weekend_habits_are_user_specific(self):

        night = get_profile(
            self.profiles,
            "NIGHT_USER",
            WEEKEND_FEATURE,
        )

        day = get_profile(
            self.profiles,
            "DAY_USER",
            WEEKEND_FEATURE,
        )

        self.assertGreater(
            float(night["personal_occurrence_rate"]),
            float(day["personal_occurrence_rate"]),
        )

    # --------------------------------------------------------
    # TEST 4: PERSONAL MAGNITUDE DISTRIBUTIONS
    # --------------------------------------------------------

    def test_04_magnitude_distributions_are_personal(self):

        night = get_profile(
            self.profiles,
            "NIGHT_USER",
            NIGHT_FEATURE,
        )

        day = get_profile(
            self.profiles,
            "DAY_USER",
            NIGHT_FEATURE,
        )

        self.assertGreater(
            float(night["personal_magnitude_days"]),
            0,
        )

        self.assertGreater(
            float(day["personal_magnitude_days"]),
            0,
        )

        self.assertNotAlmostEqual(
            float(night["personal_median"]),
            float(day["personal_median"]),
        )

        self.assertLess(
            float(night["personal_median"]),
            float(day["personal_median"]),
        )

    # --------------------------------------------------------
    # TEST 5: FIRST EVENT HOUR CYCLIC ENCODING
    # --------------------------------------------------------

    def test_05_first_event_hour_is_user_specific(self):

        night = get_profile(
            self.profiles,
            "NIGHT_USER",
            "first_event_hour_sin",
        )

        day = get_profile(
            self.profiles,
            "DAY_USER",
            "first_event_hour_sin",
        )

        self.assertAlmostEqual(
            float(night["personal_median"]),
            float(np.sin(2.0 * np.pi * 21.0 / 24.0)),
            places=12,
        )

        self.assertAlmostEqual(
            float(day["personal_median"]),
            float(np.sin(2.0 * np.pi * 9.0 / 24.0)),
            places=12,
        )

    # --------------------------------------------------------
    # TEST 6: OCCURRENCE SCORING USES PERSONAL HISTORY
    # --------------------------------------------------------

    def test_06_same_activity_has_user_specific_surprise(self):

        feature = COUNT_FEATURE

        profiles = pp.build_personal_profiles(
            self.train,
            [feature],
        )

        scoring_panel = pd.DataFrame({
            "user_id": ["NIGHT_USER", "DAY_USER"],
            "date": [
                pd.Timestamp("2010-05-03"),
                pd.Timestamp("2010-05-03"),
            ],
            "has_observed_events": [True, True],
            feature: [1.0, 1.0],
        })

        scores = pp.calculate_daily_scores(
            scoring_panel,
            profiles,
            [feature],
        )

        column = "occurrence_logon"

        self.assertIn(column, scores.columns)

        night_score = float(
            scores.loc[
                scores["user_id"] == "NIGHT_USER",
                column,
            ].iloc[0]
        )

        day_score = float(
            scores.loc[
                scores["user_id"] == "DAY_USER",
                column,
            ].iloc[0]
        )

        self.assertTrue(np.isfinite(night_score))
        self.assertTrue(np.isfinite(day_score))

        # The same activity should be less surprising for the user
        # who regularly exhibits that behavior.
        self.assertLess(night_score, day_score)

    # --------------------------------------------------------
    # TEST 7: UNOBSERVED DAYS
    # --------------------------------------------------------

    def test_07_unobserved_days_are_excluded_from_occurrence_domain(self):

        occurrence_mask, magnitude_mask = (
            pp.feature_applicability_masks(
                self.train,
                COUNT_FEATURE,
            )
        )

        observed = (
            self.train["has_observed_events"]
            .to_numpy(dtype=bool)
        )

        values = self.train[
            COUNT_FEATURE
        ].to_numpy(dtype=np.float64)

        # Occurrence eligibility requires an observed user-day; genuine
        # observed active-day zeros remain eligible.
        expected_occurrence = observed

        np.testing.assert_array_equal(
            occurrence_mask,
            expected_occurrence,
        )

        # Magnitude is evaluated only for positive observed activity.
        expected_magnitude = (
            observed
            & np.isfinite(values)
            & (values > 0)
        )

        np.testing.assert_array_equal(
            magnitude_mask,
            expected_magnitude,
        )

        # Unobserved days are never occurrence observations and are not
        # positive magnitude samples.
        self.assertFalse(
            (occurrence_mask & ~observed).any()
        )

        self.assertFalse(
            (magnitude_mask & ~observed).any()
        )
    # --------------------------------------------------------
    # TEST 8: DEVICE CHILD FEATURES
    # --------------------------------------------------------

    def test_08_device_child_uses_parent_activity_domain(self):

        occurrence_mask, magnitude_mask = (
            pp.feature_applicability_masks(
                self.train,
                CHILD_DEVICE_FEATURE,
            )
        )

        observed = self.train[
            "has_observed_events"
        ].to_numpy(dtype=bool)

        parent_active = (
            self.train["device_event_count"].to_numpy(dtype=float) > 0
        )

        child_positive = (
            self.train[CHILD_DEVICE_FEATURE].to_numpy(dtype=float) > 0
        )

        expected_occurrence = observed & parent_active
        expected_magnitude = (
            observed & parent_active & child_positive
        )

        np.testing.assert_array_equal(
            occurrence_mask,
            expected_occurrence,
        )

        np.testing.assert_array_equal(
            magnitude_mask,
            expected_magnitude,
        )

    # --------------------------------------------------------
    # TEST 9: RATIO SENTINEL
    # --------------------------------------------------------

    def test_09_undefined_ratios_are_excluded(self):

        occurrence_mask, magnitude_mask = (
            pp.feature_applicability_masks(
                self.train,
                RATIO_FEATURE,
            )
        )

        observed = self.train[
            "has_observed_events"
        ].to_numpy(dtype=bool)

        denominator_positive = (
            self.train["http_unique_host_count"].to_numpy(dtype=float) > 0
        )

        ratios = self.train[
            RATIO_FEATURE
        ].to_numpy(dtype=float)

        expected_magnitude = (
            observed
            & denominator_positive
            & np.isfinite(ratios)
            & (ratios != pp.RATIO_SENTINEL)
        )

        self.assertFalse(occurrence_mask.any())

        np.testing.assert_array_equal(
            magnitude_mask,
            expected_magnitude,
        )

        self.assertFalse(
            magnitude_mask[ratios == pp.RATIO_SENTINEL].any()
        )

    # --------------------------------------------------------
    # TEST 10: DEVICE COLD-START REFERENCE
    # --------------------------------------------------------

    def test_10_device_cold_start_uses_population_reference(self):

        row = get_profile(
            self.profiles,
            "COLD_DEVICE_USER",
            CHILD_DEVICE_FEATURE,
        )

        self.assertEqual(
            str(row["occurrence_source"]),
            "population_fallback",
        )

        self.assertEqual(
            str(row["magnitude_source"]),
            "population_fallback",
        )

        self.assertGreater(
            float(row["population_occurrence_days"]),
            0,
        )

        self.assertGreater(
            float(row["population_magnitude_days"]),
            0,
        )

        self.assertEqual(
            int(self.train.loc[
                self.train["user_id"] == "COLD_DEVICE_USER",
                "device_event_count",
            ].sum()),
            0,
        )

    # --------------------------------------------------------
    # TEST 11: NEW DEVICE ACTIVITY CAN BE SCORED
    # --------------------------------------------------------

    def test_11_new_device_activity_gets_valid_scores(self):

        cold_row = self.train.loc[
            (self.train["user_id"] == "COLD_DEVICE_USER")
            & self.train["has_observed_events"]
        ].head(1).copy()

        self.assertEqual(len(cold_row), 1)

        cold_row["device_event_count"] = 1.0
        cold_row["device_unique_pc_count"] = 1.0

        device_profiles = self.profiles.loc[
            self.profiles["feature"].isin(DEVICE_FEATURES)
        ].copy()

        raw_scores = pp.calculate_daily_scores(
            cold_row[
                [
                    "user_id",
                    "date",
                    "has_observed_events",
                    *DEVICE_FEATURES,
                ]
            ],
            device_profiles,
            DEVICE_FEATURES,
        )

        for column in (
            "occurrence_device",
            "magnitude_device",
        ):
            self.assertIn(column, raw_scores.columns)

            self.assertTrue(
                np.isfinite(
                    pd.to_numeric(
                        raw_scores[column],
                        errors="coerce",
                    ).iloc[0]
                ),
                msg=f"{column} is unavailable for a new Device activity.",
            )

        references = pp.build_train_group_percentile_references(
            self.train,
            DEVICE_FEATURES,
        )
        validation_scores, _ = pp.calibrate_daily_scores(
            raw_scores,
            raw_scores.copy(),
            references=references,
            features=DEVICE_FEATURES,
        )

        self.assertTrue(
            np.isfinite(
                float(validation_scores["personal_daily_score"].iloc[0])
            )
        )

    # --------------------------------------------------------
    # TEST 12: SCORING MUST NOT MUTATE PROFILES
    # --------------------------------------------------------

    def test_12_scoring_does_not_modify_train_profiles(self):

        before = self.profiles.copy(deep=True)

        sample = self.train.loc[
            self.train["has_observed_events"]
        ].head(30).copy()

        pp.calculate_daily_scores(
            sample,
            self.profiles,
            FEATURES,
        )

        pd.testing.assert_frame_equal(
            before,
            self.profiles,
            check_exact=True,
        )

    # --------------------------------------------------------
    # TEST 13: NO FABRICATED POPULATION REFERENCE
    # --------------------------------------------------------

    def test_13_missing_population_support_must_not_create_probability(self):

        no_device = self.train.copy()

        no_device["device_event_count"] = 0.0
        no_device["device_unique_pc_count"] = 0.0

        profiles = pp.build_personal_profiles(
            no_device,
            DEVICE_FEATURES,
        )

        row = get_profile(
            profiles,
            "COLD_DEVICE_USER",
            CHILD_DEVICE_FEATURE,
        )

        self.assertEqual(
            int(row["population_occurrence_days"]),
            0,
        )

        self.assertEqual(
            int(row["population_magnitude_days"]),
            0,
        )

        probability = pd.to_numeric(
            pd.Series([row["effective_occurrence_probability"]]),
            errors="coerce",
        ).iloc[0]

        self.assertTrue(
            pd.isna(probability),
            msg=(
                "A fabricated occurrence probability was created "
                "without personal or population evidence. "
                f"Observed probability: {probability}"
            ),
        )

    # --------------------------------------------------------
    # TEST 14: ALL FIVE SOURCE GROUPS CONTRIBUTE TO SCORING
    # --------------------------------------------------------

    def test_14_all_five_sources_have_scoring_evidence(self):

        sample = self.train.loc[
            (self.train["user_id"] == "NIGHT_USER")
            & self.train["has_observed_events"]
        ].copy()

        scores = pp.calculate_daily_scores(
            sample,
            self.profiles,
            FEATURES,
        )

        for group in ("logon", "device", "file", "http", "email"):

            occurrence_column = f"occurrence_{group}"
            magnitude_column = f"magnitude_{group}"

            self.assertIn(
                occurrence_column,
                scores.columns,
            )

            self.assertIn(
                magnitude_column,
                scores.columns,
            )

            evidence = (
                scores[occurrence_column].notna()
                | scores[magnitude_column].notna()
            )

            self.assertTrue(
                evidence.any(),
                msg=f"No scoring evidence was produced for {group}.",
            )


# ============================================================
# FEATURE-DOMAIN REGRESSION TESTS
# ============================================================

class TestPersonalProfileFeatureDomains(unittest.TestCase):

    CYCLIC_FEATURES = (
        "first_event_hour_sin",
        "first_event_hour_cos",
        "last_event_hour_sin",
        "last_event_hour_cos",
        "event_hour_sin_mean",
        "event_hour_cos_mean",
        "logon_first_hour_sin",
        "logon_first_hour_cos",
        "logon_last_hour_sin",
        "logon_last_hour_cos",
        "device_first_hour_sin",
        "device_first_hour_cos",
        "device_last_hour_sin",
        "device_last_hour_cos",
        "file_first_hour_sin",
        "file_first_hour_cos",
        "file_last_hour_sin",
        "file_last_hour_cos",
        "email_first_hour_sin",
        "email_first_hour_cos",
        "email_last_hour_sin",
        "email_last_hour_cos",
        "http_first_hour_sin",
        "http_first_hour_cos",
        "http_last_hour_sin",
        "http_last_hour_cos",
    )

    @staticmethod
    def _cyclic_quantiles():
        return (-0.5, -0.25, 0.0, 0.25, 0.5)

    def test_cyclic_features_accept_negative_and_positive_values(self):
        values = np.array([-0.75, -0.25, 0.0, 0.25, 0.75], dtype=float)
        q05, q25, median, q75, q95 = self._cyclic_quantiles()

        for feature in self.CYCLIC_FEATURES:
            self.assertTrue(pp.is_cyclic_feature(feature), feature)
            self.assertEqual(pp.feature_domain(feature), "cyclic", feature)

            scores = pp.calculate_magnitude_deviation(
                values,
                np.full(len(values), q05),
                np.full(len(values), q25),
                np.full(len(values), median),
                np.full(len(values), q75),
                np.full(len(values), q95),
                feature,
            )

            self.assertTrue(np.isfinite(scores).all(), feature)
            self.assertTrue((scores >= 0.0).all(), feature)
            self.assertTrue(
                (scores <= pp.MAGNITUDE_SCORE_CAP).all(),
                feature,
            )
            self.assertGreater(scores[0], scores[1], feature)
            self.assertAlmostEqual(scores[0], scores[4], places=12)
            self.assertEqual(scores[2], 0.0, feature)

    def test_cyclic_profiles_and_validation_scoring_accept_both_signs(self):
        values = np.array([-0.75, -0.25, 0.0, 0.25, 0.75], dtype=float)
        panel = pd.DataFrame({
            "user_id": ["u1"] * len(values),
            "date": pd.date_range("2024-01-01", periods=len(values)),
            "has_observed_events": [True] * len(values),
        })
        for feature in self.CYCLIC_FEATURES:
            panel[feature] = values

        features = list(self.CYCLIC_FEATURES)
        profiles = pp.build_personal_profiles(panel, features)
        self.assertTrue(
            (profiles["feature_kind"] == "cyclic").all()
        )
        self.assertTrue(
            (profiles["personal_magnitude_days"] == len(values)).all()
        )

        scored = pp.calculate_daily_scores(panel, profiles, features)
        self.assertTrue(np.isfinite(scored["magnitude_raw"]).all())
        for feature in features:
            scores = scored[f"feature_magnitude__{feature}"].to_numpy(
                dtype=float
            )
            self.assertTrue(np.isfinite(scores).all(), feature)

    def test_cyclic_degenerate_profile_scale_remains_finite(self):
        values = np.array([-0.5, 0.0, 0.5], dtype=float)
        quantiles = np.zeros(len(values), dtype=float)
        for feature in (
            "first_event_hour_sin",
            "first_event_hour_cos",
            "event_hour_sin_mean",
            "event_hour_cos_mean",
        ):
            scores = pp.calculate_magnitude_deviation(
                values,
                quantiles,
                quantiles,
                quantiles,
                quantiles,
                quantiles,
                feature,
            )
            self.assertTrue(np.isfinite(scores).all(), feature)
            self.assertTrue((scores >= 0.0).all(), feature)
            self.assertTrue(
                (scores <= pp.MAGNITUDE_SCORE_CAP).all(),
                feature,
            )

    def test_signed_features_use_original_domain(self):
        features = [
            "logon_event_count_deviation",
            "device_event_count_deviation",
            "file_event_count_deviation",
            "email_event_count_deviation",
            "http_event_count_deviation",
            "total_event_count_deviation",
        ]
        values = np.array([-4.0, -1.0, 0.0, 1.0, 4.0], dtype=float)
        panel = pd.DataFrame({
            "user_id": ["u1"] * len(values),
            "date": pd.date_range("2024-01-01", periods=len(values)),
            "has_observed_events": [True] * len(values),
        })
        for feature in features:
            panel[feature] = values
            self.assertTrue(pp.is_signed_feature(feature), feature)
            self.assertEqual(pp.feature_domain(feature), "signed", feature)

        profiles = pp.build_personal_profiles(panel, features)
        self.assertTrue((profiles["feature_kind"] == "signed").all())
        scored = pp.calculate_daily_scores(panel, profiles, features)
        self.assertTrue(np.isfinite(scored["magnitude_raw"]).all())
        for feature in features:
            scores = scored[f"feature_magnitude__{feature}"].to_numpy(
                dtype=float
            )
            self.assertTrue(np.isfinite(scores).all(), feature)
            self.assertEqual(scores[2], 0.0, feature)
            self.assertAlmostEqual(scores[0], scores[4], places=12)

    def test_non_negative_count_features_keep_log_and_discrete_step(self):
        values = np.array([1.0, 2.0, 4.0], dtype=float)
        quantiles = np.ones(len(values), dtype=float)
        scores = pp.calculate_magnitude_deviation(
            values,
            quantiles,
            quantiles,
            quantiles,
            quantiles,
            quantiles,
            "logon_event_count",
        )

        one_step = np.log1p(2.0) - np.log1p(1.0)
        expected = np.array([
            0.0,
            1.0,
            (np.log1p(4.0) - np.log1p(1.0)) / one_step,
        ])
        np.testing.assert_allclose(scores, expected, rtol=0, atol=1e-12)

    def test_non_negative_continuous_and_ratio_domains(self):
        self.assertEqual(
            pp.feature_domain("source_activity_entropy"),
            "continuous",
        )
        self.assertTrue(pp.is_ratio_feature("hour_bin_08_11_share"))
        self.assertTrue(pp.is_ratio_feature("http_top_host_share"))

    def test_negative_values_in_non_negative_features_are_rejected(self):
        negative = np.array([-1.0], dtype=float)
        zero = np.zeros(1, dtype=float)
        for feature in (
            "logon_event_count",
            "event_hour_concentration",
            "hour_bin_08_11_share",
        ):
            with self.assertRaisesRegex(
                ValueError,
                "Negative value in non-negative feature",
            ):
                pp.calculate_magnitude_deviation(
                    negative,
                    zero,
                    zero,
                    zero,
                    zero,
                    zero,
                    feature,
                )

        panel = pd.DataFrame({
            "user_id": ["u1"],
            "date": pd.to_datetime(["2024-01-01"]),
            "has_observed_events": [True],
            "logon_event_count": [-1.0],
        })
        with self.assertRaisesRegex(
            ValueError,
            "Negative value in non-negative feature logon_event_count",
        ):
            pp.build_personal_profiles(panel, ["logon_event_count"])

    def test_valid_magnitude_scores_are_finite_and_bounded(self):
        values = np.array([-0.8, -0.2, 0.0, 0.2, 0.8], dtype=float)
        for feature in (
            "first_event_hour_sin",
            "first_event_hour_cos",
            "event_hour_sin_mean",
            "event_hour_cos_mean",
            "logon_event_count_deviation",
            "logon_event_count",
            "event_hour_concentration",
        ):
            nonnegative = feature in {
                "logon_event_count",
                "event_hour_concentration",
            }
            test_values = np.abs(values) if nonnegative else values
            quantiles = np.quantile(
                test_values,
                [0.05, 0.25, 0.50, 0.75, 0.95],
            )
            scores = pp.calculate_magnitude_deviation(
                test_values,
                *[np.full(len(test_values), q) for q in quantiles],
                feature,
            )
            self.assertTrue(np.isfinite(scores).all(), feature)
            self.assertTrue((scores >= 0.0).all(), feature)
            self.assertTrue(
                (scores <= pp.MAGNITUDE_SCORE_CAP).all(),
                feature,
            )

    def test_canonical_schema_and_registries_align_with_layer1(self):
        pp.validate_registry_consistency()

        contract = yaml.safe_load(
            (PROJECT_ROOT / "configs" / "experiment_contract.yaml").read_text(
                encoding="utf-8"
            )
        )
        layer2 = contract["layer2"]["input"]
        manifest = list(
            contract["layer1_representation"]["retained_feature_columns"]
        )
        groups = layer2["feature_groups"]
        context = layer2["context_features"]
        self.assertEqual(len(manifest), 115)
        self.assertEqual(len(set(manifest)), 115)
        self.assertEqual(tuple(manifest), pp.CANONICAL_RETAINED_FEATURES)
        self.assertEqual(
            manifest, [f for f in FEATURE_COLUMNS if f != "file_other_count"]
        )
        self.assertEqual(layer2["input_feature_count"], 115)
        self.assertEqual(layer2["behavioral_feature_count"], 112)
        self.assertEqual(layer2["context_feature_count"], 3)
        self.assertEqual(len(context), 3)
        self.assertEqual(len(groups), 7)
        self.assertEqual(
            set(groups),
            {
                "general",
                "hourly_pattern",
                "logon",
                "device",
                "file",
                "email",
                "http",
            },
        )
        group_features = []
        for group_name, group in groups.items():
            features = group["features"]
            self.assertEqual(group["expected_count"], len(features))
            self.assertEqual(len(features), len(set(features)))
            self.assertEqual(
                [f for f in manifest if f in set(features)], features
            )
            self.assertTrue(set(features).isdisjoint(context))
            group_features.extend(features)
        self.assertEqual(len(group_features), 112)
        self.assertEqual(len(set(group_features)), 112)
        for feature in group_features:
            self.assertEqual(
                sum(
                    feature in set(groups[name]["features"])
                    for name in groups
                ),
                1,
                msg=f"{feature} must belong to exactly one behavioral group",
            )
        self.assertEqual(set(group_features) | set(context), set(manifest))
        self.assertTrue(set(group_features).isdisjoint(context))
        self.assertIs(layer2["context_features_are_input_only"], True)
        self.assertIs(
            layer2["context_features_excluded_from_loss_and_score_1"], True
        )
        self.assertIs(
            contract["layer2"]["loss"]["context_features_excluded"], True
        )
        self.assertEqual(
            contract["layer2"]["loss"]["activity_weighting"][
                "context_features_weight"
            ],
            0.0,
        )
        self.assertEqual(
            contract["layer2"]["score_1"]["groups"],
            "all seven behavioral feature groups with equal group weight via "
            "arithmetic mean of per-group mean Huber errors",
        )
        pp.validate_feature_schema(manifest)

        # Obsolete pre-Layer-1 names must not survive in registries.
        obsolete = {
            "weekday_off_hours_event_count",
            "weekday_before_work_hours_event_count",
            "weekday_after_work_hours_event_count",
            "weekday_event_count",
            "weekday_work_hours_event_count",
            "saturday_event_count",
            "sunday_event_count",
            "http_request_count",
            "unique_host_count",
            "unique_url_count",
            "email_attachment_ratio",
            "logon_logoff_difference",
            "device_connect_disconnect_difference",
        }
        registered = (
            set(pp.SOURCE_PARENT_FEATURES)
            | set(pp.SOURCE_TEMPORAL_PARENTS)
            | set(pp.SOURCE_TEMPORAL_PARENTS.values())
            | set(pp.OCCURRENCE_REFERENCE_REGISTRY)
            | set(pp.WEEKEND_OCCURRENCE_FEATURES)
            | set(pp.SIGNED_FEATURES)
            | set(pp.CALENDAR_CONTEXT_FEATURES)
            | set(pp.RATIO_FEATURES)
        )
        self.assertFalse(obsolete & registered)

        # HTTP parent corrections are preserved and all parent references
        # resolve to canonical features or explicit support metadata.
        self.assertEqual(
            pp.feature_parent_source("http_top_host_share"),
            "http_unique_host_count",
        )
        self.assertEqual(
            pp.feature_parent_source("http_host_entropy"),
            "http_unique_host_count",
        )
        self.assertEqual(
            pp.feature_parent_source("http_unique_host_count"),
            "http_event_count",
        )
        self.assertEqual(
            pp.feature_parent_source("http_event_count"),
            "http_event_count",
        )
        for feature in manifest:
            parent = pp.feature_parent_source(feature)
            if parent is not None:
                self.assertTrue(
                    parent in pp.CANONICAL_RETAINED_FEATURES
                    or parent in pp.SUPPORT_COLUMNS,
                    (feature, parent),
                )

    def test_schema_mismatches_fail_loudly(self):
        with self.assertRaisesRegex(ValueError, "Unknown or obsolete"):
            pp.validate_feature_schema(["http_request_count"])
        with self.assertRaisesRegex(ValueError, "Unknown or obsolete"):
            pp.validate_feature_schema(["weekday_off_hours_event_count"])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            pp.validate_feature_schema(
                ["logon_event_count", "logon_event_count"]
            )
        with self.assertRaisesRegex(ValueError, "Metadata"):
            pp.validate_feature_schema(["has_observed_events"])

    def test_feature_domains_are_explicit_and_token_bounded(self):
        domains = [
            pp.feature_domain(feature)
            for feature in pp.CANONICAL_RETAINED_FEATURES
        ]
        self.assertEqual(domains.count("count"), 64)
        self.assertEqual(domains.count("continuous"), 9)
        self.assertEqual(domains.count("ratio"), 7)
        self.assertEqual(domains.count("signed"), 6)
        self.assertEqual(domains.count("cyclic"), 26)
        self.assertEqual(domains.count("calendar"), 3)

        # "concentration" contains the substring "ratio" but is not a ratio.
        self.assertFalse(pp.is_ratio_feature("event_hour_concentration"))
        self.assertEqual(
            pp.feature_domain("event_hour_concentration"),
            "continuous",
        )
        self.assertTrue(pp.is_ratio_feature("http_top_host_share"))
        self.assertTrue(pp.is_ratio_feature("hour_bin_08_11_share"))

    def test_removable_transfer_features_share_one_family(self):
        removable = {
            "file_to_removable_count",
            "file_from_removable_count",
            "file_removable_activity_count",
        }
        self.assertEqual(pp.REMOVABLE_TRANSFER_FEATURES, removable)
        self.assertEqual(
            {pp.feature_family(feature) for feature in removable},
            {"file:removable_transfer"},
        )
        pp.validate_registry_consistency()

    def test_top_k_family_aggregation_does_not_zero_pad(self):
        matrix = np.array([
            [2.0, np.nan, np.nan],
            [1.0, 3.0, 2.0],
            [np.nan, np.nan, np.nan],
        ])
        scores, available = pp.top_k_row_mean(matrix, 2)
        np.testing.assert_allclose(scores[:2], [2.0, 2.5])
        self.assertTrue(np.isnan(scores[2]))
        np.testing.assert_array_equal(available, [1, 3, 0])

    def test_file_group_uses_top_two_families_and_exposes_counts(self):
        features = [
            "file_event_count",
            "file_open_count",
            "file_to_removable_count",
            "file_from_removable_count",
            "file_removable_activity_count",
        ]
        dates = pd.date_range("2020-01-06", periods=14, freq="D")
        rows = []
        for index, date in enumerate(dates):
            rows.append({
                "user_id": "FILE_USER",
                "date": date,
                "has_observed_events": True,
                "file_event_count": 5.0,
                "file_open_count": 2.0 if index % 2 == 0 else 0.0,
                "file_to_removable_count": 1.0 if index % 4 == 0 else 0.0,
                "file_from_removable_count": 1.0 if index % 6 == 0 else 0.0,
                "file_removable_activity_count": (
                    1.0 if index % 4 == 0 or index % 6 == 0 else 0.0
                ),
            })
        train = pd.DataFrame(rows)
        profiles = pp.build_personal_profiles(train, features)

        scoring = pd.DataFrame([{
            "user_id": "FILE_USER",
            "date": pd.Timestamp("2020-02-03"),
            "has_observed_events": True,
            "file_event_count": 8.0,
            "file_open_count": 1.0,
            "file_to_removable_count": 0.0,
            "file_from_removable_count": 0.0,
            "file_removable_activity_count": 0.0,
        }])
        scored = pp.calculate_daily_scores(
            scoring,
            profiles,
            features,
        )

        # Per-feature diagnostics remain present alongside the independent
        # group score and its available-family count.
        self.assertIn("feature_occurrence__file_removable_activity_count", scored.columns)
        self.assertIn("feature_magnitude__file_removable_activity_count", scored.columns)
        self.assertIn("occurrence_file", scored.columns)
        self.assertIn("magnitude_file", scored.columns)
        self.assertEqual(int(scored.loc[0, "occurrence_family_count_file"]), 3)
        self.assertEqual(int(scored.loc[0, "magnitude_family_count_file"]), 2)

        removable_scores = [
            float(scored.loc[0, f"feature_occurrence__{feature}"])
            for feature in (
                "file_to_removable_count",
                "file_from_removable_count",
                "file_removable_activity_count",
            )
        ]
        family_scores = [
            float(scored.loc[0, "feature_occurrence__file_event_count"]),
            float(scored.loc[0, "feature_occurrence__file_open_count"]),
            float(np.mean(removable_scores)),
        ]
        expected_top_two = float(np.mean(sorted(family_scores)[-2:]))
        self.assertAlmostEqual(
            float(scored.loc[0, "occurrence_file"]),
            expected_top_two,
            places=12,
        )

        # A group with no available family keeps NaN score and zero count;
        # it is not padded with fabricated zero scores.
        self.assertTrue(pd.isna(scored.loc[0, "occurrence_logon"]))
        self.assertEqual(int(scored.loc[0, "occurrence_family_count_logon"]), 0)

    @staticmethod
    def _chronological_reference_panel() -> tuple[pd.DataFrame, list[str]]:
        features = [
            "logon_event_count",
            "device_event_count",
            "file_event_count",
            "email_event_count",
            "http_event_count",
            "active_hours_count",
            "total_event_count",
        ]
        dates = pd.date_range("2020-01-06", periods=36, freq="D")
        rows = []
        for user_index, user_id in enumerate(("u1", "u2")):
            for day_index, date in enumerate(dates):
                rows.append({
                    "user_id": user_id,
                    "date": date,
                    "has_observed_events": True,
                    "logon_event_count": float((day_index + user_index) % 4),
                    "device_event_count": float((day_index + 1) % 3),
                    "file_event_count": float((day_index + 2) % 5),
                    "email_event_count": float((day_index * 2) % 6),
                    "http_event_count": float((day_index + 3) % 7),
                    "active_hours_count": float(1 + day_index % 4),
                    "total_event_count": float(5 + (day_index * 3 + user_index) % 15),
                })
        return pd.DataFrame(rows), features

    def test_train_group_references_are_chronological_and_out_of_sample(self):
        train, features = self._chronological_reference_panel()
        reference_scores, metadata = pp.build_train_reference_scores(
            train,
            features,
            folds=2,
        )

        self.assertEqual(metadata["reference_source"], "Train only")
        self.assertEqual(metadata["folds_used"], 2)
        self.assertFalse(metadata["same_day_or_future_rows_used_for_profiles"])
        self.assertFalse(metadata["validation_or_test_used"])

        start_dates = train["date"].drop_duplicates().sort_values().to_list()
        for fold in metadata["fold_details"]:
            self.assertLess(fold["fit_date_end"], fold["score_date_start"])
        first_holdout_start = start_dates[12]
        self.assertGreaterEqual(
            pd.Timestamp(reference_scores["date"].min()),
            first_holdout_start,
        )

        references = pp.build_group_percentile_references(reference_scores)
        for channel in ("occurrence", "magnitude"):
            for group in pp.FEATURE_GROUPS:
                self.assertIn(group, references[channel])
                values = references[channel][group]
                self.assertGreater(values.size, 0, (channel, group))
                self.assertTrue(np.isfinite(values).all())
                self.assertTrue(np.all(np.diff(values) >= 0))

        # Future Train rows cannot influence earlier fold scores/profiles.
        altered = train.copy()
        last_block = altered["date"] >= start_dates[24]
        for feature in features:
            altered.loc[last_block, feature] = altered.loc[last_block, feature] * 50.0
        altered_scores, altered_metadata = pp.build_train_reference_scores(
            altered,
            features,
            folds=2,
        )
        first_fold_original = reference_scores.loc[
            reference_scores["reference_fold"] == 1
        ].reset_index(drop=True)
        first_fold_altered = altered_scores.loc[
            altered_scores["reference_fold"] == 1
        ].reset_index(drop=True)
        score_columns = [
            f"{channel}_{group}"
            for channel in ("occurrence", "magnitude")
            for group in pp.FEATURE_GROUPS
        ]
        np.testing.assert_allclose(
            first_fold_original[score_columns].to_numpy(dtype=float),
            first_fold_altered[score_columns].to_numpy(dtype=float),
            equal_nan=True,
        )
        self.assertEqual(
            altered_metadata["fold_details"][0]["fit_date_end"],
            metadata["fold_details"][0]["fit_date_end"],
        )

    def test_calibration_uses_frozen_train_references_and_preserves_support(self):
        train, features = self._chronological_reference_panel()
        references = pp.build_train_group_percentile_references(
            train,
            features,
            folds=2,
        )
        profiles = pp.build_personal_profiles(train, features)
        raw = pp.calculate_daily_scores(
            train.tail(8).reset_index(drop=True),
            profiles,
            features,
        )
        before = raw.copy(deep=True)
        reference_copies = {
            channel: {
                group: values.copy()
                for group, values in group_refs.items()
            }
            for channel, group_refs in references.items()
        }

        calibrated = pp.apply_group_percentile_calibration(
            raw,
            references,
            features=features,
        )

        # Raw group scores, family counts, coverage, and support survive.
        for column in before.columns:
            if pd.api.types.is_numeric_dtype(before[column]):
                np.testing.assert_allclose(
                    calibrated[column].to_numpy(dtype=float),
                    before[column].to_numpy(dtype=float),
                    equal_nan=True,
                )
            else:
                pd.testing.assert_series_equal(
                    calibrated[column],
                    before[column],
                )
        observed_constant_references = 0
        observed_nonconstant_references = 0
        for group in pp.FEATURE_GROUPS:
            self.assertIn(
                f"occurrence_family_count_{group}",
                calibrated.columns,
            )
            self.assertIn(
                f"magnitude_family_count_{group}",
                calibrated.columns,
            )
            for channel in ("occurrence", "magnitude"):
                percentile_column = f"{channel}_{group}_percentile"
                availability_column = f"{percentile_column}_available"
                constant_column = f"{channel}_{group}_reference_constant"
                self.assertIn(percentile_column, calibrated.columns)
                self.assertIn(availability_column, calibrated.columns)
                self.assertIn(constant_column, calibrated.columns)
                reference = np.asarray(
                    references[channel][group],
                    dtype=float,
                )
                is_constant = bool(
                    reference.size
                    and np.all(reference == reference[0])
                )
                if is_constant:
                    observed_constant_references += 1
                    self.assertTrue(
                        calibrated[percentile_column].isna().all()
                    )
                    self.assertFalse(
                        calibrated[availability_column].any()
                    )
                    self.assertTrue(calibrated[constant_column].all())
                    continue

                observed_nonconstant_references += 1
                expected = pp.empirical_percentile(
                    before[f"{channel}_{group}"].to_numpy(dtype=float),
                    reference,
                )
                self.assertFalse(calibrated[constant_column].any())
                np.testing.assert_allclose(
                    calibrated[percentile_column].to_numpy(dtype=float),
                    expected,
                    equal_nan=True,
                )
                np.testing.assert_array_equal(
                    calibrated[availability_column].to_numpy(dtype=bool),
                    np.isfinite(expected),
                )
                values = calibrated[percentile_column].dropna()
                self.assertTrue(((values >= 0.0) & (values <= 1.0)).all())
        self.assertGreater(observed_nonconstant_references, 0)
        self.assertGreater(observed_constant_references, 0)
        self.assertTrue(
            np.isfinite(calibrated["personal_daily_score"]).all()
        )
        for channel, group_refs in references.items():
            for group, values in group_refs.items():
                np.testing.assert_array_equal(
                    values,
                    reference_copies[channel][group],
                )

        # Changing the validation frame cannot change a target's calibration
        # when frozen Train references are supplied.
        validation_a = raw.copy(deep=True)
        validation_b = raw.copy(deep=True)
        validation_b["occurrence_logon"] = (
            validation_b["occurrence_logon"] * 100.0 + 50.0
        )
        target_a, target_b = raw.copy(deep=True), raw.copy(deep=True)
        calibrated_a, calibrated_target_a = pp.calibrate_daily_scores(
            validation_a,
            target_a,
            references=references,
            features=features,
        )
        _, calibrated_target_b = pp.calibrate_daily_scores(
            validation_b,
            target_b,
            references=references,
            features=features,
        )
        for column in (
            "occurrence_raw_percentile",
            "magnitude_raw_percentile",
            "personal_daily_score",
            "occurrence_logon_percentile",
            "magnitude_logon_percentile",
        ):
            np.testing.assert_allclose(
                calibrated_target_a[column].to_numpy(dtype=float),
                calibrated_target_b[column].to_numpy(dtype=float),
                equal_nan=True,
            )
        self.assertIn("occurrence_raw_percentile", calibrated_a.columns)

        # A missing reference leaves that group percentile as NaN, never 0.
        incomplete_references = {
            "occurrence": dict(references["occurrence"]),
            "magnitude": dict(references["magnitude"]),
        }
        del incomplete_references["occurrence"]["file"]
        incomplete = pp.apply_group_percentile_calibration(
            raw,
            incomplete_references,
            features=features,
        )
        self.assertTrue(
            incomplete["occurrence_file_percentile"].isna().all()
        )
        self.assertTrue(
            incomplete["personal_daily_score"].notna().all()
        )

    def test_empirical_percentile_is_tie_aware_mid_rank(self):
        reference = np.array([1.0, 2.0, 2.0, 2.0, 5.0, np.nan])
        values = np.array([
            0.0, 1.0, 1.5, 2.0, 5.0, 6.0, np.nan, np.inf,
        ])
        result = pp.empirical_percentile(values, reference)
        np.testing.assert_allclose(
            result,
            [0.0, 0.1, 0.2, 0.5, 0.9, 1.0, np.nan, np.nan],
            equal_nan=True,
        )
        equal_reference = pp.empirical_percentile(
            np.array([3.0, 4.0, 5.0]),
            np.array([4.0, 4.0, 4.0]),
        )
        np.testing.assert_allclose(equal_reference, [0.0, 0.5, 1.0])
        with self.assertRaisesRegex(ValueError, "empty reference"):
            pp.empirical_percentile(values, np.array([np.nan]))

    def test_constant_reference_is_unavailable_and_excluded_from_weights(self):
        features = ["logon_event_count", "email_event_count"]
        frame = pd.DataFrame({
            "user_id": ["u1", "u1"],
            "date": pd.to_datetime(["2020-01-01", "2020-01-02"]),
            "has_observed_events": [True, True],
            "occurrence_logon": [0.2, 0.4],
            "magnitude_logon": [0.1, 0.3],
            "occurrence_email": [0.5, 0.7],
            "magnitude_email": [0.6, 0.8],
        })
        references = {
            "occurrence": {
                "logon": np.array([0.1, 0.2, 0.3]),
                "email": np.ones(4),
            },
            "magnitude": {
                "logon": np.array([0.1, 0.2, 0.3]),
                "email": np.ones(4),
            },
        }
        calibrated = pp.apply_group_percentile_calibration(
            frame,
            references,
            features=features,
        )
        weights = pp.source_group_weights(features)
        for channel in ("occurrence", "magnitude"):
            expected_channel_percentile = pp.empirical_percentile(
                frame[f"{channel}_logon"].to_numpy(dtype=float),
                references[channel]["logon"],
            )
            np.testing.assert_allclose(
                calibrated[f"{channel}_logon_percentile"].to_numpy(
                    dtype=float
                ),
                expected_channel_percentile,
                equal_nan=True,
            )
            self.assertTrue(
                calibrated[f"{channel}_email_percentile"].isna().all()
            )
            self.assertFalse(
                calibrated[f"{channel}_email_percentile_available"].any()
            )
            self.assertTrue(
                calibrated[f"{channel}_email_reference_constant"].all()
            )
            self.assertTrue(
                calibrated[f"{channel}_logon_percentile_available"].all()
            )
            np.testing.assert_allclose(
                calibrated[f"{channel}_group_percentile_coverage"].to_numpy(
                    dtype=float
                ),
                weights["logon"],
            )
            np.testing.assert_allclose(
                calibrated[f"{channel}_raw_percentile"].to_numpy(dtype=float),
                expected_channel_percentile,
                equal_nan=True,
            )
        expected_daily = (
            pp.OCCURRENCE_WEIGHT * calibrated["occurrence_raw_percentile"]
            + pp.MAGNITUDE_WEIGHT * calibrated["magnitude_raw_percentile"]
        )
        np.testing.assert_allclose(
            calibrated["personal_daily_score"].to_numpy(dtype=float),
            expected_daily.to_numpy(dtype=float),
            equal_nan=True,
        )

        all_constant_references = {
            "occurrence": {"email": np.ones(3)},
            "magnitude": {"email": np.ones(3)},
        }
        unavailable = pp.apply_group_percentile_calibration(
            frame[
                [
                    "user_id",
                    "date",
                    "has_observed_events",
                    "occurrence_email",
                    "magnitude_email",
                ]
            ],
            all_constant_references,
            features=features,
        )
        self.assertTrue(
            unavailable["personal_daily_score"].isna().all()
        )
        self.assertFalse(
            unavailable["occurrence_raw_percentile_available"].any()
        )
        self.assertFalse(
            unavailable["magnitude_raw_percentile_available"].any()
        )

    def test_calibration_requires_explicit_train_references(self):
        features = ["logon_event_count"]
        frame = pd.DataFrame({
            "user_id": ["u1", "u1"],
            "date": pd.to_datetime(["2020-01-01", "2020-01-02"]),
            "has_observed_events": [True, True],
            "occurrence_logon": [0.2, 0.4],
            "magnitude_logon": [0.1, 0.3],
        })
        with self.assertRaisesRegex(
            ValueError,
            "Train-derived source-group percentile references are required",
        ):
            pp.calibrate_daily_scores(
                frame,
                frame.copy(),
                features=features,
            )
        with self.assertRaisesRegex(ValueError, "Train-derived"):
            pp.calibrate_daily_scores(
                frame,
                frame.copy(),
                references=None,
                features=features,
            )
        with self.assertRaisesRegex(ValueError, "at least one finite"):
            pp.calibrate_daily_scores(
                frame,
                frame.copy(),
                references={},
                features=features,
            )
        with self.assertRaisesRegex(ValueError, "at least one finite"):
            pp.calibrate_daily_scores(
                frame,
                frame.copy(),
                references={
                    "occurrence": {"logon": np.array([np.nan])},
                },
                features=features,
            )
        with self.assertRaisesRegex(ValueError, "Train-derived"):
            pp.apply_group_percentile_calibration(
                frame,
                None,
                features=features,
            )
        explicit_references = {
            "occurrence": {"logon": np.array([0.1, 0.2, 0.3])},
            "magnitude": {"logon": np.array([0.1, 0.2, 0.3])},
        }
        calibrated_validation, calibrated_test = pp.calibrate_daily_scores(
            frame,
            frame.copy(),
            references=explicit_references,
            features=features,
        )
        self.assertTrue(
            np.isfinite(
                calibrated_validation["personal_daily_score"].to_numpy(
                    dtype=float
                )
            ).all()
        )
        self.assertTrue(
            np.isfinite(
                calibrated_test["personal_daily_score"].to_numpy(dtype=float)
            ).all()
        )

    def test_temporal_windows_expose_group_evidence_and_support(self):
        dates = pd.date_range("2024-01-01", periods=7)
        logon_occurrence = np.array([0.1, 0.2, 0.0, 0.4, 0.3, 0.5, 0.6])
        logon_percentile = np.array(
            [0.2, np.nan, 0.4, 0.6, 0.8, 1.0, 0.0]
        )
        family_counts = np.array([1.0, 2.0, 0.0, 1.0, 2.0, 2.0, 1.0])
        daily = pd.DataFrame({
            "user_id": ["u1"] * 7,
            "date": dates,
            "has_observed_events": [True] * 7,
            "personal_daily_score": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7],
            "occurrence_logon": logon_occurrence,
            "magnitude_logon": np.full(7, 0.2),
            "occurrence_logon_percentile": logon_percentile,
            "magnitude_logon_percentile": np.linspace(0.1, 0.7, 7),
            "occurrence_family_count_logon": family_counts,
            "magnitude_family_count_logon": family_counts,
            "occurrence_email": np.full(7, np.nan),
            "occurrence_email_percentile": np.full(7, np.nan),
        })

        def expected_window_score(values: np.ndarray) -> float:
            finite = values[np.isfinite(values)]
            if not finite.size:
                return np.nan
            return float(
                pp.WINDOW_MAX_WEIGHT * finite.max()
                + pp.WINDOW_MEAN_WEIGHT * finite.mean()
            )

        windows = pp.build_temporal_windows(daily)
        self.assertEqual(len(windows), 1)
        window = windows.iloc[0]
        self.assertAlmostEqual(
            float(window["occurrence_logon_window_score"]),
            expected_window_score(logon_occurrence),
        )
        self.assertTrue(bool(window["occurrence_logon_window_available"]))
        self.assertAlmostEqual(
            float(window["occurrence_logon_percentile_window_score"]),
            expected_window_score(logon_percentile),
        )
        self.assertAlmostEqual(
            float(window["occurrence_logon_percentile_window_max"]),
            float(np.nanmax(logon_percentile)),
        )
        self.assertAlmostEqual(
            float(window["occurrence_logon_percentile_window_mean"]),
            float(np.nanmean(logon_percentile)),
        )
        self.assertTrue(
            bool(window["occurrence_logon_percentile_window_available"])
        )
        self.assertEqual(
            int(window["occurrence_logon_percentile_window_valid_days"]),
            6,
        )
        self.assertAlmostEqual(
            float(window["occurrence_family_count_logon_window_mean"]),
            float(family_counts.mean()),
        )
        self.assertAlmostEqual(
            float(window["occurrence_family_count_logon_window_max"]),
            float(family_counts.max()),
        )
        self.assertTrue(pd.isna(window["occurrence_email_window_score"]))
        self.assertFalse(bool(window["occurrence_email_window_available"]))
        self.assertTrue(
            pd.isna(window["occurrence_email_percentile_window_score"])
        )
        self.assertFalse(
            bool(window["occurrence_email_percentile_window_available"])
        )
        self.assertEqual(
            int(window["occurrence_email_percentile_window_valid_days"]),
            0,
        )
        self.assertAlmostEqual(
            float(window["personal_window_score"]),
            expected_window_score(
                daily["personal_daily_score"].to_numpy(dtype=float)
            ),
        )

    def test_train_reference_builder_rejects_single_date(self):
        train, features = self._chronological_reference_panel()
        one_date = train.loc[
            train["date"] == train["date"].min()
        ].reset_index(drop=True)
        with self.assertRaisesRegex(ValueError, "at least two unique dates"):
            pp.build_train_reference_scores(one_date, features)


def test_local_preprocessing_report_matches_contract_manifest():
    if not pp.PREPROCESSING_REPORT.is_file():
        pytest.skip(
            "Local generated Phase 2 preprocessing report is absent; the schema "
            "test validates the committed contract manifest independently."
        )
    contract = yaml.safe_load(
        (PROJECT_ROOT / "configs" / "experiment_contract.yaml").read_text(
            encoding="utf-8"
        )
    )
    manifest = list(
        contract["layer1_representation"]["retained_feature_columns"]
    )
    assert pp.load_feature_manifest() == manifest


# ============================================================
# TEST RUNNER
# ============================================================

if __name__ == "__main__":

    print("=" * 72)
    print("PERSONAL PROFILE — SYNTHETIC BEHAVIORAL TESTS")
    print("=" * 72)

    print(f"Users: {len(USERS)}")
    print(f"Features: {len(FEATURES)}")
    print("Labels: NOT USED")
    print("Real CERT data: NOT USED")
    print("Existing project outputs: NOT MODIFIED")

    unittest.main(verbosity=2)