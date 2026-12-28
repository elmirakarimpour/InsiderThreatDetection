from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

# ============================================================
# PROJECT IMPORT
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from insider_threat_detection.training import personal_profile as pp


# ============================================================
# SYNTHETIC TEST CONFIGURATION
# ============================================================

USERS = ["NIGHT_USER", "DAY_USER", "COLD_DEVICE_USER"]

FEATURES = [
    "weekday_off_hours_event_count",
    "weekend_event_count",
    "hour_09_count",
    "hour_21_count",
    "first_event_hour",
    "logon_event_count",
    "logon_weekday_off_hours_count",
    "device_event_count",
    "device_unique_pc_count",
    "file_event_count",
    "file_open_count",
    "http_request_count",
    "http_unique_host_count",
    "email_event_count",
    "email_attachment_ratio",
]

DEVICE_FEATURES = [
    "device_event_count",
    "device_unique_pc_count",
]

WEEKDAY_FEATURE = "weekday_off_hours_event_count"
WEEKEND_FEATURE = "weekend_event_count"
NIGHT_FEATURE = "hour_21_count"
RATIO_FEATURE = "email_attachment_ratio"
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
            }

            for feature in FEATURES:
                row[feature] = 0.0

            row["email_attachment_ratio"] = -1.0
            row["first_event_hour"] = 0.0

            if observed:

                # --------------------------------------------
                # USER A: NIGHTTIME / WEEKEND ROUTINE
                # --------------------------------------------

                if user_id == "NIGHT_USER":

                    row["weekday_off_hours_event_count"] = (
                        2.0 if weekday and i % 6 != 0 else 0.0
                    )

                    row["weekend_event_count"] = (
                        2.0 if weekend else 0.0
                    )

                    row["hour_21_count"] = (
                        2.0 if i % 5 != 0 else 0.0
                    )

                    row["hour_09_count"] = 0.0
                    row["first_event_hour"] = 21.0

                    row["logon_event_count"] = (
                        1.0 if i % 3 != 0 else 0.0
                    )

                    row["logon_weekday_off_hours_count"] = (
                        1.0
                        if weekday and row["logon_event_count"] > 0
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

                    row["http_request_count"] = (
                        2.0 if i % 3 != 0 else 0.0
                    )

                    row["http_unique_host_count"] = (
                        1.0 if row["http_request_count"] > 0 else 0.0
                    )

                    row["email_event_count"] = (
                        1.0 if i % 2 == 0 else 0.0
                    )

                    row["email_attachment_ratio"] = (
                        0.25 if row["email_event_count"] > 0 else -1.0
                    )

                # --------------------------------------------
                # USER B: DAYTIME / LIMITED WEEKEND ROUTINE
                # --------------------------------------------

                elif user_id == "DAY_USER":

                    row["weekday_off_hours_event_count"] = (
                        1.0 if weekday and i % 5 == 0 else 0.0
                    )

                    row["weekend_event_count"] = (
                        1.0 if weekend and i % 4 == 0 else 0.0
                    )

                    row["hour_21_count"] = (
                        5.0 if i % 5 == 0 else 0.0
                    )

                    row["hour_09_count"] = (
                        3.0 if i % 2 == 0 else 0.0
                    )

                    row["first_event_hour"] = 9.0

                    row["logon_event_count"] = (
                        1.0 if i % 3 == 0 else 0.0
                    )

                    row["logon_weekday_off_hours_count"] = (
                        1.0
                        if weekday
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

                    row["http_request_count"] = (
                        1.0 if i % 4 == 0 else 0.0
                    )

                    row["http_unique_host_count"] = (
                        1.0 if row["http_request_count"] > 0 else 0.0
                    )

                    row["email_event_count"] = (
                        1.0 if i % 5 == 0 else 0.0
                    )

                    row["email_attachment_ratio"] = (
                        0.80 if row["email_event_count"] > 0 else -1.0
                    )

                # --------------------------------------------
                # USER C: DEVICE COLD START
                # --------------------------------------------

                else:

                    row["weekday_off_hours_event_count"] = (
                        1.0 if weekday and i % 4 == 0 else 0.0
                    )

                    row["weekend_event_count"] = (
                        1.0 if weekend and i % 3 == 0 else 0.0
                    )

                    row["hour_21_count"] = 0.0

                    row["hour_09_count"] = (
                        1.0 if i % 2 == 0 else 0.0
                    )

                    row["first_event_hour"] = 11.0

                    row["logon_event_count"] = (
                        1.0 if i % 4 == 0 else 0.0
                    )

                    row["logon_weekday_off_hours_count"] = (
                        0.0
                    )

                    # No Device history in Train.
                    row["device_event_count"] = 0.0
                    row["device_unique_pc_count"] = 0.0

                    row["file_event_count"] = (
                        1.0 if i % 6 == 0 else 0.0
                    )

                    row["file_open_count"] = (
                        1.0 if row["file_event_count"] > 0 else 0.0
                    )

                    row["http_request_count"] = (
                        1.0 if i % 3 == 0 else 0.0
                    )

                    row["http_unique_host_count"] = (
                        1.0 if row["http_request_count"] > 0 else 0.0
                    )

                    row["email_event_count"] = (
                        1.0 if i % 4 == 0 else 0.0
                    )

                    row["email_attachment_ratio"] = (
                        0.50 if row["email_event_count"] > 0 else -1.0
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
            WEEKDAY_FEATURE,
        )

        day = get_profile(
            self.profiles,
            "DAY_USER",
            WEEKDAY_FEATURE,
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
    # TEST 5: FIRST EVENT HOUR
    # --------------------------------------------------------

    def test_05_first_event_hour_is_user_specific(self):

        night = get_profile(
            self.profiles,
            "NIGHT_USER",
            "first_event_hour",
        )

        day = get_profile(
            self.profiles,
            "DAY_USER",
            "first_event_hour",
        )

        self.assertEqual(
            float(night["personal_median"]),
            21.0,
        )

        self.assertEqual(
            float(day["personal_median"]),
            9.0,
        )

    # --------------------------------------------------------
    # TEST 6: OCCURRENCE SCORING USES PERSONAL HISTORY
    # --------------------------------------------------------

    def test_06_same_activity_has_user_specific_surprise(self):

        feature = WEEKDAY_FEATURE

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

        column = "occurrence_hourly_pattern"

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
                WEEKDAY_FEATURE,
            )
        )

        weekdays = (
                self.train["date"].dt.dayofweek.to_numpy() < 5
        )

        observed = (
            self.train["has_observed_events"]
            .to_numpy(dtype=bool)
        )

        values = self.train[
            WEEKDAY_FEATURE
        ].to_numpy(dtype=np.float64)

        # Occurrence eligibility requires an observed user-day; genuine
        # observed active-day zeros remain eligible.
        expected_occurrence = weekdays & observed

        np.testing.assert_array_equal(
            occurrence_mask,
            expected_occurrence,
        )

        # Magnitude is evaluated only for positive observed activity.
        expected_magnitude = (
                weekdays
                & observed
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
            self.train["email_event_count"].to_numpy(dtype=float) > 0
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

        validation_scores, _ = pp.calibrate_daily_scores(
            raw_scores,
            raw_scores.copy(),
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