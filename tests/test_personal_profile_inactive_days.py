import numpy as np
import pandas as pd

from insider_threat_detection.training.personal_profile import (
    apply_thresholds,
    build_group_percentile_references,
    build_personal_profiles,
    build_temporal_windows,
    calculate_daily_scores,
    calibrate_daily_scores,
    validate_daily_scores,
)


FEATURES = ["logon_event_count", "hour_bin_08_11_share"]


def _panel() -> pd.DataFrame:
    return pd.DataFrame({
        "user_id": ["u1"] * 7,
        "date": pd.date_range("2024-01-01", periods=7),
        "has_observed_events": [True, True, True, False, True, True, False],
        "logon_event_count": [2, 0, 1, 0, 0, 3, 0],
        "hour_bin_08_11_share": [0.2, 0.0, 0.4, 0.0, 0.3, 0.5, 0.0],
    })


def test_profiles_exclude_inactive_days_but_retain_active_zero_values():
    profiles = build_personal_profiles(_panel(), FEATURES).set_index("feature")

    hour_profile = profiles.loc["logon_event_count"]
    # Five observed days are eligible (the two inactive days are excluded),
    # and the two genuine active-day zeros remain in the occurrence domain.
    assert hour_profile["personal_occurrence_days"] == 5
    assert hour_profile["personal_occurrence_events"] == 3
    assert hour_profile["personal_occurrence_rate"] == 3 / 5

    active_hour_profile = profiles.loc["hour_bin_08_11_share"]
    # Ratio features are evaluated by magnitude on observed days only.
    assert active_hour_profile["personal_magnitude_days"] == 5
    assert active_hour_profile["personal_occurrence_days"] == 0
    assert 0.0 <= active_hour_profile["personal_q05"] < 0.05
    assert np.isclose(active_hour_profile["personal_median"], 0.3)


def test_inactive_days_have_no_daily_score_or_active_hour_magnitude():
    train = _panel()
    profiles = build_personal_profiles(train, FEATURES)

    active_validation = train.loc[
        train["has_observed_events"]
    ].reset_index(drop=True)
    validation_raw = calculate_daily_scores(
        active_validation,
        profiles,
        FEATURES,
    )
    test_raw = calculate_daily_scores(train, profiles, FEATURES)
    reference_raw = calculate_daily_scores(train, profiles, FEATURES)
    references = build_group_percentile_references(reference_raw)

    validation, test = calibrate_daily_scores(
        validation_raw,
        test_raw,
        references=references,
        features=FEATURES,
    )
    inactive = ~test["has_observed_events"]

    assert test.loc[inactive, "occurrence_raw"].isna().all()
    assert test.loc[inactive, "magnitude_raw"].isna().all()
    assert test.loc[inactive, "personal_daily_score"].isna().all()
    assert test.loc[~inactive, "personal_daily_score"].notna().all()
    validate_daily_scores(validation, "Validation")
    validate_daily_scores(test, "Test")


def test_windows_keep_seven_dates_and_ignore_days_without_evidence():
    dates = pd.date_range("2024-01-01", periods=7)
    daily = pd.DataFrame({
        "user_id": ["u1"] * 7,
        "date": dates,
        "has_observed_events": [True, True, False, True, True, True, True],
        "personal_daily_score": [0.2, 0.4, np.nan, 0.6, 0.3, 0.5, 0.7],
    })

    windows = build_temporal_windows(daily)
    window = windows.iloc[0]
    evidence = daily["personal_daily_score"].dropna().to_numpy()

    assert len(windows) == 1
    assert window["window_start_date"] == dates[0]
    assert window["window_end_date"] == dates[-1]
    assert (window["window_end_date"] - window["window_start_date"]).days == 6
    assert window["window_max_daily_score"] == np.max(evidence)
    assert np.isclose(window["window_mean_daily_score"], np.mean(evidence))


def test_all_inactive_window_has_no_score_and_cannot_alert():
    daily = pd.DataFrame({
        "user_id": ["u1"] * 7,
        "date": pd.date_range("2024-02-01", periods=7),
        "has_observed_events": [False] * 7,
        "personal_daily_score": [np.nan] * 7,
    })

    windows = build_temporal_windows(daily)

    assert len(windows) == 1
    assert pd.isna(windows.loc[0, "window_max_daily_score"])
    assert pd.isna(windows.loc[0, "window_mean_daily_score"])
    assert pd.isna(windows.loc[0, "personal_window_score"])

    scored = apply_thresholds(windows, {"q90": 0.5})
    assert not scored.loc[0, "alert_q90"]
