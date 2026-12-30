from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from insider_threat_detection.data.feature_engineering import SOURCE_ORDER
from insider_threat_detection.data.sequences import (
    DAY_STATUS_ACTIVE,
    DAY_STATUS_UNAVAILABLE,
    DAY_STATUS_ZERO_ACTIVITY,
    build_user_sequences,
    encode_day_status_mask,
    load_sequence_batch,
)

ROOT = Path(__file__).resolve().parents[1]


def test_sequences_are_built_per_user_and_in_time_order():
    frame = pd.DataFrame({
        "user": ["u1", "u1", "u1", "u2", "u2"],
        "date": pd.to_datetime([
            "2024-01-02", "2024-01-01", "2024-01-03",
            "2024-01-01", "2024-01-02"
        ]),
        "activity": [2, 1, 3, 10, 20],
    })
    x, users, ends = build_user_sequences(
        frame, ["activity"], "user", "date", sequence_length=2
    )
    assert x.shape == (3, 2, 1)
    assert list(x[0, :, 0]) == [1.0, 2.0]
    assert list(users) == ["u1", "u1", "u2"]
    assert len(ends) == 3


def test_seven_day_sequence_shape_is_n_7_115_and_mask_preserves_activity():
    feature_columns = [f"feature_{i}" for i in range(115)]
    dates = pd.date_range("2024-01-01", periods=8, freq="D")
    observed = [1, 0, 1, 1, 0, 0, 1, 0]
    data = {
        column: [float(day_index + 1) for day_index in range(8)]
        for column in feature_columns
    }
    data.update(
        {
            "user": ["u1"] * 8,
            "date": dates,
            "has_observed_events": observed,
        }
    )
    for source in SOURCE_ORDER:
        data[f"{source}_source_available"] = [1] * 8
    frame = pd.DataFrame(data)
    x, users, ends, mask = build_user_sequences(
        frame,
        feature_columns,
        "user",
        "date",
        sequence_length=7,
        observed_column="has_observed_events",
        return_day_mask=True,
    )
    assert x.shape == (2, 7, 115)
    assert mask.shape == (2, 7)
    assert mask.dtype == np.uint8
    assert list(users) == ["u1", "u1"]
    all_available = np.ones(7, dtype=bool)
    expected_first = encode_day_status_mask(
        np.array(observed[:7], dtype=bool), all_available
    )
    expected_second = encode_day_status_mask(
        np.array(observed[1:], dtype=bool), all_available
    )
    np.testing.assert_array_equal(mask[0], expected_first)
    np.testing.assert_array_equal(mask[1], expected_second)
    expected_codes = {
        value: DAY_STATUS_ACTIVE if value else DAY_STATUS_ZERO_ACTIVITY
        for value in observed
    }
    for row_mask, row_observed in zip(mask, (observed[:7], observed[1:])):
        for code, status in zip(row_mask, row_observed):
            assert code == expected_codes[status]


def test_day_mask_keeps_unavailable_positions_distinct_from_inactive():
    observed = np.array([True, False, True, False])
    available = np.array([True, True, False, False])
    mask = encode_day_status_mask(observed, available)
    assert mask.tolist() == [
        DAY_STATUS_ACTIVE,
        DAY_STATUS_ZERO_ACTIVITY,
        DAY_STATUS_UNAVAILABLE,
        DAY_STATUS_UNAVAILABLE,
    ]
    # An unavailable position is never converted into observed zero-activity.
    assert mask[2] != DAY_STATUS_ZERO_ACTIVITY
    assert mask[3] != DAY_STATUS_ZERO_ACTIVITY
    with pytest.raises(ValueError):
        encode_day_status_mask(observed, available[:2])
    with pytest.raises(ValueError):
        encode_day_status_mask(observed, available, valid_positions=available[:2])


def test_day_mask_invalid_temporal_positions_are_unavailable_not_zero_activity():
    observed = np.array([False, True, False, False])
    available = np.array([True, True, True, False])
    valid_positions = np.array([True, False, True, True])
    mask = encode_day_status_mask(
        observed, available, valid_positions=valid_positions
    )
    assert mask.tolist() == [
        DAY_STATUS_ZERO_ACTIVITY,
        DAY_STATUS_UNAVAILABLE,
        DAY_STATUS_ZERO_ACTIVITY,
        DAY_STATUS_UNAVAILABLE,
    ]


def test_day_mask_uses_source_availability_for_all_one_missing_and_partial_time():
    dates = pd.date_range("2024-01-01", periods=7, freq="D")
    data = {
        "user": ["u1"] * 7,
        "date": dates,
        "activity": np.arange(1, 8, dtype=float),
        "has_observed_events": [0, 0, 0, 0, 1, 0, 0],
    }
    for source in SOURCE_ORDER:
        data[f"{source}_source_available"] = [1] * 7
    # One missing source on an available zero-activity day: day stays available.
    data["http_source_available"] = [1, 0, 1, 1, 1, 0, 1]
    # Partial-time unavailable days (all sources missing) are unavailable.
    for source in SOURCE_ORDER:
        data[f"{source}_source_available"][1] = 0
        data[f"{source}_source_available"][6] = 0
    frame = pd.DataFrame(data)
    x, users, ends, mask = build_user_sequences(
        frame,
        ["activity"],
        "user",
        "date",
        sequence_length=7,
        observed_column="has_observed_events",
        return_day_mask=True,
    )
    assert x.shape == (1, 7, 1)
    assert list(users) == ["u1"]
    assert mask.tolist() == [[
        DAY_STATUS_ZERO_ACTIVITY,
        DAY_STATUS_UNAVAILABLE,
        DAY_STATUS_ZERO_ACTIVITY,
        DAY_STATUS_ZERO_ACTIVITY,
        DAY_STATUS_ACTIVE,
        DAY_STATUS_ZERO_ACTIVITY,
        DAY_STATUS_UNAVAILABLE,
    ]]


def test_build_user_sequences_requires_authoritative_availability_metadata():
    dates = pd.date_range("2024-01-01", periods=7, freq="D")
    frame = pd.DataFrame({
        "user": ["u1"] * 7,
        "date": dates,
        "activity": np.arange(1, 8, dtype=float),
        "has_observed_events": [1] + [0] * 6,
    })
    with pytest.raises(ValueError, match="Missing columns"):
        build_user_sequences(
            frame,
            ["activity"],
            "user",
            "date",
            sequence_length=7,
            observed_column="has_observed_events",
            return_day_mask=True,
        )
    for source in SOURCE_ORDER:
        frame[f"{source}_source_available"] = [0] * 7
    with pytest.raises(ValueError, match="without available source metadata"):
        build_user_sequences(
            frame,
            ["activity"],
            "user",
            "date",
            sequence_length=7,
            observed_column="has_observed_events",
            return_day_mask=True,
        )


def test_sequences_do_not_bridge_calendar_gaps_or_split_boundaries():
    dates = pd.to_datetime([
        "2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04",
        "2024-01-06", "2024-01-07", "2024-01-08", "2024-01-09",
    ])
    data = {
        "user": ["u1"] * 8,
        "date": dates,
        "activity": np.arange(1, 9, dtype=float),
        "has_observed_events": [1, 0, 1, 1, 1, 1, 1, 1],
    }
    for source in SOURCE_ORDER:
        data[f"{source}_source_available"] = [1] * 8
    frame = pd.DataFrame(data)
    x, users, ends, mask = build_user_sequences(
        frame,
        ["activity"],
        "user",
        "date",
        sequence_length=3,
        observed_column="has_observed_events",
        return_day_mask=True,
    )
    assert x.shape == (4, 3, 1)
    expected_ends = pd.to_datetime(
        ["2024-01-03", "2024-01-04", "2024-01-08", "2024-01-09"]
    ).to_numpy(dtype="datetime64[ns]")
    np.testing.assert_array_equal(ends, expected_ends)
    # No window spans Jan 5 gap: each window's values stay within one run.
    assert x[0, :, 0].tolist() == [1.0, 2.0, 3.0]
    assert x[1, :, 0].tolist() == [2.0, 3.0, 4.0]
    assert x[2, :, 0].tolist() == [5.0, 6.0, 7.0]
    assert x[3, :, 0].tolist() == [6.0, 7.0, 8.0]
    assert not (mask == DAY_STATUS_UNAVAILABLE).any()
    assert mask[0].tolist() == [
        DAY_STATUS_ACTIVE,
        DAY_STATUS_ZERO_ACTIVITY,
        DAY_STATUS_ACTIVE,
    ]


def test_layer2_versioned_sequences_shape_mask_and_split_boundaries():
    contract = yaml.safe_load(
        (ROOT / "configs" / "experiment_contract.yaml").read_text(encoding="utf-8")
    )
    splits = contract["temporal_splits"]
    output_root = ROOT / contract["layer2"]["input_preprocessing"]["output_paths"][
        "sequences_dir"
    ]
    required_paths = []
    for split_name in ("train", "validation", "test"):
        split_dir = output_root / split_name
        required_paths.extend(
            [
                split_dir / "features.npy",
                split_dir / "window_indices.npy",
                split_dir / "day_mask.npy",
                split_dir / "metadata.csv.gz",
            ]
        )
    missing = [
        path.relative_to(ROOT).as_posix()
        for path in required_paths
        if not path.is_file()
    ]
    if not missing and not (output_root / "phase2_sequence_report.json").is_file():
        missing.append(
            (output_root / "phase2_sequence_report.json")
            .relative_to(ROOT)
            .as_posix()
        )
    if missing:
        pytest.skip(
            "Local generated Layer 2 sequence artifacts are absent: "
            + ", ".join(missing)
        )

    report = json.loads(
        (output_root / "phase2_sequence_report.json").read_text(encoding="utf-8")
    )
    assert report["feature_count"] == 115
    assert report["day_mask"]["enabled"] is True
    assert report["windows_cross_split_boundaries"] is False
    assert report["windows_bridge_missing_calendar_days"] is False

    for split_name in ("train", "validation", "test"):
        split_dir = output_root / split_name
        features = np.load(split_dir / "features.npy", mmap_mode="r")
        indices = np.load(split_dir / "window_indices.npy", mmap_mode="r")
        mask = np.load(split_dir / "day_mask.npy", mmap_mode="r")
        metadata = pd.read_csv(split_dir / "metadata.csv.gz")
        assert features.shape[1] == 115
        assert features.dtype == np.float32
        assert indices.shape == (len(metadata), 7)
        assert mask.shape == indices.shape
        assert mask.dtype == np.uint8
        assert np.isin(mask, (0, 1, 2)).all()
        assert list(metadata["sequence_index"]) == list(range(len(metadata)))
        assert np.array_equal(
            metadata["end_day_has_observed_events"].to_numpy(dtype=bool),
            mask[:, -1] == DAY_STATUS_ACTIVE,
        )
        assert np.array_equal(
            metadata["window_observed_days"].to_numpy(dtype=np.int64),
            (mask == DAY_STATUS_ACTIVE).sum(axis=1),
        )
        start_dates = pd.to_datetime(metadata["window_start_date"])
        end_dates = pd.to_datetime(metadata["window_end_date"])
        assert (end_dates - start_dates == pd.Timedelta(days=6)).all()
        assert (start_dates >= pd.Timestamp(splits[split_name]["start_date"])).all()
        assert (end_dates <= pd.Timestamp(splits[split_name]["end_date"])).all()
        # Each user's emitted windows cover consecutive end days with no gaps.
        per_user_dates = (
            metadata.assign(end_date=end_dates)
            .sort_values(["user_id", "end_date"])
            .groupby("user_id", sort=False)["end_date"]
        )
        for _, user_dates in per_user_dates:
            assert (user_dates.diff().dropna() == pd.Timedelta(days=1)).all()

        sample = load_sequence_batch(
            split_dir / "features.npy",
            split_dir / "window_indices.npy",
            0,
            min(4, len(indices)),
        )
        assert sample.shape == (min(4, len(indices)), 7, 115)
        assert np.isfinite(sample).all()
        stats = report["split_statistics"][split_name]
        assert stats["window_count"] == len(indices)
        assert stats["day_mask_counts"]["invalid_or_unavailable_position"] == 0
        assert (
            stats["day_mask_counts"]["observed_active_day"]
            == int((mask == DAY_STATUS_ACTIVE).sum())
        )
        assert (
            stats["day_mask_counts"]["observed_zero_activity_day"]
            == int((mask == DAY_STATUS_ZERO_ACTIVITY).sum())
        )
