from __future__ import annotations

import sys
from itertools import zip_longest
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from insider_threat_detection.data.feature_engineering import (  # noqa: E402
    DAILY_METADATA_COLUMNS,
    FEATURE_COLUMNS,
    UNDEFINED_RATIO_DEFINITIONS,
    aggregate_daily_user_features,
    apply_undefined_ratio_sentinels,
    run_daily_feature_pipeline,
    source_availability_for_day,
)
from insider_threat_detection.data.sequences import (  # noqa: E402
    complete_daily_user_panel_file,
)


EXPECTED_RATIO_DEFINITIONS = {
    "weekday_off_hours_event_ratio": (
        "weekday_off_hours_event_count",
        "weekday_event_count",
    ),
    "weekend_event_ratio": (
        "weekend_event_count",
        "total_event_count",
    ),
    "weekday_before_work_hours_ratio": (
        "weekday_before_work_hours_event_count",
        "weekday_event_count",
    ),
    "weekday_after_work_hours_ratio": (
        "weekday_after_work_hours_event_count",
        "weekday_event_count",
    ),
    "file_write_to_open_ratio": ("file_write_count", "file_open_count"),
    "file_removable_activity_ratio": (
        "file_removable_activity_count",
        "file_event_count",
    ),
    "email_send_receive_ratio": ("email_send_count", "email_receive_count"),
    "email_attachment_ratio": (
        "emails_with_attachments_count",
        "email_event_count",
    ),
    "http_unique_host_ratio": ("unique_host_count", "http_request_count"),
}


def test_ratio_definitions_and_zero_nonzero_denominators():
    assert UNDEFINED_RATIO_DEFINITIONS == EXPECTED_RATIO_DEFINITIONS

    required_columns = {
        column
        for numerator, denominator in EXPECTED_RATIO_DEFINITIONS.values()
        for column in (numerator, denominator)
    }
    values = {column: [2.0, 2.0] for column in required_columns}
    for _, denominator in EXPECTED_RATIO_DEFINITIONS.values():
        values[denominator] = [0.0, 4.0]
    for ratio in EXPECTED_RATIO_DEFINITIONS:
        values[ratio] = [0.0, 0.0]
    values["unrelated_feature"] = [19.0, 23.0]
    original = pd.DataFrame(values)

    transformed = apply_undefined_ratio_sentinels(original)

    for ratio in EXPECTED_RATIO_DEFINITIONS:
        np.testing.assert_array_equal(
            transformed[ratio].to_numpy(),
            np.array([-1.0, 0.5]),
        )
    np.testing.assert_array_equal(
        transformed["unrelated_feature"].to_numpy(),
        original["unrelated_feature"].to_numpy(),
    )
    assert original["weekend_event_ratio"].tolist() == [0.0, 0.0]


def test_ratio_transform_rejects_missing_components():
    with pytest.raises(ValueError, match="Missing columns required"):
        apply_undefined_ratio_sentinels(
            pd.DataFrame({"weekend_event_ratio": [0.0]})
        )


@pytest.mark.parametrize("split", ("train", "validation", "test"))
def test_transformed_regular_panel_matches_ratiofixed_reference(split):
    regular = ROOT / "data" / "interim" / f"cert_r52_{split}_panel.csv.gz"
    reference = (
        ROOT
        / "data"
        / "interim"
        / f"cert_r52_{split}_panel_ratiofixed.csv.gz"
    )
    missing = [
        path.relative_to(ROOT).as_posix()
        for path in (regular, reference)
        if not path.is_file()
    ]
    if missing:
        pytest.skip(
            "Local generated ratiofixed reference panel artifacts are absent: "
            + ", ".join(missing)
        )

    regular_chunks = pd.read_csv(
        regular,
        compression="infer",
        chunksize=50_000,
    )
    reference_chunks = pd.read_csv(
        reference,
        compression="infer",
        chunksize=50_000,
    )

    compared_rows = 0
    for regular_chunk, reference_chunk in zip_longest(
        regular_chunks,
        reference_chunks,
    ):
        assert regular_chunk is not None
        assert reference_chunk is not None
        pd.testing.assert_frame_equal(
            apply_undefined_ratio_sentinels(regular_chunk),
            reference_chunk,
            check_exact=True,
        )
        compared_rows += len(regular_chunk)

    assert compared_rows > 0


def _event_rows(
    user: str,
    day: str,
    hour: int,
    source: str,
    event_type: str,
    pc: str = "PC1",
    **extra: object,
) -> dict[str, object]:
    row: dict[str, object] = {
        "user_id": user,
        "timestamp": pd.Timestamp(f"{day} {hour:02d}:00:00"),
        "pc_id": pc,
        "source": source,
        "event_type": event_type,
    }
    row.update(extra)
    return row


def _availability(days: list[str], sources: tuple[str, ...] = (
    "logon", "device", "file", "email", "http"
)) -> dict[str, set[pd.Timestamp]]:
    return {
        source: {pd.Timestamp(day) for day in days}
        for source in sources
    }


def _write_raw_source_files(root: Path, *, include_future: bool) -> None:
    root.mkdir(parents=True, exist_ok=True)
    day1 = "01/02/2024 09:00:00"
    day2 = "01/03/2024 10:00:00"
    day3 = "01/04/2024 11:00:00"
    future_day = "01/05/2024 12:00:00"

    logon_rows = [
        ("l1", day1, "u_isolation", "PC1", "logon"),
        ("l2", day2, "u_isolation", "PC1", "logoff"),
        ("l3", day3, "u_other", "PC2", "logon"),
    ]
    device_rows = [
        ("d1", day1, "u_isolation", "PC1", "C:\\a.txt;D:\\b.pdf", "connect"),
    ]
    file_rows = [
        ("f1", day1, "u_isolation", "PC1", "C:\\work\\report.pdf", "file open", "False", "False", ""),
    ]
    email_rows = [
        ("e1", day1, "u_isolation", "PC1", "a@example.com;b@example.com", "", "", "sender@example.com", "send", "100", "x.pdf", ""),
    ]
    http_rows = [
        ("h1", day1, "u_isolation", "PC1", "https://Example.com/path", ""),
        ("h2", day2, "u_isolation", "PC1", "https://Example.com/other", ""),
    ]
    if include_future:
        logon_rows.extend([
            ("l5", day3, "u_new", "PC3", "logon"),
            ("l4", future_day, "u_isolation", "PC9", "logon"),
        ])
        http_rows.append(("h3", future_day, "u_isolation", "PC9", "https://future.example/x", ""))

    pd.DataFrame(
        logon_rows,
        columns=["id", "date", "user", "pc", "activity"],
    ).to_csv(root / "logon.csv", index=False)
    pd.DataFrame(
        device_rows,
        columns=["id", "date", "user", "pc", "file_tree", "activity"],
    ).to_csv(root / "device.csv", index=False)
    pd.DataFrame(
        file_rows,
        columns=[
            "id", "date", "user", "pc", "filename", "activity",
            "to_removable_media", "from_removable_media", "content",
        ],
    ).to_csv(root / "file.csv", index=False)
    pd.DataFrame(
        email_rows,
        columns=[
            "id", "date", "user", "pc", "to", "cc", "bcc", "from",
            "activity", "size", "attachments", "content",
        ],
    ).to_csv(root / "email.csv", index=False)
    pd.DataFrame(
        http_rows,
        columns=["id", "date", "user", "pc", "url", "content"],
    ).to_csv(root / "http.csv", index=False)


def test_future_leakage_invariance_features_and_panel(tmp_path):
    base_rows = [
        _event_rows("u1", f"2024-01-{day:02d}", 9 + day % 8, "logon", "logon", pc=f"PC{day % 2}")
        for day in range(1, 9)
    ]
    base_rows.extend([
        _event_rows("u1", "2024-01-02", 14, "http", "request", url="https://a.example/1"),
        _event_rows("u1", "2024-01-05", 15, "file", "file open", filename="C:\\x\\a.pdf"),
    ])
    future_rows = [
        _event_rows("u1", "2024-01-09", 20, "logon", "logon", pc="PC9"),
        _event_rows("u1", "2024-01-10", 21, "http", "request", pc="PC9", url="https://future.example/x"),
        _event_rows("u_new", "2024-01-10", 22, "email", "send", to="a@example.com", size="5"),
    ]
    availability = _availability([f"2024-01-{day:02d}" for day in range(1, 11)])

    base_events = pd.DataFrame(base_rows)
    future_events = pd.DataFrame([*base_rows, *future_rows])

    base_daily = aggregate_daily_user_features(
        base_events, source_availability=availability
    )
    future_daily = aggregate_daily_user_features(
        future_events, source_availability=availability
    )
    cutoff = pd.Timestamp("2024-01-08")
    base_daily["date"] = pd.to_datetime(base_daily["date"])
    future_daily["date"] = pd.to_datetime(future_daily["date"])
    pd.testing.assert_frame_equal(
        base_daily.loc[base_daily["date"] <= cutoff].reset_index(drop=True),
        future_daily.loc[future_daily["date"] <= cutoff].reset_index(drop=True),
    )

    # Panel completion must also be invariant for rows on or before cutoff.
    panel_input_full = tmp_path / "full.csv.gz"
    panel_input_base = tmp_path / "base.csv.gz"
    future_daily.to_csv(panel_input_full, index=False)
    base_daily.to_csv(panel_input_base, index=False)
    panel_full = tmp_path / "panel_full.csv.gz"
    panel_base = tmp_path / "panel_base.csv.gz"
    complete_daily_user_panel_file(
        panel_input_full, panel_full, source_availability=availability
    )
    complete_daily_user_panel_file(
        panel_input_base, panel_base, source_availability=availability
    )
    full_frame = pd.read_csv(panel_full)
    base_frame = pd.read_csv(panel_base)
    full_frame["date"] = pd.to_datetime(full_frame["date"])
    base_frame["date"] = pd.to_datetime(base_frame["date"])
    full_early = full_frame.loc[full_frame["date"] <= cutoff].reset_index(drop=True)
    base_early = base_frame.loc[base_frame["date"] <= cutoff].reset_index(drop=True)
    pd.testing.assert_frame_equal(full_early, base_early)


def test_user_isolation_and_source_key_alignment():
    days = ["2024-01-01", "2024-01-02"]
    availability = _availability(days)
    u1_events = pd.DataFrame([
        _event_rows("u1", "2024-01-01", 9, "logon", "logon", pc="PC1"),
        _event_rows("u1", "2024-01-01", 17, "logon", "logoff", pc="PC1"),
        _event_rows(
            "u1", "2024-01-01", 10, "device", "connect",
            file_tree="C:\\a.txt;D:\\b.pdf",
        ),
        _event_rows(
            "u1", "2024-01-01", 11, "file", "file open",
            filename="C:\\secret\\report.pdf",
            to_removable_media="False", from_removable_media="False",
        ),
        _event_rows(
            "u1", "2024-01-01", 12, "email", "send",
            to="a@example.com;b@example.com", cc="", bcc="",
            sender="sender@example.com", size="100",
            attachments="x.pdf;y.doc",
        ),
        _event_rows(
            "u1", "2024-01-01", 13, "http", "request",
            url="https://Example.com/path?x=1",
        ),
    ])
    u2_events = pd.DataFrame([
        _event_rows("u2", "2024-01-01", 15, "http", "request", pc="OTHERPC",
                    url="https://other.example/z"),
        _event_rows("u2", "2024-01-02", 16, "email", "receive", pc="OTHERPC",
                    to="u2@example.com", sender="x@example.com", size="999"),
    ])
    combined = aggregate_daily_user_features(
        pd.concat([u1_events, u2_events], ignore_index=True),
        source_availability=availability,
    )
    u1_alone = aggregate_daily_user_features(
        u1_events, source_availability=availability
    )
    combined_u1 = combined.loc[combined["user_id"].eq("u1")].reset_index(drop=True)
    pd.testing.assert_frame_equal(combined_u1, u1_alone)

    # Changing another user's behavior must not alter u1 features.
    u2_changed = u2_events.copy()
    u2_changed["pc_id"] = "CHANGEDPC"
    u2_changed["url"] = "https://changed.example/q"
    changed = aggregate_daily_user_features(
        pd.concat([u1_events, u2_changed], ignore_index=True),
        source_availability=availability,
    )
    changed_u1 = changed.loc[changed["user_id"].eq("u1")].reset_index(drop=True)
    pd.testing.assert_frame_equal(combined_u1, changed_u1)

    row = u1_alone.iloc[0]
    assert row["total_event_count"] == 6
    assert row["logon_event_count"] == 2
    assert row["device_event_count"] == 1
    assert row["file_event_count"] == 1
    assert row["email_event_count"] == 1
    assert row["http_event_count"] == 1
    assert row["logon_count"] == 1
    assert row["logoff_count"] == 1
    assert row["device_connect_count"] == 1
    assert row["file_open_count"] == 1
    assert row["file_pdf_count"] == 1
    assert row["email_send_count"] == 1
    assert row["email_to_recipient_count"] == 2
    assert row["total_attachment_count"] == 2
    assert row["multi_recipient_email_count"] == 1
    assert row["http_unique_host_count"] == 1
    assert row["active_source_count"] == 5
    for source in ("logon", "device", "file", "email", "http"):
        assert row[f"has_{source}_events"] == 1
        assert row[f"{source}_source_available"] == 1
        assert row[f"has_{source}_events"] in (0, 1, True, False)

    # Raw PII-like text must never appear as emitted feature columns or values.
    emitted = set(u1_alone.columns)
    for forbidden in ("content", "filename", "url", "to", "cc", "bcc", "sender", "file_tree"):
        assert forbidden not in emitted
    text_values = u1_alone.astype(str).to_numpy().ravel().tolist()
    for raw_value in ("a@example.com", "Example.com", "report.pdf", "secret"):
        assert not any(raw_value in value for value in text_values)


def test_panel_completion_distinguishes_zero_activity_missing_source_and_not_yet_observed(tmp_path):
    availability = {
        "logon": {pd.Timestamp("2024-01-01"), pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-03")},
        "device": {pd.Timestamp("2024-01-01"), pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-03")},
        "file": {pd.Timestamp("2024-01-01"), pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-03")},
        "email": {pd.Timestamp("2024-01-01"), pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-03")},
        "http": {pd.Timestamp("2024-01-01"), pd.Timestamp("2024-01-03")},
    }
    events = pd.DataFrame([
        _event_rows("u1", "2024-01-01", 9, "logon", "logon"),
        _event_rows("u1", "2024-01-03", 10, "logon", "logon"),
        _event_rows("u2", "2024-01-03", 11, "logon", "logon"),
    ])
    active = aggregate_daily_user_features(events, source_availability=availability)
    active_path = tmp_path / "active.csv.gz"
    panel_path = tmp_path / "panel.csv.gz"
    active.to_csv(active_path, index=False)
    summary = complete_daily_user_panel_file(
        active_path, panel_path, source_availability=availability
    )
    panel = pd.read_csv(panel_path)
    panel["date"] = pd.to_datetime(panel["date"])
    assert summary["total_calendar_user_day_rows"] == len(panel) == 4
    # Day 1: only u1 observed; u2 is not yet observed and has no row.
    day1 = panel.loc[panel["date"].eq(pd.Timestamp("2024-01-01"))]
    assert day1["user_id"].tolist() == ["u1"]
    # Day 2: u1 zero-activity row; source availability is explicit and http unavailable.
    day2 = panel.loc[panel["date"].eq(pd.Timestamp("2024-01-02"))].iloc[0]
    assert day2["user_id"] == "u1"
    assert day2["has_observed_events"] == 0
    assert day2["logon_source_available"] == 1
    assert day2["http_source_available"] == 0
    assert day2["has_logon_events"] == 0
    assert day2["prior_active_days"] == 1
    assert day2["has_prior_active_history"] == 1
    assert day2["has_sufficient_personal_history"] == 0
    assert day2["total_event_count_deviation"] == 0
    assert day2["day_of_week_sin"] == np.sin(
        2 * np.pi * pd.Timestamp("2024-01-02").day_of_week / 7.0
    )
    # Day 3: both active; u2 has no earlier invented rows.
    day3 = panel.loc[panel["date"].eq(pd.Timestamp("2024-01-03"))]
    assert day3["user_id"].tolist() == ["u1", "u2"]
    assert day3.loc[day3["user_id"].eq("u2"), "prior_active_days"].iloc[0] == 0

    # Duplicate active user-days are rejected rather than silently aggregated.
    duplicated = pd.concat([active, active.iloc[[0]]], ignore_index=True)
    duplicated = duplicated.sort_values(["date", "user_id"], kind="stable")
    dup_input = tmp_path / "duplicate.csv.gz"
    duplicated.to_csv(dup_input, index=False)
    with pytest.raises(ValueError, match="Duplicate active user-day"):
        complete_daily_user_panel_file(
            dup_input, tmp_path / "dup_panel.csv.gz",
            source_availability=availability,
        )


def test_personal_history_support_and_causal_deviation():
    days = [f"2024-01-{day:02d}" for day in range(1, 8)]
    availability = _availability(days)
    rows = []
    for day_number in range(1, 6):
        day = f"2024-01-{day_number:02d}"
        rows.append(_event_rows("u1", day, 9, "logon", "logon"))
    rows.append(_event_rows("u1", "2024-01-06", 9, "logon", "logon"))
    rows.extend([
        _event_rows("u1", "2024-01-06", 10, "logon", "logon"),
        _event_rows("u1", "2024-01-06", 11, "logon", "logon"),
    ])
    features = aggregate_daily_user_features(
        pd.DataFrame(rows), source_availability=availability
    )
    features["date"] = pd.to_datetime(features["date"])
    ordered = features.sort_values("date").reset_index(drop=True)
    assert ordered["prior_active_days"].tolist() == [0, 1, 2, 3, 4, 5]
    assert ordered["has_sufficient_personal_history"].tolist() == [0, 0, 0, 0, 0, 1]
    # First five active days have insufficient personal history -> zero deviation.
    assert (ordered.loc[:4, "total_event_count_deviation"] == 0).all()
    # Day 6 has five strictly prior active days and a larger log count -> nonzero.
    assert ordered.loc[5, "total_event_count_deviation"] != 0


def test_label_independence_absent_or_ignored_answers(tmp_path):
    raw_without = tmp_path / "raw_without"
    raw_with = tmp_path / "raw_with"
    _write_raw_source_files(raw_without, include_future=False)
    _write_raw_source_files(raw_with, include_future=False)
    answers_dir = raw_with / "answers"
    answers_dir.mkdir()
    (answers_dir / "insiders.csv").write_text(
        "user,start,end\nemail,01/01/2024,12/31/2024\n",
        encoding="utf-8",
    )
    availability = _availability(["2024-01-02", "2024-01-03", "2024-01-04"])
    output_without = tmp_path / "features_without.csv.gz"
    output_with = tmp_path / "features_with.csv.gz"
    summary_without = run_daily_feature_pipeline(
        dataset_dir=raw_without,
        output_path=output_without,
        chunksize=100,
        source_availability=availability,
    )
    summary_with = run_daily_feature_pipeline(
        dataset_dir=raw_with,
        output_path=output_with,
        chunksize=100,
        source_availability=availability,
    )
    assert summary_without["feature_columns"] == summary_with["feature_columns"]
    assert summary_without["labels_accessed"] is False
    assert summary_with["labels_accessed"] is False
    assert summary_with["answers_directory_accessed"] is False
    frame_without = pd.read_csv(output_without)
    frame_with = pd.read_csv(output_with)
    pd.testing.assert_frame_equal(frame_without, frame_with)
    forbidden = {
        "label", "labels", "scenario", "insider", "is_insider",
        "is_anomaly", "anomaly_label", "attack_label", "ground_truth",
    }
    assert forbidden.isdisjoint({column.lower() for column in frame_with.columns})


def test_layer2_feature_groups_partition_canonical_behavioral_schema():
    import yaml

    contract_path = ROOT / "configs" / "experiment_contract.yaml"
    contract = yaml.safe_load(contract_path.read_text(encoding="utf-8"))
    retained = contract["layer1_representation"]["retained_feature_columns"]
    layer2 = contract["layer2"]["input"]
    groups = layer2["feature_groups"]

    expected_counts = {
        "general": 7,
        "hourly_pattern": 12,
        "logon": 12,
        "device": 17,
        "file": 25,
        "email": 25,
        "http": 14,
    }
    assert set(groups) == set(expected_counts)
    assert len(groups) == 7
    for group_name, expected_count in expected_counts.items():
        features = groups[group_name]["features"]
        assert groups[group_name]["expected_count"] == expected_count
        assert len(features) == expected_count
        assert len(set(features)) == expected_count
        assert [f for f in retained if f in set(features)] == features

    all_group_features = [
        feature
        for group_name in expected_counts
        for feature in groups[group_name]["features"]
    ]
    assert len(all_group_features) == 112
    assert len(set(all_group_features)) == 112
    assert all(feature in retained for feature in all_group_features)
    assert all(retained.count(feature) == 1 for feature in all_group_features)
    for feature in all_group_features:
        assert sum(
            feature in set(groups[group_name]["features"])
            for group_name in expected_counts
        ) == 1

    context = layer2["context_features"]
    assert context == ["is_weekend", "day_of_week_sin", "day_of_week_cos"]
    assert len(context) == 3
    assert all(feature in retained for feature in context)
    assert set(context).isdisjoint(all_group_features)
    for group_name in expected_counts:
        assert set(groups[group_name]["features"]).isdisjoint(context)

    assert set(all_group_features) | set(context) == set(retained)
    assert len(retained) == 115
    assert len(set(retained)) == 115
    assert layer2["input_feature_count"] == 115
    assert layer2["behavioral_feature_count"] == 112
    assert layer2["context_feature_count"] == 3

    # Canonical order is the frozen retained list; the live Layer 1 code order
    # agrees exactly after excluding the dropped constant file_other_count.
    assert retained == [f for f in FEATURE_COLUMNS if f != "file_other_count"]
    assert layer2["context_features_are_input_only"] is True
    assert layer2["context_features_excluded_from_loss_and_score_1"] is True
    layer2_full = contract["layer2"]
    assert layer2_full["loss"]["context_features_excluded"] is True
    assert layer2_full["loss"]["activity_weighting"]["context_features_weight"] == 0.0
    assert layer2_full["score_1"]["groups"] == (
        "all seven behavioral feature groups with equal group weight via "
        "arithmetic mean of per-group mean Huber errors"
    )


def test_local_phase2_preprocessing_report_matches_contract_schema():
    import json
    import yaml

    report_path = ROOT / "data" / "interim" / "phase2_preprocessing_report.json"
    if not report_path.is_file():
        pytest.skip(
            "Local generated Phase 2 preprocessing report is absent; schema "
            "tests run independently from this integration artifact."
        )
    contract = yaml.safe_load(
        (ROOT / "configs" / "experiment_contract.yaml").read_text(encoding="utf-8")
    )
    retained = contract["layer1_representation"]["retained_feature_columns"]
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["retained_features"] == retained


def test_source_availability_metadata_distinguishes_all_one_missing_and_partial_time():
    day1 = pd.Timestamp("2024-01-01")
    day2 = pd.Timestamp("2024-01-02")
    day3 = pd.Timestamp("2024-01-03")
    availability = {
        "logon": {day1, day3},
        "device": {day1, day3},
        "file": {day1, day3},
        "email": {day1, day3},
        "http": {day1},
    }
    assert source_availability_for_day(day1, availability) == {
        "logon": 1, "device": 1, "file": 1, "email": 1, "http": 1,
    }
    assert source_availability_for_day(day2, availability) == {
        "logon": 0, "device": 0, "file": 0, "email": 0, "http": 0,
    }
    assert source_availability_for_day(day3, availability) == {
        "logon": 1, "device": 1, "file": 1, "email": 1, "http": 0,
    }


def test_source_availability_metadata_is_required_not_assumed_all_available():
    events = pd.DataFrame([
        _event_rows("u1", "2024-01-01", 9, "logon", "logon"),
        _event_rows("u1", "2024-01-01", 10, "http", "request", url="https://a.example/"),
    ])
    with pytest.raises(ValueError, match="Authoritative source_availability"):
        aggregate_daily_user_features(events, source_availability=None)
    availability = _availability(["2024-01-01"])
    features = aggregate_daily_user_features(events, source_availability=availability)
    row = features.iloc[0]
    assert row["logon_event_count"] == 1
    assert row["http_event_count"] == 1
    assert row["email_event_count"] == 0
    assert row["has_email_events"] == 0
    assert row["email_source_available"] == 1
    assert len(features.columns) == len(DAILY_METADATA_COLUMNS) + len(FEATURE_COLUMNS)
