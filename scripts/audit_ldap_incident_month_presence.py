"""Audit CERT r5.2 insider presence in LDAP at incident boundaries and over time.

This is an extended version of the existing Phase 1 audit. It preserves the
start-month/end-month membership checks and adds each user's first and last
observed LDAP snapshot month, plus a timing classification for the last sighting.

Only insiders.csv and the small monthly LDAP snapshots are read. Large activity
CSV files are not scanned, and source dataset files are never modified.

Expected location: <project_root>/scripts/audit_ldap_incident_month_presence.py
Run from the project root:
    python .\\scripts\\audit_ldap_incident_month_presence.py
"""

from __future__ import annotations

import csv
import json
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_ROOT = PROJECT_ROOT / "data" / "raw"
INSIDERS_FILE = RAW_ROOT / "answers" / "insiders.csv"
LDAP_DIR = RAW_ROOT / "r5.2" / "LDAP"
OUTPUT_FILE = PROJECT_ROOT / "reports" / "phase1_ldap_incident_month_presence.json"

DATE_FORMATS = (
    "%m/%d/%Y %H:%M:%S",
    "%m/%d/%Y %H:%M",
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%d %H:%M",
    "%Y-%m-%d",
)


def normalize_dataset(value: str | None) -> str:
    """Normalize common spellings such as '5.2' and 'r5.2'."""
    normalized = (value or "").strip().lower().replace(" ", "")
    if normalized.startswith("r"):
        normalized = normalized[1:]
    return normalized


def parse_datetime(value: str | None) -> datetime | None:
    """Parse the date formats used in CERT insiders.csv."""
    raw_value = (value or "").strip()
    if not raw_value:
        return None
    for date_format in DATE_FORMATS:
        try:
            return datetime.strptime(raw_value, date_format)
        except ValueError:
            continue
    return None


def find_column(fieldnames: list[str] | None, expected: str) -> str:
    """Resolve a column name without depending on capitalization."""
    if not fieldnames:
        raise ValueError("CSV file has no header row.")
    lookup = {name.strip().lower(): name for name in fieldnames if name}
    actual = lookup.get(expected.lower())
    if actual is None:
        raise ValueError(
            f"Required column '{expected}' was not found. "
            f"Available columns: {fieldnames}"
        )
    return actual


def load_ldap_snapshots() -> dict[str, set[str]]:
    """Load only user IDs from the small monthly LDAP snapshots."""
    if not LDAP_DIR.is_dir():
        raise FileNotFoundError(f"LDAP directory not found: {LDAP_DIR}")

    snapshots: dict[str, set[str]] = {}
    for path in sorted(LDAP_DIR.glob("*.csv")):
        match = re.fullmatch(r"(\d{4}-\d{2})\.csv", path.name)
        if not match:
            continue

        month = match.group(1)
        with path.open("r", encoding="utf-8-sig", newline="") as csv_file:
            reader = csv.DictReader(csv_file)
            user_id_col = find_column(reader.fieldnames, "user_id")
            user_ids = {
                (row.get(user_id_col) or "").strip()
                for row in reader
                if (row.get(user_id_col) or "").strip()
            }
        snapshots[month] = user_ids

    if not snapshots:
        raise FileNotFoundError(
            f"No monthly LDAP CSV snapshots found in: {LDAP_DIR}"
        )
    return snapshots


def check_presence(
    user_id: str,
    month: str | None,
    snapshots: dict[str, set[str]],
) -> str:
    """Return membership status for one user in one monthly snapshot."""
    if not month:
        return "invalid_date"
    month_users = snapshots.get(month)
    if month_users is None:
        return "snapshot_missing"
    return "present" if user_id in month_users else "absent"


def classify_last_presence(
    start_month: str | None,
    end_month: str | None,
    last_ldap_month: str | None,
) -> str:
    """Compare a user's last observed LDAP month with the incident interval.

    Months use YYYY-MM strings, whose lexicographical order is chronological.
    LDAP snapshots are monthly, so this classification does not establish an
    exact account-removal date or an exact employment end date.
    """
    if not start_month or not end_month:
        return "invalid_date"
    if not last_ldap_month:
        return "never_observed_in_ldap"
    if last_ldap_month < start_month:
        return "last_seen_before_incident_start"
    if last_ldap_month > end_month:
        return "last_seen_after_incident_end"
    return "last_seen_within_incident_month_range"


def main() -> int:
    if not INSIDERS_FILE.is_file():
        raise FileNotFoundError(f"Insiders file not found: {INSIDERS_FILE}")

    snapshots = load_ldap_snapshots()
    snapshot_months = sorted(snapshots)
    results: list[dict[str, Any]] = []
    skipped_non_r52 = 0

    with INSIDERS_FILE.open("r", encoding="utf-8-sig", newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        dataset_col = find_column(reader.fieldnames, "dataset")
        scenario_col = find_column(reader.fieldnames, "scenario")
        user_col = find_column(reader.fieldnames, "user")
        start_col = find_column(reader.fieldnames, "start")
        end_col = find_column(reader.fieldnames, "end")

        for row_number, row in enumerate(reader, start=2):
            if normalize_dataset(row.get(dataset_col)) != "5.2":
                skipped_non_r52 += 1
                continue

            user_id = (row.get(user_col) or "").strip()
            start_dt = parse_datetime(row.get(start_col))
            end_dt = parse_datetime(row.get(end_col))
            start_month = start_dt.strftime("%Y-%m") if start_dt else None
            end_month = end_dt.strftime("%Y-%m") if end_dt else None

            start_status = check_presence(user_id, start_month, snapshots)
            end_status = check_presence(user_id, end_month, snapshots)

            # Find all monthly snapshots containing this user. This is a small
            # lookup over at most 18 LDAP snapshots, not a scan of activity logs.
            user_ldap_months = [
                month for month in snapshot_months
                if user_id and user_id in snapshots[month]
            ]
            first_ldap_month = user_ldap_months[0] if user_ldap_months else None
            last_ldap_month = user_ldap_months[-1] if user_ldap_months else None
            last_presence_timing = classify_last_presence(
                start_month,
                end_month,
                last_ldap_month,
            )

            results.append(
                {
                    "source_row": row_number,
                    "dataset": (row.get(dataset_col) or "").strip(),
                    "scenario": (row.get(scenario_col) or "").strip(),
                    "user": user_id,
                    "start": (row.get(start_col) or "").strip(),
                    "start_month": start_month,
                    "start_ldap_status": start_status,
                    "end": (row.get(end_col) or "").strip(),
                    "end_month": end_month,
                    "end_ldap_status": end_status,
                    "first_ldap_month": first_ldap_month,
                    "last_ldap_month": last_ldap_month,
                    "ldap_months_present_count": len(user_ldap_months),
                    "last_presence_timing": last_presence_timing,
                }
            )

    start_counts = Counter(item["start_ldap_status"] for item in results)
    end_counts = Counter(item["end_ldap_status"] for item in results)
    last_presence_counts = Counter(
        item["last_presence_timing"] for item in results
    )

    both_present = sum(
        item["start_ldap_status"] == "present"
        and item["end_ldap_status"] == "present"
        for item in results
    )
    any_absent = sum(
        item["start_ldap_status"] == "absent"
        or item["end_ldap_status"] == "absent"
        for item in results
    )
    any_snapshot_missing = sum(
        item["start_ldap_status"] == "snapshot_missing"
        or item["end_ldap_status"] == "snapshot_missing"
        for item in results
    )
    invalid_date_rows = sum(
        item["start_ldap_status"] == "invalid_date"
        or item["end_ldap_status"] == "invalid_date"
        for item in results
    )

    scenario_breakdown: dict[str, dict[str, int]] = {}
    scenario_groups: dict[str, Counter[str]] = defaultdict(Counter)
    for item in results:
        scenario_groups[item["scenario"]][item["last_presence_timing"]] += 1
    for scenario, counts in sorted(scenario_groups.items()):
        scenario_breakdown[scenario] = dict(sorted(counts.items()))

    report = {
        "audit": "incident_month_ldap_presence",
        "scope": (
            "CERT r5.2 insiders only; start-month/end-month LDAP membership "
            "and first/last observed LDAP snapshot month per user"
        ),
        "source_files": {
            "insiders": str(INSIDERS_FILE),
            "ldap_directory": str(LDAP_DIR),
        },
        "ldap_snapshot_months": snapshot_months,
        "summary": {
            "r52_incident_records_checked": len(results),
            "non_r52_records_skipped": skipped_non_r52,
            "present_in_both_start_and_end_months": both_present,
            "records_absent_in_start_or_end_month": any_absent,
            "records_with_missing_ldap_snapshot": any_snapshot_missing,
            "records_with_unparsed_start_or_end_date": invalid_date_rows,
            "start_month_status_counts": dict(start_counts),
            "end_month_status_counts": dict(end_counts),
            "last_presence_timing_counts": dict(last_presence_counts),
            "scenario_breakdown_by_last_presence_timing": scenario_breakdown,
        },
        "interpretation_note": (
            "LDAP is available as monthly snapshots. First/last observed LDAP "
            "months indicate snapshot membership only; they do not establish "
            "an exact account-removal date or employment end date."
        ),
        "records": results,
    }

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_FILE.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n=== LDAP Incident-Month and Last-Presence Audit ===")
    print(f"LDAP snapshots loaded: {len(snapshots)}")
    print(f"Snapshot range: {min(snapshot_months)} to {max(snapshot_months)}")
    print(f"r5.2 incident records checked: {len(results)}")
    print(f"Non-r5.2 records skipped: {skipped_non_r52}")
    print(f"Present in both start and end months: {both_present}")
    print(f"Absent in start or end month: {any_absent}")
    print(f"Missing LDAP snapshot: {any_snapshot_missing}")
    print(f"Unparsed start/end dates: {invalid_date_rows}")
    print(f"Start-month statuses: {dict(start_counts)}")
    print(f"End-month statuses: {dict(end_counts)}")
    print("Last LDAP presence timing:")
    for label, count in sorted(last_presence_counts.items()):
        print(f"  {label}: {count}")
    print("\nScenario breakdown by last-presence timing:")
    for scenario, counts in sorted(scenario_breakdown.items()):
        print(f"  Scenario {scenario}: {counts}")
    print(f"\nJSON report saved to: {OUTPUT_FILE}")
    print("Source dataset files were not modified.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, csv.Error) as error:
        print(f"AUDIT FAILED: {error}", file=sys.stderr)
        raise SystemExit(1)
