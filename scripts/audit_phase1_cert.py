"""
Phase 1 CERT r5.2 dataset audit.

Run from the project root:
    python scripts/audit_phase1_cert.py

The script reads source files only and writes:
    reports/phase1_audit_report.json

It streams CSV rows; it does not load large CSV files into memory.
It does not modify the dataset or train a model.
"""
from __future__ import annotations

import csv
import json
import re
import sqlite3
import tempfile
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
RELEASE = RAW / "r5.2"
ANSWERS = RAW / "answers"
OUT = ROOT / "reports" / "phase1_audit_report.json"

DATE_FORMATS = (
    "%m/%d/%Y %H:%M:%S",
    "%m/%d/%Y %H:%M",
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%d %H:%M",
    "%Y-%m-%d",
)

def parse_datetime(value: str | None) -> datetime | None:
    if not value:
        return None
    value = value.strip()
    for fmt in DATE_FORMATS:
        try:
            return datetime.strptime(value, fmt)
        except ValueError:
            pass
    return None

def norm_header(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", (value or "").strip().lower()).strip("_")

def pick_column(headers: list[str], candidates: tuple[str, ...]) -> str | None:
    normalized = {norm_header(h): h for h in headers}
    for candidate in candidates:
        if candidate in normalized:
            return normalized[candidate]
    return None

def safe_int(value: Any) -> int | None:
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return None

def scan_csv(path: Path, check_id_duplicates: bool = True) -> dict[str, Any]:
    result: dict[str, Any] = {
        "file": str(path.relative_to(ROOT)),
        "size_bytes": path.stat().st_size,
        "readable": True,
        "row_count": 0,
        "headers": [],
        "blank_counts": {},
        "malformed_rows": 0,
        "timestamp_column": None,
        "unparsed_timestamp_count": 0,
        "timestamp_min": None,
        "timestamp_max": None,
        "id_column": None,
        "duplicate_id_count": None,
    }
    if path.stat().st_size == 0:
        result["readable"] = False
        result["error"] = "File is empty."
        return result

    # A temporary on-disk SQLite index avoids keeping every event ID in RAM.
    db_path = None
    conn = None
    try:
        with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as f:
            reader = csv.reader(f)
            headers = next(reader, None)
            if not headers:
                result["readable"] = False
                result["error"] = "No CSV header found."
                return result
            headers = [h.strip() for h in headers]
            result["headers"] = headers
            result["blank_counts"] = {h: 0 for h in headers}

            date_col = pick_column(headers, ("date", "datetime", "timestamp", "time"))
            id_col = pick_column(headers, ("id", "event_id", "eventid"))
            result["timestamp_column"] = date_col
            result["id_column"] = id_col

            if check_id_duplicates and id_col:
                tmp = tempfile.NamedTemporaryFile(prefix="cert_audit_", suffix=".sqlite", delete=False)
                db_path = Path(tmp.name)
                tmp.close()
                conn = sqlite3.connect(str(db_path))
                conn.execute("PRAGMA journal_mode=OFF")
                conn.execute("PRAGMA synchronous=OFF")
                conn.execute("CREATE TABLE ids (value TEXT PRIMARY KEY)")
            id_index = headers.index(id_col) if id_col in headers else None
            date_index = headers.index(date_col) if date_col in headers else None

            batch: list[tuple[str]] = []
            duplicate_count = 0
            min_dt: datetime | None = None
            max_dt: datetime | None = None

            for row in reader:
                if len(row) != len(headers):
                    result["malformed_rows"] += 1
                    # Still count the physical data row, but avoid unsafe column indexing.
                    result["row_count"] += 1
                    continue
                result["row_count"] += 1
                for i, value in enumerate(row):
                    if not value.strip():
                        result["blank_counts"][headers[i]] += 1

                if date_index is not None:
                    raw_dt = row[date_index].strip()
                    if raw_dt:
                        dt = parse_datetime(raw_dt)
                        if dt is None:
                            result["unparsed_timestamp_count"] += 1
                        else:
                            min_dt = dt if min_dt is None or dt < min_dt else min_dt
                            max_dt = dt if max_dt is None or dt > max_dt else max_dt

                if conn is not None and id_index is not None:
                    value = row[id_index].strip()
                    if value:
                        batch.append((value,))
                    if len(batch) >= 5000:
                        before = conn.total_changes
                        conn.executemany("INSERT OR IGNORE INTO ids(value) VALUES (?)", batch)
                        duplicate_count += len(batch) - (conn.total_changes - before)
                        conn.commit()
                        batch.clear()

            if conn is not None and batch:
                before = conn.total_changes
                conn.executemany("INSERT OR IGNORE INTO ids(value) VALUES (?)", batch)
                duplicate_count += len(batch) - (conn.total_changes - before)
                conn.commit()

            result["duplicate_id_count"] = duplicate_count if conn is not None else None
            result["timestamp_min"] = min_dt.isoformat(sep=" ") if min_dt else None
            result["timestamp_max"] = max_dt.isoformat(sep=" ") if max_dt else None
    except Exception as exc:
        result["readable"] = False
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        if conn is not None:
            conn.close()
        if db_path is not None:
            try:
                db_path.unlink(missing_ok=True)
            except OSError:
                pass
    return result

def load_ldap_snapshots(ldap_dir: Path) -> tuple[list[dict[str, Any]], dict[str, set[str]]]:
    summaries: list[dict[str, Any]] = []
    ids_by_month: dict[str, set[str]] = {}
    files = sorted(ldap_dir.glob("*.csv"))
    for path in files:
        month = path.stem
        ids: set[str] = set()
        rows = 0
        duplicate_ids = 0
        try:
            with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as f:
                reader = csv.DictReader(f)
                user_col = pick_column(reader.fieldnames or [], ("user_id", "userid", "user"))
                if not user_col:
                    summaries.append({"file": str(path.relative_to(ROOT)), "error": "No user_id column"})
                    continue
                for row in reader:
                    rows += 1
                    user_id = (row.get(user_col) or "").strip()
                    if user_id:
                        if user_id in ids:
                            duplicate_ids += 1
                        ids.add(user_id)
            ids_by_month[month] = ids
            summaries.append({
                "month": month,
                "file": str(path.relative_to(ROOT)),
                "row_count": rows,
                "unique_user_ids": len(ids),
                "duplicate_user_id_rows": duplicate_ids,
            })
        except Exception as exc:
            summaries.append({"month": month, "file": str(path.relative_to(ROOT)), "error": f"{type(exc).__name__}: {exc}"})
    return summaries, ids_by_month

def audit_insiders(path: Path, ids_by_month: dict[str, set[str]]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "file_exists": path.exists(),
        "record_count": 0,
        "unique_users": 0,
        "scenario_counts": {},
        "users_found_in_any_ldap_snapshot": None,
        "users_missing_from_all_ldap_snapshots": None,
        "records_with_unparseable_start": 0,
        "records_with_unparseable_end": 0,
        "records_user_absent_from_start_month_ldap": None,
        "records_user_absent_from_end_month_ldap": None,
        "referenced_observable_files": {"found": 0, "missing": 0, "missing_examples": []},
        "schema": [],
        "error": None,
    }
    if not path.exists():
        out["error"] = f"Not found: {path}"
        return out

    users: set[str] = set()
    scenarios: Counter[str] = Counter()
    found_any: set[str] = set()
    missing_any: set[str] = set()
    absent_start = 0
    absent_end = 0
    start_bad = 0
    end_bad = 0
    found_files = 0
    missing_files = 0
    missing_examples: list[str] = []

    try:
        with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as f:
            reader = csv.DictReader(f)
            headers = reader.fieldnames or []
            out["schema"] = headers
            dataset_col = pick_column(headers, ("dataset", "release", "dataset_release"))
            user_col = pick_column(headers, ("user", "user_id", "userid", "username"))
            scenario_col = pick_column(headers, ("scenario", "scenario_id", "red_team_scenario"))
            start_col = pick_column(headers, ("start", "start_time", "starttime", "start_date"))
            end_col = pick_column(headers, ("end", "end_time", "endtime", "end_date"))
            file_col = pick_column(headers, ("file", "filename", "observable_file", "observables"))

            for row in reader:
                dataset = (row.get(dataset_col) or "").strip().lower() if dataset_col else ""
                if dataset and dataset not in ("5.2", "r5.2", "release 5.2", "release5.2"):
                    continue
                out["record_count"] += 1
                user = (row.get(user_col) or "").strip() if user_col else ""
                scenario = (row.get(scenario_col) or "").strip() if scenario_col else "unknown"
                if user:
                    users.add(user)
                    if any(user in month_ids for month_ids in ids_by_month.values()):
                        found_any.add(user)
                    else:
                        missing_any.add(user)
                scenarios[scenario] += 1

                start_dt = parse_datetime(row.get(start_col) if start_col else None)
                end_dt = parse_datetime(row.get(end_col) if end_col else None)
                if start_col and not start_dt:
                    start_bad += 1
                if end_col and not end_dt:
                    end_bad += 1
                if user and start_dt:
                    month = start_dt.strftime("%Y-%m")
                    if month in ids_by_month and user not in ids_by_month[month]:
                        absent_start += 1
                if user and end_dt:
                    month = end_dt.strftime("%Y-%m")
                    if month in ids_by_month and user not in ids_by_month[month]:
                        absent_end += 1

                if file_col:
                    observable = (row.get(file_col) or "").strip()
                    if observable:
                        candidate = (ANSWERS / observable)
                        if candidate.exists():
                            found_files += 1
                        else:
                            # Some manifests store a relative path from answers or a basename.
                            alternatives = list(ANSWERS.rglob(Path(observable).name)) if Path(observable).name else []
                            if alternatives:
                                found_files += 1
                            else:
                                missing_files += 1
                                if len(missing_examples) < 10:
                                    missing_examples.append(observable)

        out.update({
            "unique_users": len(users),
            "scenario_counts": dict(sorted(scenarios.items())),
            "users_found_in_any_ldap_snapshot": len(found_any),
            "users_missing_from_all_ldap_snapshots": len(missing_any),
            "records_with_unparseable_start": start_bad,
            "records_with_unparseable_end": end_bad,
            "records_user_absent_from_start_month_ldap": absent_start,
            "records_user_absent_from_end_month_ldap": absent_end,
            "referenced_observable_files": {
                "found": found_files,
                "missing": missing_files,
                "missing_examples": missing_examples,
            },
        })
    except Exception as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
    return out

def main() -> None:
    report: dict[str, Any] = {
        "report_type": "CERT r5.2 Phase 1 dataset audit",
        "generated_at_local": datetime.now().isoformat(timespec="seconds"),
        "project_root": str(ROOT),
        "scope": {
            "release_directory": str(RELEASE),
            "answers_directory": str(ANSWERS),
            "source_files_modified": False,
            "labels_used_for_model_training": False,
        },
        "warnings": [],
    }

    if not RELEASE.exists():
        report["error"] = f"Release folder not found: {RELEASE}"
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Release folder not found. Report written to: {OUT}")
        return

    csv_files = sorted(p for p in RELEASE.glob("*.csv") if p.is_file())
    report["main_csv_files"] = [scan_csv(path) for path in csv_files]

    ldap_dir = RELEASE / "LDAP"
    ldap_summaries, ids_by_month = load_ldap_snapshots(ldap_dir) if ldap_dir.exists() else ([], {})
    report["ldap"] = {
        "snapshot_count": len(ldap_summaries),
        "snapshots": ldap_summaries,
        "first_to_last_user_count_changes": [],
    }
    previous: set[str] | None = None
    for month in sorted(ids_by_month):
        current = ids_by_month[month]
        if previous is not None:
            report["ldap"]["first_to_last_user_count_changes"].append({
                "month": month,
                "new_user_ids_vs_previous_snapshot": len(current - previous),
                "no_longer_present_vs_previous_snapshot": len(previous - current),
            })
        previous = current

    report["answers"] = {
        "directory_exists": ANSWERS.exists(),
        "top_level_files": sorted(p.name for p in ANSWERS.iterdir()) if ANSWERS.exists() else [],
        "insiders": audit_insiders(ANSWERS / "insiders.csv", ids_by_month),
    }

    if not csv_files:
        report["warnings"].append("No top-level CSV files found in data/raw/r5.2.")
    if not ids_by_month:
        report["warnings"].append("No LDAP monthly snapshots were successfully read.")
    if report["answers"]["insiders"].get("error"):
        report["warnings"].append("insiders.csv could not be fully audited; inspect answers.insiders.error.")
    report["notes"] = [
        "Blank values are counted as empty strings; semantic missing-value conventions need domain review.",
        "Timestamp parsing uses common CERT date formats; unparsed values are reported.",
        "The audit report may contain file paths and schema metadata, but does not copy event content.",
        "Answers are used only for dataset audit and later evaluation, never as model-training inputs.",
    ]

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Audit complete. Report: {OUT}")
    print(f"Main CSVs scanned: {len(csv_files)}")
    print(f"LDAP snapshots scanned: {len(ldap_summaries)}")
    print(f"Insider records in selected release: {report['answers']['insiders'].get('record_count')}")
    print("Source data was not modified.")

if __name__ == "__main__":
    main()
