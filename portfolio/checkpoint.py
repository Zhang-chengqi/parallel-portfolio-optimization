"""Helpers for resuming CSV benchmark sweeps row by row."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterable, Sequence


def completed_keys(path: str | Path, fields: Sequence[str]) -> set[tuple[str, ...]]:
    """Return rows that are both non-empty and semantically successful."""
    csv_path = Path(path)
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        return set()
    with open(csv_path, encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            return set()
        missing = [field for field in fields if field not in reader.fieldnames]
        if missing:
            return set()
        completed = set()
        for row in reader:
            incomplete = False
            for field in fields:
                value = row.get(field)
                if (
                    value is None
                    or str(value).strip() == ""
                    or str(value).strip().lower() in ("n/a", "na", "nan")
                ):
                    incomplete = True
                    break
            if incomplete:
                continue
            run_status = str(row.get("run_status", "")).strip().lower()
            if run_status and run_status not in ("completed", "solved", "ok"):
                continue
            solver_status = str(row.get("solver_status", "")).strip().lower()
            if solver_status in {
                "error", "failed", "timeout", "max_iter", "max_outer",
                "not_optimal", "unknown", "unsolved", "n/a", "nan",
            }:
                continue
            requested_value = row.get(
                "requested_runs",
                row.get("repeats", row.get("runs")),
            )
            valid_fields = [
                key for key in row
                if key == "valid_runs" or key.endswith("_valid_runs")
            ]
            if requested_value not in (None, "") and valid_fields:
                try:
                    requested = int(float(requested_value))
                except (TypeError, ValueError):
                    continue
                if requested <= 0:
                    continue
                complete = True
                for field in valid_fields:
                    raw_value = str(row[field]).strip()
                    if raw_value.lower() in ("n/a", "na"):
                        # Not applicable (e.g. MOSEK skipped by --mosek-max-n).
                        continue
                    try:
                        valid = int(float(raw_value))
                    except (TypeError, ValueError):
                        complete = False
                        break
                    if valid < requested:
                        complete = False
                        break
                if not complete:
                    continue
            completed.add(tuple(str(row[field]) for field in fields))
        return completed


def key_for(values: Iterable[object]) -> tuple[str, ...]:
    return tuple(str(value) for value in values)


def open_resumable_csv(
    path: str | Path,
    header: Sequence[str],
    resume: bool,
) -> tuple[object, csv.writer, bool]:
    """Open a CSV for append or truncate and create the header if needed.

    Returns ``(file_handle, csv_writer, append_mode)``.
    """
    csv_path = Path(path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    append_mode = resume and csv_path.exists() and csv_path.stat().st_size > 0
    handle = open(
        csv_path,
        "a" if append_mode else "w",
        newline="",
        encoding="utf-8",
    )
    writer = csv.writer(handle)
    if not append_mode:
        writer.writerow(header)
    return handle, writer, append_mode
