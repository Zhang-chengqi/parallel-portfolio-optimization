import csv
import tempfile
import unittest
from pathlib import Path

from portfolio.checkpoint import completed_keys


class CheckpointTests(unittest.TestCase):
    def test_completed_keys_requires_success_status(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "result.csv"
            with path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow([
                    "n", "run_status", "solver_status",
                    "valid_runs", "requested_runs",
                ])
                writer.writerow(["10", "completed", "solved", "10", "10"])
                writer.writerow(["20", "max_outer", "max_outer", "0", "10"])
                writer.writerow(["30", "failed", "error", "3", "10"])
            self.assertEqual(completed_keys(path, ("n",)), {("10",)})

    def test_completed_keys_checks_solver_specific_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "result.csv"
            with path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow([
                    "n", "repeats", "cu_valid_runs", "py_valid_runs",
                ])
                writer.writerow(["10", "10", "10", "10"])
                writer.writerow(["20", "10", "10", "7"])
            self.assertEqual(completed_keys(path, ("n",)), {("10",)})

    def test_completed_keys_ignores_empty_non_key_columns(self):
        """Success rows have an empty failure_summary column; that must not
        invalidate the row (issue 18 in problem.md)."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "result.csv"
            with path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow([
                    "n", "run_status", "solver_status",
                    "valid_runs", "requested_runs", "failure_summary",
                ])
                writer.writerow(["10", "completed", "solved", "10", "10", ""])
                writer.writerow(["20", "completed", "solved", "3", "10",
                                 "cuOSQP:timeout"])
            self.assertEqual(completed_keys(path, ("n",)), {("10",)})

    def test_completed_keys_rejects_na_and_error_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "result.csv"
            with path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(["n", "run_status", "solver_status"])
                writer.writerow(["10", "completed", "solved"])
                writer.writerow(["N/A", "completed", "solved"])
                writer.writerow(["30", "error", "N/A"])
            self.assertEqual(completed_keys(path, ("n",)), {("10",)})

    def test_completed_keys_without_status_columns(self):
        """CSVs with only valid/requested counts still gate on them."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "result.csv"
            with path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow([
                    "n", "requested_runs", "MOSEK_valid_runs",
                    "cuOSQP_valid_runs", "failure_summary",
                ])
                writer.writerow(["10", "10", "10", "10", ""])
                writer.writerow(["20", "10", "0", "10", "mosek:not_optimal"])
                # MOSEK skipped (N/A) does not invalidate the row.
                writer.writerow(["30", "10", "N/A", "10", ""])
            self.assertEqual(
                completed_keys(path, ("n",)), {("10",), ("30",)}
            )

    def test_completed_keys_accepts_runs_as_requested_count(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "result.csv"
            with path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow([
                    "n", "N", "runs", "valid_runs",
                    "run_status", "solver_status",
                ])
                writer.writerow([
                    "10", "1", "10", "10", "completed", "converged",
                ])
                writer.writerow([
                    "20", "1", "10", "3", "completed", "converged",
                ])
            self.assertEqual(completed_keys(path, ("n", "N")), {("10", "1")})


if __name__ == "__main__":
    unittest.main()
