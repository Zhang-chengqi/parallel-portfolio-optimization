import unittest
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

from portfolio.benchmarks.full5_speed_repeat import (
    parse_solver_status,
    run_cuosqp_once,
    summarize_rows,
)


def _row(
    run,
    mosek_time,
    cuosqp_time,
    speedup,
    mosek_status="optimal",
    cuosqp_status="converged",
    gap=1e-6,
    viol=1e-6,
):
    return {
        "n": 10,
        "N": 1,
        "run": run,
        "order": "MOSEK->cuOSQP",
        "MOSEK_s": mosek_time,
        "MOSEK_status": mosek_status,
        "MOSEK_obj": -1.0,
        "MOSEK_gap": 0.0,
        "MOSEK_viol_max": 0.0,
        "MOSEK_viol": 0.0,
        "cuOSQP_s": cuosqp_time,
        "cuOSQP_status": cuosqp_status,
        "cuOSQP_obj": -1.0,
        "cuOSQP_gap": gap,
        "cuOSQP_viol_max": viol,
        "cuOSQP_viol": viol,
        "outer": 4,
        "primal_res": 1e-7,
        "dual_res": 1e-7,
        "feas_res": 1e-6,
        "dykstra_iters": 100,
        "speedup": speedup,
        "error": "",
    }


class Full5SpeedRepeatTests(unittest.TestCase):
    def test_parse_solver_status_uses_final_status_line(self):
        stdout = "\n".join(
            [
                "outer=1 primal=1e-2 dual=1e-2 feas=1e-2 dykstra=25",
                "status=maximum iterations outer=8 primal=1e-3 dual=1e-3",
                "status=converged outer=4 primal=1e-7 dual=1e-7 "
                "feas=1e-6 dykstra=100",
            ]
        )
        parsed = parse_solver_status(stdout)
        self.assertEqual(parsed["status"], "converged")
        self.assertEqual(parsed["outer"], "4")
        self.assertEqual(parsed["dykstra"], "100")

    def test_summary_computes_paired_speedup_and_accuracy(self):
        rows = [
            _row(1, 10.0, 5.0, 2.0),
            _row(2, 11.0, 5.5, 2.0),
            _row(3, 9.0, 4.5, 2.0),
            _row(4, 10.5, 5.2, 10.5 / 5.2),
            _row(5, 10.2, 5.1, 2.0),
        ]
        summary = summarize_rows(
            10, 1, rows, feas_tol=1e-5, gap_tol=1e-4
        )
        self.assertEqual(summary["MOSEK_valid_runs"], 5)
        self.assertEqual(summary["cuOSQP_valid_runs"], 5)
        self.assertEqual(summary["paired_runs"], 5)
        self.assertEqual(summary["accuracy_ok_runs"], 5)
        self.assertEqual(summary["accuracy_excluded_runs"], 0)
        self.assertTrue(summary["all_pairs_accuracy_ok"])
        self.assertGreater(summary["speedup_mean"], 1.9)
        self.assertLess(summary["speedup_mean"], 2.1)
        self.assertGreater(summary["speedup_ci95_low"], 1.0)

    def test_summary_marks_failed_pair_as_invalid(self):
        rows = [
            _row(1, 10.0, 5.0, 2.0),
            _row(
                2,
                11.0,
                5.5,
                None,
                mosek_status="error",
                cuosqp_status="timeout",
            ),
        ]
        summary = summarize_rows(
            10, 1, rows, feas_tol=1e-5, gap_tol=1e-4
        )
        self.assertEqual(summary["MOSEK_valid_runs"], 1)
        self.assertEqual(summary["cuOSQP_valid_runs"], 1)
        self.assertEqual(summary["paired_runs"], 1)
        self.assertEqual(summary["accuracy_ok_runs"], 1)
        self.assertFalse(summary["all_pairs_accuracy_ok"])

    def test_summary_requires_accuracy_for_comparable_speedup(self):
        rows = [
            _row(1, 10.0, 5.0, 2.0),
            _row(2, 11.0, 5.5, 2.0, gap=2e-3, viol=1e-3),
        ]
        summary = summarize_rows(
            10, 1, rows, feas_tol=1e-5, gap_tol=1e-4
        )
        self.assertEqual(summary["paired_runs"], 2)
        self.assertEqual(summary["accuracy_ok_runs"], 1)
        self.assertEqual(summary["accuracy_excluded_runs"], 1)
        self.assertFalse(summary["all_pairs_accuracy_ok"])
        self.assertAlmostEqual(summary["MOSEK_s_mean"], 10.0)
        self.assertAlmostEqual(summary["cuOSQP_s_mean"], 5.0)
        self.assertIn("cuOSQP:accuracy:1", summary["cuOSQP_failure_summary"])

    def test_failed_solver_does_not_reuse_stale_solution(self):
        with tempfile.TemporaryDirectory() as tmp:
            input_path = str(Path(tmp) / "problem.bin")
            output_path = Path(tmp) / "solution.bin"
            output_path.write_bytes(b"\x00" * 12)
            with patch(
                "portfolio.benchmarks.full5_speed_repeat.export_problem",
                return_value=1,
            ):
                result = run_cuosqp_once(
                    sys.executable,
                    input_path,
                    str(output_path),
                    3,
                    5.0,
                    -1.0,
                    object(),
                    {},
                )
            self.assertTrue(str(result["status"]).startswith("error_code_"))
            self.assertIsNone(result["obj"])
            self.assertIsNone(result["gap"])
            self.assertFalse(output_path.exists())


if __name__ == "__main__":
    unittest.main()
