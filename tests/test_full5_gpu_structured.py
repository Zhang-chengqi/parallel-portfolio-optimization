import unittest
from unittest.mock import patch

import portfolio.benchmarks.full5_gpu_structured as full5_gpu_structured
from portfolio.benchmarks.full5_gpu_structured import (
    classify_accuracy_status,
    run_passes_accuracy_gate,
    solver_environment,
)


class Full5GpuStructuredTests(unittest.TestCase):
    def test_completed_requires_feasibility_and_gap_tolerance(self):
        run_status, solver_status = classify_accuracy_status(
            "completed",
            "converged",
            violation=2e-3,
            gap=2e-3,
            feas_tol=1e-5,
            gap_tol=1e-4,
        )
        self.assertEqual(run_status, "partial_accuracy")
        self.assertEqual(solver_status, "converged_accuracy_failed")

    def test_completed_accepts_accurate_solution(self):
        run_status, solver_status = classify_accuracy_status(
            "completed",
            "converged",
            violation=5e-6,
            gap=5e-6,
            feas_tol=1e-5,
            gap_tol=1e-4,
        )
        self.assertEqual(run_status, "completed")
        self.assertEqual(solver_status, "converged")

    def test_run_accuracy_gate_rejects_converged_infeasible_run(self):
        self.assertFalse(
            run_passes_accuracy_gate(
                "converged",
                violation=2e-3,
                gap=1e-6,
                feas_tol=1e-5,
                gap_tol=1e-4,
            )
        )

    def test_run_accuracy_gate_accepts_converged_accurate_run(self):
        self.assertTrue(
            run_passes_accuracy_gate(
                "converged",
                violation=5e-6,
                gap=5e-6,
                feas_tol=1e-5,
                gap_tol=1e-4,
            )
        )

    def test_row_is_complete_requires_every_requested_run(self):
        self.assertFalse(
            full5_gpu_structured.row_is_complete(
                "partial_accuracy",
                valid_runs=1,
                requested_runs=10,
            )
        )
        self.assertTrue(
            full5_gpu_structured.row_is_complete(
                "completed",
                valid_runs=10,
                requested_runs=10,
            )
        )

    def test_solver_environment_explicitly_controls_flags(self):
        with patch.dict(
            "os.environ",
            {
                "PATH": "keep",
                "FULL5_PERSISTENT": "stale",
                "FULL5_PROFILE": "stale",
                "FULL5_ACTIVE_DIAG": "stale",
                "FULL5_SKIP_DOWNSIDE": "stale",
                "FULL5_GRAPH": "stale",
                "FULL5_SCREEN_TOL": "stale",
            },
            clear=False,
        ):
            environment = solver_environment(
                persistent=True,
                profile=True,
                active_diag=True,
                screen=True,
                screen_tol=1e-6,
            )
            self.assertEqual(environment["PATH"], "keep")
            self.assertEqual(environment["FULL5_PERSISTENT"], "1")
            self.assertEqual(environment["FULL5_PROFILE"], "1")
            self.assertEqual(environment["FULL5_ACTIVE_DIAG"], "1")
            self.assertEqual(environment["FULL5_SCREEN"], "1")
            self.assertEqual(environment["FULL5_SCREEN_TOL"], "1e-06")
            self.assertNotIn("FULL5_SKIP_DOWNSIDE", environment)
            self.assertNotIn("FULL5_GRAPH", environment)
        with patch.dict(
            "os.environ",
            {
                "PATH": "keep",
                "FULL5_PERSISTENT": "stale",
                "FULL5_PROFILE": "stale",
                "FULL5_ACTIVE_DIAG": "stale",
            },
            clear=False,
        ):
            environment = solver_environment(
                persistent=False,
                profile=False,
            )
            self.assertEqual(environment["PATH"], "keep")
            self.assertNotIn("FULL5_PERSISTENT", environment)
            self.assertNotIn("FULL5_PROFILE", environment)
            self.assertNotIn("FULL5_ACTIVE_DIAG", environment)


if __name__ == "__main__":
    unittest.main()
