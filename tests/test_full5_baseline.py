import unittest
from unittest import mock

import numpy as np

from portfolio.benchmarks.full5_cuosqp_baseline import (
    classify_baseline_result,
    classify_cuosqp_exception,
    solve_same_problem,
)
from portfolio.solvers.full5_problem import build_full5


class Full5BaselineTests(unittest.TestCase):
    def test_exception_classification_matches_fixed_failure_vocabulary(self):
        self.assertEqual(
            classify_cuosqp_exception(RuntimeError("solver timed out")),
            "timeout",
        )
        self.assertEqual(
            classify_cuosqp_exception(RuntimeError("CUDA out of memory")),
            "oom",
        )
        self.assertEqual(
            classify_cuosqp_exception(
                RuntimeError("maximum iterations reached")
            ),
            "max_iter",
        )
        self.assertEqual(
            classify_cuosqp_exception(RuntimeError("unknown CLI failure")),
            "solver_error",
        )

    def test_result_classification_enforces_accuracy(self):
        self.assertEqual(
            classify_baseline_result(
                {"status": "solved"},
                np.asarray([0.1, 0.2]),
                violation=1e-6,
                gap=1e-6,
                feas_tol=1e-5,
                gap_tol=1e-4,
            ),
            "completed",
        )
        self.assertEqual(
            classify_baseline_result(
                {"status": "solved"},
                np.asarray([0.1, 0.2]),
                violation=1e-3,
                gap=1e-6,
                feas_tol=1e-5,
                gap_tol=1e-4,
            ),
            "accuracy_failed",
        )
        self.assertEqual(
            classify_baseline_result(
                {"status": "maximum iterations"},
                None,
                violation=None,
                gap=None,
                feas_tol=1e-5,
                gap_tol=1e-4,
            ),
            "max_iter",
        )
        self.assertEqual(
            classify_baseline_result(
                {"status": "solved"},
                np.asarray([np.nan, 0.2]),
                violation=0.0,
                gap=0.0,
                feas_tol=1e-5,
                gap_tol=1e-4,
            ),
            "nonfinite_solution",
        )

    def test_solver_receives_exact_lifted_problem_and_double_precision(self):
        prob = build_full5(5, N=1)
        sentinel = {"status": "solved", "x": np.zeros(prob["n"])}
        with mock.patch(
            "portfolio.benchmarks.full5_cuosqp_baseline.cuosqp_solve",
            return_value=sentinel,
        ) as solve:
            result = solve_same_problem(
                prob,
                precision="double",
                timeout=12.0,
                rho=1.0,
                sigma=1.0,
                eps=1e-4,
            )

        self.assertIs(result, sentinel)
        args, kwargs = solve.call_args
        self.assertIs(args[0], prob["P"])
        self.assertIs(args[1], prob["q"])
        self.assertIs(args[2], prob["A"])
        self.assertIs(args[3], prob["l"])
        self.assertIs(args[4], prob["u"])
        self.assertTrue(kwargs["gpu"])
        self.assertTrue(kwargs["return_x"])
        self.assertEqual(kwargs["precision"], "double")
        self.assertEqual(kwargs["timeout"], 12.0)


if __name__ == "__main__":
    unittest.main()
