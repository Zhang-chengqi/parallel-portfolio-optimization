import unittest

import numpy as np

from portfolio.methods.row_selection import (
    binding_class_from_slack,
    classify_downside_slack,
    diagnose_downside_rows,
    update_active_downside,
)
from portfolio.solvers.full5_problem import build_full5


class RowSelectionTests(unittest.TestCase):
    def test_binding_class_requires_relaxed_violation(self):
        self.assertEqual(
            binding_class_from_slack(
                np.asarray([-2e-4]),
                tolerance=1e-5,
            ),
            "cut_required",
        )
        self.assertEqual(
            binding_class_from_slack(
                np.asarray([1e-6]),
                tolerance=1e-5,
            ),
            "none",
        )

    def test_classification_distinguishes_active_and_violated(self):
        slack = np.array([-2e-5, -1e-6, 0.0, 1e-6, 4e-5])
        result = classify_downside_slack(slack, tolerance=1e-5)
        np.testing.assert_array_equal(result.violated, [0])
        np.testing.assert_array_equal(result.active, [1, 2, 3])
        np.testing.assert_array_equal(result.near_active, [0, 1, 2, 3])
        np.testing.assert_array_equal(result.inactive, [4])

    def test_reference_solution_is_inactive(self):
        prob = build_full5(6, seed=41)
        result = diagnose_downside_rows(prob, prob["x0"], tolerance=1e-5)
        self.assertEqual(result.violated.size, 0)
        self.assertEqual(result.active.size, 0)
        self.assertEqual(result.near_active.size, 0)
        self.assertEqual(result.inactive.size, prob["n_assets"])

    def test_active_set_update_is_idempotent(self):
        active, added = update_active_downside({0, 1}, np.array([1, 3, 5]))
        self.assertEqual(active, {0, 1, 3, 5})
        self.assertEqual(added, 2)
        active, added = update_active_downside(active, np.array([1, 3]))
        self.assertEqual(active, {0, 1, 3, 5})
        self.assertEqual(added, 0)


if __name__ == "__main__":
    unittest.main()
