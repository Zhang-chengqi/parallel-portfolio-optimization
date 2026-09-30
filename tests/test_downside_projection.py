import unittest

import numpy as np

from portfolio.methods.downside_projection import (
    project_downside_rows_dykstra,
)
from portfolio.methods.structured_pairwise import (
    downside_row_value_with_reference,
)


class DownsideProjectionTests(unittest.TestCase):
    def test_projection_reaches_downside_feasibility(self):
        rng = np.random.RandomState(71)
        n = 4
        weights = rng.normal(size=n)
        references = rng.normal(size=n)
        budgets = np.full(n, 0.05)
        result = project_downside_rows_dykstra(
            weights,
            references,
            budgets,
            c_reference=np.full(n, 0.5),
            c_pair=1.0,
            tolerance=1e-10,
            max_iter=2000,
        )
        self.assertTrue(result.converged)
        self.assertLessEqual(result.max_violation, 1e-8)
        for row in range(n):
            self.assertLessEqual(
                downside_row_value_with_reference(
                    result.weights,
                    row,
                    references[row],
                    0.5,
                    1.0,
                ),
                budgets[row] + 1e-8,
            )

    def test_projection_is_identity_for_feasible_zero_point(self):
        result = project_downside_rows_dykstra(
            np.zeros(3),
            np.array([0.2, -0.1, 0.4]),
            np.array([0.1, 0.2, 0.3]),
            c_reference=np.array([0.5, 0.5, 0.5]),
            c_pair=1.0,
        )
        self.assertTrue(result.converged)
        self.assertEqual(result.iterations, 1)
        np.testing.assert_array_equal(result.weights, np.zeros(3))


if __name__ == "__main__":
    unittest.main()
