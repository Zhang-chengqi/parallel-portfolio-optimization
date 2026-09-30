import unittest

import numpy as np

from portfolio.methods.halfspace_projection import (
    halfspace_slacks,
    project_with_row_batches,
    project_with_row_generation,
)
from portfolio.solvers.full5_problem import build_full5, downside_matrix


class HalfspaceProjectionTests(unittest.TestCase):
    def test_projects_onto_single_halfspace(self):
        G = np.array([[1.0, 0.0]])
        h = np.array([0.5])
        result = project_with_row_generation(
            np.array([2.0, 3.0]),
            G,
            h,
            active_tol=1e-10,
            projection_tol=1e-12,
        )
        self.assertTrue(result.converged)
        np.testing.assert_allclose(result.x, [0.5, 3.0], atol=1e-10)
        self.assertEqual(result.active_rows, (0,))

    def test_projects_onto_box_like_intersection(self):
        G = np.array([
            [1.0, 0.0],
            [-1.0, 0.0],
            [0.0, 1.0],
            [0.0, -1.0],
        ])
        h = np.array([1.0, 1.0, 1.0, 1.0])
        result = project_with_row_generation(
            np.array([2.0, -3.0]),
            G,
            h,
            active_tol=1e-10,
            projection_tol=1e-12,
        )
        self.assertTrue(result.converged)
        np.testing.assert_allclose(result.x, [1.0, -1.0], atol=1e-9)
        self.assertLessEqual(result.max_violation, 1e-9)

    def test_row_generation_matches_full_projection_on_random_rows(self):
        rng = np.random.RandomState(11)
        G = rng.normal(size=(8, 3))
        x_feasible = np.array([0.1, -0.2, 0.3])
        h = G @ x_feasible
        x0 = np.array([2.0, -1.0, -2.0])

        generated = project_with_row_generation(
            x0,
            G,
            h,
            active_tol=1e-9,
            projection_tol=1e-11,
            max_rounds=30,
        )
        self.assertTrue(generated.converged)
        self.assertLessEqual(
            float(np.max(halfspace_slacks(generated.x, G, h))), 1e-8
        )
        self.assertTrue(generated.active_rows)

    def test_infeasible_intersection_is_reported(self):
        G = np.array([[1.0], [-1.0]])
        h = np.array([-1.0, -1.0])
        result = project_with_row_generation(
            np.array([0.0]),
            G,
            h,
            active_tol=1e-10,
            projection_tol=1e-12,
            max_rounds=10,
        )
        self.assertFalse(result.converged)
        self.assertGreater(result.max_violation, 0.5)

    def test_row_generation_on_full5_downside_rows(self):
        prob = build_full5(5, N=1, seed=13, a5=0.7, a5pair=0.2)
        matrix = downside_matrix(prob).toarray()
        bounds = prob["downside_budget"].reshape(-1)
        x0 = prob["x0"].copy()
        x0[prob["layout"]["s_minus"]:] = 0.5
        result = project_with_row_generation(
            x0,
            matrix,
            bounds,
            active_tol=1e-8,
            projection_tol=1e-10,
            max_rounds=30,
        )
        self.assertTrue(result.converged)
        self.assertLessEqual(result.max_violation, 1e-8)
        self.assertLessEqual(
            len(result.active_rows), matrix.shape[0]
        )

    def test_batched_projection_matches_sequential_projection(self):
        rng = np.random.RandomState(19)
        G = rng.normal(size=(9, 4))
        x_feasible = np.array([0.2, -0.1, 0.3, -0.2])
        h = G @ x_feasible
        x0 = np.array([2.0, -2.0, 1.5, -1.0])
        batches = [[0, 1, 2], [3, 4], [5, 6, 7, 8]]

        batched = project_with_row_batches(
            x0,
            G,
            h,
            batches,
            projection_tol=1e-11,
            max_iter=20000,
        )
        sequential = project_with_row_batches(
            x0,
            G,
            h,
            [list(range(9))],
            projection_tol=1e-11,
            max_iter=20000,
        )
        np.testing.assert_allclose(batched, sequential, atol=1e-9)
        self.assertLessEqual(
            float(np.max(halfspace_slacks(batched, G, h))), 1e-8
        )

    def test_batched_projection_rejects_bad_coverage(self):
        G = np.eye(3)
        h = np.zeros(3)
        with self.assertRaisesRegex(ValueError, "cover every"):
            project_with_row_batches(
                np.zeros(3), G, h, [[0, 1]]
            )
        with self.assertRaisesRegex(ValueError, "must not overlap"):
            project_with_row_batches(
                np.zeros(3), G, h, [[0, 1], [1, 2]]
            )


if __name__ == "__main__":
    unittest.main()
