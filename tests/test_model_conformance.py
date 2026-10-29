import unittest

import numpy as np

from portfolio.methods.row_groups import full5_row_groups
from portfolio.solvers.full5_problem import INF, build_full5, max_violation


def dense_row(matrix, index):
    return np.asarray(matrix.getrow(index).toarray()).ravel()


def pair_index(i, j, n):
    return i * (2 * n - i - 1) // 2 + (j - i - 1)


class ModelConformanceTests(unittest.TestCase):
    def setUp(self):
        self.n = 3
        self.periods = 2
        self.prob = build_full5(self.n, N=self.periods, seed=43)
        self.groups = full5_row_groups(self.prob)
        self.layout = self.prob["layout"]

    def test_constraint_1_is_period_asset_box(self):
        n = self.n
        periods = self.periods
        A = self.prob["A"]
        w0 = self.prob["w0"]
        delta = self.prob["delta"]

        for m in range(periods):
            for i in range(n):
                row_index = self.groups.constraints_1.start + m * n + i
                expected = np.zeros(self.prob["n"])
                expected[self.layout["w"] + m * n + i] = 1.0
                np.testing.assert_allclose(
                    dense_row(A, row_index), expected
                )
                self.assertAlmostEqual(
                    self.prob["l"][row_index], max(0.0, w0[i] - delta)
                )
                self.assertAlmostEqual(
                    self.prob["u"][row_index], w0[i] + delta
                )

    def test_constraint_2_is_asset_cumulative_box(self):
        expected = np.zeros(self.prob["n"])
        for i in range(self.n):
            expected[:] = 0.0
            for m in range(self.periods):
                expected[self.layout["w"] + m * self.n + i] = 1.0
            row_index = self.groups.constraints_2.start + i
            np.testing.assert_allclose(
                dense_row(self.prob["A"], row_index), expected
            )

    def test_constraint_3_uses_return_vector_not_alpha(self):
        expected = np.zeros(self.prob["n"])
        for i in range(self.n):
            expected[:] = 0.0
            for m in range(self.periods):
                expected[self.layout["w"] + m * self.n + i] = self.prob["r"][
                    i, m
                ]
            row_index = self.groups.constraints_3.start + i
            np.testing.assert_allclose(
                dense_row(self.prob["A"], row_index), expected
            )

    def test_objective_signs_and_risk_matrices_match_pdf(self):
        n = self.n
        risk_gamma = 1.7
        alpha = np.arange(1.0, 7.0).reshape(n, self.periods)
        risk_matrices = np.asarray(
            [
                [[2.0, 0.2], [0.2, 1.0]],
                [[3.0, 0.0], [0.0, 4.0]],
                [[1.5, -0.1], [-0.1, 2.5]],
            ]
        )
        prob = build_full5(
            n,
            N=self.periods,
            alpha=alpha,
            risk_matrices=risk_matrices,
            risk_gamma=risk_gamma,
        )
        P = prob["P"].toarray()
        q = prob["q"]

        for i in range(n):
            for m in range(self.periods):
                for mp in range(self.periods):
                    self.assertAlmostEqual(
                        P[m * n + i, mp * n + i],
                        2.0 * risk_gamma * risk_matrices[i, m, mp],
                    )
                self.assertAlmostEqual(
                    q[m * n + i], -alpha[i, m]
                )

    def test_instance_protocol_records_common_reference_for_v_and_u(self):
        self.assertEqual(self.prob["reference_policy"], "common_v_u")
        np.testing.assert_allclose(self.prob["v"], self.prob["w0"])
        np.testing.assert_allclose(self.prob["u_ref"], self.prob["w0"])

    def test_constraints_4a_and_4b_match_nonuniform_rows(self):
        n = self.n
        periods = self.periods
        a4 = np.asarray([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        a4_pair = np.asarray([[0.2, 0.3], [0.4, 0.5], [0.6, 0.7]])
        prob = build_full5(
            n,
            N=periods,
            a4=a4,
            a4pair=a4_pair,
            path_budget=(0.8, 0.9),
            pair_budget=(0.6, 0.7),
        )
        groups = full5_row_groups(prob)
        layout = prob["layout"]
        pairs = prob["Pairs"]

        for m in range(periods):
            expected_path = np.zeros(prob["n"])
            expected_pair = np.zeros(prob["n"])
            for i in range(n):
                expected_path[layout["s_plus"] + m * n + i] = a4[i, m]
                expected_path[layout["s_minus"] + m * n + i] = a4[i, m]
            for k in range(pairs):
                expected_pair[layout["q_plus"] + m * pairs + k] = (
                    a4_pair[k, m]
                )
                expected_pair[layout["q_minus"] + m * pairs + k] = (
                    a4_pair[k, m]
                )

            path_index = groups.path_l1.start + m
            pair_index_row = groups.pair_l1.start + m
            np.testing.assert_allclose(
                dense_row(prob["A"], path_index), expected_path
            )
            np.testing.assert_allclose(
                dense_row(prob["A"], pair_index_row), expected_pair
            )
            self.assertAlmostEqual(prob["l"][path_index], -INF)
            self.assertAlmostEqual(prob["u"][path_index], (0.8, 0.9)[m])
            self.assertAlmostEqual(prob["l"][pair_index_row], -INF)
            self.assertAlmostEqual(prob["u"][pair_index_row], (0.6, 0.7)[m])

    def test_constraint_5_matches_directional_negative_part_rows(self):
        n = self.n
        periods = self.periods
        pairs = n * (n - 1) // 2
        a5 = np.asarray([[0.5, 1.5], [2.5, 3.5], [4.5, 5.5]])
        a5_pair = np.asarray([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]])
        downside_budget = np.asarray(
            [[0.2, 0.3], [0.4, 0.5], [0.6, 0.7]]
        )
        prob = build_full5(
            n,
            N=periods,
            a5=a5,
            a5pair=a5_pair,
            downside_budget=downside_budget,
        )
        groups = full5_row_groups(prob)
        layout = prob["layout"]

        for m in range(periods):
            for i in range(n):
                expected = np.zeros(prob["n"])
                expected[layout["s_minus"] + m * n + i] = a5[i, m]
                for j in range(n):
                    if i == j:
                        continue
                    a, b = (i, j) if i < j else (j, i)
                    block = "q_plus" if i < j else "q_minus"
                    expected[
                        layout[block] + m * pairs + pair_index(a, b, n)
                    ] = a5_pair[pair_index(a, b, n), m]
                row_index = groups.downside.start + m * n + i
                np.testing.assert_allclose(
                    dense_row(prob["A"], row_index), expected
                )
                self.assertAlmostEqual(prob["l"][row_index], -INF)
                self.assertAlmostEqual(
                    prob["u"][row_index], downside_budget[i, m]
                )

    def test_non_diagonal_risk_sensitivity_remains_positive_definite(self):
        for n_assets in (20, 100):
            rng = np.random.RandomState(900 + n_assets)
            matrices = np.empty((n_assets, 3, 3))
            for i in range(n_assets):
                direction = rng.randn(3)
                direction /= np.linalg.norm(direction)
                base = np.diag([0.02, 0.03, 0.04])
                matrices[i] = base + 0.01 * np.outer(
                    direction, direction
                )

            prob = build_full5(
                n_assets,
                N=3,
                risk_matrices=matrices,
            )

            for matrix in prob["risk_matrices"]:
                self.assertGreater(
                    float(np.linalg.eigvalsh(matrix).min()), 0.0
                )
            P = prob["P"].toarray()[: 3 * n_assets, : 3 * n_assets]
            for i in range(n_assets):
                columns = [m * n_assets + i for m in range(3)]
                np.testing.assert_allclose(
                    P[np.ix_(columns, columns)],
                    2.0 * matrices[i],
                    rtol=0.0,
                    atol=2e-8,
                )
            self.assertEqual(
                max_violation(
                    prob["x0"],
                    prob["A"],
                    prob["l"],
                    prob["u"],
                ),
                0.0,
            )


if __name__ == "__main__":
    unittest.main()
