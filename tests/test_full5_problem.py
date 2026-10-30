import os
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import portfolio.solvers.full5_problem as full5_module
from portfolio.benchmarks.full5_gpu_structured import export_problem
from portfolio.benchmarks.full5_reference import (
    problem_with_row_mask,
    relaxed_downside_problem,
)
from portfolio.methods.row_groups import full5_row_groups
from portfolio.solvers.full5_problem import (
    build_full5,
    downside_matrix,
    downside_slacks,
    downside_slacks_in_row_order,
    original_objective,
)


class Full5ProblemTests(unittest.TestCase):
    def test_relaxed_downside_problem_removes_only_group_five(self):
        prob = build_full5(4, N=2, global_budget=(0.0, 0.8))
        groups = full5_row_groups(prob)
        relaxed = relaxed_downside_problem(prob)
        removed = groups.downside.count
        self.assertEqual(relaxed["m"], prob["m"] - removed)
        self.assertEqual(
            relaxed["A"].shape[0],
            prob["A"].shape[0] - removed,
        )

        keep = np.ones(prob["m"], dtype=bool)
        keep[0] = False
        sliced = problem_with_row_mask(prob, keep)
        self.assertEqual(sliced["m"], prob["m"] - 1)
        self.assertEqual(sliced["A"].shape[0], prob["A"].shape[0] - 1)

    def test_alpha_is_per_asset_and_period(self):
        alpha = np.array([[1.0, 2.0], [3.0, 4.0]])
        prob = build_full5(2, N=2, alpha=alpha)
        n = prob["n_assets"]
        q = prob["q"]

        for m in range(2):
            for i in range(n):
                self.assertAlmostEqual(q[m * n + i], -alpha[i, m])

    def test_custom_risk_matrices_define_quadratic_objective(self):
        risk_matrices = np.array([
            [[2.0, 0.5], [0.5, 1.0]],
            [[3.0, 0.0], [0.0, 4.0]],
        ])
        prob = build_full5(
            2, N=2, risk_matrices=risk_matrices, risk_gamma=1.0
        )
        n = prob["n_assets"]
        P = prob["P"]

        for i in range(n):
            for m in range(2):
                for mp in range(2):
                    expected = 2.0 * risk_matrices[i, m, mp]
                    self.assertAlmostEqual(
                        P[m * n + i, mp * n + i], expected
                    )

    def test_cumulative_budget_is_per_asset_not_global(self):
        prob = build_full5(3, N=2)
        A = prob["A"]
        n = prob["n_assets"]
        w = prob["layout"]["w"]

        for i in range(n):
            row = A.getrow(n * prob["N"] + i)
            expected_cols = {w + i, w + n + i}
            self.assertEqual(set(row.indices.tolist()), expected_cols)
            self.assertTrue(np.allclose(row.data, 1.0))

    def test_constraints_one_two_three_have_declared_coefficients(self):
        n = 4
        periods = 2
        prob = build_full5(n, N=periods, alpha=1.0, seed=43)
        groups = full5_row_groups(prob)
        A = prob["A"]
        w0 = prob["w0"]
        delta = prob["delta"]

        # (1): each per-period row is a coordinate bound.
        for m in range(periods):
            for i in range(n):
                row_index = groups.constraints_1.start + m * n + i
                row = A.getrow(row_index)
                self.assertEqual(row.nnz, 1)
                self.assertEqual(int(row.indices[0]), i + m * n)
                self.assertAlmostEqual(float(row.data[0]), 1.0)
                self.assertAlmostEqual(
                    prob["l"][row_index], max(0.0, w0[i] - delta)
                )
                self.assertAlmostEqual(
                    prob["u"][row_index], w0[i] + delta
                )

        # (2): cumulative bounds span all periods for one asset.
        eps2 = max(0.5 / n, 0.02) * periods
        for i in range(n):
            row_index = groups.constraints_2.start + i
            row = A.getrow(row_index)
            self.assertEqual(set(row.indices.tolist()), {i, n + i})
            self.assertTrue(np.allclose(row.data, 1.0))
            self.assertAlmostEqual(
                prob["l"][row_index], periods * w0[i] - eps2
            )
            self.assertAlmostEqual(
                prob["u"][row_index], periods * w0[i] + eps2
            )

        # (3): return-contribution bounds use r[i, m], not alpha*r_i.
        r = prob["r"]
        for i in range(n):
            row_index = groups.constraints_3.start + i
            row = A.getrow(row_index)
            self.assertEqual(set(row.indices.tolist()), {i, n + i})
            np.testing.assert_allclose(row.data, r[i])
            ret0 = float(sum(w0[i] * r[i, m] for m in range(periods)))
            eps3 = max(abs(ret0) * 0.5, 1e-3)
            self.assertAlmostEqual(
                prob["l"][row_index], ret0 - eps3
            )
            self.assertAlmostEqual(
                prob["u"][row_index], ret0 + eps3
            )

    def test_default_risk_matrices_are_psd_diagonal(self):
        prob = build_full5(4, N=3)
        matrices = prob["risk_matrices"]
        self.assertEqual(matrices.shape, (4, 3, 3))
        for matrix in matrices:
            self.assertTrue(np.allclose(matrix, matrix.T))
            self.assertGreaterEqual(float(np.linalg.eigvalsh(matrix).min()), 0.0)
            self.assertEqual(np.count_nonzero(matrix - np.diag(np.diag(matrix))), 0)

    def test_default_solver_window_uses_240_months(self):
        original_loader = full5_module._load_returns

        def recording_loader(n_assets, months, seed=42):
            return original_loader(n_assets, months, seed=seed)

        with patch.object(
            full5_module,
            "_load_returns",
            side_effect=recording_loader,
        ) as loader:
            prob = build_full5(4, N=1)

        self.assertEqual(loader.call_args.args[1], 240)
        self.assertEqual(prob["months"], 240)

    def test_seed_selects_distinct_problem_instance(self):
        first = build_full5(4, seed=42)
        second = build_full5(4, seed=43)
        self.assertFalse(
            np.allclose(first["risk_matrices"], second["risk_matrices"])
        )

    def test_invalid_budgets_are_rejected(self):
        with self.assertRaises(ValueError):
            build_full5(3, global_budget=(1.0, 0.5))
        with self.assertRaises(ValueError):
            build_full5(3, downside_budget=-1.0)
        with self.assertRaises(ValueError):
            build_full5(3, path_budget=-1.0)
        with self.assertRaises(ValueError):
            build_full5(3, pair_budget=-1.0)
        with self.assertRaises(ValueError):
            build_full5(3, alpha=float("nan"))

    def test_original_objective_matches_exported_qp(self):
        prob = build_full5(5, N=2, seed=43)
        x = prob["x0"]
        qp_obj = float(0.5 * x @ (prob["P"] @ x) + prob["q"] @ x)
        self.assertAlmostEqual(
            original_objective(prob, x), qp_obj, places=8
        )

    def test_original_objective_matches_explicit_formula(self):
        n = 4
        periods = 2
        prob = build_full5(
            n, N=periods, seed=31, alpha=1.0, kappa_dev=0.4,
            kappa_pair=0.2,
        )
        x = prob["x0"].copy()
        weights = np.array([
            [0.03, 0.06],
            [0.08, 0.04],
            [0.05, 0.09],
            [0.07, 0.02],
        ])
        for m in range(periods):
            for i in range(n):
                x[prob["layout"]["w"] + m * n + i] = weights[i, m]
                x[prob["layout"]["s_plus"] + m * n + i] = max(
                    weights[i, m] - prob["v"][i], 0.0
                )
                x[prob["layout"]["s_minus"] + m * n + i] = max(
                    prob["v"][i] - weights[i, m], 0.0
                )
            for i in range(n):
                for j in range(i + 1, n):
                    k = i * (2 * n - i - 1) // 2 + (j - i - 1)
                    x[
                        prob["layout"]["q_plus"] + m * prob["Pairs"] + k
                    ] = max(weights[i, m] - weights[j, m], 0.0)
                    x[
                        prob["layout"]["q_minus"] + m * prob["Pairs"] + k
                    ] = max(weights[j, m] - weights[i, m], 0.0)

        smooth = -float(np.sum(prob["alpha_values"] * weights))
        smooth += prob["risk_gamma"] * sum(
            weights[i] @ prob["risk_matrices"][i] @ weights[i]
            for i in range(n)
        )
        s_plus = x[
            prob["layout"]["s_plus"]:
            prob["layout"]["s_plus"] + n * periods
        ]
        s_minus = x[
            prob["layout"]["s_minus"]:
            prob["layout"]["s_minus"] + n * periods
        ]
        q_plus = x[
            prob["layout"]["q_plus"]:
            prob["layout"]["q_plus"] + prob["Pairs"] * periods
        ]
        q_minus = x[
            prob["layout"]["q_minus"]:
            prob["layout"]["q_minus"] + prob["Pairs"] * periods
        ]
        expected = (
            smooth
            + prob["kappa_dev"] * np.sum(s_plus + s_minus)
            + prob["kappa_pair"] * np.sum(q_plus + q_minus)
        )
        self.assertAlmostEqual(original_objective(prob, x), expected, places=12)

    def test_nonuniform_pair_coefficients_match_qp_and_objective(self):
        n = 4
        periods = 2
        pairs = n * (n - 1) // 2
        kappa_dev = np.array([0.3, 0.4, 0.5, 0.6])
        kappa_pair = np.arange(1, pairs + 1, dtype=float) * 0.1
        prob = build_full5(
            n,
            N=periods,
            seed=47,
            kappa_dev=kappa_dev,
            kappa_pair=kappa_pair,
        )
        q = prob["q"]
        expected_dev = np.tile(kappa_dev, periods)
        expected_pair = np.tile(kappa_pair, periods)
        np.testing.assert_allclose(
            q[
                prob["layout"]["s_plus"]:
                prob["layout"]["s_plus"] + n * periods
            ],
            expected_dev,
        )
        np.testing.assert_allclose(
            q[
                prob["layout"]["s_minus"]:
                prob["layout"]["s_minus"] + n * periods
            ],
            expected_dev,
        )
        np.testing.assert_allclose(
            q[
                prob["layout"]["q_plus"]:
                prob["layout"]["q_plus"] + pairs * periods
            ],
            expected_pair,
        )
        np.testing.assert_allclose(
            q[
                prob["layout"]["q_minus"]:
                prob["layout"]["q_minus"] + pairs * periods
            ],
            expected_pair,
        )

        x = prob["x0"].copy()
        x[prob["layout"]["s_plus"]] = 0.1
        x[prob["layout"]["s_minus"]] = 0.2
        x[prob["layout"]["q_plus"]] = 0.3
        x[prob["layout"]["q_minus"]] = 0.4
        expected_extra = (
            kappa_dev[0] * (x[prob["layout"]["s_plus"]] + x[prob["layout"]["s_minus"]])
            + kappa_pair[0] * (x[prob["layout"]["q_plus"]] + x[prob["layout"]["q_minus"]])
        )
        base = build_full5(
            n,
            N=periods,
            seed=47,
            kappa_dev=0.0,
            kappa_pair=0.0,
        )
        base_x = base["x0"].copy()
        base_x[base["layout"]["s_plus"]] = 0.1
        base_x[base["layout"]["s_minus"]] = 0.2
        base_x[base["layout"]["q_plus"]] = 0.3
        base_x[base["layout"]["q_minus"]] = 0.4
        self.assertAlmostEqual(
            original_objective(prob, x)
            - original_objective(base, base_x),
            expected_extra,
            places=12,
        )

    def test_path_and_pair_budget_rows_match_explicit_decomposition(self):
        n = 4
        periods = 2
        prob = build_full5(n, N=periods, seed=37)
        x = prob["x0"].copy()
        weights = np.array([
            [0.03, 0.06],
            [0.08, 0.04],
            [0.05, 0.09],
            [0.07, 0.02],
        ])
        for m in range(periods):
            for i in range(n):
                x[prob["layout"]["w"] + m * n + i] = weights[i, m]
                x[prob["layout"]["s_plus"] + m * n + i] = max(
                    weights[i, m] - prob["v"][i], 0.0
                )
                x[prob["layout"]["s_minus"] + m * n + i] = max(
                    prob["v"][i] - weights[i, m], 0.0
                )
            for i in range(n):
                for j in range(i + 1, n):
                    k = i * (2 * n - i - 1) // 2 + (j - i - 1)
                    x[
                        prob["layout"]["q_plus"] + m * prob["Pairs"] + k
                    ] = max(weights[i, m] - weights[j, m], 0.0)
                    x[
                        prob["layout"]["q_minus"] + m * prob["Pairs"] + k
                    ] = max(weights[j, m] - weights[i, m], 0.0)

        path_start = 2 * periods * n + 2 * n + periods * prob["Pairs"]
        pair_start = path_start + periods
        for m in range(periods):
            path_value = float(
                np.asarray(prob["A"].getrow(path_start + m) @ x).item()
            )
            pair_value = float(
                np.asarray(prob["A"].getrow(pair_start + m) @ x).item()
            )
            expected_path = float(
                prob["a4"] * np.sum(
                    x[
                        prob["layout"]["s_plus"] + m * n:
                        prob["layout"]["s_plus"] + (m + 1) * n
                    ]
                    + x[
                        prob["layout"]["s_minus"] + m * n:
                        prob["layout"]["s_minus"] + (m + 1) * n
                    ]
                )
            )
            expected_pair = float(
                prob["a4pair"] * np.sum(
                    x[
                        prob["layout"]["q_plus"] + m * prob["Pairs"]:
                        prob["layout"]["q_plus"] + (m + 1) * prob["Pairs"]
                    ]
                    + x[
                        prob["layout"]["q_minus"] + m * prob["Pairs"]:
                        prob["layout"]["q_minus"] + (m + 1) * prob["Pairs"]
                    ]
                )
            )
            self.assertAlmostEqual(path_value, expected_path, places=12)
            self.assertAlmostEqual(pair_value, expected_pair, places=12)

    def test_downside_matrix_has_declared_rows(self):
        prob = build_full5(5, N=3)
        self.assertEqual(
            downside_matrix(prob).shape,
            (prob["n_assets"] * prob["N"], prob["n"]),
        )

    def test_downside_rows_match_direct_formula(self):
        """All downside rows must match pairwise neg(w_j - w_i)."""
        n = 4
        periods = 2
        a5 = 0.7
        a5pair = 0.2
        prob = build_full5(
            n, N=periods, a5=a5, a5pair=a5pair, seed=17
        )
        A = prob["A"]
        layout = prob["layout"]
        pairs = prob["Pairs"]
        downside_start = 2 * n * periods + 2 * n + 2 * periods + pairs * periods
        w = np.random.RandomState(123).normal(size=(periods, n))
        x = np.zeros(prob["n"], dtype=float)

        for m in range(periods):
            for i in range(n):
                x[layout["w"] + m * n + i] = w[m, i]
                x[layout["s_minus"] + m * n + i] = max(
                    0.0, -(w[m, i] - prob["u_ref"][i])
                )
            for i in range(n):
                for j in range(i + 1, n):
                    pair = i * (2 * n - i - 1) // 2 + (j - i - 1)
                    q_plus = layout["q_plus"] + m * pairs + pair
                    q_minus = layout["q_minus"] + m * pairs + pair
                    x[q_plus] = max(0.0, w[m, i] - w[m, j])
                    x[q_minus] = max(0.0, w[m, j] - w[m, i])

        for m in range(periods):
            for i in range(n):
                row = A.getrow(downside_start + m * n + i)
                expected = a5 * max(
                    0.0, -(w[m, i] - prob["u_ref"][i])
                )
                expected += a5pair * sum(
                    max(0.0, w[m, i] - w[m, j])
                    for j in range(n)
                    if j != i
                )
                self.assertAlmostEqual(
        float(np.asarray(row @ x).item()), expected, places=10
                )

    def test_downside_pair_direction_is_per_row(self):
        """j > i uses q_plus(i, j); j < i uses q_minus(j, i)."""
        n = 3
        prob = build_full5(n, a5=0.0, a5pair=0.25)
        A = prob["A"]
        layout = prob["layout"]
        pairs = prob["Pairs"]
        downside_start = 4 * n + 2 + pairs
        q_plus = layout["q_plus"]
        q_minus = layout["q_minus"]

        expected = [
            {"q_plus": {0, 1}, "q_minus": set()},
            {"q_plus": {2}, "q_minus": {0}},
            {"q_plus": set(), "q_minus": {1, 2}},
        ]
        for i in range(n):
            row = A.getrow(downside_start + i)
            plus = set(
                np.flatnonzero(
                    np.asarray(
                        row[:, q_plus:q_plus + pairs].todense()
                    ).ravel()
                )
            )
            minus = set(
                np.flatnonzero(
                    np.asarray(
                        row[:, q_minus:q_minus + pairs].todense()
                    ).ravel()
                )
            )
            self.assertEqual(plus, expected[i]["q_plus"])
            self.assertEqual(minus, expected[i]["q_minus"])

    def test_downside_slacks_at_reference_and_global_budget(self):
        base = build_full5(4)
        slack = downside_slacks(base, base["x0"])
        np.testing.assert_allclose(slack, base["downside_budget"])

        stress = build_full5(4, global_budget=(0.95, 1.05))
        self.assertEqual(stress["m"], base["m"] + 1)
        stress_slack = downside_slacks(stress, stress["x0"])
        np.testing.assert_allclose(
            stress_slack, stress["downside_budget"]
        )

    def test_downside_slack_row_order_matches_period_major_rows(self):
        prob = build_full5(4, N=3, seed=19)
        x = prob["x0"].copy()
        n = prob["n_assets"]
        periods = prob["N"]
        pairs = prob["Pairs"]
        layout = prob["layout"]
        rng = np.random.RandomState(23)
        x[layout["w"]:layout["w"] + n * periods] = (
            rng.normal(size=n * periods) * 0.03
        )
        x[layout["s_minus"]:layout["s_minus"] + n * periods] = (
            np.maximum(rng.normal(size=n * periods), 0.0) * 0.002
        )
        x[layout["q_plus"]:layout["q_plus"] + pairs * periods] = (
            np.maximum(rng.normal(size=pairs * periods), 0.0) * 0.002
        )
        x[layout["q_minus"]:layout["q_minus"] + pairs * periods] = (
            np.maximum(rng.normal(size=pairs * periods), 0.0) * 0.002
        )
        expected = np.asarray(
            downside_matrix(prob) @ x,
            dtype=float,
        ).ravel()
        observed = downside_slacks_in_row_order(prob, x)
        np.testing.assert_allclose(
            observed,
            prob["downside_budget"].T.reshape(-1) - expected,
        )

    def test_active_g_row_filter(self):
        prob = build_full5(3, global_budget=(0.0, 0.8))
        common = {
            "tau": 0.2,
            "max_outer": 2,
            "dykstra_iter": 10,
            "eps_abs": 1e-5,
            "eps_rel": 1e-4,
            "feas_tol": 1e-5,
            "min_outer": 2,
            "check_interval": 1,
            "inner_check_interval": 1,
            "dtype": np.float64,
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "problem.bin")
            full = export_problem(prob, path, **common)
            self.assertEqual(full, 2 + 3 + 2)
            self.assertEqual(
                export_problem(
                    prob, path, active_g_rows={0, 1}, **common
                ),
                2,
            )
            self.assertEqual(
                export_problem(
                    prob, path, active_g_rows={0, 1, 2}, **common
                ),
                3,
            )
            self.assertEqual(
                export_problem(
                    prob, path, active_g_rows={5, 6}, **common
                ),
                2,
            )


if __name__ == "__main__":
    unittest.main()
