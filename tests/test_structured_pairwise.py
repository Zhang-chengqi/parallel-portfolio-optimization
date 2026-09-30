import unittest

import numpy as np

from portfolio.methods.structured_pairwise import (
    downside_expression_from_weights,
    downside_row_linearization,
    downside_row_value_with_reference,
    downside_slacks_structured,
    pairwise_absolute_sum,
    pairwise_negative_sums,
    pairwise_negative_sums_bruteforce,
    project_downside_row,
    project_downside_row_with_reference,
)
from portfolio.solvers.full5_problem import build_full5, downside_slacks


class StructuredPairwiseTests(unittest.TestCase):
    def test_negative_sums_match_bruteforce(self):
        rng = np.random.RandomState(123)
        for n in (1, 2, 7, 20):
            weights = rng.normal(size=n)
            np.testing.assert_allclose(
                pairwise_negative_sums(weights),
                pairwise_negative_sums_bruteforce(weights),
                rtol=1e-12,
                atol=1e-12,
            )

    def test_negative_sums_handle_duplicates(self):
        weights = np.array([0.3, 0.1, 0.3, 0.2, 0.1])
        np.testing.assert_allclose(
            pairwise_negative_sums(weights),
            pairwise_negative_sums_bruteforce(weights),
            rtol=1e-12,
            atol=1e-12,
        )

    def test_absolute_sum_matches_pairwise_formula(self):
        rng = np.random.RandomState(7)
        weights = rng.normal(size=12)
        expected = sum(
            abs(weights[i] - weights[j])
            for i in range(weights.size)
            for j in range(i + 1, weights.size)
        )
        self.assertAlmostEqual(pairwise_absolute_sum(weights), expected)

    def test_downside_expression_matches_full5_slack(self):
        prob = build_full5(6, seed=19, a5=0.7, a5pair=0.2)
        x = prob["x0"].copy()
        weights = np.array([0.04, 0.08, 0.02, 0.12, 0.06, 0.09])
        for i, value in enumerate(weights):
            x[prob["layout"]["w"] + i] = value

        # Build the exact q/s decomposition so the comparison isolates the
        # structured downside evaluator rather than the auxiliary variables.
        for i, value in enumerate(weights):
            x[prob["layout"]["s_plus"] + i] = max(
                value - prob["v"][i], 0.0
            )
            x[prob["layout"]["s_minus"] + i] = max(
                prob["v"][i] - value, 0.0
            )
        pairs = prob["Pairs"]
        for i in range(weights.size):
            for j in range(i + 1, weights.size):
                k = i * (2 * weights.size - i - 1) // 2 + (j - i - 1)
                x[prob["layout"]["q_plus"] + k] = max(
                    weights[i] - weights[j], 0.0
                )
                x[prob["layout"]["q_minus"] + k] = max(
                    weights[j] - weights[i], 0.0
                )

        expected = downside_slacks(prob, x).reshape(-1)
        expression = downside_expression_from_weights(
            weights, prob["v"], prob["a5"], prob["a5pair"]
        )
        np.testing.assert_allclose(
            prob["downside_budget"].reshape(-1) - expression,
            expected,
            rtol=1e-12,
            atol=1e-12,
        )
        self.assertGreater(pairs, 0)

    def test_structured_slacks_match_q_variable_slacks_multi_period(self):
        n = 5
        periods = 2
        prob = build_full5(
            n, N=periods, seed=23, a5=0.7, a5pair=0.2
        )
        x = prob["x0"].copy()
        rng = np.random.RandomState(29)
        weights = rng.uniform(0.01, 0.20, size=(periods, n))
        for m in range(periods):
            for i in range(n):
                value = weights[m, i]
                x[prob["layout"]["w"] + m * n + i] = value
                x[prob["layout"]["s_plus"] + m * n + i] = max(
                    value - prob["v"][i], 0.0
                )
                x[prob["layout"]["s_minus"] + m * n + i] = max(
                    prob["v"][i] - value, 0.0
                )
            for i in range(n):
                for j in range(i + 1, n):
                    k = (
                        i * (2 * n - i - 1) // 2
                        + (j - i - 1)
                    )
                    x[
                        prob["layout"]["q_plus"] + m * prob["Pairs"] + k
                    ] = max(weights[m, i] - weights[m, j], 0.0)
                    x[
                        prob["layout"]["q_minus"] + m * prob["Pairs"] + k
                    ] = max(weights[m, j] - weights[m, i], 0.0)

        np.testing.assert_allclose(
            downside_slacks_structured(prob, x),
            downside_slacks(prob, x),
            rtol=1e-12,
            atol=1e-12,
        )

    def test_structured_slacks_match_nonuniform_coefficients(self):
        n = 4
        pairs = n * (n - 1) // 2
        prob = build_full5(
            n,
            N=2,
            seed=37,
            a5=np.array([0.7, 0.8, 0.9, 1.0]),
            a5pair=np.arange(1, pairs + 1, dtype=float) * 0.1,
        )
        x = prob["x0"].copy()
        rng = np.random.RandomState(43)
        weights = rng.uniform(0.01, 0.20, size=(n, prob["N"]))
        for m in range(prob["N"]):
            for i in range(n):
                value = weights[i, m]
                x[prob["layout"]["w"] + m * n + i] = value
                x[prob["layout"]["s_plus"] + m * n + i] = max(
                    value - prob["v"][i], 0.0
                )
                x[prob["layout"]["s_minus"] + m * n + i] = max(
                    prob["v"][i] - value, 0.0
                )
            for i in range(n):
                for j in range(i + 1, n):
                    k = i * (2 * n - i - 1) // 2 + (j - i - 1)
                    x[
                        prob["layout"]["q_plus"] + m * pairs + k
                    ] = max(weights[i, m] - weights[j, m], 0.0)
                    x[
                        prob["layout"]["q_minus"] + m * pairs + k
                    ] = max(weights[j, m] - weights[i, m], 0.0)
        np.testing.assert_allclose(
            downside_slacks_structured(prob, x),
            downside_slacks(prob, x),
            rtol=1e-12,
            atol=1e-12,
        )

    def test_downside_row_linearization_matches_numeric_gradient(self):
        weights = np.array([0.2, -0.1, 0.5, 0.05])
        for index in range(weights.size):
            value, gradient, norm2 = downside_row_linearization(
                weights, index
            )
            expected_value = sum(
                max(weights[index] - weights[j], 0.0)
                for j in range(weights.size)
            )
            self.assertAlmostEqual(value, expected_value)
            self.assertAlmostEqual(norm2, float(gradient @ gradient))

            epsilon = 1e-7
            numeric = np.zeros_like(weights)
            for j in range(weights.size):
                plus = weights.copy()
                minus = weights.copy()
                plus[j] += epsilon
                minus[j] -= epsilon
                numeric[j] = (
                    downside_row_linearization(plus, index)[0]
                    - downside_row_linearization(minus, index)[0]
                ) / (2.0 * epsilon)
            np.testing.assert_allclose(
                gradient,
                numeric,
                rtol=1e-7,
                atol=1e-7,
            )

    def test_downside_row_linearization_has_valid_tie_subgradient(self):
        weights = np.array([0.2, 0.2, 0.1])
        value, gradient, norm2 = downside_row_linearization(weights, 0)
        self.assertAlmostEqual(value, 0.1)
        self.assertEqual(gradient[0], 1.0)
        self.assertEqual(gradient[1], 0.0)
        self.assertEqual(gradient[2], -1.0)
        self.assertAlmostEqual(norm2, float(gradient @ gradient))

    def test_project_downside_row_satisfies_kkt_conditions(self):
        rng = np.random.RandomState(31)
        for n in (2, 3, 7, 12):
            for _ in range(30):
                weights = rng.normal(size=n)
                index = int(rng.randint(n))
                current = np.maximum(
                    weights[index] - weights, 0.0
                ).sum()
                budget = max(0.0, current - rng.uniform(0.01, 2.0))
                projected = project_downside_row(
                    weights, index, budget
                )
                projected_value = np.maximum(
                    projected[index] - projected, 0.0
                ).sum()
                self.assertLessEqual(projected_value, budget + 1e-10)

                delta = projected - weights
                t = projected[index]
                strict = np.flatnonzero(
                    (projected < t - 1e-9)
                    & (np.arange(n) != index)
                )
                lam = (
                    float(delta[strict[0]])
                    if strict.size
                    else weights[index] - t
                )
                alpha = np.zeros(n, dtype=float)
                if lam > 1e-10:
                    for j in range(n):
                        if j == index:
                            continue
                        if projected[j] < t - 1e-9:
                            alpha[j] = 1.0
                        elif abs(projected[j] - t) <= 1e-9:
                            alpha[j] = (t - weights[j]) / lam
                            self.assertGreaterEqual(alpha[j], -1e-8)
                            self.assertLessEqual(alpha[j], 1.0 + 1e-8)

                    # KKT stationarity for the piecewise-linear row.
                    for j in range(n):
                        if j == index:
                            continue
                        self.assertAlmostEqual(
                            delta[j],
                            lam * alpha[j],
                            delta=1e-8,
                        )
                    self.assertAlmostEqual(
                        t - weights[index] + lam * alpha.sum(),
                        0.0,
                        delta=1e-8,
                    )

    def test_project_downside_row_is_identity_when_feasible(self):
        weights = np.array([0.2, -0.1, 0.5])
        projected = project_downside_row(weights, 0, 10.0)
        np.testing.assert_array_equal(projected, weights)

    def test_project_downside_row_regression_example(self):
        weights = np.array([0.27644576, 0.70054489, -0.44476746])
        projected = project_downside_row(weights, 1, 0.7122656582636406)
        np.testing.assert_allclose(
            projected,
            [0.4148296, 0.4148296, -0.29743606],
            rtol=1e-6,
            atol=1e-7,
        )

    def assert_reference_kkt(
        self,
        weights,
        projected,
        index,
        reference,
        c_reference,
        c_pair,
    ):
        scale = max(
            1.0,
            float(np.max(np.abs(weights))),
            float(np.max(np.abs(projected))),
            abs(reference),
        )
        tolerance = 1e-7 * scale
        projected_i = projected[index]
        strict = np.flatnonzero(
            (projected < projected_i - tolerance)
            & (np.arange(weights.size) != index)
        )
        if strict.size == 0:
            return
        multiplier = float(
            projected[strict[0]] - weights[strict[0]]
        )
        if multiplier <= 0.0:
            return

        alpha = np.zeros(weights.size, dtype=float)
        for j in range(weights.size):
            if j == index:
                continue
            if projected[j] < projected_i - tolerance:
                alpha[j] = 1.0
            elif abs(projected[j] - projected_i) <= tolerance:
                alpha[j] = (projected_i - weights[j]) / multiplier
                self.assertGreaterEqual(alpha[j], -tolerance)
                self.assertLessEqual(alpha[j], 1.0 + tolerance)
            else:
                self.assertLessEqual(
                    projected[j] - weights[j],
                    tolerance,
                )

        ratio = c_reference / c_pair
        if projected_i < reference - tolerance:
            beta = 1.0
        elif projected_i > reference + tolerance:
            beta = 0.0
        else:
            beta = (
                alpha.sum()
                + (projected_i - weights[index]) / multiplier
            ) / ratio
            self.assertGreaterEqual(beta, -tolerance)
            self.assertLessEqual(beta, 1.0 + tolerance)

        self.assertAlmostEqual(
            projected_i
            - weights[index]
            + multiplier * (alpha.sum() - ratio * beta),
            0.0,
            delta=tolerance,
        )
        for j in range(weights.size):
            if j == index:
                continue
            self.assertAlmostEqual(
                projected[j] - weights[j],
                multiplier * alpha[j],
                delta=tolerance,
            )

    def test_reference_projection_is_identity_when_feasible(self):
        weights = np.array([0.2, -0.1, 0.5])
        projected = project_downside_row_with_reference(
            weights, 0, 0.3, 10.0, 0.7, 1.2
        )
        np.testing.assert_array_equal(projected, weights)

    def test_reference_projection_boundary_regression(self):
        weights = np.array([-0.5793016, -0.19619597])
        projected = project_downside_row_with_reference(
            weights,
            index=1,
            reference=1.145222007454132,
            budget=0.6015742552150599,
            c_reference=0.508507670976172,
            c_pair=1.3763538089614413,
        )
        np.testing.assert_allclose(
            projected,
            [-0.03779703, -0.03779703],
            rtol=1e-7,
            atol=1e-8,
        )

    def test_reference_projection_satisfies_kkt_conditions(self):
        rng = np.random.RandomState(41)
        for n in (2, 3, 7, 12):
            for _ in range(30):
                weights = rng.normal(size=n)
                index = int(rng.randint(n))
                reference = float(rng.normal())
                c_reference = float(rng.uniform(0.0, 2.0))
                c_pair = float(rng.uniform(0.1, 2.0))
                current = downside_row_value_with_reference(
                    weights,
                    index,
                    reference,
                    c_reference,
                    c_pair,
                )
                budget = max(0.0, current - rng.uniform(0.01, 2.0))
                projected = project_downside_row_with_reference(
                    weights,
                    index,
                    reference,
                    budget,
                    c_reference,
                    c_pair,
                )
                self.assertLessEqual(
                    downside_row_value_with_reference(
                        projected,
                        index,
                        reference,
                        c_reference,
                        c_pair,
                    ),
                    budget + 1e-8,
                )
                self.assert_reference_kkt(
                    weights,
                    projected,
                    index,
                    reference,
                    c_reference,
                    c_pair,
                )


if __name__ == "__main__":
    unittest.main()
