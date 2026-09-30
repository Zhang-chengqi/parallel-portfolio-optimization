import unittest

import numpy as np

from portfolio.solvers.portfolio_problem import _load_returns, generate_problem


class PortfolioScalingTests(unittest.TestCase):
    def test_synthetic_extension_above_real_data_size(self):
        mu, sigma, returns = _load_returns(1500, 120)
        self.assertEqual(mu.shape, (1500,))
        self.assertEqual(sigma.shape, (1500, 1500))
        self.assertEqual(returns.shape, (120, 1500))

    def test_generate_problem_seed_selects_distinct_instances(self):
        first = generate_problem(8, seed=42)
        second = generate_problem(8, seed=43)
        self.assertFalse(np.array_equal(first["P"].toarray(), second["P"].toarray()))
        self.assertFalse(np.array_equal(first["A"].toarray(), second["A"].toarray()))


if __name__ == "__main__":
    unittest.main()
