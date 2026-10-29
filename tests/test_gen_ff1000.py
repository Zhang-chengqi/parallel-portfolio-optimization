import unittest

import numpy as np

from portfolio.utils.gen_ff1000 import generate_ff1000_returns


class GenFF1000Tests(unittest.TestCase):
    def setUp(self):
        self.dates = np.asarray([202001, 202002, 202003, 202004])
        self.factors = np.asarray(
            [
                [0.01, 0.00, 0.01, 0.00, 0.00],
                [-0.02, 0.01, 0.00, 0.01, 0.00],
                [0.03, -0.01, 0.02, 0.00, 0.01],
                [0.00, 0.02, -0.01, 0.01, -0.01],
            ]
        )

    def test_generator_does_not_advance_global_numpy_rng(self):
        np.random.seed(123)
        expected = np.random.random(3)
        np.random.seed(123)

        generate_ff1000_returns(
            self.dates,
            self.factors,
            n_assets=5,
            seed=42,
        )

        np.testing.assert_allclose(np.random.random(3), expected)

    def test_generator_is_reproducible_by_local_seed(self):
        first, _, _, _ = generate_ff1000_returns(
            self.dates,
            self.factors,
            n_assets=5,
            seed=42,
        )
        second, _, _, _ = generate_ff1000_returns(
            self.dates,
            self.factors,
            n_assets=5,
            seed=42,
        )
        different, _, _, _ = generate_ff1000_returns(
            self.dates,
            self.factors,
            n_assets=5,
            seed=43,
        )

        np.testing.assert_allclose(first, second)
        self.assertFalse(np.allclose(first, different))


if __name__ == "__main__":
    unittest.main()
