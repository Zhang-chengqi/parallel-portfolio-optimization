import unittest

from portfolio.benchmarks.full5_binding_suite import (
    _ranked_candidates,
    _select_candidate,
)


class BindingSuiteTests(unittest.TestCase):
    def test_selects_closest_cut_required_candidate(self):
        rows = [
            {
                "n_assets": 20,
                "n_periods": 1,
                "binding_class": "none",
                "full_status": "optimal",
                "relaxed_status": "optimal",
            },
            {
                "n_assets": 20,
                "n_periods": 1,
                "binding_class": "cut_required",
                "full_status": "optimal",
                "relaxed_status": "optimal",
                "relaxed_cut_fraction": 0.01,
            },
            {
                "n_assets": 20,
                "n_periods": 1,
                "binding_class": "cut_required",
                "full_status": "optimal",
                "relaxed_status": "optimal",
                "relaxed_cut_fraction": 0.12,
            },
        ]
        selected = _select_candidate(rows, 20, 1, 0.10)
        self.assertEqual(selected["relaxed_cut_fraction"], 0.12)

    def test_returns_none_without_binding_candidate(self):
        self.assertIsNone(_select_candidate([], 20, 1, 0.10))

    def test_ranked_candidates_keep_multiple_fallbacks(self):
        rows = [
            {
                "n_assets": 20,
                "n_periods": 1,
                "binding_class": "cut_required",
                "full_status": "optimal",
                "relaxed_status": "optimal",
                "relaxed_cut_fraction": 0.01,
            },
            {
                "n_assets": 20,
                "n_periods": 1,
                "binding_class": "cut_required",
                "full_status": "optimal",
                "relaxed_status": "optimal",
                "relaxed_cut_fraction": 0.12,
            },
        ]
        ranked = _ranked_candidates(rows, 20, 1, 0.10)
        self.assertEqual(len(ranked), 2)
        self.assertEqual(ranked[0]["relaxed_cut_fraction"], 0.12)


if __name__ == "__main__":
    unittest.main()
