import unittest
import json

from portfolio.methods.row_groups import (
    full5_row_groups,
    full5_row_groups_dict,
)
from portfolio.solvers.full5_problem import build_full5


class RowGroupTests(unittest.TestCase):
    def test_row_groups_cover_problem_without_global_budget(self):
        prob = build_full5(5, N=2)
        groups = full5_row_groups(prob)
        self.assertEqual(groups.constraints_1.count, 10)
        self.assertEqual(groups.constraints_2.count, 5)
        self.assertEqual(groups.constraints_3.count, 5)
        self.assertEqual(groups.s_equalties.count, 10)
        self.assertEqual(groups.q_equalties.count, 20)
        self.assertEqual(groups.path_l1.count, 2)
        self.assertEqual(groups.pair_l1.count, 2)
        self.assertEqual(groups.downside.count, 10)
        self.assertIsNone(groups.global_budget)
        self.assertEqual(groups.nonnegative.stop, prob["m"])

    def test_row_groups_include_global_budget(self):
        prob = build_full5(4, N=1, global_budget=(0.0, 0.8))
        groups = full5_row_groups(prob)
        self.assertIsNotNone(groups.global_budget)
        self.assertEqual(groups.global_budget.count, 1)
        self.assertEqual(groups.global_budget.start, groups.downside.stop)
        self.assertEqual(groups.nonnegative.stop, prob["m"])

    def test_downside_matrix_uses_canonical_group(self):
        prob = build_full5(5, N=3)
        groups = full5_row_groups(prob)
        self.assertEqual(
            prob["A"][groups.downside.start:groups.downside.stop].shape[0],
            groups.downside.count,
        )

    def test_row_groups_are_json_serializable(self):
        prob = build_full5(4, N=2, global_budget=(0.0, 0.8))
        payload = full5_row_groups_dict(prob)
        encoded = json.dumps(payload, sort_keys=True)
        decoded = json.loads(encoded)
        self.assertEqual(decoded["downside"]["count"], 8)
        self.assertEqual(decoded["global_budget"]["count"], 1)


if __name__ == "__main__":
    unittest.main()
