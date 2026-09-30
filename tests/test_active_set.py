import unittest

import numpy as np

from portfolio.methods.active_set import (
    ActiveSetState,
    update_active_set_from_slack,
)
from portfolio.methods.row_selection import classify_downside_slack


class ActiveSetStateTests(unittest.TestCase):
    def test_converges_without_new_violations(self):
        state = ActiveSetState(max_rounds=4)
        step = state.update(
            classify_downside_slack(np.array([0.1, -0.2]), 1e-5)
        )
        self.assertEqual(step.new_rows, (1,))
        self.assertEqual(state.active_rows, {1})

        step = state.update(
            classify_downside_slack(np.array([0.1, 0.2]), 1e-5)
        )
        self.assertEqual(step.stop_reason, "converged")
        self.assertTrue(state.stopped)

    def test_no_new_rows_stops(self):
        state = ActiveSetState(max_rounds=4, active_rows={2})
        step = state.update(
            classify_downside_slack(np.array([0.0, 0.0, -0.1]), 1e-5)
        )
        self.assertEqual(step.new_rows, ())
        self.assertEqual(step.stop_reason, "no_new_rows")

    def test_max_rounds_is_reported(self):
        state = ActiveSetState(max_rounds=1)
        state.update(
            classify_downside_slack(np.array([-1.0]), 1e-5)
        )
        step = state.update(
            classify_downside_slack(np.array([-1.0]), 1e-5)
        )
        self.assertEqual(step.stop_reason, "max_rounds")
        self.assertEqual(step.new_rows, ())

    def test_slack_wrapper_matches_direct_update(self):
        active, step = update_active_set_from_slack(
            {0}, np.array([-0.1, 0.0, 0.2]), 1e-5
        )
        self.assertEqual(active, {0})
        self.assertEqual(step.new_rows, ())


if __name__ == "__main__":
    unittest.main()
