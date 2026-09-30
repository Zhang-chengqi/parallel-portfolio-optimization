import unittest

from portfolio.benchmarks.repeat import (
    is_complete_run,
    result_is_success,
    run_repeated,
)


class RepeatTests(unittest.TestCase):
    def test_result_prefers_last_success_over_last_failure(self):
        statuses = iter(["solved", "solved", "max_iter"])

        def solve():
            status = next(statuses)
            return {
                "status": status,
                "time_s": 1.0,
                "iter": 7 if status == "solved" else 99,
            }

        stats = run_repeated(solve, runs=3, warmup=False)

        self.assertEqual(stats["result"]["status"], "solved")
        self.assertEqual(stats["last_any"]["status"], "max_iter")
        self.assertEqual(stats["valid_runs"], 2)
        self.assertEqual(stats["failed_runs"], 1)

    def test_result_keeps_last_failure_when_all_runs_fail(self):
        def solve():
            return {"status": "max_iter", "time_s": 1.0, "iter": 99}

        stats = run_repeated(solve, runs=2, warmup=False)

        self.assertEqual(stats["result"]["status"], "max_iter")
        self.assertIsNone(stats["last_success"])
        self.assertEqual(stats["valid_runs"], 0)
        self.assertEqual(stats["failed_runs"], 2)

    def test_result_is_success_uses_valid_run_count(self):
        self.assertTrue(result_is_success({"status": "solved", "valid_runs": 2}))
        self.assertFalse(result_is_success({"status": "failed", "valid_runs": 0}))
        self.assertTrue(result_is_success({"status": "optimal"}))

    def test_complete_run_requires_all_requested_runs(self):
        self.assertTrue(is_complete_run({
            "valid_runs": "10.000000", "requested_runs": "10",
        }))
        self.assertFalse(is_complete_run({
            "valid_runs": "9", "requested_runs": "10",
        }))
        self.assertFalse(is_complete_run({
            "valid_runs": "0", "requested_runs": "10",
        }))
        self.assertTrue(is_complete_run({"valid_runs": "1"}))


if __name__ == "__main__":
    unittest.main()
