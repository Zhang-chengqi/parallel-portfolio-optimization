import json
import unittest

from portfolio.methods.profiling import (
    launch_replay_invariant_errors,
    parse_profile_metrics,
    persistent_consistency_errors,
    profile_schema,
    screen_consistency_errors,
)


SAMPLE = """
full5_gpu_solver: nv=1002000 nh_used=1004
[profile] graph_replays=8 graph_chunk_sweeps=25 solver_wall=91.721s
[profile] sweeps=4650 sweep_stream=91.500s solver_wall=91.700s n=1000 N=1
  equality       0.745s    1.8%
  box            0.186s    0.4%
  path-L1        0.049s    0.1%
  pair-L1        5.590s   13.3%
  tail-HS       30.978s   73.9%
  nonneg         0.104s    0.2%
  check          4.265s   10.2%
  halfspace_kernel_launches=4659300
  row0_nnz=2000 expected_path=2000 row1_nnz=999000 expected_pair=999000
[screen] rows=1004 violated=3 active=10 near_active=13 inactive=991 tol=1.000e-05 stop_reason=violated
status=converged outer=4
"""


class ProfilingTests(unittest.TestCase):
    def test_parse_profile_metrics(self):
        metrics = parse_profile_metrics(SAMPLE)
        self.assertEqual(metrics["graph_replays"], 8)
        self.assertEqual(metrics["graph_chunk_sweeps"], 25)
        self.assertEqual(metrics["sweeps"], 4650)
        self.assertAlmostEqual(metrics["solver_wall_s"], 91.7)
        self.assertAlmostEqual(metrics["sweep_stream_s"], 91.5)
        self.assertAlmostEqual(metrics["tail_halfspace_s"], 30.978)
        self.assertAlmostEqual(metrics["downside_s"], 30.978)
        self.assertEqual(metrics["n_assets"], 1000)
        self.assertEqual(metrics["n_periods"], 1)
        self.assertNotIn("n", metrics)
        self.assertNotIn("N", metrics)
        self.assertEqual(metrics["halfspace_kernel_launches"], 4659300)
        self.assertEqual(metrics["row1_nnz"], 999000)
        self.assertEqual(metrics["expected_pair"], 999000)
        self.assertEqual(metrics["screen_violated"], 3)
        self.assertEqual(metrics["screen_active"], 10)
        self.assertEqual(metrics["screen_near_active"], 13)
        self.assertEqual(metrics["screen_inactive"], 991)
        self.assertAlmostEqual(metrics["screen_tol"], 1e-5)
        self.assertEqual(metrics["screen_stop_reason"], "violated")

    def test_profile_schema_is_json_serializable(self):
        payload = {"schema": profile_schema(), "metrics": parse_profile_metrics(SAMPLE)}
        decoded = json.loads(json.dumps(payload))
        self.assertEqual(decoded["metrics"]["n_periods"], 1)

    def test_missing_profile_returns_empty_mapping(self):
        self.assertEqual(parse_profile_metrics("status=converged\n"), {})

    def test_parse_persistent_projection_phase(self):
        metrics = parse_profile_metrics(
            "[profile] sweeps=10 sweep_stream=1.000s "
            "solver_wall=1.100s n=100 N=1\n"
            "  persistent 0.750s 75.0%\n"
            "  halfspace_kernel_launches=10\n"
        )
        self.assertAlmostEqual(metrics["persistent_s"], 0.75)
        self.assertEqual(metrics["halfspace_kernel_launches"], 10)

    def test_screen_consistency_detects_mismatch(self):
        metrics = parse_profile_metrics(SAMPLE)
        self.assertEqual(
            screen_consistency_errors(
                metrics,
                rows=1004,
                violated=3,
                active=10,
                near_active=13,
                inactive=991,
            ),
            [],
        )
        self.assertEqual(
            screen_consistency_errors(
                metrics,
                rows=1004,
                violated=4,
                active=10,
                near_active=13,
                inactive=990,
            ),
            [
                "screen_violated: cuda=3 host=4",
                "screen_inactive: cuda=991 host=990",
            ],
        )

    def test_screen_consistency_uses_strict_active_semantics(self):
        """A deeply violated row must not be counted as active on either side.

        Regression for the host/CUDA mismatch where CUDA used ``slack <= tol``
        while the host used ``abs(slack) <= tol``.
        """
        metrics = parse_profile_metrics(
            "[screen] rows=4 violated=1 active=2 near_active=3 inactive=1 "
            "tol=1.000e-05 stop_reason=violated\n"
        )
        self.assertEqual(
            screen_consistency_errors(
                metrics,
                rows=4,
                violated=1,
                active=2,
                near_active=3,
                inactive=1,
            ),
            [],
        )

    def test_screen_consistency_requires_screen_record(self):
        """A run without any [screen] record must fail instead of passing."""
        self.assertEqual(
            screen_consistency_errors(
                {"sweeps": 10},
                rows=10,
                violated=0,
                active=0,
                near_active=0,
                inactive=10,
            ),
            ["screen_rows: missing (FULL5_SCREEN did not take effect)"],
        )

    def test_screen_consistency_rejects_partial_record(self):
        self.assertEqual(
            screen_consistency_errors(
                {"screen_rows": 10},
                rows=10,
                violated=0,
                active=0,
                near_active=0,
                inactive=10,
            ),
            [
                "screen_active: missing",
                "screen_inactive: missing",
                "screen_near_active: missing",
                "screen_violated: missing",
            ],
        )

    def test_persistent_consistency_requires_profile_fields(self):
        self.assertEqual(
            persistent_consistency_errors(
                {"sweeps": 10, "halfspace_kernel_launches": 10}
            ),
            ["persistent_s: missing"],
        )

    def test_persistent_consistency_checks_launch_count(self):
        self.assertEqual(
            persistent_consistency_errors(
                {
                    "sweeps": 10,
                    "halfspace_kernel_launches": 10,
                    "persistent_s": 0.5,
                }
            ),
            [],
        )
        self.assertEqual(
            persistent_consistency_errors(
                {
                    "sweeps": 10,
                    "halfspace_kernel_launches": 100,
                    "persistent_s": 0.5,
                }
            ),
            ["halfspace_kernel_launches: persistent=100 sweeps=10"],
        )

    def test_sequential_launch_invariant_rejects_mismatch(self):
        self.assertEqual(
            launch_replay_invariant_errors(
                {
                    "sweeps": 10,
                    "halfspace_kernel_launches": 99,
                    "nh_used": 4,
                },
                mode="sequential",
            ),
            [
                "halfspace_kernel_launches: "
                "sequential=99 expected=40 sweeps=10 nh_used=4"
            ],
        )

    def test_graph_replay_invariant_rejects_mismatch(self):
        self.assertEqual(
            launch_replay_invariant_errors(
                {
                    "graph_replays": 3,
                    "graph_chunk_sweeps": 10,
                    "sweeps": 31,
                },
                mode="graph",
            ),
            [
                "graph_replays: graph=30 expected=31 "
                "chunk_sweeps=10 sweeps=31"
            ],
        )

    def test_launch_invariants_require_positive_counts(self):
        self.assertEqual(
            launch_replay_invariant_errors(
                {
                    "sweeps": 10,
                    "halfspace_kernel_launches": 10,
                },
                mode="persistent",
                nh_used=0,
            ),
            ["nh_used: must be positive, got 0"],
        )
        self.assertEqual(
            launch_replay_invariant_errors(
                {
                    "graph_replays": 1,
                    "graph_chunk_sweeps": 0,
                    "sweeps": 10,
                },
                mode="graph",
            ),
            ["graph_chunk_sweeps: must be positive, got 0"],
        )


if __name__ == "__main__":
    unittest.main()
