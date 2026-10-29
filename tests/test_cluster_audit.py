import json
import tempfile
import unittest
from pathlib import Path

from scripts.audit_cluster_results import (
    compare_sequential_persistent,
    generation_invariant_errors,
    summarize_generation,
)


def _write_summary(path: Path, rounds, **run_overrides):
    run = {
        "n_assets": 100,
        "n_periods": 1,
        "full_nh": 102,
        "mosek_objective": -1.0,
        "objective": -0.999,
        "obj_gap": 1e-4,
        "max_violation": 1e-6,
        "min_slack": 2e-6,
        "active_1e-5": 0,
        "violated_1e-5": 0,
        "stop_reason": "converged",
        "rounds": rounds,
    }
    run.update(run_overrides)
    path.write_text(
        json.dumps({"runs": [run]}),
        encoding="utf-8",
    )


class ClusterAuditTests(unittest.TestCase):
    def test_summarize_generation_aggregates_round_metrics(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "summary.json"
            _write_summary(
                path,
                [
                    {
                        "solver_process_wall_s": 0.25,
                        "included_downside": 2,
                        "nh_used": 100,
                        "profile": {
                            "sweeps": 10,
                            "halfspace_kernel_launches": 1000,
                        },
                    },
                    {
                        "solver_process_wall_s": 0.75,
                        "included_downside": 5,
                        "nh_used": 100,
                        "profile": {
                            "sweeps": 20,
                            "halfspace_kernel_launches": 2000,
                        },
                    },
                ],
            )
            record = summarize_generation(path)[0]
        self.assertAlmostEqual(record["solver_process_wall_s"], 1.0)
        self.assertEqual(record["sweeps"], 30)
        self.assertEqual(record["halfspace_kernel_launches"], 3000)
        self.assertEqual(record["included_downside"], 5)
        self.assertTrue(record["sequential_profile_consistent"])
        self.assertFalse(record["persistent_profile_consistent"])

    def test_compare_sequential_and_persistent_launches(self):
        sequential = [
            {
                "n_assets": 100,
                "n_periods": 1,
                "solver_process_wall_s": 2.0,
                "halfspace_kernel_launches": 1000,
                "sequential_profile_consistent": True,
            }
        ]
        persistent = [
            {
                "n_assets": 100,
                "n_periods": 1,
                "solver_process_wall_s": 1.0,
                "sweeps": 10,
                "halfspace_kernel_launches": 10,
                "persistent_profile_consistent": True,
            }
        ]
        comparison = compare_sequential_persistent(
            sequential, persistent
        )[0]
        self.assertAlmostEqual(comparison["time_ratio"], 2.0)
        self.assertAlmostEqual(comparison["launch_ratio"], 100.0)
        self.assertTrue(comparison["sequential_profile_consistent"])
        self.assertTrue(comparison["persistent_profile_consistent"])

    def test_generation_audit_rejects_launch_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "summary.json"
            _write_summary(
                path,
                [
                    {
                        "nh_used": 4,
                        "profile": {
                            "sweeps": 10,
                            "halfspace_kernel_launches": 99,
                        },
                    }
                ],
            )

            errors = generation_invariant_errors(path, mode="sequential")

        self.assertEqual(
            errors,
            [
                "summary.json:runs[0].rounds[0]: "
                "halfspace_kernel_launches: sequential=99 expected=40 "
                "sweeps=10 nh_used=4"
            ],
        )


if __name__ == "__main__":
    unittest.main()
