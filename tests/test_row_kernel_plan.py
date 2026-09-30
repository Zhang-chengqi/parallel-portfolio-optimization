import json
import os
import tempfile
import unittest

from portfolio.benchmarks.full5_gpu_structured import export_problem
from portfolio.methods.row_kernel_plan import (
    build_row_kernel_plan,
    read_row_kernel_plan,
    write_row_kernel_plan,
)
from portfolio.solvers.full5_problem import build_full5


class RowKernelPlanTests(unittest.TestCase):
    def test_row_plan_tracks_groups_and_batches(self):
        prob = build_full5(7, N=2, global_budget=(0.0, 0.8))
        with tempfile.TemporaryDirectory() as tmp:
            metadata_path = os.path.join(tmp, "problem.meta.json")
            export_problem(
                prob,
                os.path.join(tmp, "problem.bin"),
                tau=0.2,
                max_outer=8,
                dykstra_iter=3,
                eps_abs=1e-5,
                eps_rel=1e-4,
                feas_tol=1e-5,
                min_outer=2,
                metadata_out=metadata_path,
            )
            metadata = json.loads(open(metadata_path, encoding="utf-8").read())

        plan = build_row_kernel_plan(metadata, max_rows_per_batch=3)
        segments = {item["group"]: item for item in plan["segments"]}
        self.assertEqual(segments["constraints_2"]["batch_count"], 5)
        self.assertEqual(segments["constraints_3"]["batch_count"], 5)
        self.assertEqual(segments["path_l1"]["batch_count"], 1)
        self.assertEqual(segments["pair_l1"]["batch_count"], 1)
        self.assertEqual(segments["downside"]["batch_count"], 5)
        self.assertEqual(segments["global_budget"]["batch_count"], 1)
        self.assertEqual(
            segments["downside"]["total_nnz"],
            sum(
                metadata["row_nnz"][row]
                for row in segments["downside"]["rows_exported"]
            ),
        )

    def test_row_plan_rejects_bad_schema(self):
        with self.assertRaisesRegex(ValueError, "unsupported"):
            build_row_kernel_plan({"schema_version": 2})

    def test_row_plan_json_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan = {
                "schema_version": 1,
                "max_rows_per_batch": 2,
                "row_count": 3,
                "segments": [
                    {
                        "group": "path_l1",
                        "rows_exported": [0, 1, 2],
                        "rows_original": [0, 1, 2],
                        "total_nnz": 4,
                        "batch_count": 2,
                    }
                ],
            }
            path = os.path.join(tmp, "plan.json")
            write_row_kernel_plan(plan, path)
            decoded = read_row_kernel_plan(path)
        self.assertEqual(decoded, plan)

    def test_row_plan_rejects_missing_fields(self):
        with self.assertRaisesRegex(ValueError, "missing n_halfspaces"):
            build_row_kernel_plan(
                {"schema_version": 1, "row_nnz": [], "groups": {}}
            )
        with self.assertRaisesRegex(ValueError, "missing segments"):
            write_row_kernel_plan(
                {
                    "schema_version": 1,
                    "max_rows_per_batch": 2,
                    "row_count": 0,
                },
                "unused.json",
            )

    def test_row_plan_rejects_duplicate_and_uncovered_rows(self):
        base = {
            "schema_version": 1,
            "max_rows_per_batch": 2,
            "row_count": 2,
            "segments": [
                {
                    "group": "path_l1",
                    "rows_exported": [0, 0],
                    "rows_original": [0, 1],
                    "total_nnz": 4,
                    "batch_count": 1,
                }
            ],
        }
        with self.assertRaisesRegex(ValueError, "duplicate"):
            write_row_kernel_plan(base, "unused.json")

        base["segments"][0]["rows_exported"] = [0]
        base["segments"][0]["rows_original"] = [0]
        with self.assertRaisesRegex(ValueError, "coverage"):
            write_row_kernel_plan(base, "unused.json")

    def test_row_plan_rejects_inconsistent_batch_count(self):
        plan = {
            "schema_version": 1,
            "max_rows_per_batch": 2,
            "row_count": 1,
            "segments": [
                {
                    "group": "path_l1",
                    "rows_exported": [0],
                    "rows_original": [0],
                    "total_nnz": 4,
                    "batch_count": 2,
                }
            ],
        }
        with self.assertRaisesRegex(ValueError, "batch_count"):
            write_row_kernel_plan(plan, "unused.json")


if __name__ == "__main__":
    unittest.main()
