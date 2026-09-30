import json
import os
import tempfile
import unittest

import numpy as np

from portfolio.benchmarks.full5_gpu_structured import export_problem
from portfolio.methods.problem_binary import read_problem_binary
from portfolio.methods.row_kernel_plan import build_row_kernel_plan
from portfolio.solvers.full5_problem import build_full5


class InterfaceContractTests(unittest.TestCase):
    def test_binary_metadata_and_row_plan_agree(self):
        prob = build_full5(8, N=2, global_budget=(0.0, 0.8))
        with tempfile.TemporaryDirectory() as tmp:
            binary_path = os.path.join(tmp, "problem.bin")
            metadata_path = os.path.join(tmp, "problem.meta.json")
            nh = export_problem(
                prob,
                binary_path,
                tau=0.2,
                max_outer=8,
                dykstra_iter=7,
                eps_abs=1e-5,
                eps_rel=1e-4,
                feas_tol=1e-5,
                min_outer=2,
                metadata_out=metadata_path,
            )
            binary = read_problem_binary(binary_path, dtype=np.float32)
            metadata = json.loads(open(metadata_path, encoding="utf-8").read())

        plan = build_row_kernel_plan(metadata, max_rows_per_batch=3)
        self.assertEqual(binary.header.n_halfspaces, nh)
        self.assertEqual(metadata["n_halfspaces"], nh)
        self.assertEqual(plan["row_count"], nh)
        self.assertEqual(len(metadata["row_nnz"]), nh)
        self.assertEqual(
            metadata["n_variables"], binary.header.n_variables
        )
        self.assertEqual(metadata["n_assets"], binary.header.n_assets)
        self.assertEqual(metadata["periods"], binary.header.n_periods)

        exported = [
            row
            for segment in plan["segments"]
            for row in segment["rows_exported"]
        ]
        self.assertEqual(sorted(exported), list(range(nh)))


if __name__ == "__main__":
    unittest.main()
