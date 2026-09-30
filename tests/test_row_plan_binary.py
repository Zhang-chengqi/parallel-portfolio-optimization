import json
import os
import struct
import tempfile
import unittest

from portfolio.benchmarks.full5_gpu_structured import export_problem
from portfolio.methods.row_kernel_plan import build_row_kernel_plan
from portfolio.methods.row_plan_binary import (
    ROW_PLAN_HEADER,
    ROW_PLAN_SEGMENT_HEADER,
    read_row_plan_binary,
    write_row_plan_binary,
)
from portfolio.solvers.full5_problem import build_full5


class RowPlanBinaryTests(unittest.TestCase):
    def test_fixed_width_layout_matches_cuda_reader(self):
        self.assertEqual(struct.calcsize(ROW_PLAN_HEADER), 20)
        self.assertEqual(struct.calcsize(ROW_PLAN_SEGMENT_HEADER), 24)

    def _plan(self):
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
        return build_row_kernel_plan(metadata, max_rows_per_batch=3)

    def test_binary_round_trip(self):
        plan = self._plan()
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "plan.rpbin")
            write_row_plan_binary(plan, path)
            decoded = read_row_plan_binary(path)
        self.assertEqual(decoded, plan)

    def test_binary_rejects_bad_magic(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "plan.rpbin")
            with open(path, "wb") as handle:
                handle.write(b"bad!")
            with self.assertRaises(ValueError):
                read_row_plan_binary(path)

    def test_binary_rejects_unknown_version(self):
        plan = self._plan()
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "plan.rpbin")
            write_row_plan_binary(plan, path)
            data = bytearray(open(path, "rb").read())
            struct.pack_into("<i", data, 4, 999)
            with open(path, "wb") as handle:
                handle.write(data)
            with self.assertRaisesRegex(ValueError, "unsupported"):
                read_row_plan_binary(path)

    def test_binary_rejects_truncated_row_ids(self):
        plan = self._plan()
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "plan.rpbin")
            write_row_plan_binary(plan, path)
            data = open(path, "rb").read()
            with open(path, "wb") as handle:
                handle.write(data[:-4])
            with self.assertRaisesRegex(ValueError, "truncated"):
                read_row_plan_binary(path)


if __name__ == "__main__":
    unittest.main()
