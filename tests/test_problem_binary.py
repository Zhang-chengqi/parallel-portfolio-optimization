import os
import tempfile
import unittest

import numpy as np

from portfolio.benchmarks.full5_gpu_structured import (
    export_problem,
)
from portfolio.methods.problem_binary import (
    FULL5_MAGIC,
    g_matrix,
    g_slacks,
    read_problem_binary,
)
from portfolio.solvers.full5_problem import build_full5


class ProblemBinaryTests(unittest.TestCase):
    def _export(self, dtype):
        prob = build_full5(5, N=2)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "problem.bin")
            nh = export_problem(
                prob,
                path,
                tau=0.2,
                max_outer=8,
                dykstra_iter=7,
                eps_abs=1e-5,
                eps_rel=1e-4,
                feas_tol=1e-5,
                min_outer=2,
                dtype=dtype,
            )
            return nh, read_problem_binary(path, dtype=dtype)

    def test_float32_binary_round_trip(self):
        nh, payload = self._export(np.float32)
        self.assertEqual(payload.header.magic, FULL5_MAGIC)
        self.assertEqual(payload.header.n_halfspaces, nh)
        self.assertEqual(payload.g_ptr.size, nh + 1)
        self.assertEqual(payload.g_idx.size, payload.header.g_nnz)
        self.assertEqual(payload.q.dtype, np.float32)
        self.assertEqual(payload.h.shape, (nh,))
        self.assertEqual(g_matrix(payload).shape, (nh, payload.header.n_variables))
        self.assertEqual(g_slacks(payload, payload.x0).shape, (nh,))

    def test_float64_binary_round_trip(self):
        nh, payload = self._export(np.float64)
        self.assertEqual(payload.header.n_halfspaces, nh)
        self.assertEqual(payload.p_val.dtype, np.float64)
        self.assertEqual(payload.box_lower.dtype, np.float64)


if __name__ == "__main__":
    unittest.main()
