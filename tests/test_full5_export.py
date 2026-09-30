import json
import os
import struct
import tempfile
import unittest

import numpy as np
import scipy.sparse as sp

from portfolio.benchmarks.full5_gpu_structured import (
    MAGIC,
    export_problem,
    parse_solver_status,
    precision_dtype,
    summarize_run_statuses,
)
from portfolio.solvers.full5_problem import build_full5


class Full5ExportTests(unittest.TestCase):
    def test_parse_solver_status_uses_final_status_line(self):
        stdout = "\n".join([
            "status=max_outer outer=8 primal=1e-2 dual=1e-2 feas=1e-2",
            "status=converged outer=4 primal=1e-7 dual=1e-7 feas=1e-6",
        ])
        parsed = parse_solver_status(stdout)
        self.assertEqual(parsed["status"], "converged")
        self.assertEqual(parsed["outer"], "4")

    def test_summarize_run_statuses_marks_partial_results(self):
        valid, row_status, solver_status = summarize_run_statuses(
            ["max_outer", "converged", "converged"], 3
        )
        self.assertEqual(valid, 2)
        self.assertEqual(row_status, "partial_converged")
        self.assertEqual(solver_status, "mixed")

    def test_summarize_run_statuses_rejects_max_outer(self):
        valid, row_status, solver_status = summarize_run_statuses(
            ["max_outer", "max_outer"], 2
        )
        self.assertEqual(valid, 0)
        self.assertEqual(row_status, "max_outer")
        self.assertEqual(solver_status, "max_outer")

    def test_sparse_problem_header_and_payload_size(self):
        prob = build_full5(5, N=1)
        tau = 0.2
        feas_tol = 1e-5
        header_fmt = "<11i4f3i"
        header_size = struct.calcsize(header_fmt)

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "problem.bin")
            nh = export_problem(
                prob,
                path,
                tau=tau,
                max_outer=8,
                dykstra_iter=3,
                eps_abs=1e-5,
                eps_rel=1e-4,
                feas_tol=feas_tol,
                min_outer=2,
            )

            with open(path, "rb") as handle:
                header = struct.unpack(header_fmt, handle.read(header_size))

            nv = int(prob["n"])
            p_nnz = int((sp.eye(nv, format="csc") + tau * prob["P"]).nnz)
            n_assets = int(prob["n_assets"])
            g_nnz = int(header[4])
            expected_size = (
                header_size
                + (nv + 1) * 4
                + p_nnz * 4
                + p_nnz * 4
                + nv * 4
                + nv * 4
                + n_assets * 4
                + (nh + 1) * 4
                + g_nnz * 4
                + g_nnz * 4
                + nh * 4
                + nh * 4
                + nh * 4
                + nv * 4
                + nv * 4
            )

            self.assertEqual(header[0], MAGIC)
            self.assertEqual(header[1], nv)
            self.assertEqual(header[2], nh)
            self.assertEqual(nh, 7)
            self.assertGreater(g_nnz, 0)
            self.assertAlmostEqual(header[14], feas_tol)
            self.assertEqual(os.path.getsize(path), expected_size)

    def test_double_problem_payload_uses_float64(self):
        prob = build_full5(5, N=1)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "problem.bin")
            nh = export_problem(
                prob,
                path,
                tau=0.2,
                max_outer=8,
                dykstra_iter=3,
                eps_abs=1e-5,
                eps_rel=1e-4,
                feas_tol=1e-5,
                min_outer=2,
                dtype=precision_dtype("double"),
            )

            header_fmt = "<11i4f3i"
            header_size = struct.calcsize(header_fmt)
            nv = int(prob["n"])
            p_nnz = int((sp.eye(nv, format="csc") + 0.2 * prob["P"]).nnz)
            n_assets = int(prob["n_assets"])
            with open(path, "rb") as handle:
                header = struct.unpack(header_fmt, handle.read(header_size))
            g_nnz = int(header[4])
            expected_size = (
                header_size
                + (nv + 1) * 4
                + p_nnz * 4
                + p_nnz * 8
                + nv * 8
                + nv * 8
                + n_assets * 8
                + (nh + 1) * 4
                + g_nnz * 4
                + g_nnz * 8
                + nh * 8
                + nh * 8
                + nh * 4
                + nv * 8
                + nv * 8
            )
            self.assertEqual(os.path.getsize(path), expected_size)

    def test_export_metadata_records_row_groups(self):
        prob = build_full5(5, N=1, global_budget=(0.0, 0.8))
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "problem.bin")
            metadata_path = os.path.join(tmp, "problem.meta.json")
            nh = export_problem(
                prob,
                path,
                tau=0.2,
                max_outer=8,
                dykstra_iter=3,
                eps_abs=1e-5,
                eps_rel=1e-4,
                feas_tol=1e-5,
                min_outer=2,
                metadata_out=metadata_path,
            )
            metadata = json.loads(
                open(metadata_path, encoding="utf-8").read()
            )

        self.assertEqual(metadata["schema_version"], 1)
        self.assertEqual(metadata["n_halfspaces"], nh)
        self.assertIsNone(metadata["active_g_rows"])
        self.assertEqual(metadata["groups"]["path_l1"]["count"], 1)
        self.assertEqual(metadata["groups"]["pair_l1"]["count"], 1)
        self.assertEqual(metadata["groups"]["downside"]["count"], 5)
        self.assertEqual(metadata["groups"]["global_budget"]["count"], 2)
        self.assertEqual(len(metadata["a_to_g_rows"]), 9)

    def test_export_metadata_tracks_active_rows(self):
        n = 5
        prob = build_full5(n, N=1, global_budget=(0.0, 0.8))
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "problem.bin")
            metadata_path = os.path.join(tmp, "problem.meta.json")
            nh = export_problem(
                prob,
                path,
                tau=0.2,
                max_outer=8,
                dykstra_iter=3,
                eps_abs=1e-5,
                eps_rel=1e-4,
                feas_tol=1e-5,
                min_outer=2,
                active_g_rows={0, 1, 4, 7, 8},
                metadata_out=metadata_path,
            )
            metadata = json.loads(
                open(metadata_path, encoding="utf-8").read()
            )

        self.assertEqual(nh, 5)
        self.assertEqual(metadata["active_g_rows"], [0, 1, 4, 7, 8])
        self.assertEqual(metadata["groups"]["path_l1"]["count"], 1)
        self.assertEqual(metadata["groups"]["pair_l1"]["count"], 1)
        self.assertEqual(metadata["groups"]["downside"]["count"], 1)
        self.assertEqual(metadata["groups"]["global_budget"]["count"], 2)
        exported = [
            item["g_row_exported"] for item in metadata["a_to_g_rows"]
        ]
        self.assertEqual(sorted(exported), list(range(nh)))

    def test_n1_coordinate_bounds_are_merged_into_box(self):
        prob = build_full5(7, N=1)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "problem.bin")
            export_problem(
                prob,
                path,
                tau=0.2,
                max_outer=8,
                dykstra_iter=3,
                eps_abs=1e-5,
                eps_rel=1e-4,
                feas_tol=1e-5,
                min_outer=2,
            )
            with open(path, "rb") as handle:
                header_fmt = "<11i4f3i"
                header_size = struct.calcsize(header_fmt)
                header = struct.unpack(header_fmt, handle.read(header_size))
                nv = int(header[1])
                nh = int(header[2])
                nnz = int(header[3])
                g_nnz = int(header[4])
                n_assets = int(header[9])

                def skip(items):
                    handle.seek(items, os.SEEK_CUR)

                skip((nv + 1) * 4)
                skip(nnz * 4)
                skip(nnz * 4)
                skip(nv * 4)
                skip(nv * 4)
                skip(n_assets * 4)
                skip((nh + 1) * 4)
                skip(g_nnz * 4)
                skip(g_nnz * 4)
                skip(nh * 4)
                skip(nh * 4)
                skip(nh * 4)
                lower = np.fromfile(handle, dtype=np.float32, count=nv)
                upper = np.fromfile(handle, dtype=np.float32, count=nv)

        expected_lower = np.full(nv, -1e10, dtype=float)
        expected_upper = np.full(nv, 1e10, dtype=float)
        first_nonneg = prob["A"].shape[0] - (nv - prob["layout"]["s_plus"])
        for row_index in range(first_nonneg):
            row = prob["A"].getrow(row_index).tocsr()
            row.sum_duplicates()
            row.eliminate_zeros()
            if row.nnz != 1:
                continue
            col = int(row.indices[0])
            coef = float(row.data[0])
            lo = float(prob["l"][row_index])
            hi = float(prob["u"][row_index])
            if coef > 0.0:
                row_lower, row_upper = lo / coef, hi / coef
            else:
                row_lower, row_upper = hi / coef, lo / coef
            expected_lower[col] = max(expected_lower[col], row_lower)
            expected_upper[col] = min(expected_upper[col], row_upper)

        self.assertTrue(np.allclose(lower, expected_lower))
        self.assertTrue(np.allclose(upper, expected_upper))


if __name__ == "__main__":
    unittest.main()
