"""Ordinary equality constraints must survive the GPU problem export."""

import numpy as np
import json

from portfolio.benchmarks.full5_gpu_structured import export_problem
from portfolio.methods.problem_binary import g_matrix, read_problem_binary
from portfolio.solvers.full5_problem import build_full5


def export(prob, tmp_path):
    path = tmp_path / "problem.bin"
    metadata = tmp_path / "metadata.json"
    export_problem(
        prob, path, tau=0.2, max_outer=8, dykstra_iter=3,
        eps_abs=1e-5, eps_rel=1e-4, feas_tol=1e-5, min_outer=2,
        metadata_out=metadata,
    )
    return read_problem_binary(path), json.loads(metadata.read_text(encoding="utf-8"))


def test_exact_global_budget_is_exported_in_both_directions(tmp_path):
    prob = build_full5(3, global_budget=(1.0, 1.0))
    payload, metadata = export(prob, tmp_path)
    rows = metadata["groups"]["global_budget"]["g_rows_exported"]
    assert len(rows) == 2
    G = g_matrix(payload)[rows]
    for total in (0.9, 1.1):
        x = prob["x0"].copy()
        x[:3] = total / 3
        assert np.any(G @ x > payload.h[rows] + 1e-6)


def test_fixed_weight_bounds_remain_fixed_after_export(tmp_path):
    prob = build_full5(3, delta=0.0)
    payload, _ = export(prob, tmp_path)
    np.testing.assert_allclose(payload.box_lower[:3], prob["w0"])
    np.testing.assert_allclose(payload.box_upper[:3], prob["w0"])
