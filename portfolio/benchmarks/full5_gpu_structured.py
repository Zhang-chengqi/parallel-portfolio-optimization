#!/usr/bin/env python3
"""Run the CUDA structured full-five-constraint solver prototype.

The Python side builds the problem and exports only the remaining affine
inequalities.  Decomposition equalities are projected exactly in CUDA with
the closed form for `H = 3 I + D^T D = (n+3) I - 11^T`, while the remaining
inequalities and nonnegative slacks use Dykstra updates.  The actual x-update
and projection loop execute in the platform-specific `full5_gpu_solver`
binary located by the shared build helper.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from portfolio.benchmarks.full5_reference import mosek_solve
from portfolio.benchmarks.full5_stats import summarize_times
from portfolio.binaries import find_cuosqp_binary
from portfolio.methods.row_groups import full5_row_groups
from portfolio.paths import output_path
from portfolio.checkpoint import completed_keys, key_for, open_resumable_csv
from portfolio.solvers.full5_problem import (
    DEFAULT_FULL5_MONTHS,
    build_full5,
    max_violation,
    original_objective,
)


# FUL8 adds exported elementwise box bounds to the original FUL7 payload.
MAGIC = 0x46554C38


def parse_solver_status(stdout: str) -> dict[str, str]:
    """Parse the final status line emitted by full5_gpu_solver."""
    fields: dict[str, str] = {}
    for raw_line in stdout.splitlines():
        line = raw_line.strip()
        if not line.startswith("status="):
            continue
        parsed: dict[str, str] = {}
        for item in line.split():
            if "=" in item:
                key, value = item.split("=", 1)
                parsed[key] = value
        if parsed:
            fields = parsed
    return fields


def precision_dtype(precision: str):
    if precision == "single":
        return np.float32
    if precision == "double":
        return np.float64
    raise ValueError(f"unknown precision {precision!r}")


def solver_environment(
    *,
    persistent: bool = False,
    profile: bool = False,
    active_diag: bool = False,
    trace_projection: bool = False,
    screen: bool = False,
    screen_tol: float | None = None,
    verbose: bool = False,
    graph: bool = False,
    skip_downside: bool = False,
) -> dict[str, str]:
    """Build a deterministic environment for the CUDA prototype process."""
    environment = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("FULL5_")
    }
    for key, enabled in (
        ("FULL5_PERSISTENT", persistent),
        ("FULL5_PROFILE", profile),
        ("FULL5_ACTIVE_DIAG", active_diag),
        ("FULL5_TRACE_PROJECTION", trace_projection),
        ("FULL5_SCREEN", screen),
        ("FULL5_VERBOSE", verbose),
        ("FULL5_GRAPH", graph),
        ("FULL5_SKIP_DOWNSIDE", skip_downside),
    ):
        if enabled:
            environment[key] = "1"
    if screen_tol is not None:
        environment["FULL5_SCREEN_TOL"] = str(screen_tol)
    return environment


def summarize_run_statuses(
    statuses: list[str],
    requested_runs: int,
) -> tuple[int, str, str]:
    """Return valid count, row status, and aggregated solver status."""
    valid_runs = sum(status == "converged" for status in statuses)
    if requested_runs > 0 and valid_runs == requested_runs:
        return valid_runs, "completed", "converged"
    if valid_runs:
        return valid_runs, "partial_converged", "mixed"
    solver_status = statuses[-1] if statuses else "unknown"
    return valid_runs, solver_status, solver_status


def row_is_complete(
    run_status: str,
    valid_runs: int,
    requested_runs: int,
) -> bool:
    return (
        requested_runs > 0
        and valid_runs == requested_runs
        and run_status == "completed"
    )


def classify_accuracy_status(
    run_status: str,
    solver_status: str,
    violation: float,
    gap: float,
    feas_tol: float,
    gap_tol: float,
) -> tuple[str, str]:
    """Require both feasibility and objective accuracy for completion."""
    accuracy_ok = (
        np.isfinite(violation)
        and np.isfinite(gap)
        and violation <= feas_tol
        and gap <= gap_tol
    )
    if run_status == "completed" and not accuracy_ok:
        return "partial_accuracy", "converged_accuracy_failed"
    return run_status, solver_status


def run_passes_accuracy_gate(
    solver_status: str,
    violation: float,
    gap: float,
    feas_tol: float,
    gap_tol: float,
) -> bool:
    """Return whether one solver run satisfies every formal accuracy gate."""
    return (
        solver_status == "converged"
        and np.isfinite(violation)
        and np.isfinite(gap)
        and violation <= feas_tol
        and gap <= gap_tol
    )


def export_problem(
    prob,
    path,
    tau,
    max_outer,
    dykstra_iter,
    eps_abs,
    eps_rel,
    feas_tol,
    min_outer,
    check_interval=1,
    inner_check_interval=25,
    dtype=np.float32,
    active_g_rows=None,
    metadata_out=None,
):
    """Export P=(I+tau P), tau*q, x0, and projection sets.

    Single-variable affine rows are merged into elementwise box bounds.  This
    removes a large number of trivial halfspaces, especially for N=1 where
    constraints (1)-(3) all reduce to bounds on the weight variables.
    ``active_g_rows`` may restrict the exported halfspaces to a subset of the
    full G-row order; it is used by the constraint-generation runner.
    """
    nv = prob["n"]
    P = (sp.eye(nv, format="csc") + tau * prob["P"]).tocsc()
    q_tau = tau * np.asarray(prob["q"], dtype=dtype)
    x0 = np.asarray(prob["x0"], dtype=dtype)
    v = np.asarray(prob["v"], dtype=dtype)
    n_assets = int(prob["n_assets"])
    n_periods = int(prob["N"])

    A = prob["A"].tocsr()
    l = prob["l"]
    u = prob["u"]
    nonneg_start = int(prob["layout"]["s_plus"])
    nonneg_count = nv - nonneg_start
    first_nonneg = A.shape[0] - nonneg_count
    row_groups = full5_row_groups(prob)

    box_lower = np.full(nv, -1.0e10, dtype=float)
    box_upper = np.full(nv, 1.0e10, dtype=float)
    G_rows = []
    H = []
    EQ = []
    G_row_nnz = []
    g_index = 0
    a_to_g_rows: dict[int, list[dict[str, int]]] = {}

    def append_g_row(row, bound, a_index):
        nonlocal g_index
        if active_g_rows is None or g_index in active_g_rows:
            exported_index = len(G_rows)
            G_rows.append(row)
            H.append(bound)
            EQ.append(0)
            G_row_nnz.append(int(row.nnz))
            a_to_g_rows.setdefault(a_index, []).append({
                "a_row": int(a_index),
                "g_row_original": int(g_index),
                "g_row_exported": int(exported_index),
            })
        g_index += 1

    for i in range(first_nonneg):
        row = A.getrow(i).tocsr()
        row.sum_duplicates()
        row.eliminate_zeros()
        lo = float(l[i])
        hi = float(u[i])
        if row_groups.s_equalties.start <= i < row_groups.q_equalties.stop:
            # Only the known decomposition equalities have a separate CUDA
            # projection. Ordinary equalities must remain as bounds/halfspaces.
            continue
        if row.nnz == 1:
            col = int(row.indices[0])
            coef = float(row.data[0])
            if coef > 0.0:
                lower = lo / coef
                upper = hi / coef
            else:
                lower = hi / coef
                upper = lo / coef
            box_lower[col] = max(box_lower[col], lower)
            box_upper[col] = min(box_upper[col], upper)
            continue
        if hi < 1e9:
            append_g_row(row, hi, i)
        if lo > -1e9:
            append_g_row(-row, -lo, i)

    if G_rows:
        G = sp.vstack(G_rows, format="csr")
    else:
        G = sp.csr_matrix((0, nv), dtype=dtype)
    G.sum_duplicates()
    G.sort_indices()
    G_ptr = np.asarray(G.indptr, dtype=np.int32)
    G_idx = np.asarray(G.indices, dtype=np.int32)
    G_val = np.asarray(G.data, dtype=dtype)
    H = np.asarray(H, dtype=dtype)
    GN = np.asarray(G.multiply(G).sum(axis=1)).ravel().astype(dtype)
    EQ = np.asarray(EQ, dtype=np.int32)

    with open(path, "wb") as f:
        f.write(struct.pack(
            "<11i4f3i",
            MAGIC,
            nv,
            G.shape[0],
            P.nnz,
            G.nnz,
            int(max_outer),
            int(dykstra_iter),
            nonneg_start,
            nonneg_count,
            n_assets,
            n_periods,
            float(tau),
            float(eps_abs),
            float(eps_rel),
            float(feas_tol),
            int(min_outer),
            int(check_interval),
            int(inner_check_interval),
        ))
        f.write(P.indptr.astype(np.int32).tobytes())
        f.write(P.indices.astype(np.int32).tobytes())
        f.write(P.data.astype(dtype).tobytes())
        f.write(q_tau.astype(dtype).tobytes())
        f.write(x0.astype(dtype).tobytes())
        f.write(v.astype(dtype).tobytes())
        f.write(G_ptr.tobytes())
        f.write(G_idx.tobytes())
        f.write(G_val.tobytes())
        f.write(H.astype(dtype).tobytes())
        f.write(GN.astype(dtype).tobytes())
        f.write(EQ.astype(np.int32).tobytes())
        f.write(box_lower.astype(dtype).tobytes())
        f.write(box_upper.astype(dtype).tobytes())

    if metadata_out is not None:
        group_map = {
            "constraints_2": row_groups.constraints_2,
            "constraints_3": row_groups.constraints_3,
            "path_l1": row_groups.path_l1,
            "pair_l1": row_groups.pair_l1,
            "downside": row_groups.downside,
            "global_budget": row_groups.global_budget,
        }
        metadata_groups: dict[str, object] = {}
        for name, group in group_map.items():
            if group is None:
                metadata_groups[name] = None
                continue
            mapped: list[dict[str, int]] = []
            for a_row in range(group.start, group.stop):
                mapped.extend(a_to_g_rows.get(a_row, []))
            metadata_groups[name] = {
                "a_row_start": int(group.start),
                "a_row_stop": int(group.stop),
                "a_row_count": int(group.count),
                "g_rows_original": [
                    int(item["g_row_original"]) for item in mapped
                ],
                "g_rows_exported": [
                    int(item["g_row_exported"]) for item in mapped
                ],
                "count": len(mapped),
            }
        metadata = {
            "schema_version": 1,
            "n_variables": int(nv),
            "n_halfspaces": int(G.shape[0]),
            "n_assets": n_assets,
            "periods": n_periods,
            "precision": "float64" if dtype == np.float64 else "float32",
            "active_g_rows": (
                None
                if active_g_rows is None
                else sorted(int(value) for value in active_g_rows)
            ),
            "groups": metadata_groups,
            "row_nnz": G_row_nnz,
            "a_to_g_rows": [
                item
                for items in a_to_g_rows.values()
                for item in items
            ],
        }
        Path(metadata_out).write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    return int(G.shape[0])


def main():
    exit_code = 0
    parser = argparse.ArgumentParser()
    parser.add_argument("--ns", default="10,20,30,50")
    parser.add_argument("--periods", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--downside-budget",
        type=float,
        default=None,
        help="Override the default per-asset downside budget (default: 0.10).",
    )
    parser.add_argument("--global-budget-low", type=float, default=None)
    parser.add_argument("--global-budget-high", type=float, default=None)
    parser.add_argument("--a5pair", type=float, default=0.05)
    parser.add_argument(
        "--precision",
        choices=("single", "double"),
        default="single",
    )
    parser.add_argument("--tau", type=float, default=0.2)
    parser.add_argument("--max-outer", type=int, default=8)
    parser.add_argument("--dykstra-iter", type=int, default=2000)
    parser.add_argument("--eps-abs", type=float, default=1e-5)
    parser.add_argument("--eps-rel", type=float, default=1e-4)
    parser.add_argument("--feas-tol", type=float, default=1e-5)
    parser.add_argument("--gap-tol", type=float, default=1e-4)
    parser.add_argument("--min-outer", type=int, default=2)
    parser.add_argument("--check-interval", type=int, default=1)
    parser.add_argument("--inner-check-interval", type=int, default=10)
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--large-n-threshold", type=int, default=100)
    parser.add_argument("--large-runs", type=int, default=1)
    parser.add_argument("--large-warmup", type=int, default=0)
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--persistent", action="store_true")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--active-diag", action="store_true")
    parser.add_argument("--out", default=None)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if (args.global_budget_low is None) != (
        args.global_budget_high is None
    ):
        parser.error(
            "set both --global-budget-low and --global-budget-high"
        )

    dtype = precision_dtype(args.precision)
    variant = "double" if args.precision == "double" else "gpu"
    exe = str(find_cuosqp_binary("full5_gpu_solver", variant=variant))

    ns = [int(x) for x in args.ns.split(",") if x]
    out = args.out or str(output_path("full5_gpu_structured.csv"))
    completed = completed_keys(out, ("N", "n")) if args.resume else set()

    header = [
        "n", "N", "months", "vars", "cons", "halfspaces", "run_status",
        "solver_status", "time_mean_s", "time_std_s", "runs", "valid_runs",
        "max_violation", "obj",
        "mosek_obj", "obj_gap", "outer", "primal_res", "dual_res",
        "feas_res", "dykstra_iters", "feas_tol",
    ]
    with open_resumable_csv(out, header, args.resume)[0] as csvf:
        writer = csv.writer(csvf)
        for n in ns:
            if key_for((args.periods, n)) in completed:
                print(
                    "\nSkipping completed full5 GPU n=%d N=%d"
                    % (n, args.periods)
                )
                continue
            runs = args.large_runs if n > args.large_n_threshold else args.runs
            warmup = (
                args.large_warmup
                if n > args.large_n_threshold
                else args.warmup
            )
            print(
                "\n" + "=" * 60 +
                "\nGPU structured full5 n=%d N=%d" % (n, args.periods)
            )
            prob = build_full5(
                n,
                N=args.periods,
                months=DEFAULT_FULL5_MONTHS,
                seed=args.seed,
                downside_budget=args.downside_budget,
                a5pair=args.a5pair,
                global_budget=(
                    None
                    if args.global_budget_low is None
                    else (
                        args.global_budget_low,
                        args.global_budget_high,
                    )
                ),
            )
            ref = mosek_solve(prob)
            ref_obj = (
                original_objective(prob, ref["x"])
                if ref["x"] is not None
                else float("nan")
            )

            with tempfile.TemporaryDirectory(prefix="full5_gpu_") as tmp:
                in_path = os.path.join(tmp, "problem.bin")
                out_path = os.path.join(tmp, "solution.bin")
                nh = export_problem(
                    prob,
                    in_path,
                    tau=args.tau,
                    max_outer=args.max_outer,
                    dykstra_iter=args.dykstra_iter,
                    eps_abs=args.eps_abs,
                    eps_rel=args.eps_rel,
                    feas_tol=args.feas_tol,
                    min_outer=args.min_outer,
                    check_interval=args.check_interval,
                    inner_check_interval=args.inner_check_interval,
                    dtype=dtype,
                )
                for _ in range(warmup):
                    try:
                        subprocess.run(
                            [exe, in_path, out_path],
                            capture_output=True,
                            text=True,
                            timeout=args.timeout,
                            env=solver_environment(
                                persistent=args.persistent,
                                profile=args.profile,
                                active_diag=args.active_diag,
                            ),
                        )
                    except subprocess.TimeoutExpired:
                        pass

                times = []
                proc = None
                run_error = None
                run_statuses = []
                valid_runs = 0
                valid_run_metrics = []
                last_run_metrics = None
                last_run_x = None
                for _ in range(runs):
                    t0 = time.perf_counter()
                    try:
                        proc = subprocess.run(
                            [exe, in_path, out_path],
                            capture_output=True,
                            text=True,
                            timeout=args.timeout,
                            env=solver_environment(
                                persistent=args.persistent,
                                profile=args.profile,
                                active_diag=args.active_diag,
                            ),
                        )
                    except subprocess.TimeoutExpired:
                        run_error = "timeout"
                        break
                    times.append(time.perf_counter() - t0)
                    if proc.returncode != 0:
                        print(proc.stdout)
                        print(proc.stderr, file=sys.stderr)
                        run_error = "error_code_%d" % proc.returncode
                        break
                    status_fields = parse_solver_status(proc.stdout)
                    solver_status = status_fields.get("status", "unknown")
                    candidate = np.fromfile(
                        out_path, dtype=dtype
                    ).astype(float)
                    candidate_metrics = None
                    if (
                        candidate.size == prob["n"]
                        and np.isfinite(candidate).all()
                    ):
                        violation = max_violation(
                            candidate,
                            prob["A"],
                            prob["l"],
                            prob["u"],
                        )
                        objective = original_objective(prob, candidate)
                        gap = (
                            abs(objective - ref_obj)
                            / (abs(ref_obj) + 1e-10)
                            if np.isfinite(ref_obj)
                            else float("nan")
                        )
                        candidate_metrics = {
                            "x": candidate,
                            "violation": float(violation),
                            "gap": float(gap),
                            "obj": float(objective),
                        }
                        last_run_x = candidate
                        last_run_metrics = candidate_metrics
                    if (
                        candidate_metrics is not None
                        and run_passes_accuracy_gate(
                            solver_status,
                            candidate_metrics["violation"],
                            candidate_metrics["gap"],
                            args.feas_tol,
                            args.gap_tol,
                        )
                    ):
                        run_statuses.append("converged")
                        valid_run_metrics.append(candidate_metrics)
                    else:
                        run_statuses.append(
                            "converged_accuracy_failed"
                            if solver_status == "converged"
                            else solver_status
                        )
                    valid_runs, _, _ = summarize_run_statuses(
                        run_statuses, runs
                    )
                if run_error:
                    exit_code = 1
                    writer.writerow(
                        [n, args.periods, prob["months"],
                         prob["n"], prob["m"], nh,
                         run_error, run_error,
                         "N/A", "N/A", runs, valid_runs,
                         "N/A", "N/A", "N/A", "N/A",
                         "N/A", "N/A", "N/A", "N/A", "N/A",
                         "%.3e" % args.feas_tol]
                    )
                    csvf.flush()
                    continue
                elapsed, elapsed_std = summarize_times(times)
                if proc is not None:
                    print("  " + proc.stdout.strip().replace("\n", "\n  "))
                status_fields = parse_solver_status(proc.stdout)
                outer = int(status_fields.get("outer", 0))
                primal_res = float(status_fields.get("primal", "nan"))
                dual_res = float(status_fields.get("dual", "nan"))
                feas_res = float(status_fields.get("feas", "nan"))
                dykstra_iters = int(status_fields.get("dykstra", 0))
                valid_runs, _, solver_status = summarize_run_statuses(
                    run_statuses, runs
                )
                x = (
                    valid_run_metrics[-1]["x"]
                    if valid_run_metrics
                    else (
                        last_run_x
                        if last_run_x is not None
                        else np.fromfile(out_path, dtype=dtype).astype(float)
                    )
                )

            if x.size != prob["n"]:
                exit_code = 1
                message = "solution_size_%d_expected_%d" % (
                    x.size, prob["n"]
                )
                print("  " + message)
                writer.writerow(
                    [n, args.periods, prob["months"],
                     prob["n"], prob["m"], nh,
                     message, message, "N/A", "N/A", runs, 0,
                     "N/A", "N/A", "N/A", "N/A",
                     "N/A", "N/A", "N/A", "N/A", "N/A",
                     "%.3e" % args.feas_tol]
                )
                csvf.flush()
                continue
            if not np.isfinite(x).all():
                exit_code = 1
                message = "nonfinite_solution"
                print("  " + message)
                writer.writerow(
                    [n, args.periods, prob["months"],
                     prob["n"], prob["m"], nh,
                     message, message, "N/A", "N/A", runs, 0,
                     "N/A", "N/A", "N/A", "N/A",
                     "N/A", "N/A", "N/A", "N/A", "N/A",
                     "%.3e" % args.feas_tol]
                )
                csvf.flush()
                continue
            viol = max_violation(x, prob["A"], prob["l"], prob["u"])
            obj = original_objective(prob, x)
            gap = (
                abs(obj - ref_obj) / (abs(ref_obj) + 1e-10)
                if np.isfinite(ref_obj)
                else float("nan")
            )
            if valid_run_metrics:
                viol = max(
                    metric["violation"] for metric in valid_run_metrics
                )
                gap = max(metric["gap"] for metric in valid_run_metrics)
                obj = valid_run_metrics[-1]["obj"]
            elif last_run_metrics is not None:
                viol = last_run_metrics["violation"]
                gap = last_run_metrics["gap"]
                obj = last_run_metrics["obj"]
            valid_runs, run_status, solver_status = summarize_run_statuses(
                run_statuses, runs
            )
            run_status, solver_status = classify_accuracy_status(
                run_status,
                solver_status,
                viol,
                gap,
                args.feas_tol,
                args.gap_tol,
            )
            if not row_is_complete(run_status, valid_runs, runs):
                exit_code = 1
            print(
                "  solver_status=%s run_status=%s time=%.3f+-%.3fs runs=%d "
                "viol=%.3e obj_gap=%.3e"
                % (
                    solver_status,
                    run_status,
                    elapsed,
                    elapsed_std,
                    runs,
                    viol,
                    gap,
                )
            )
            writer.writerow(
                [
                    n, args.periods, prob["months"],
                    prob["n"], prob["m"], nh,
                    run_status, solver_status,
                    "%.6f" % elapsed,
                    "%.6f" % elapsed_std,
                    runs,
                    valid_runs,
                    "%.3e" % viol,
                    "%.10e" % obj,
                    "%.10e" % ref_obj,
                    "%.3e" % gap,
                    outer,
                    "%.3e" % primal_res,
                    "%.3e" % dual_res,
                    "%.3e" % feas_res,
                    dykstra_iters,
                    "%.3e" % args.feas_tol,
                ]
            )
            csvf.flush()

    print("\nSaved %s" % out)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
