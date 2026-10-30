#!/usr/bin/env python3
"""Probe the current cuosqp path on the exact full five-constraint QP.

This is deliberately a baseline/failure-boundary experiment, not the final
structured solver.  It serializes the explicit dense A matrix and calls the
current CUDA CLI without any structure-aware reformulation.

Usage:
  python portfolio/benchmarks/full5_cuosqp_baseline.py
  python portfolio/benchmarks/full5_cuosqp_baseline.py --ns 2,3,5,10 --timeout 30
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time

import numpy as np


sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from portfolio.benchmarks.full5_reference import mosek_solve
from portfolio.solvers.cuosqp_solver import solve as cuosqp_solve
from portfolio.paths import output_path
from portfolio.checkpoint import completed_keys, key_for, open_resumable_csv
from portfolio.solvers.full5_problem import (
    DEFAULT_FULL5_MONTHS,
    build_full5,
    max_violation,
    original_objective,
)


def solve_reference(prob):
    result = mosek_solve(prob)
    if result["x"] is None:
        return result, float("nan")
    return result, original_objective(prob, result["x"])


def classify_cuosqp_exception(exc):
    message = str(exc).lower()
    if "timed out" in message or "timeout" in message:
        return "timeout"
    if "out of memory" in message or "cuda_error_out_of_memory" in message:
        return "oom"
    if "maximum iteration" in message or "max_iter" in message:
        return "max_iter"
    if "maximum outer" in message or "max_outer" in message:
        return "max_outer"
    return "solver_error"


def classify_baseline_result(
    result,
    x,
    *,
    violation,
    gap,
    feas_tol,
    gap_tol,
):
    status = str(result.get("status", "unknown")).lower()
    if "maximum iteration" in status or "max_iter" in status:
        return "max_iter"
    if "maximum outer" in status or "max_outer" in status:
        return "max_outer"
    if status not in ("solved", "optimal"):
        return "solver_error"
    if x is None:
        return "nonfinite_solution"
    values = np.asarray(x, dtype=float)
    if not np.isfinite(values).all():
        return "nonfinite_solution"
    if (
        violation is None
        or gap is None
        or not np.isfinite(violation)
        or not np.isfinite(gap)
        or violation > feas_tol
        or gap > gap_tol
    ):
        return "accuracy_failed"
    return "completed"


def solve_same_problem(
    prob,
    *,
    precision,
    timeout,
    rho,
    sigma,
    eps,
):
    return cuosqp_solve(
        prob["P"],
        prob["q"],
        prob["A"],
        prob["l"],
        prob["u"],
        gpu=True,
        return_x=True,
        precision=precision,
        timeout=timeout,
        rho=rho,
        sigma=sigma,
        eps=eps,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ns", default="2,3,5,10,20,30,50")
    parser.add_argument("--N", type=int, default=1)
    parser.add_argument("--a5pair", type=float, default=0.05)
    parser.add_argument("--downside-budget", type=float, default=None)
    parser.add_argument("--global-budget-low", type=float, default=None)
    parser.add_argument("--global-budget-high", type=float, default=None)
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--rho", type=float, default=1.0)
    parser.add_argument("--sigma", type=float, default=1.0)
    parser.add_argument("--eps", type=float, default=1e-4)
    parser.add_argument(
        "--precision",
        choices=("single", "double"),
        default="double",
    )
    parser.add_argument("--feas-tol", type=float, default=1e-5)
    parser.add_argument("--gap-tol", type=float, default=1e-4)
    parser.add_argument("--out", default=None)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if (args.global_budget_low is None) != (
        args.global_budget_high is None
    ):
        parser.error(
            "set both --global-budget-low and --global-budget-high"
        )

    ns = [int(x) for x in args.ns.split(",") if x]
    out = args.out or str(output_path("full5_cuosqp_baseline.csv"))
    completed = completed_keys(out, ("N", "n")) if args.resume else set()

    header = [
        "n", "N", "months", "vars", "cons", "nnz_A", "run_status", "cu_s",
        "cu_iter", "max_violation", "cu_obj", "mosek_obj",
        "obj_gap", "timed_out",
    ]
    with open_resumable_csv(out, header, args.resume)[0] as f:
        writer = csv.writer(f)
        for n in ns:
            if key_for((args.N, n)) in completed:
                print("\nSkipping completed full5 baseline n=%d" % n)
                continue
            print("\n" + "=" * 60 + "\nfull5 cuosqp baseline n=%d" % n)
            prob = build_full5(
                n,
                N=args.N,
                months=DEFAULT_FULL5_MONTHS,
                a5pair=args.a5pair,
                downside_budget=args.downside_budget,
                global_budget=(
                    None
                    if args.global_budget_low is None
                    else (
                        args.global_budget_low,
                        args.global_budget_high,
                    )
                ),
            )
            print(
                "  vars=%d cons=%d nnz_A=%d pairs=%d"
                % (prob["n"], prob["m"], prob["A"].nnz, prob["Pairs"])
            )

            ref, ref_obj = solve_reference(prob)
            if ref["x"] is None:
                print("  MOSEK reference failed: %s" % ref["status"])
                writer.writerow(
                    [n, args.N, prob["months"],
                     prob["n"], prob["m"], prob["A"].nnz,
                     "ref_" + ref["status"], "N/A", 0, "N/A",
                     "N/A", "N/A", "N/A", 0]
                )
                f.flush()
                continue

            timed_out = 0
            t0 = time.perf_counter()
            try:
                result = solve_same_problem(
                    prob,
                    precision=args.precision,
                    timeout=args.timeout,
                    rho=args.rho,
                    sigma=args.sigma,
                    eps=args.eps,
                )
            except Exception as exc:
                elapsed = time.perf_counter() - t0
                status = classify_cuosqp_exception(exc)
                timed_out = 1 if status == "timeout" else 0
                print("  cuosqp %s after %.2fs" % (status, elapsed))
                writer.writerow(
                    [n, args.N, prob["months"],
                     prob["n"], prob["m"], prob["A"].nnz,
                     status, "%.4f" % elapsed, 0, "N/A",
                     "N/A", "%.10e" % ref_obj, "N/A", timed_out]
                )
                f.flush()
                continue

            elapsed = time.perf_counter() - t0
            x = result.get("x")
            if x is None:
                print(
                    "  cuosqp status=%s iter=%s time=%.3fs no_x"
                    % (result.get("status"), result.get("iter", 0), elapsed)
                )
                writer.writerow(
                    [n, args.N, prob["months"],
                     prob["n"], prob["m"], prob["A"].nnz,
                     result.get("status", "unknown"), "%.4f" % elapsed,
                     result.get("iter", 0), "N/A", "N/A",
                     "%.10e" % ref_obj, "N/A", 0]
                )
                f.flush()
                continue

            viol = max_violation(x, prob["A"], prob["l"], prob["u"])
            cu_obj = original_objective(prob, x)
            gap = abs(cu_obj - ref_obj) / (abs(ref_obj) + 1e-10)
            solver_status = result.get("status", "unknown")
            run_status = classify_baseline_result(
                result,
                x,
                violation=viol,
                gap=gap,
                feas_tol=args.feas_tol,
                gap_tol=args.gap_tol,
            )
            print(
                "  cuosqp status=%s iter=%s time=%.3fs viol=%.3e gap=%.3e"
                % (solver_status, result.get("iter", 0),
                   elapsed, viol, gap)
            )
            writer.writerow(
                [n, args.N, prob["months"],
                 prob["n"], prob["m"], prob["A"].nnz,
                 run_status, "%.4f" % elapsed,
                 result.get("iter", 0), "%.3e" % viol,
                 "%.10e" % cu_obj, "%.10e" % ref_obj,
                 "%.3e" % gap, 0]
            )
            f.flush()

    print("\nSaved %s" % out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
