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


sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from portfolio.benchmarks.full5_reference import mosek_solve
from portfolio.solvers.cuosqp_solver import solve as cuosqp_solve
from portfolio.paths import output_path
from portfolio.checkpoint import completed_keys, key_for, open_resumable_csv
from portfolio.solvers.full5_problem import (
    build_full5,
    max_violation,
    original_objective,
)


def solve_reference(prob):
    result = mosek_solve(prob)
    if result["x"] is None:
        return result, float("nan")
    return result, original_objective(prob, result["x"])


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
    completed = completed_keys(out, ("n",)) if args.resume else set()

    header = [
        "n", "vars", "cons", "nnz_A", "run_status", "cu_s",
        "cu_iter", "max_violation", "cu_obj", "mosek_obj",
        "obj_gap", "timed_out",
    ]
    with open_resumable_csv(out, header, args.resume)[0] as f:
        writer = csv.writer(f)
        for n in ns:
            if key_for((n,)) in completed:
                print("\nSkipping completed full5 baseline n=%d" % n)
                continue
            print("\n" + "=" * 60 + "\nfull5 cuosqp baseline n=%d" % n)
            prob = build_full5(
                n,
                N=args.N,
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
                    [n, prob["n"], prob["m"], prob["A"].nnz,
                     "ref_" + ref["status"], "N/A", 0, "N/A",
                     "N/A", "N/A", "N/A", 0]
                )
                f.flush()
                continue

            timed_out = 0
            t0 = time.perf_counter()
            try:
                result = cuosqp_solve(
                    prob["P"],
                    prob["q"],
                    prob["A"],
                    prob["l"],
                    prob["u"],
                    gpu=True,
                    return_x=True,
                    rho=args.rho,
                    sigma=args.sigma,
                    eps=args.eps,
                    timeout=args.timeout,
                )
            except Exception as exc:
                elapsed = time.perf_counter() - t0
                msg = str(exc)
                if "timed out" in msg.lower() or "timeout" in msg.lower():
                    status = "timeout"
                    timed_out = 1
                else:
                    status = "error:%s" % msg
                print("  cuosqp %s after %.2fs" % (status, elapsed))
                writer.writerow(
                    [n, prob["n"], prob["m"], prob["A"].nnz,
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
                    [n, prob["n"], prob["m"], prob["A"].nnz,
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
            run_status = (
                "completed" if solver_status in ("solved", "optimal")
                else solver_status
            )
            print(
                "  cuosqp status=%s iter=%s time=%.3fs viol=%.3e gap=%.3e"
                % (solver_status, result.get("iter", 0),
                   elapsed, viol, gap)
            )
            writer.writerow(
                [n, prob["n"], prob["m"], prob["A"].nnz,
                 run_status, "%.4f" % elapsed,
                 result.get("iter", 0), "%.3e" % viol,
                 "%.10e" % cu_obj, "%.10e" % ref_obj,
                 "%.3e" % gap, 0]
            )
            f.flush()

    print("\nSaved %s" % out)


if __name__ == "__main__":
    main()
