#!/usr/bin/env python3
"""Small-scale MOSEK reference for the exact full five-constraint QP.

This script is intentionally separate from the current simplified benchmarks.
Its purpose is to answer two questions before changing cuosqp:

  1. Does the full five-constraint instance builder produce a feasible problem
     with the reference portfolio?
  2. Can MOSEK solve the explicit dense full problem and return a solution that
     satisfies all five constraints?

Usage:
  python portfolio/benchmarks/full5_reference.py
  python portfolio/benchmarks/full5_reference.py --ns 10,30,50 --out tmp.csv
  python portfolio/benchmarks/full5_reference.py --ns 10,20,30,50,100 --runs 10
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from portfolio.benchmarks.full5_stats import summarize_times
from portfolio.solvers.full5_problem import (
    DEFAULT_FULL5_MONTHS,
    build_full5,
    decomposition_residuals,
    max_violation,
    original_objective,
)
from portfolio.methods.row_groups import full5_row_groups
from portfolio.paths import output_path
from portfolio.checkpoint import completed_keys, key_for, open_resumable_csv


def mosek_solve(prob):
    try:
        import mosek
    except ImportError:
        return {"status": "no_mosek", "time_s": 0.0, "x": None}

    P = prob["P"]
    q = prob["q"]
    A = prob["A"]
    lb = prob["l"]
    ub = prob["u"]
    nv = prob["n"]
    nc = A.shape[0]

    t0 = time.perf_counter()
    try:
        with mosek.Task() as task:
            task.putintparam(mosek.iparam.log, 0)
            task.appendvars(nv)
            for j in range(nv):
                task.putvarbound(j, mosek.boundkey.fr, 0.0, 0.0)
            task.appendcons(nc)

            Ac = A.tocoo()
            task.putaijlist(
                Ac.row.astype(int).tolist(),
                Ac.col.astype(int).tolist(),
                Ac.data.tolist(),
            )
            for i in range(nc):
                lo = float(lb[i])
                hi = float(ub[i])
                lf = np.isfinite(lo) and lo > -1e6
                hf = np.isfinite(hi) and hi < 1e6
                if lf and hf:
                    task.putconbound(i, mosek.boundkey.ra, lo, hi)
                elif lf:
                    task.putconbound(i, mosek.boundkey.lo, lo, 1.0)
                elif hf:
                    task.putconbound(i, mosek.boundkey.up, 0.0, hi)
                else:
                    task.putconbound(i, mosek.boundkey.fr, 0.0, 0.0)

            task.putobjsense(mosek.objsense.minimize)
            task.putclist(list(range(nv)), q.tolist())
            Pc = P.tocoo()
            mask = Pc.row >= Pc.col
            if Pc.nnz:
                task.putqobj(
                    Pc.row[mask].astype(int).tolist(),
                    Pc.col[mask].astype(int).tolist(),
                    Pc.data[mask].tolist(),
                )
            optimize_start = time.perf_counter()
            task.optimize()
            optimize_end = time.perf_counter()
            elapsed = optimize_end - t0
            solsta = task.getsolsta(mosek.soltype.itr)
            if solsta != mosek.solsta.optimal:
                return {
                    "status": str(solsta).split(".")[-1],
                    "time_s": elapsed,
                    "x": None,
                }
            x = np.zeros(nv, dtype=float)
            task.getxx(mosek.soltype.itr, x)
            return {
                "status": "optimal",
                "time_s": elapsed,
                "setup_s": optimize_start - t0,
                "solve_s": optimize_end - optimize_start,
                "x": x,
            }
    except Exception as exc:
        return {
            "status": "error:%s" % exc,
            "time_s": time.perf_counter() - t0,
            "x": None,
        }


def problem_with_row_mask(prob, keep_rows):
    """Return a shallow problem copy containing only selected affine rows."""
    mask = np.asarray(keep_rows, dtype=bool).reshape(-1)
    if mask.size != int(prob["m"]):
        raise ValueError("row mask does not match the problem row count")
    if not np.any(mask):
        raise ValueError("row mask would remove every affine constraint")
    sliced = dict(prob)
    sliced["A"] = prob["A"].tocsr()[mask]
    sliced["l"] = np.asarray(prob["l"])[mask]
    sliced["u"] = np.asarray(prob["u"])[mask]
    sliced["m"] = int(sliced["A"].shape[0])
    return sliced


def relaxed_downside_problem(prob):
    """Remove only constraint group (5) for active-set stress scanning."""
    groups = full5_row_groups(prob)
    keep = np.ones(int(prob["m"]), dtype=bool)
    keep[groups.downside.start:groups.downside.stop] = False
    return problem_with_row_mask(prob, keep)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ns", default="10,20,30,50,100")
    parser.add_argument("--N", type=int, default=1)
    parser.add_argument("--a5pair", type=float, default=0.05)
    parser.add_argument("--downside-budget", type=float, default=None)
    parser.add_argument("--global-budget-low", type=float, default=None)
    parser.add_argument("--global-budget-high", type=float, default=None)
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--large-n-threshold", type=int, default=100)
    parser.add_argument("--large-runs", type=int, default=1)
    parser.add_argument("--large-warmup", type=int, default=0)
    parser.add_argument("--out", default=None)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    if args.runs < 1:
        raise ValueError("--runs must be at least 1")
    if args.warmup < 0:
        raise ValueError("--warmup must be nonnegative")
    if (args.global_budget_low is None) != (
        args.global_budget_high is None
    ):
        parser.error(
            "set both --global-budget-low and --global-budget-high"
        )

    ns = [int(x) for x in args.ns.split(",") if x]
    out = args.out or str(output_path("full5_reference.csv"))
    completed = completed_keys(out, ("N", "n")) if args.resume else set()

    header = [
        "n", "N", "months", "vars", "cons", "run_status", "mosek_s",
        "mosek_s_std", "mosek_runs", "mosek_warmup",
        "mosek_obj", "original_obj", "max_violation",
        "s_decomp_res", "q_decomp_res",
    ]
    with open_resumable_csv(out, header, args.resume)[0] as f:
        writer = csv.writer(f)
        for n in ns:
            if key_for((args.N, n)) in completed:
                print("\nSkipping completed full5 n=%d N=%d" % (n, args.N))
                continue
            runs = args.large_runs if n > args.large_n_threshold else args.runs
            warmup = (
                args.large_warmup
                if n > args.large_n_threshold
                else args.warmup
            )
            print("\n" + "=" * 60 + "\nfull5 n=%d N=%d" % (n, args.N))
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
            x0_viol = max_violation(prob["x0"], prob["A"], prob["l"], prob["u"])
            print(
                "  vars=%d cons=%d nnz_A=%d pairs=%d a5pair=%.4g"
                % (prob["n"], prob["m"], prob["A"].nnz, prob["Pairs"], args.a5pair)
            )
            print("  reference feasible max_violation=%.3e" % x0_viol)

            for _ in range(warmup):
                warm = mosek_solve(prob)
                if warm["x"] is None:
                    print("  MOSEK warm-up status=%s" % warm["status"])

            times = []
            result = None
            for _ in range(runs):
                result = mosek_solve(prob)
                if result["x"] is None:
                    break
                times.append(float(result["time_s"]))

            if result is None or result["x"] is None or len(times) != runs:
                status = result["status"] if result is not None else "not_run"
                fail_time = (
                    str(result["time_s"]) if result is not None else "N/A"
                )
                print("  MOSEK status=%s" % status)
                writer.writerow(
                    [
                        n, args.N, prob["months"], prob["n"], prob["m"],
                        status,
                        fail_time, "N/A", runs, warmup,
                        "N/A", "N/A", "N/A", "N/A", "N/A",
                    ]
                )
                f.flush()
                continue

            mean_time, std_time = summarize_times(times)
            x = result["x"]
            qp_obj = float(0.5 * x @ (prob["P"] @ x) + prob["q"] @ x)
            orig_obj = original_objective(prob, x)
            viol = max_violation(x, prob["A"], prob["l"], prob["u"])
            res = decomposition_residuals(prob, x)
            print(
                "  MOSEK status=optimal time=%.6f+-%.6fs runs=%d "
                "qp_obj=%.6e "
                "orig_obj=%.6e max_viol=%.3e decomp=(%.2e, %.2e)"
                % (
                    mean_time, std_time, runs, qp_obj, orig_obj, viol,
                    res["s"], res["q"],
                )
            )
            writer.writerow(
                [
                    n, args.N, prob["months"], prob["n"], prob["m"],
                    "completed",
                    "%.6f" % mean_time,
                    "%.6f" % std_time,
                    runs,
                    warmup,
                    "%.10e" % qp_obj,
                    "%.10e" % orig_obj,
                    "%.3e" % viol,
                    "%.3e" % res["s"],
                    "%.3e" % res["q"],
                ]
            )
            f.flush()

    print("\nSaved %s" % out)


if __name__ == "__main__":
    main()
