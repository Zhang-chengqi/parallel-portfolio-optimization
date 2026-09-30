#!/usr/bin/env python3
"""Hybrid structured cuosqp prototype for the full five-constraint QP.

The x-update is delegated to the existing cuosqp GPU CLI through an
equivalent unconstrained QP:

    minimize 0.5 x' (I + tau P) x - rhs' x

For this prototype the Dykstra feasibility projection still runs in
Python.  The purpose is to validate the cuosqp integration before porting
the projection layer to CUDA.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))
from portfolio.benchmarks.full5_reference import mosek_solve
from portfolio.benchmarks.legacy.full5_projected_admm import (
    build_projector,
    project_feasible,
)
from portfolio.solvers.cuosqp_solver import solve as cuosqp_solve
from portfolio.solvers.full5_problem import (
    build_full5,
    max_violation,
    original_objective,
)


def cuosqp_prox(prob, rhs, tau, eps=1e-6, timeout=120.0):
    """Solve (I + tau P) x = rhs with cuosqp's GPU linear algebra path."""
    nv = prob["n"]
    P_prox = (sp.eye(nv, format="csc") + tau * prob["P"]).tocsc()
    A = sp.eye(nv, format="csc")
    l = np.full(nv, -1e10, dtype=float)
    u = np.full(nv, 1e10, dtype=float)
    result = cuosqp_solve(
        P_prox,
        -np.asarray(rhs, dtype=float),
        A,
        l,
        u,
        gpu=True,
        return_x=True,
        rho=1e-6,
        sigma=1e-6,
        eps=eps,
        timeout=timeout,
    )
    if result.get("x") is None:
        raise RuntimeError("cuosqp prox failed: %s" % result.get("status"))
    return result, result["x"].astype(float)


def solve_cuosqp_structured(
    prob,
    tau=0.2,
    max_iter=50,
    tol=1e-5,
    dykstra_iter=300,
    prox_eps=1e-6,
    prox_timeout=120.0,
    verbose=True,
):
    projector = build_projector(prob)
    x = prob["x0"].copy()
    z = x.copy()
    u = np.zeros(prob["n"], dtype=float)
    z_prev = z.copy()
    prox_iters = []

    for it in range(max_iter):
        rhs = z - u - tau * prob["q"]
        prox_result, x = cuosqp_prox(
            prob, rhs, tau, eps=prox_eps, timeout=prox_timeout
        )
        prox_iters.append(int(prox_result.get("iter", 0)))

        z_prev = z.copy()
        z = project_feasible(
            x + u,
            projector,
            max_iter=dykstra_iter,
            tol=1e-8,
            prob=prob,
        )
        u = u + x - z

        primal = float(np.linalg.norm(x - z, ord=np.inf))
        dual = float(np.linalg.norm(z - z_prev, ord=np.inf))
        viol = max_violation(z, prob["A"], prob["l"], prob["u"])

        if verbose and (it < 5 or (it + 1) % 10 == 0):
            print(
                "  iter=%3d primal=%.3e dual=%.3e viol=%.3e prox_iter=%d"
                % (it + 1, primal, dual, viol, prox_iters[-1]),
                flush=True,
            )

        if primal < tol and dual < tol and viol < 10.0 * tol:
            break

    converged = primal < tol and dual < tol and viol < 10.0 * tol
    return {
        "status": "converged" if converged else "max_iter",
        "iter": it + 1,
        "x": z,
        "primal_res": primal,
        "dual_res": dual,
        "max_violation": viol,
        "prox_iter_mean": float(np.mean(prox_iters)),
        "prox_iter_max": int(np.max(prox_iters)) if prox_iters else 0,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ns", default="10,20,30")
    parser.add_argument("--tau", type=float, default=0.2)
    parser.add_argument("--max-iter", type=int, default=50)
    parser.add_argument("--dykstra-iter", type=int, default=300)
    parser.add_argument("--tol", type=float, default=1e-5)
    parser.add_argument("--prox-eps", type=float, default=1e-6)
    parser.add_argument("--prox-timeout", type=float, default=120.0)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    ns = [int(x) for x in args.ns.split(",") if x]
    out = args.out or os.path.join(
        os.path.dirname(__file__), "..", "..", "results",
        "full5_cuosqp_structured.csv",
    )

    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "n", "vars", "cons", "status", "iter", "time_s",
                "max_violation", "obj", "mosek_obj", "obj_gap",
                "primal_res", "dual_res", "prox_iter_mean", "prox_iter_max",
            ]
        )
        for n in ns:
            print("\n" + "=" * 60 + "\nstructured cuosqp full5 n=%d" % n)
            prob = build_full5(n)
            print(
                "  vars=%d cons=%d nnz_A=%d pairs=%d"
                % (prob["n"], prob["m"], prob["A"].nnz, prob["Pairs"])
            )

            ref = mosek_solve(prob)
            ref_obj = (
                original_objective(prob, ref["x"])
                if ref["x"] is not None
                else float("nan")
            )

            t0 = time.perf_counter()
            result = solve_cuosqp_structured(
                prob,
                tau=args.tau,
                max_iter=args.max_iter,
                tol=args.tol,
                dykstra_iter=args.dykstra_iter,
                prox_eps=args.prox_eps,
                prox_timeout=args.prox_timeout,
            )
            elapsed = time.perf_counter() - t0
            obj = original_objective(prob, result["x"])
            gap = (
                abs(obj - ref_obj) / (abs(ref_obj) + 1e-10)
                if np.isfinite(ref_obj)
                else float("nan")
            )
            print(
                "  status=%s iter=%d time=%.3fs viol=%.3e gap=%.3e"
                % (
                    result["status"],
                    result["iter"],
                    elapsed,
                    result["max_violation"],
                    gap,
                )
            )
            writer.writerow(
                [
                    n, prob["n"], prob["m"], result["status"],
                    result["iter"], "%.6f" % elapsed,
                    "%.3e" % result["max_violation"],
                    "%.10e" % obj,
                    "%.10e" % ref_obj,
                    "%.3e" % gap,
                    "%.3e" % result["primal_res"],
                    "%.3e" % result["dual_res"],
                    "%.3f" % result["prox_iter_mean"],
                    result["prox_iter_max"],
                ]
            )
            f.flush()

    print("\nSaved %s" % out)


if __name__ == "__main__":
    main()
