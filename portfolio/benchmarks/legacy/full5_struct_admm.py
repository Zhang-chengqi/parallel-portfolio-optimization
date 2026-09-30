#!/usr/bin/env python3
"""Sparse-equality ADMM prototype for the full five-constraint QP.

This is the bridge toward a structured cuosqp implementation:

  - equality decompositions Cx=d stay in the x-update;
  - all inequality sets stay in the z-update;
  - the x-update is the sparse linear system
        [P + rho I, C' ; C, 0] [x; lambda] = [rho v - q; d]
    which is exactly the kind of system cuosqp PCG can solve;
  - the z-update is a Dykstra projection onto the inequality sets.

The script is a correctness prototype for that decomposition.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))
from portfolio.benchmarks.full5_reference import mosek_solve
from portfolio.benchmarks.legacy.full5_projected_admm import build_projector
from portfolio.solvers.full5_problem import (
    build_full5,
    max_violation,
    original_objective,
)


def build_equality_blocks(prob):
    A = prob["A"].tocsr()
    l = prob["l"]
    u = prob["u"]
    eq = np.abs(l - u) <= 1e-10
    C = A[eq, :]
    d = l[eq].astype(float)
    return C.tocsc(), d


def project_inequalities(x, halfspaces, max_iter=300):
    """Dykstra projection onto all inequality sets.

    We deliberately do not stop on iterate change here: a short cycle can be
    almost stationary before all halfspaces are satisfied.  The fixed inner
    iteration budget is safer for this prototype.
    """
    x = np.asarray(x, dtype=float)
    p = [np.zeros_like(x) for _ in halfspaces]
    for _ in range(max_iter):
        for j, (g, h, gn2) in enumerate(halfspaces):
            y = x + p[j]
            gx = float(g @ y)
            if gx > h:
                x_new = y - ((gx - h) / gn2) * g
            else:
                x_new = y
            p[j] = y - x_new
            x = x_new
    return x


def solve_struct_admm(
    prob,
    rho=5.0,
    max_iter=200,
    tol=1e-5,
    dykstra_iter=300,
    verbose=True,
):
    P = prob["P"].tocsc()
    q = prob["q"]
    nv = prob["n"]
    C, d = build_equality_blocks(prob)
    block = sp.bmat(
        [
            [P + rho * sp.eye(nv, format="csc"), C.T],
            [C, None],
        ],
        format="csc",
    )
    factor = splu(block)

    projector = build_projector(prob)
    halfspaces = projector["halfspaces"]

    x = prob["x0"].copy()
    z = x.copy()
    u = np.zeros(nv, dtype=float)
    z_prev = z.copy()

    for it in range(max_iter):
        rhs = np.concatenate([rho * (z - u) - q, d])
        sol = factor.solve(rhs)
        x = sol[:nv]

        z_prev = z.copy()
        z = project_inequalities(
            x + u, halfspaces=halfspaces, max_iter=dykstra_iter
        )
        u = u + x - z

        primal = float(np.linalg.norm(x - z, ord=np.inf))
        dual = float(rho * np.linalg.norm(z - z_prev, ord=np.inf))
        eq_res = float(np.linalg.norm(C @ z - d, ord=np.inf))
        viol = max_violation(z, prob["A"], prob["l"], prob["u"])

        if verbose and (it < 5 or (it + 1) % 25 == 0):
            print(
                "  iter=%4d primal=%.3e dual=%.3e eq=%.3e viol=%.3e"
                % (it + 1, primal, dual, eq_res, viol),
                flush=True,
            )

        if primal < tol and dual < tol and eq_res < tol:
            break

    converged = primal < tol and dual < tol and eq_res < tol
    return {
        "status": "converged" if converged else "max_iter",
        "iter": it + 1,
        "x": z,
        "primal_res": primal,
        "dual_res": dual,
        "eq_res": eq_res,
        "max_violation": viol,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ns", default="10,20,30,50")
    parser.add_argument("--rho", type=float, default=5.0)
    parser.add_argument("--max-iter", type=int, default=200)
    parser.add_argument("--dykstra-iter", type=int, default=300)
    parser.add_argument("--tol", type=float, default=1e-5)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    ns = [int(x) for x in args.ns.split(",") if x]
    out = args.out or os.path.join(
        os.path.dirname(__file__), "..", "..", "results",
        "full5_struct_admm.csv",
    )

    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "n", "vars", "cons", "status", "iter", "time_s",
                "max_violation", "eq_res", "obj", "mosek_obj", "obj_gap",
                "primal_res", "dual_res",
            ]
        )
        for n in ns:
            print("\n" + "=" * 60 + "\nstruct ADMM full5 n=%d" % n)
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
            result = solve_struct_admm(
                prob,
                rho=args.rho,
                max_iter=args.max_iter,
                tol=args.tol,
                dykstra_iter=args.dykstra_iter,
            )
            elapsed = time.perf_counter() - t0
            obj = original_objective(prob, result["x"])
            gap = (
                abs(obj - ref_obj) / (abs(ref_obj) + 1e-10)
                if np.isfinite(ref_obj)
                else float("nan")
            )
            print(
                "  status=%s iter=%d time=%.3fs viol=%.3e eq=%.3e gap=%.3e"
                % (
                    result["status"],
                    result["iter"],
                    elapsed,
                    result["max_violation"],
                    result["eq_res"],
                    gap,
                )
            )
            writer.writerow(
                [
                    n, prob["n"], prob["m"], result["status"],
                    result["iter"], "%.6f" % elapsed,
                    "%.3e" % result["max_violation"],
                    "%.3e" % result["eq_res"],
                    "%.10e" % obj,
                    "%.10e" % ref_obj,
                    "%.3e" % gap,
                    "%.3e" % result["primal_res"],
                    "%.3e" % result["dual_res"],
                ]
            )
            f.flush()

    print("\nSaved %s" % out)


if __name__ == "__main__":
    main()
