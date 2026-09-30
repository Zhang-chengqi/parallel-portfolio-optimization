#!/usr/bin/env python3
"""Structure-aware projected ADMM prototype for the full five-constraint QP.

This is a correctness-oriented prototype.  It keeps the full five-constraint
problem explicit but replaces the dense KKT solve with:

  x-prox:   (I + tau P) x = rhs
  z-proj:   Dykstra projection onto
              - all equality decomposition constraints,
              - all affine bounds/return/path/pair/downside inequalities.

The point of the prototype is to verify that the full five-constraint
problem can be expressed with structured projections before porting the
projection layer into cuosqp.

Usage:
  python portfolio/benchmarks/legacy/full5_projected_admm.py --ns 5,10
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
from portfolio.solvers.full5_problem import (
    build_full5,
    max_violation,
    original_objective,
)


INF_THRESHOLD = 1e9


def _row_dense(A_csr, i):
    row = A_csr.getrow(i).toarray().ravel().astype(float)
    return row


def build_projector(prob):
    """Precompute equality and halfspace projections for S."""
    A = prob["A"].tocsr()
    l = prob["l"]
    u = prob["u"]
    m = A.shape[0]

    eq_rows = []
    halfspaces = []
    for i in range(m):
        lo = float(l[i])
        hi = float(u[i])
        if abs(lo - hi) <= 1e-10:
            eq_rows.append(i)
            continue
        row = _row_dense(A, i)
        if hi < INF_THRESHOLD:
            halfspaces.append((row, hi))
        if lo > -INF_THRESHOLD:
            halfspaces.append((-row, -lo))

    C = A.tocsr()[eq_rows, :]
    d = l[eq_rows].astype(float)
    CCT = (C @ C.T).tocsc()
    try:
        eq_factor = splu(CCT)
    except RuntimeError as exc:
        raise RuntimeError("singular equality system: %s" % exc)

    packed_halfspaces = []
    for g, h in halfspaces:
        g = np.asarray(g, dtype=float)
        gn2 = float(g @ g)
        if gn2 > 1e-16:
            packed_halfspaces.append((g, float(h), gn2))

    return {
        "C": C,
        "d": d,
        "eq_factor": eq_factor,
        "halfspaces": packed_halfspaces,
    }


def project_equality(x, projector):
    C = projector["C"]
    rhs = C @ x - projector["d"]
    if rhs.size == 0:
        return x
    lam = projector["eq_factor"].solve(rhs)
    return x - C.T @ lam


def project_halfspace(x, g, h, gn2):
    gx = float(g @ x)
    if gx <= h:
        return x
    return x - ((gx - h) / gn2) * g


def project_feasible(x, projector, max_iter=12, tol=1e-8, prob=None):
    """Dykstra projection onto equality + all affine inequalities."""
    x = np.asarray(x, dtype=float)
    sets = 1 + len(projector["halfspaces"])
    p = [np.zeros_like(x) for _ in range(sets)]

    for _ in range(max_iter):
        x_prev = x.copy()

        y = x + p[0]
        x_new = project_equality(y, projector)
        p[0] = y - x_new
        x = x_new

        for j, (g, h, gn2) in enumerate(projector["halfspaces"], start=1):
            y = x + p[j]
            x_new = project_halfspace(y, g, h, gn2)
            p[j] = y - x_new
            x = x_new

        change = np.linalg.norm(x - x_prev, ord=np.inf)
        if prob is not None:
            violation = max_violation(x, prob["A"], prob["l"], prob["u"])
            if violation <= tol:
                break
        elif change <= tol * (1.0 + np.linalg.norm(x)):
            break
    return x


def project_pocs(x, projector, max_iter=200, tol=1e-10):
    """Alternating feasibility projection.

    POCS is used here as a numerically robust feasibility map while the
    exact projection layer is still under development.  The resulting point
    lies in the intersection when the inner loop converges; unlike Dykstra,
    it is not guaranteed to be the Euclidean projection.
    """
    x = np.asarray(x, dtype=float)
    for _ in range(max_iter):
        x_prev = x.copy()
        x = project_equality(x, projector)
        for g, h, gn2 in projector["halfspaces"]:
            x = project_halfspace(x, g, h, gn2)
        if np.linalg.norm(x - x_prev, ord=np.inf) <= tol * (1.0 + np.linalg.norm(x)):
            break
    return x


def solve_projected_admm(
    prob,
    tau=0.2,
    max_iter=3000,
    tol=1e-5,
    dykstra_iter=12,
    project_mode="pocs",
    verbose=True,
):
    P = prob["P"].tocsc()
    q = prob["q"]
    nv = prob["n"]

    M = (sp.eye(nv, format="csc") + tau * P).tocsc()
    factor = splu(M)
    projector = build_projector(prob)

    x = prob["x0"].copy()
    z = x.copy()
    u = np.zeros(nv, dtype=float)
    z_prev = z.copy()
    history = []

    def prox_f(v):
        return factor.solve(v - tau * q)

    for it in range(max_iter):
        x = prox_f(z - u)
        z_prev = z.copy()
        if project_mode == "dykstra":
            z = project_feasible(
                x + u, projector, max_iter=dykstra_iter, tol=1e-8, prob=prob
            )
        else:
            z = project_pocs(
                x + u, projector, max_iter=dykstra_iter, tol=1e-10
            )
        u = u + x - z

        primal = float(np.linalg.norm(x - z, ord=np.inf))
        dual = float(np.linalg.norm(z - z_prev, ord=np.inf))
        viol = max_violation(z, prob["A"], prob["l"], prob["u"])
        history.append((it + 1, primal, dual, viol))

        if verbose and (it < 5 or (it + 1) % 100 == 0):
            print(
                "  iter=%4d primal=%.3e dual=%.3e viol=%.3e"
                % (it + 1, primal, dual, viol),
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
        "history": history,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ns", default="5,10")
    parser.add_argument("--tau", type=float, default=0.2)
    parser.add_argument("--max-iter", type=int, default=3000)
    parser.add_argument("--dykstra-iter", type=int, default=200)
    parser.add_argument("--project-mode", choices=["pocs", "dykstra"], default="pocs")
    parser.add_argument("--tol", type=float, default=1e-5)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    ns = [int(x) for x in args.ns.split(",") if x]
    out = args.out or os.path.join(
        os.path.dirname(__file__), "..", "..", "results",
        "full5_projected_admm.csv",
    )

    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "n", "vars", "cons", "status", "iter", "time_s",
                "max_violation", "obj", "mosek_obj", "obj_gap",
                "primal_res", "dual_res",
            ]
        )
        for n in ns:
            print("\n" + "=" * 60 + "\nprojected ADMM full5 n=%d" % n)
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
            result = solve_projected_admm(
                prob,
                tau=args.tau,
                max_iter=args.max_iter,
                tol=args.tol,
                dykstra_iter=args.dykstra_iter,
                project_mode=args.project_mode,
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
                ]
            )
            f.flush()

    print("\nSaved %s" % out)


if __name__ == "__main__":
    main()
