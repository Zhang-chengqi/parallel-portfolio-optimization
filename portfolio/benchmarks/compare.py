#!/usr/bin/env python3
"""MOSEK vs cuOSQP (GPU) on reference-portfolio QP."""

import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "Mosek_solution"))
from portfolio.solvers.portfolio_problem import generate_problem
from portfolio.solvers.cuosqp_solver import solve as cuosqp_solve
import numpy as np


def mosek_solve(prob):
    try: import mosek
    except ImportError: return {"status":"no_mosek","time_s":0,"iter":0}
    P,q,A,lb,ub = prob["P"],prob["q"],prob["A"],prob["l"],prob["u"]
    n,m = prob["n"], A.shape[0]

    def put_bound(idx, lo, hi):
        lf = np.isfinite(lo) and lo > -1e6
        hf = np.isfinite(hi) and hi < 1e6
        if lf and hf:
            task.putconbound(idx, mosek.boundkey.ra, float(lo), float(hi))
        elif lf:
            task.putconbound(idx, mosek.boundkey.lo, float(lo), 1.0)
        elif hf:
            task.putconbound(idx, mosek.boundkey.up, 0.0, float(hi))
        else:
            task.putconbound(idx, mosek.boundkey.fr, 0.0, 0.0)

    t0 = time.perf_counter()
    try:
        with mosek.Task() as task:
            task.putintparam(mosek.iparam.log, 0)
            task.appendvars(n)
            for j in range(n): task.putvarbound(j, mosek.boundkey.fr, 0.0, 0.0)
            task.appendcons(m)
            Ac = A.tocoo()
            task.putaijlist(Ac.row.astype(int).tolist(), Ac.col.astype(int).tolist(), Ac.data.tolist())
            for i in range(m): put_bound(i, lb[i], ub[i])
            task.putobjsense(mosek.objsense.minimize)
            task.putclist(list(range(n)), q.tolist())
            Pc = P.tocoo(); mask = Pc.row >= Pc.col
            if Pc.nnz > 0:
                task.putqobj(Pc.row[mask].astype(int).tolist(), Pc.col[mask].astype(int).tolist(), Pc.data[mask].tolist())
            task.optimize()
            t = time.perf_counter() - t0
            return {"status": str(task.getsolsta(mosek.soltype.itr)).split(".")[-1], "time_s": t, "iter": 0}
    except Exception as e:
        return {"status": f"err:{e}", "time_s": 0, "iter": 0}


print(f"{'n_a':>4} {'vars':>5} {'cons':>5} {'MOSEK':>16} {'s':>8} {'cuOSQP_GPU':>16} {'s':>8} {'iters':>5}")
print("-"*85)
for na in [50, 100, 200, 300, 500, 1000]:
    prob = generate_problem(na, simple=True)
    rm = mosek_solve(prob)
    rg = cuosqp_solve(prob["P"], prob["q"], prob["A"], prob["l"], prob["u"], gpu=True)
    print(f"{na:>4} {prob['n']:>5} {prob['m']:>5} {rm['status']:>16} {rm['time_s']:>7.3f}s {rg['status']:>16} {rg['time_s']:>7.3f}s {rg['iter']:>5}")
print("\nDone.")
