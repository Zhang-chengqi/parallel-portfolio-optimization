#!/usr/bin/env python3
"""Legacy full 3-way comparison: MOSEK vs cuOSQP vs PyADMM."""

import sys, os, time, csv
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))
from portfolio.solvers.portfolio_problem import generate_problem
from portfolio.solvers.cuosqp_solver import solve as cuosqp_solve
from portfolio.pytorch_admm.admm import solve_pytorch


def mosek_solve(prob):
    try: import mosek
    except ImportError: return None
    P,q,A,lb,ub = prob["P"],prob["q"],prob["A"],prob["l"],prob["u"]
    n,m = prob["n"], A.shape[0]
    t0=time.perf_counter()
    try:
        with mosek.Task() as task:
            task.putintparam(mosek.iparam.log,0)
            task.appendvars(n)
            for j in range(n): task.putvarbound(j,mosek.boundkey.fr,0,0)
            task.appendcons(m)
            Ac=A.tocoo(); task.putaijlist(Ac.row.astype(int).tolist(),Ac.col.astype(int).tolist(),Ac.data.tolist())
            for i in range(m):
                lo,hi=float(lb[i]),float(ub[i])
                lf,hf=np.isfinite(lo)and lo>-1e6, np.isfinite(hi)and hi<1e6
                if lf and hf: task.putconbound(i,mosek.boundkey.ra,lo,hi)
                elif lf: task.putconbound(i,mosek.boundkey.lo,lo,1.0)
                elif hf: task.putconbound(i,mosek.boundkey.up,0.0,hi)
                else: task.putconbound(i,mosek.boundkey.fr,0,0)
            task.putobjsense(mosek.objsense.minimize)
            task.putclist(list(range(n)),q.tolist())
            Pc=P.tocoo(); mask=Pc.row>=Pc.col
            if Pc.nnz>0: task.putqobj(Pc.row[mask].astype(int).tolist(),Pc.col[mask].astype(int).tolist(),Pc.data[mask].tolist())
            task.optimize()
            t=time.perf_counter()-t0
            if task.getsolsta(mosek.soltype.itr)==mosek.solsta.optimal:
                x=np.zeros(n); task.getxx(mosek.soltype.itr,x)
                return {"status":"optimal","time_s":t,"iter":0,"x":x}
    except: pass
    return None


def relative_offset(x, x_ref):
    if x_ref is None or np.linalg.norm(x_ref) < 1e-8:
        return 0
    return np.linalg.norm(x - x_ref) / np.linalg.norm(x_ref)


OUT = os.path.join(
    os.path.dirname(__file__), "..", "..", "results", "legacy_pyadmm.csv"
)
DONE = {}
with open(OUT, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["n","vars","cons","MOSEK_s","cuOSQP_s","PyADMM_s","cuOSQP_iter","PyADMM_iter",
                "cu_offset","py_offset","cu_speedup","py_speedup"])
    for na in [50, 100, 200, 300, 500, 1000]:
        prob = generate_problem(na, simple=True)
        nv, nc = prob["n"], prob["m"]
        rm = mosek_solve(prob)
        rc = cuosqp_solve(prob["P"],prob["q"],prob["A"],prob["l"],prob["u"],gpu=True,return_x=True)
        rp = solve_pytorch(prob, max_iter=20000, device='cuda')
        x_ref = rm["x"] if rm else (rc.get("x") if "x" in rc else None)
        cu_off = relative_offset(rc.get("x",np.zeros(nv)), x_ref) if rc.get("x") is not None and x_ref is not None else 0
        py_x = rp.get("x")
        if hasattr(py_x, 'cpu'): py_x = py_x.cpu().numpy()
        py_off = relative_offset(py_x if py_x is not None else np.zeros(nv), x_ref) if x_ref is not None else 0
        cu_sp = (rm["time_s"]/rc["time_s"]) if rm and rc["time_s"]>0 else 0
        py_sp = (rm["time_s"]/rp["time_s"]) if rm and rp["time_s"]>0 else 0
        w.writerow([na,nv,nc,
            f"{rm['time_s']:.3f}" if rm else "N/A",
            f"{rc['time_s']:.3f}" if rc else "N/A",
            f"{rp['time_s']:.3f}" if rp else "N/A",
            rc.get("iter",0),rp.get("iter",0),
            f"{cu_off:.6f}",f"{py_off:.6f}",
            f"{cu_sp:.2f}",f"{py_sp:.2f}"])
        print(f"n={na:4d} vars={nv:6d} MOSEK={rm['time_s']:.3f}s cuOSQP={rc['time_s']:.3f}s PyADMM={rp['time_s']:.3f}s cu_offset={cu_off:.4f} py_offset={py_off:.4f}")

print(f"\nResults saved to {OUT}")
