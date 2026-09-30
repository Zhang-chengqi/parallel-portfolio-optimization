#!/usr/bin/env python3
"""E3 structure scan: MOSEK vs cuosqp across the structure ladder x size.

Every (level, n) cell builds ONE expanded QP (slack variables included) and
both solvers solve that exact problem, 10 runs each. This is the phase-map
data: which solver wins under which problem structure and scale.

Small cells (n<=1000) use real Fama-French data; large cells (n>=5000) use
a synthetic factor model so cuosqp's ultra-large regime is exercised.

Usage:
  python portfolio/benchmarks/structure_scan.py
  python portfolio/benchmarks/structure_scan.py --levels sparse,factor
  python portfolio/benchmarks/structure_scan.py --ns 50,100,200 --runs 3
"""

import sys
import os
import time
import csv
import argparse
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from portfolio.solvers.scan_problems import (
    build_expanded, relative_offset, violation, max_violation, objective,
)
from portfolio.solvers.cuosqp_solver import solve as cuosqp_solve
from portfolio.paths import output_path
from portfolio.checkpoint import completed_keys, key_for, open_resumable_csv
from portfolio.benchmarks.repeat import (
    failure_text,
    result_is_success,
    run_repeated,
)

DEFAULT_NS = {
    "sparse": [50, 100, 200, 300, 500, 1000],
    "factor": [50, 100, 200, 300, 500, 1000],
    "pair": [50, 100, 200, 300, 500],
}
# Large-scale synthetic cells (no real data above n=1000).
# sparse/factor scale to 1e5; pair stays small (O(n^2) slacks).
LARGE_NS = {
    "sparse": [5000, 10000, 50000, 100000, 250000, 500000],
    "factor": [5000, 10000, 50000, 100000, 250000, 500000],
}


def mosek_solve(prob):
    try:
        import mosek
    except ImportError:
        return None
    P, q, A, lb, ub = prob["P"], prob["q"], prob["A"], prob["l"], prob["u"]
    n, m = prob["n"], A.shape[0]
    t0 = time.perf_counter()
    try:
        with mosek.Task() as task:
            task.putintparam(mosek.iparam.log, 0)
            task.appendvars(n)
            for j in range(n):
                task.putvarbound(j, mosek.boundkey.fr, 0, 0)
            task.appendcons(m)
            Ac = A.tocoo()
            task.putaijlist(Ac.row.astype(int).tolist(),
                            Ac.col.astype(int).tolist(),
                            Ac.data.tolist())
            for i in range(m):
                lo, hi = float(lb[i]), float(ub[i])
                lf = np.isfinite(lo) and lo > -1e6
                hf = np.isfinite(hi) and hi < 1e6
                if lf and hf:
                    task.putconbound(i, mosek.boundkey.ra, lo, hi)
                elif lf:
                    task.putconbound(i, mosek.boundkey.lo, lo, 1.0)
                elif hf:
                    task.putconbound(i, mosek.boundkey.up, 0.0, hi)
                else:
                    task.putconbound(i, mosek.boundkey.fr, 0, 0)
            task.putobjsense(mosek.objsense.minimize)
            task.putclist(list(range(n)), q.tolist())
            Pc = P.tocoo()
            mask = Pc.row >= Pc.col
            if Pc.nnz > 0:
                task.putqobj(Pc.row[mask].astype(int).tolist(),
                             Pc.col[mask].astype(int).tolist(),
                             Pc.data[mask].tolist())
            task.optimize()
            t = time.perf_counter() - t0
            if task.getsolsta(mosek.soltype.itr) != mosek.solsta.optimal:
                return {"status": "not_optimal", "time_s": t, "x": None}
            x = np.zeros(n)
            task.getxx(mosek.soltype.itr, x)
            return {"status": "optimal", "time_s": t, "x": x}
    except Exception as e:
        return {"status": "err:%s" % e, "time_s": 0.0, "x": None}


def run_10x(func, *args, **kwargs):
    stats = run_repeated(func, *args, **kwargs)
    result = stats.pop("result")
    if result is None:
        result = {"status": "failed", "time_s": 0.0, "iter": 0}
    result.update({
        "valid_runs": stats["valid_runs"],
        "requested_runs": stats["requested_runs"],
        "failed_runs": stats["failed_runs"],
        "failures": failure_text(stats["failures"]),
    })
    return result, stats["time_mean_s"], stats["time_std_s"]


def _run_cell(level, n, source, w, f, args):
    print("\n" + "=" * 60 + "\nlevel=%s n=%d source=%s" % (level, n, source), flush=True)
    prob = build_expanded(n, level, source=source)
    print("  vars=%d cons=%d nnz_A=%d k=%d" %
          (prob["n"], prob["m"], prob["A"].nnz, prob["k_factors"]), flush=True)

    rm, mosek_mean, mosek_std = run_10x(mosek_solve, prob, runs=args.runs)
    rm_ok = result_is_success(rm)
    if rm_ok and rm.get("x") is not None:
        print("  MOSEK:   %.3f +- %.3f s" % (mosek_mean, mosek_std), flush=True)
    else:
        print("  MOSEK:   %s" % (rm.get("status") if rm else "no mosek"), flush=True)

    rc, cu_mean, cu_std = run_10x(
        cuosqp_solve, prob["P"], prob["q"], prob["A"],
        prob["l"], prob["u"], gpu=True, return_x=True,
        rho=1.0, sigma=1.0, timeout=600, runs=args.runs)
    rc_ok = result_is_success(rc)
    print("  cuosqp:  status=%s iter=%d %.3f +- %.3f s" %
          (rc.get("status"), rc.get("iter", 0), cu_mean, cu_std), flush=True)

    x_ref = rm.get("x") if rm_ok else None
    if x_ref is not None and rc_ok and rc.get("x") is not None:
        off = relative_offset(rc["x"], x_ref)
        viol = violation(rc["x"], prob["A"], prob["l"], prob["u"])
        viol_max = max_violation(rc["x"], prob["A"], prob["l"], prob["u"])
        cu_obj = objective(prob, rc["x"])
        mosek_obj = objective(prob, x_ref)
        cu_gap = abs(cu_obj - mosek_obj) / (abs(mosek_obj) + 1e-10)
    else:
        off, viol, viol_max = float("nan"), float("nan"), float("nan")
        cu_obj, mosek_obj, cu_gap = float("nan"), float("nan"), float("nan")
    sp = (
        mosek_mean / cu_mean
        if rm_ok and rc_ok and mosek_mean > 0 and cu_mean > 0
        else float("nan")
    )
    print("  offset=%.2e viol=%.2e speedup=%.2fx" % (off, viol, sp), flush=True)

    w.writerow([level, n, 42, args.runs, "end_to_end_wall",
                source, prob["n"], prob["m"], prob["A"].nnz,
                prob["k_factors"],
                "%.4f" % mosek_mean if rm_ok else "N/A",
                "%.4f" % mosek_std if rm_ok else "N/A",
                "%.4f" % cu_mean if rc_ok else "N/A",
                "%.4f" % cu_std if rc_ok else "N/A",
                rc.get("iter", 0),
                "%.3e" % off if off == off else "N/A",
                "%.3e" % viol if viol == viol else "N/A",
                "%.3e" % viol_max if viol_max == viol_max else "N/A",
                "%.6e" % cu_obj if cu_obj == cu_obj else "N/A",
                "%.6e" % mosek_obj if mosek_obj == mosek_obj else "N/A",
                "%.3e" % cu_gap if cu_gap == cu_gap else "N/A",
                "%.3f" % sp if sp == sp else "N/A",
                rc.get("valid_runs", args.runs),
                rc.get("failed_runs", 0),
                rc.get("failures", "")])
    f.flush()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", default="sparse,factor,pair")
    ap.add_argument("--ns", default=None, help="comma list; overrides defaults")
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--max-n", type=int, default=100000,
                    help="Safety guard; lower this for a shorter run.")
    ap.add_argument("--out", default=None)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    levels = [l for l in args.levels.split(",") if l]
    out = args.out or str(output_path("structure_scan.csv"))
    completed = (
        completed_keys(out, ("level", "n", "source"))
        if args.resume
        else set()
    )

    header = ["level", "n", "seed", "repeats", "timing_scope",
              "source", "vars", "cons", "nnz_A", "k_factors",
              "mosek_s", "mosek_std", "cu_s", "cu_std", "cu_iter",
              "cu_offset", "cu_viol", "cu_viol_max",
              "cu_obj", "mosek_obj", "cu_gap", "speedup",
              "cu_valid_runs", "cu_failed_runs", "failure_summary"]
    with open_resumable_csv(out, header, args.resume)[0] as f:
        w = csv.writer(f)
        for level in levels:
            ns = [int(x) for x in args.ns.split(",")] if args.ns else DEFAULT_NS[level]
            ns = [n for n in ns if n <= args.max_n]
            for n in ns:
                if key_for((level, n, "ff")) in completed:
                    print("\nSkipping completed %s n=%d source=ff" % (level, n))
                    continue
                _run_cell(level, n, "ff", w, f, args)
            if level in LARGE_NS and not args.ns:
                large_ns = [n for n in LARGE_NS[level] if n <= args.max_n]
                for n in large_ns:
                    if key_for((level, n, "synth")) in completed:
                        print("\nSkipping completed %s n=%d source=synth" % (level, n))
                        continue
                    _run_cell(level, n, "synth", w, f, args)
    print("\nSaved %s" % out)


if __name__ == "__main__":
    main()
