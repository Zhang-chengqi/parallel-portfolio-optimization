#!/usr/bin/env python3
"""Four-solver comparison on the dense (pair-slack) portfolio QP.

All solvers solve the exact same `generate_problem(simple=True)` QP:
  MOSEK, cuosqp (GPU), PyADMM (PyTorch, same ADMM algorithm), ReLU-QP.
Times are 10-run averages. Output defaults to DYAN_RUN_DIR/portfolio.
"""

import sys, os, time, csv, argparse
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from portfolio.solvers.portfolio_problem import generate_problem
from portfolio.solvers.cuosqp_solver import solve as cuosqp_solve
from portfolio.paths import output_path
from portfolio.checkpoint import completed_keys, key_for, open_resumable_csv
from portfolio.benchmarks.repeat import (
    failure_text,
    result_is_success,
    run_repeated,
)
from portfolio.solvers.scan_problems import (
    relative_offset, violation, max_violation, objective,
)
from portfolio.pytorch_admm.admm import solve_pytorch
from portfolio.relu_qp.relu_qp import solve_relu_qp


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
                return None
            x = np.zeros(n)
            task.getxx(mosek.soltype.itr, x)
            return {"status": "optimal", "time_s": t, "x": x}
    except Exception:
        return None


def to_numpy(x):
    if hasattr(x, "cpu"):
        return x.cpu().numpy()
    if hasattr(x, "numpy"):
        return x.numpy()
    return np.asarray(x)


def run_10x(func, *args, **kwargs):
    """Run a solver N times after one discarded warm-up."""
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scales", default="10,30,50,100,200,300,500,1000")
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--max-n", type=int, default=1000,
                    help="Skip scales above this value unless explicitly raised. "
                         "This guards only the ultra-large regime.")
    ap.add_argument("--out", default=None)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    SCALES = [int(x) for x in args.scales.split(",") if x]
    OUT = args.out or str(output_path("solver_comparison.csv"))
    completed = completed_keys(OUT, ("n",)) if args.resume else set()

    header = ["n", "seed", "repeats", "timing_scope", "vars", "cons",
              "MOSEK_s", "MOSEK_std",
              "cu_s", "cu_std", "cu_iter",
              "py_s", "py_std", "py_iter",
              "rq_s", "rq_std", "rq_iter",
              "cu_offset", "py_offset", "rq_offset",
              "cu_viol", "cu_speedup", "py_speedup", "rq_speedup",
              "cu_viol_max", "cu_setup_s_last", "cu_solve_s_last",
              "cu_wall_s", "cu_status", "py_status", "rq_status",
              "cu_obj_gap", "py_obj_gap", "rq_obj_gap",
              "py_primal_res", "py_dual_res",
              "rq_primal_res", "rq_dual_res",
              "cu_valid_runs", "py_valid_runs", "rq_valid_runs",
              "cu_failed_runs", "py_failed_runs", "rq_failed_runs",
              "failure_summary"]
    with open_resumable_csv(OUT, header, args.resume)[0] as f:
        w = csv.writer(f)
        for na in SCALES:
            if key_for((na,)) in completed:
                print("\nSkipping completed n=%d" % na)
                continue
            if na > args.max_n:
                print("\n" + "=" * 60 +
                      "\nn=%d skipped by --max-n=%d safety guard" %
                      (na, args.max_n), flush=True)
                continue
            print("\n" + "=" * 60 + "\nn=%d" % na, flush=True)
            prob = generate_problem(na, simple=True)
            nv, nc = prob["n"], prob["m"]
            print("  vars=%d cons=%d" % (nv, nc), flush=True)

            rm, mosek_mean, mosek_std = run_10x(mosek_solve, prob, runs=args.runs)
            print("  MOSEK:   %.3f +- %.3f s" % (mosek_mean, mosek_std), flush=True)

            rc, cu_mean, cu_std = run_10x(
                cuosqp_solve, prob["P"], prob["q"], prob["A"], prob["l"],
                prob["u"], gpu=True, return_x=True, runs=args.runs)
            print("  cuosqp:  %.3f +- %.3f s iter=%d" %
                  (cu_mean, cu_std, rc.get("iter", 0)), flush=True)

            rp, py_mean, py_std = run_10x(
                solve_pytorch, prob, max_iter=20000, device="cuda", runs=args.runs)
            print("  PyADMM:  %.3f +- %.3f s iter=%d" %
                  (py_mean, py_std, rp.get("iter", 0)), flush=True)

            rr, rq_mean, rq_std = run_10x(
                solve_relu_qp, prob, max_iter=20000, device="cuda", runs=args.runs)
            print("  ReLU-QP: %.3f +- %.3f s iter=%d" %
                  (rq_mean, rq_std, rr.get("iter", 0)), flush=True)

            rm_ok = result_is_success(rm)
            cu_ok = result_is_success(rc)
            py_ok = result_is_success(rp)
            rq_ok = result_is_success(rr)

            def _sol(res):
                if not result_is_success(res):
                    return None
                x = res.get("x") if res else None
                return to_numpy(x) if x is not None else None

            x_ref = rm.get("x") if rm_ok else None
            cu_x, py_x, rq_x = _sol(rc), _sol(rp), _sol(rr)
            cu_off = (
                relative_offset(cu_x, x_ref)
                if x_ref is not None and cu_x is not None else float("nan")
            )
            py_off = (
                relative_offset(py_x, x_ref)
                if x_ref is not None and py_x is not None else float("nan")
            )
            rq_off = (
                relative_offset(rq_x, x_ref)
                if x_ref is not None and rq_x is not None else float("nan")
            )
            if cu_x is not None:
                cu_viol = violation(cu_x, prob["A"], prob["l"], prob["u"])
                cu_viol_max = max_violation(
                    cu_x, prob["A"], prob["l"], prob["u"]
                )
            else:
                cu_viol = cu_viol_max = float("nan")
            if x_ref is not None:
                ref_obj = objective(prob, x_ref)
                def _gap(x):
                    if x is None:
                        return float("nan")
                    return abs(objective(prob, x) - ref_obj) / (
                        abs(ref_obj) + 1e-10
                    )

                cu_obj_gap = _gap(cu_x)
                py_obj_gap = _gap(py_x)
                rq_obj_gap = _gap(rq_x)
            else:
                cu_obj_gap = py_obj_gap = rq_obj_gap = float("nan")

            cu_sp = (
                mosek_mean / cu_mean
                if rm_ok and cu_ok and cu_mean > 0 else float("nan")
            )
            py_sp = (
                mosek_mean / py_mean
                if rm_ok and py_ok and py_mean > 0 else float("nan")
            )
            rq_sp = (
                mosek_mean / rq_mean
                if rm_ok and rq_ok and rq_mean > 0 else float("nan")
            )
            print("  offset cu=%.2e py=%.2e rq=%.2e cu_viol=%.2e" %
                  (cu_off, py_off, rq_off, cu_viol), flush=True)

            w.writerow([na, 42, args.runs, "end_to_end_wall", nv, nc,
                        "%.4f" % mosek_mean if rm_ok else "N/A",
                        "%.4f" % mosek_std if rm_ok else "N/A",
                        "%.4f" % cu_mean if cu_ok else "N/A",
                        "%.4f" % cu_std if cu_ok else "N/A",
                        rc.get("iter", 0),
                        "%.4f" % py_mean if py_ok else "N/A",
                        "%.4f" % py_std if py_ok else "N/A",
                        rp.get("iter", 0),
                        "%.4f" % rq_mean if rq_ok else "N/A",
                        "%.4f" % rq_std if rq_ok else "N/A",
                        rr.get("iter", 0),
                        "%.4e" % cu_off if cu_off == cu_off else "N/A",
                        "%.4e" % py_off if py_off == py_off else "N/A",
                        "%.4e" % rq_off if rq_off == rq_off else "N/A",
                        "%.3e" % cu_viol if cu_viol == cu_viol else "N/A",
                        "%.2f" % cu_sp if cu_sp == cu_sp else "N/A",
                        "%.2f" % py_sp if py_sp == py_sp else "N/A",
                        "%.2f" % rq_sp if rq_sp == rq_sp else "N/A",
                        "%.3e" % cu_viol_max if cu_viol_max == cu_viol_max else "N/A",
                        "%.4f" % rc.get("setup_s", 0.0) if cu_ok else "N/A",
                        "%.4f" % rc.get("solve_s", 0.0) if cu_ok else "N/A",
                        "%.4f" % cu_mean if cu_ok else "N/A",
                        rc.get("status", "unknown"),
                        rp.get("status", "unknown"),
                        rr.get("status", "unknown"),
                        "%.3e" % cu_obj_gap if cu_obj_gap == cu_obj_gap else "N/A",
                        "%.3e" % py_obj_gap if py_obj_gap == py_obj_gap else "N/A",
                        "%.3e" % rq_obj_gap if rq_obj_gap == rq_obj_gap else "N/A",
                        "%.3e" % rp.get("primal_res", float("nan"))
                        if py_ok else "N/A",
                        "%.3e" % rp.get("dual_res", float("nan"))
                        if py_ok else "N/A",
                        "%.3e" % rr.get("primal_res", float("nan"))
                        if rq_ok else "N/A",
                        "%.3e" % rr.get("dual_res", float("nan"))
                        if rq_ok else "N/A",
                        rc.get("valid_runs", args.runs),
                        rp.get("valid_runs", args.runs),
                        rr.get("valid_runs", args.runs),
                        rc.get("failed_runs", 0),
                        rp.get("failed_runs", 0),
                        rr.get("failed_runs", 0),
                        " | ".join(
                            text for text in (
                                rc.get("failures", ""),
                                rp.get("failures", ""),
                                rr.get("failures", ""),
                            ) if text
                        )])
            f.flush()
    print("\nSaved %s" % OUT)


if __name__ == "__main__":
    main()
