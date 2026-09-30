#!/usr/bin/env python3
"""E4 decomposition: how much of the speedup comes from the prox reformulation,
from the GPU, and from single vs double precision.

Same factor-level instance at several sizes, run as:
  MOSEK                      (expanded form)
  cuosqp expanded, GPU single
  cuosqp expanded, GPU double
  cuosqp compact prox, GPU single
  cuosqp compact prox, GPU double
  cuosqp compact prox, CPU double

Writes form_decomposition.csv under DYAN_RUN_DIR/portfolio.
"""

import sys
import os
import csv
import argparse
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from portfolio.solvers.scan_problems import (
    build_expanded, build_compact, relative_offset,
)
from portfolio.solvers.cuosqp_solver import solve as cuosqp_solve
from portfolio.paths import output_path
from portfolio.checkpoint import completed_keys, key_for, open_resumable_csv
from portfolio.benchmarks.structure_scan import mosek_solve
from portfolio.benchmarks.repeat import (
    failure_text,
    result_is_success,
    run_repeated,
)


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


def compact_obj(prob, x):
    x = np.asarray(x, dtype=float)[: prob["n"]]
    P_diag = prob["P"].diagonal()
    obj = 0.5 * np.dot(P_diag * x, x) + np.dot(prob["q"], x)
    n = prob["n_assets"]
    obj += prob["kappa_dev"] * np.sum(np.abs(x[:n] - prob["v"]))
    return float(obj)


def expanded_obj(prob, x):
    x = np.asarray(x, dtype=float)[: prob["n"]]
    P_diag = prob["P"].diagonal()
    return float(0.5 * np.dot(P_diag * x, x) + np.dot(prob["q"], x))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ns", default="100,200,500,1000")
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--max-n", type=int, default=1000,
                    help="Safety guard; lower this for a shorter run.")
    ap.add_argument("--out", default=None)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    ns = [int(x) for x in args.ns.split(",") if x]
    ns = [n for n in ns if n <= args.max_n]
    out = args.out or str(output_path("form_decomposition.csv"))
    completed = completed_keys(out, ("n",)) if args.resume else set()

    header = ["n", "repeats", "vars_expanded", "vars_compact", "cons_compact",
              "mosek_s", "mosek_std",
              "cu_exp_gpu32_s", "cu_exp_gpu32_std", "cu_exp_gpu32_iter",
              "cu_exp_gpu64_s", "cu_exp_gpu64_std", "cu_exp_gpu64_iter",
              "cu_prox_gpu32_s", "cu_prox_gpu32_std", "cu_prox_gpu32_iter",
              "cu_prox_gpu64_s", "cu_prox_gpu64_std", "cu_prox_gpu64_iter",
              "cu_prox_cpu64_s", "cu_prox_cpu64_std", "cu_prox_cpu64_iter",
              "mosek_obj", "prox_obj", "prox_obj_gap",
              "prox_gpu32_offset", "prox_gpu64_offset",
              "valid_runs_min", "failure_summary"]
    with open_resumable_csv(out, header, args.resume)[0] as f:
        w = csv.writer(f)
        for n in ns:
            if key_for((n,)) in completed:
                print("\nSkipping completed n=%d" % n)
                continue
            print("\n" + "=" * 60 + "\nn=%d (factor level)" % n, flush=True)
            source = "ff" if n <= 1000 else "synth"
            exp = build_expanded(n, "factor", source=source)
            comp = build_compact(n, "factor", source=source)
            n_core = comp["n"]
            print("  expanded vars=%d cons=%d | compact vars=%d cons=%d" %
                  (exp["n"], exp["m"], comp["n"], comp["m"]), flush=True)

            rm, ms_mean, ms_std = run_10x(mosek_solve, exp, runs=args.runs)
            print("  mosek:      %.3f +- %.3f s" % (ms_mean, ms_std), flush=True)

            re32, e32_mean, e32_std = run_10x(
                cuosqp_solve, exp["P"], exp["q"], exp["A"], exp["l"], exp["u"],
                gpu=True, precision="single", rho=1.0, sigma=1.0, eps=1e-4,
                return_x=True, timeout=600, runs=args.runs)
            print("  exp gpu32:  %.3f +- %.3f s iter=%d" %
                  (e32_mean, e32_std, re32.get("iter", 0)), flush=True)

            re64, e64_mean, e64_std = run_10x(
                cuosqp_solve, exp["P"], exp["q"], exp["A"], exp["l"], exp["u"],
                gpu=True, precision="double", rho=1.0, sigma=1.0, eps=1e-4,
                return_x=True, timeout=600, runs=args.runs)
            print("  exp gpu64:  %.3f +- %.3f s iter=%d" %
                  (e64_mean, e64_std, re64.get("iter", 0)), flush=True)

            rp32, p32_mean, p32_std = run_10x(
                cuosqp_solve, comp["P"], comp["q"], comp["A"], comp["l"], comp["u"],
                gpu=True, precision="single", rho=1.0, sigma=1.0, eps=1e-4,
                prox_v=comp["v"], n_prox=comp["n_assets"],
                kappa_dev=comp["kappa_dev"], kappa_pair=0.0,
                return_x=True, timeout=600, runs=args.runs)
            print("  prox gpu32: %.3f +- %.3f s iter=%d" %
                  (p32_mean, p32_std, rp32.get("iter", 0)), flush=True)

            rp64, p64_mean, p64_std = run_10x(
                cuosqp_solve, comp["P"], comp["q"], comp["A"], comp["l"], comp["u"],
                gpu=True, precision="double", rho=1.0, sigma=1.0, eps=1e-4,
                prox_v=comp["v"], n_prox=comp["n_assets"],
                kappa_dev=comp["kappa_dev"], kappa_pair=0.0,
                return_x=True, timeout=600, runs=args.runs)
            print("  prox gpu64: %.3f +- %.3f s iter=%d" %
                  (p64_mean, p64_std, rp64.get("iter", 0)), flush=True)

            rc64, c64_mean, c64_std = run_10x(
                cuosqp_solve, comp["P"], comp["q"], comp["A"], comp["l"], comp["u"],
                gpu=False, precision="double", rho=1.0, sigma=1.0, eps=1e-4,
                prox_v=comp["v"], n_prox=comp["n_assets"],
                kappa_dev=comp["kappa_dev"], kappa_pair=0.0,
                return_x=True, timeout=600, runs=args.runs)
            print("  prox cpu64: %.3f +- %.3f s iter=%d" %
                  (c64_mean, c64_std, rc64.get("iter", 0)), flush=True)

            ok_rm = result_is_success(rm)
            ok_e32 = result_is_success(re32)
            ok_e64 = result_is_success(re64)
            ok_p32 = result_is_success(rp32)
            ok_p64 = result_is_success(rp64)
            ok_c64 = result_is_success(rc64)

            x_ref = rm.get("x") if ok_rm else None
            op = None
            off32 = off64 = float("nan")
            if x_ref is not None:
                mosek_obj = expanded_obj(exp, x_ref)
                if ok_p32 and rp32.get("x") is not None:
                    op = compact_obj(comp, rp32["x"])
                    off32 = relative_offset(rp32["x"][:n_core], x_ref[:n_core])
                if ok_p64 and rp64.get("x") is not None:
                    off64 = relative_offset(rp64["x"][:n_core], x_ref[:n_core])
                gap = (abs(op - mosek_obj) / (abs(mosek_obj) + 1e-10)
                       if op is not None else float("nan"))
                print("  mosek_obj=%.6f prox_obj=%.6f gap=%.2e "
                      "offset32=%.2e offset64=%.2e" %
                      (mosek_obj, op if op is not None else float("nan"),
                       gap, off32, off64), flush=True)
            else:
                mosek_obj = gap = float("nan")

            results = (rm, re32, re64, rp32, rp64, rc64)
            valid_runs_min = min(
                result.get("valid_runs", args.runs)
                for result in results if result is not None
            )
            failure_summary = " | ".join(
                result.get("failures", "")
                for result in results
                if result is not None and result.get("failures")
            )
            w.writerow([n, args.runs, exp["n"], comp["n"], comp["m"],
                        "%.4f" % ms_mean if ok_rm else "N/A",
                        "%.4f" % ms_std if ok_rm else "N/A",
                        "%.4f" % e32_mean if ok_e32 else "N/A",
                        "%.4f" % e32_std if ok_e32 else "N/A",
                        re32.get("iter", 0),
                        "%.4f" % e64_mean if ok_e64 else "N/A",
                        "%.4f" % e64_std if ok_e64 else "N/A",
                        re64.get("iter", 0),
                        "%.4f" % p32_mean if ok_p32 else "N/A",
                        "%.4f" % p32_std if ok_p32 else "N/A",
                        rp32.get("iter", 0),
                        "%.4f" % p64_mean if ok_p64 else "N/A",
                        "%.4f" % p64_std if ok_p64 else "N/A",
                        rp64.get("iter", 0),
                        "%.4f" % c64_mean if ok_c64 else "N/A",
                        "%.4f" % c64_std if ok_c64 else "N/A",
                        rc64.get("iter", 0),
                        "%.6f" % mosek_obj if mosek_obj == mosek_obj else "N/A",
                        "%.6f" % op if op is not None else "N/A",
                        "%.3e" % gap if gap == gap else "N/A",
                        "%.3e" % off32 if off32 == off32 else "N/A",
                        "%.3e" % off64 if off64 == off64 else "N/A",
                        valid_runs_min,
                        failure_summary])
            f.flush()
    print("\nSaved %s" % out)


if __name__ == "__main__":
    main()
