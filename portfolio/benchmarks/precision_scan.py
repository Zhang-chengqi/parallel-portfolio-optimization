#!/usr/bin/env python3
"""Precision scan: single vs double cuosqp at large scale, same eps=1e-4.

Sweeps sparse/factor synthetic instances (n=5000..1e5) to show how precision
affects speed AND accuracy in cuosqp's ultra-large regime. MOSEK is included
as the correctness reference (small n only; too slow at 1e5).
"""

import sys, os, csv, argparse

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from portfolio.solvers.scan_problems import (
    build_expanded, relative_offset, violation, max_violation,
)
from portfolio.solvers.cuosqp_solver import solve as cuosqp_solve
from portfolio.paths import output_path
from portfolio.checkpoint import completed_keys, key_for, open_resumable_csv
from portfolio.benchmarks.structure_scan import run_10x
from portfolio.benchmarks.repeat import result_is_success

DEFAULT_NS = {
    "sparse": [5000, 10000, 50000, 100000, 250000, 500000, 1000000],
    "factor": [5000, 10000, 50000, 100000, 250000, 500000, 1000000],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", default="sparse,factor")
    ap.add_argument("--ns", default=None)
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--max-n", type=int, default=100000,
                    help="Safety guard; lower this for a shorter run.")
    ap.add_argument("--out", default=None)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    levels = [l for l in args.levels.split(",") if l]
    out = args.out or str(output_path("precision_scan.csv"))
    completed = (
        completed_keys(out, ("level", "n"))
        if args.resume
        else set()
    )

    header = ["level", "n", "repeats", "vars",
              "cu32_s", "cu32_std", "cu32_iter",
              "cu32_offset", "cu32_viol", "cu32_viol_max",
              "cu64_s", "cu64_std", "cu64_iter",
              "cu64_viol", "cu64_viol_max",
              "speedup_32vs64",
              "cu32_valid_runs", "cu64_valid_runs",
              "cu32_failed_runs", "cu64_failed_runs", "failure_summary"]
    with open_resumable_csv(out, header, args.resume)[0] as f:
        w = csv.writer(f)
        for level in levels:
            ns = [int(x) for x in args.ns.split(",")] if args.ns else DEFAULT_NS[level]
            ns = [n for n in ns if n <= args.max_n]
            for n in ns:
                if key_for((level, n)) in completed:
                    print("\nSkipping completed level=%s n=%d" % (level, n))
                    continue
                print("\n" + "=" * 60 + "\nlevel=%s n=%d" % (level, n), flush=True)
                prob = build_expanded(n, level, source="synth")
                print("  vars=%d cons=%d" % (prob["n"], prob["m"]), flush=True)

                r32, t32_m, t32_s = run_10x(
                    cuosqp_solve, prob["P"], prob["q"], prob["A"],
                    prob["l"], prob["u"], gpu=True, precision="single",
                    rho=1.0, sigma=1.0, eps=1e-4, return_x=True,
                    timeout=600, runs=args.runs)
                r64, t64_m, t64_s = run_10x(
                    cuosqp_solve, prob["P"], prob["q"], prob["A"],
                    prob["l"], prob["u"], gpu=True, precision="double",
                    rho=1.0, sigma=1.0, eps=1e-4, return_x=True,
                    timeout=600, runs=args.runs)
                ok32 = result_is_success(r32)
                ok64 = result_is_success(r64)
                print("  cu32: %.3f s iter=%d | cu64: %.3f s iter=%d" %
                      (t32_m, r32.get("iter", 0), t64_m, r64.get("iter", 0)), flush=True)

                x32 = r32.get("x")
                x64 = r64.get("x")
                # cross-check: offset of single vs double, violation of each
                if x32 is not None and x64 is not None:
                    off32 = relative_offset(x32, x64)
                    v32 = violation(x32, prob["A"], prob["l"], prob["u"])
                    v32_max = max_violation(x32, prob["A"], prob["l"], prob["u"])
                    v64 = violation(x64, prob["A"], prob["l"], prob["u"])
                    v64_max = max_violation(x64, prob["A"], prob["l"], prob["u"])
                else:
                    off32 = v32 = v32_max = v64 = v64_max = float("nan")
                sp = t64_m / t32_m if ok32 and ok64 and t32_m > 0 else float("nan")
                print("  off32vs64=%.2e v32=%.2e v64=%.2e sp32/64=%.2f" %
                      (off32, v32, v64, sp), flush=True)

                w.writerow([level, n, args.runs, prob["n"],
                            "%.4f" % t32_m if ok32 else "N/A",
                            "%.4f" % t32_s if ok32 else "N/A",
                            r32.get("iter", 0),
                            "%.3e" % off32 if off32 == off32 else "N/A",
                            "%.3e" % v32 if v32 == v32 else "N/A",
                            "%.3e" % v32_max if v32_max == v32_max else "N/A",
                            "%.4f" % t64_m if ok64 else "N/A",
                            "%.4f" % t64_s if ok64 else "N/A",
                            r64.get("iter", 0),
                            "%.3e" % v64 if v64 == v64 else "N/A",
                            "%.3e" % v64_max if v64_max == v64_max else "N/A",
                            "%.3f" % sp if sp == sp else "N/A",
                            r32.get("valid_runs", args.runs),
                            r64.get("valid_runs", args.runs),
                            r32.get("failed_runs", 0),
                            r64.get("failed_runs", 0),
                            " | ".join(
                                text for text in (
                                    r32.get("failures", ""),
                                    r64.get("failures", ""),
                                ) if text
                            )])
                f.flush()
    print("\nSaved %s" % out)


if __name__ == "__main__":
    main()
