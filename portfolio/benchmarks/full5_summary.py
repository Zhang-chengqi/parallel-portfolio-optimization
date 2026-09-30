#!/usr/bin/env python3
"""Build the final full-five-constraint comparison table."""

from __future__ import annotations

import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from portfolio.paths import output_path, results_dir


def load(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ref", default=None)
    parser.add_argument("--gpu", default=None)
    parser.add_argument("--baseline", default=None)
    parser.add_argument("--N", type=int, default=None)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    base = results_dir("portfolio")
    ref_path = args.ref or str(base / "full5_reference.csv")
    gpu_path = args.gpu or str(base / "full5_gpu_structured.csv")
    baseline_path = args.baseline or str(base / "full5_cuosqp_baseline.csv")
    out = args.out or str(output_path("full5_summary.csv"))

    ref = {
        (int(r.get("N", 1)), int(r["n"])): r
        for r in load(ref_path)
        if r.get("run_status", "completed") == "completed"
        and r.get("mosek_s", "N/A") not in ("", "N/A")
    }
    gpu_rows = []
    for row in load(gpu_path):
        requested = int(row.get("runs", 1))
        valid = int(float(row.get("valid_runs", requested)))
        run_status = row.get("run_status", row.get("status", "unknown"))
        if run_status != "completed" or valid < requested:
            continue
        gpu_rows.append(row)
    gpu = {
        (int(r.get("N", 1)), int(r["n"])): r
        for r in gpu_rows
    }
    if os.path.exists(baseline_path):
        original = {
            (int(r.get("N", 1)), int(r["n"])): r
            for r in load(baseline_path)
        }
    else:
        original = {}

    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "n", "N", "mosek_s", "mosek_s_std", "mosek_runs",
                "mosek_warmup", "mosek_obj",
                "original_cuosqp_status", "original_cuosqp_s",
                "original_cuosqp_gap",
                "structured_solver_status", "structured_valid_runs",
                "structured_gpu_s", "structured_gpu_std",
                "structured_gpu_runs", "structured_gpu_viol",
                "structured_gpu_gap",
                "structured_vs_mosek_time_ratio",
            ]
        )
        for key in sorted(gpu, key=lambda item: (item[1], item[0])):
            if key not in ref:
                continue
            if args.N is not None and key[0] != args.N:
                continue
            n, N = key[1], key[0]
            r = ref[key]
            g = gpu[key]
            o = original.get((N, n))
            mosek_s = float(r["mosek_s"])
            gpu_s = float(g["time_mean_s"])
            w.writerow(
                [
                    n,
                    N,
                    "%.6f" % mosek_s,
                    r.get("mosek_s_std", ""),
                    r.get("mosek_runs", 1),
                    r.get("mosek_warmup", 0),
                    r["mosek_obj"],
                    o.get("run_status", o.get("status", "not_run"))
                    if o else "not_run",
                    o["cu_s"] if o else "",
                    o["obj_gap"] if o else "",
                    g.get("solver_status", g.get("status", "unknown")),
                    g.get("valid_runs", g.get("runs", 1)),
                    "%.6f" % gpu_s,
                    g.get("time_std_s", ""),
                    g.get("runs", 1),
                    g["max_violation"],
                    g["obj_gap"],
                    "%.2f" % (gpu_s / mosek_s if mosek_s > 0 else 0.0),
                ]
            )
    print("Saved %s" % out)


if __name__ == "__main__":
    main()
