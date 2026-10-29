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


def row_is_complete(row):
    requested = int(row.get("runs", 1))
    valid = int(float(row.get("valid_runs", requested)))
    run_status = row.get("run_status", row.get("status", "unknown"))
    return run_status == "completed" and valid == requested


def summary_input_errors(ref_rows, gpu_rows, baseline_rows, periods=None):
    selected_ref = [
        row
        for row in ref_rows
        if periods is None or int(row.get("N", 1)) == periods
    ]
    if not selected_ref:
        return ["reference result contains no instance rows"], {}, {}, {}

    errors = []
    reference = {}
    for row in selected_ref:
        key = (int(row.get("N", 1)), int(row["n"]))
        if (
            row.get("run_status", "completed") != "completed"
            or row.get("mosek_s", "N/A") in ("", "N/A")
        ):
            errors.append(f"reference row is incomplete: N={key[0]},n={key[1]}")
            continue
        reference[key] = row

    gpu = {
        (int(row.get("N", 1)), int(row["n"])): row
        for row in gpu_rows
    }
    original = {
        (int(row.get("N", 1)), int(row["n"])): row
        for row in baseline_rows
    }
    for key in reference:
        gpu_row = gpu.get(key)
        if gpu_row is None:
            errors.append(f"missing GPU row: N={key[0]},n={key[1]}")
        elif not row_is_complete(gpu_row):
            errors.append(
                "GPU row is incomplete: "
                f"N={key[0]},n={key[1]},"
                f"status={gpu_row.get('run_status', 'unknown')}"
            )
        if key not in original:
            errors.append(f"missing original cuOSQP row: N={key[0]},n={key[1]}")
    return errors, reference, gpu, original


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--ref", default=None)
    parser.add_argument("--gpu", default=None)
    parser.add_argument("--baseline", default=None)
    parser.add_argument("--N", type=int, default=None)
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)

    base = results_dir("portfolio")
    ref_path = args.ref or str(base / "full5_reference.csv")
    gpu_path = args.gpu or str(base / "full5_gpu_structured.csv")
    baseline_path = args.baseline or str(base / "full5_cuosqp_baseline.csv")
    out = args.out or str(output_path("full5_summary.csv"))

    try:
        ref_rows = load(ref_path)
        gpu_rows = load(gpu_path)
        original_rows = load(baseline_path)
    except OSError as exc:
        print(f"summary input error: {exc}", file=sys.stderr)
        return 1
    errors, ref, gpu, original = summary_input_errors(
        ref_rows,
        gpu_rows,
        original_rows,
        periods=args.N,
    )
    if errors:
        for error in errors:
            print(f"summary error: {error}", file=sys.stderr)
        return 1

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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
