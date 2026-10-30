#!/usr/bin/env python3
"""Build the final full-five-constraint comparison table."""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
from pathlib import Path

from scipy.stats import t

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from portfolio.paths import output_path, results_dir
from portfolio.provenance import collect_build_provenance


COMPARISON_HEADER = [
    "instance_id",
    "n",
    "N",
    "months",
    "seed",
    "method",
    "status",
    "requested_runs",
    "valid_runs",
    "wall_s",
    "ci95_low",
    "ci95_high",
    "obj",
    "obj_gap",
    "max_violation",
    "decomp_s_res",
    "decomp_q_res",
    "cuda_arch",
    "build_sha256",
    "run_id",
]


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
        reference_months = reference[key].get("months")
        if reference_months in (None, ""):
            errors.append(f"missing months: N={key[0]},n={key[1]}")
            continue
        for label, row in (
            ("GPU", gpu_row),
            ("original cuOSQP", original.get(key)),
        ):
            if row is not None and str(row.get("months", "")) != str(
                reference_months
            ):
                errors.append(
                    "months mismatch: "
                    f"N={key[0]},n={key[1]},{label}="
                    f"{row.get('months', '')},reference={reference_months}"
                )
    return errors, reference, gpu, original


def _float_text(value, digits=10):
    if value in (None, "", "N/A"):
        return ""
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return ""
    if not math.isfinite(parsed):
        return ""
    return f"{parsed:.{digits}e}"


def _time_ci95(mean, std, runs):
    if mean in (None, "", "N/A") or std in (None, "", "N/A"):
        return "", ""
    mean = float(mean)
    std = float(std)
    runs = int(runs)
    if runs < 2 or not math.isfinite(mean) or not math.isfinite(std):
        return "", ""
    half = float(t.ppf(0.975, runs - 1)) * std / math.sqrt(runs)
    return f"{mean - half:.6f}", f"{mean + half:.6f}"


def build_comparison_rows(
    reference,
    gpu,
    original,
    *,
    run_id,
    seed,
    cuda_arch,
    binary_hashes,
):
    """Merge the three raw result tables into canonical long-form rows."""
    rows = []
    for key in sorted(reference, key=lambda item: (item[1], item[0])):
        N, n = key
        r = reference[key]
        g = gpu[key]
        o = original.get(key)
        instance_id = f"full5_n{n}_N{N}_s{seed}"

        mosek_runs = int(r.get("mosek_runs", 1))
        ci_low, ci_high = _time_ci95(
            r.get("mosek_s"),
            r.get("mosek_s_std"),
            mosek_runs,
        )
        rows.append(
            {
                "instance_id": instance_id,
                "n": n,
                "N": N,
                "months": str(r.get("months", "")),
                "seed": seed,
                "method": "mosek",
                "status": r.get("run_status", "completed"),
                "requested_runs": mosek_runs,
                "valid_runs": mosek_runs,
                "wall_s": f"{float(r['mosek_s']):.6f}",
                "ci95_low": ci_low,
                "ci95_high": ci_high,
                "obj": _float_text(
                    r.get("original_obj", r.get("mosek_obj"))
                ),
                "obj_gap": "0.0000000000e+00",
                "max_violation": _float_text(r.get("max_violation")),
                "decomp_s_res": _float_text(r.get("s_decomp_res")),
                "decomp_q_res": _float_text(r.get("q_decomp_res")),
                "cuda_arch": cuda_arch,
                "build_sha256": binary_hashes.get("mosek", ""),
                "run_id": run_id,
            }
        )

        original_wall = "" if o is None else _float_text(o.get("cu_s"), 6)
        original_ci_low, original_ci_high = _time_ci95(
            None if o is None else o.get("cu_s"),
            None,
            1,
        )
        rows.append(
            {
                "instance_id": instance_id,
                "n": n,
                "N": N,
                "months": str(r.get("months", "")),
                "seed": seed,
                "method": "original_cuosqp",
                "status": (
                    "not_run"
                    if o is None
                    else o.get("run_status", o.get("status", "unknown"))
                ),
                "requested_runs": 1,
                "valid_runs": (
                    int(o.get("run_status") == "completed")
                    if o is not None
                    else 0
                ),
                "wall_s": original_wall,
                "ci95_low": original_ci_low,
                "ci95_high": original_ci_high,
                "obj": "" if o is None else _float_text(o.get("cu_obj")),
                "obj_gap": "" if o is None else _float_text(o.get("obj_gap")),
                "max_violation": (
                    "" if o is None else _float_text(o.get("max_violation"))
                ),
                "decomp_s_res": "",
                "decomp_q_res": "",
                "cuda_arch": cuda_arch,
                "build_sha256": binary_hashes.get("original_cuosqp", ""),
                "run_id": run_id,
            }
        )

        gpu_runs = int(g.get("runs", 1))
        gpu_valid = int(float(g.get("valid_runs", gpu_runs)))
        gpu_ci_low, gpu_ci_high = _time_ci95(
            g.get("time_mean_s"),
            g.get("time_std_s"),
            gpu_runs,
        )
        rows.append(
            {
                "instance_id": instance_id,
                "n": n,
                "N": N,
                "months": str(r.get("months", "")),
                "seed": seed,
                "method": "structured_cuosqp",
                "status": g.get(
                    "solver_status",
                    g.get("status", "unknown"),
                ),
                "requested_runs": gpu_runs,
                "valid_runs": gpu_valid,
                "wall_s": f"{float(g['time_mean_s']):.6f}",
                "ci95_low": gpu_ci_low,
                "ci95_high": gpu_ci_high,
                "obj": _float_text(g.get("obj")),
                "obj_gap": _float_text(g.get("obj_gap")),
                "max_violation": _float_text(g.get("max_violation")),
                "decomp_s_res": "",
                "decomp_q_res": "",
                "cuda_arch": cuda_arch,
                "build_sha256": binary_hashes.get(
                    "structured_cuosqp",
                    "",
                ),
                "run_id": run_id,
            }
        )
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--ref", default=None)
    parser.add_argument("--gpu", default=None)
    parser.add_argument("--baseline", default=None)
    parser.add_argument("--N", type=int, default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--comparison-out", default=None)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    base = results_dir("portfolio")
    ref_path = args.ref or str(base / "full5_reference.csv")
    gpu_path = args.gpu or str(base / "full5_gpu_structured.csv")
    baseline_path = args.baseline or str(base / "full5_cuosqp_baseline.csv")
    out = args.out or str(output_path("full5_summary.csv"))
    comparison_out = (
        args.comparison_out
        or str(Path(out).with_name("full5_comparison.csv"))
    )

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
                "n", "N", "months", "mosek_s", "mosek_s_std", "mosek_runs",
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
                    r.get("months", ""),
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

    provenance = collect_build_provenance()
    metadata = provenance.get("metadata") or {}
    binaries = provenance.get("binaries") or {}
    run_id = args.run_id or os.environ.get("DYAN_RUN_ID", "")
    comparison_rows = build_comparison_rows(
        ref,
        gpu,
        original,
        run_id=run_id,
        seed=args.seed,
        cuda_arch=str(metadata.get("cuda_arch") or ""),
        binary_hashes={
            "mosek": "",
            "original_cuosqp": (
                (binaries.get("solver_cli_double") or {}).get("sha256", "")
            ),
            "structured_cuosqp": (
                (binaries.get("full5_gpu_solver_double") or {}).get(
                    "sha256", ""
                )
            ),
        },
    )
    with open(
        comparison_out,
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=COMPARISON_HEADER)
        writer.writeheader()
        writer.writerows(comparison_rows)
    print("Saved %s" % comparison_out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
