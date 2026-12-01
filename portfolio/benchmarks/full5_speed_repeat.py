#!/usr/bin/env python3
"""Paired timing for MOSEK and structured full-five cuosqp.

Each CSV row contains one paired measurement for a requested problem seed.
Seeds select asset subsets; at the full dataset width they reuse one instance.
The summary CSV reports mean, median, and a paired 95% confidence interval
for the ratio ``T_MOSEK / T_cuosqp``.  Both solvers are timed with the same
scope: for each row MOSEK constructs and solves its task, while cuosqp exports
the binary problem and invokes the solver process.
"""

from __future__ import annotations

import argparse
import csv
import numbers
import os
import statistics
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from portfolio.benchmarks.full5_gpu_structured import (
    export_problem,
    parse_solver_status,
    precision_dtype,
    solver_environment,
)
from portfolio.benchmarks.full5_reference import mosek_solve
from portfolio.binaries import find_cuosqp_binary
from portfolio.paths import output_path
from portfolio.solvers.full5_problem import (
    DEFAULT_FULL5_MONTHS,
    build_full5,
    max_violation,
    original_objective,
)


RAW_HEADER = [
    "n", "N", "run", "seed", "order",
    "MOSEK_s", "MOSEK_status", "MOSEK_obj", "MOSEK_gap",
    "MOSEK_viol_max", "MOSEK_viol",
    "cuOSQP_s", "cuOSQP_status", "cuOSQP_obj", "cuOSQP_gap",
    "cuOSQP_viol_max", "cuOSQP_viol",
    "outer", "primal_res", "dual_res", "feas_res", "dykstra_iters",
    "speedup", "error",
]

SUMMARY_HEADER = [
    "n", "N", "requested_runs", "MOSEK_valid_runs", "cuOSQP_valid_runs",
    "paired_runs", "MOSEK_s_mean", "MOSEK_s_median", "MOSEK_s_std",
    "cuOSQP_s_mean", "cuOSQP_s_median", "cuOSQP_s_std",
    "speedup_mean", "speedup_median",
    "speedup_ci95_low", "speedup_ci95_high",
    "accuracy_ok_runs", "accuracy_excluded_runs",
    "cuOSQP_gap_max", "cuOSQP_viol_max",
    "cuOSQP_failure_summary",
    "all_pairs_accuracy_ok", "feas_tol", "gap_tol",
]


def _finite(value: object) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if np.isfinite(result) else None


def _fmt(value: object, digits: int = 6) -> str:
    number = _finite(value)
    return "N/A" if number is None else f"{number:.{digits}f}"


def _raw_value(value: object) -> object:
    if value is None:
        return "N/A"
    if isinstance(value, numbers.Integral):
        return str(int(value))
    if isinstance(value, numbers.Real):
        return _fmt(value)
    return value


def _violation_sum(x: np.ndarray, A, lower, upper) -> float:
    Ax = A @ np.asarray(x, dtype=float)
    return float(
        np.sum(np.maximum(0.0, Ax - upper))
        + np.sum(np.maximum(0.0, lower - Ax))
    )


def _relative_gap(obj: float, reference: float) -> float | None:
    if not np.isfinite(obj) or not np.isfinite(reference):
        return None
    return abs(obj - reference) / (abs(reference) + 1e-10)


def run_mosek_once(prob, reference_obj: float) -> dict[str, object]:
    result = mosek_solve(prob)
    x = result.get("x")
    status = str(result.get("status", "unknown"))
    if x is None or not np.isfinite(x).all():
        return {
            "time_s": float(result.get("time_s", 0.0)),
            "status": status,
            "obj": None,
            "gap": None,
            "viol_max": None,
            "viol": None,
            "error": status,
        }

    obj = original_objective(prob, x)
    return {
        "time_s": float(result["time_s"]),
        "status": status,
        "obj": obj,
        "gap": _relative_gap(obj, reference_obj),
        "viol_max": max_violation(x, prob["A"], prob["l"], prob["u"]),
        "viol": _violation_sum(x, prob["A"], prob["l"], prob["u"]),
        "error": "",
    }


def run_cuosqp_once(
    exe: str,
    input_path: str,
    output_path: str,
    n_vars: int,
    timeout: float,
    reference_obj: float,
    prob,
    export_kwargs: dict[str, object],
    dtype=np.float32,
) -> dict[str, object]:
    t0 = time.perf_counter()
    solver_env = solver_environment()
    solution_path = Path(output_path)
    try:
        solution_path.unlink()
    except FileNotFoundError:
        pass
    except OSError as exc:
        return {
            "time_s": time.perf_counter() - t0,
            "status": "output_cleanup_error",
            "obj": None,
            "gap": None,
            "viol_max": None,
            "viol": None,
            "outer": None,
            "primal_res": None,
            "dual_res": None,
            "feas_res": None,
            "dykstra_iters": None,
            "error": "cleanup: " + str(exc),
        }
    try:
        export_problem(prob, input_path, **export_kwargs)
    except Exception as exc:
        return {
            "time_s": time.perf_counter() - t0,
            "status": "export_error",
            "obj": None,
            "gap": None,
            "viol_max": None,
            "viol": None,
            "outer": None,
            "primal_res": None,
            "dual_res": None,
            "feas_res": None,
            "dykstra_iters": None,
            "error": "export: " + str(exc),
        }
    try:
        proc = subprocess.run(
            [exe, input_path, output_path],
            capture_output=True,
            text=True,
            timeout=timeout,
            env=solver_env,
        )
    except subprocess.TimeoutExpired:
        return {
            "time_s": time.perf_counter() - t0,
            "status": "timeout",
            "obj": None,
            "gap": None,
            "viol_max": None,
            "viol": None,
            "outer": None,
            "primal_res": None,
            "dual_res": None,
            "feas_res": None,
            "dykstra_iters": None,
            "error": "timeout",
        }

    elapsed = time.perf_counter() - t0
    if solver_env.get("FULL5_TRACE_PROJECTION") and proc.stdout:
        print(proc.stdout.rstrip(), flush=True)
    status_fields = parse_solver_status(proc.stdout)
    status = status_fields.get("status", "unknown")
    error = ""
    if proc.returncode != 0:
        status = f"error_code_{proc.returncode}"
        error = (proc.stderr or proc.stdout or "no diagnostic output").strip()
        return {
            "time_s": elapsed,
            "status": status,
            "obj": None,
            "gap": None,
            "viol_max": None,
            "viol": None,
            "outer": _finite(status_fields.get("outer")),
            "primal_res": _finite(status_fields.get("primal")),
            "dual_res": _finite(status_fields.get("dual")),
            "feas_res": _finite(status_fields.get("feas")),
            "dykstra_iters": _finite(status_fields.get("dykstra")),
            "error": error[:240],
        }

    x = None
    if solution_path.exists():
        candidate = np.fromfile(solution_path, dtype=dtype).astype(float)
        if candidate.size == n_vars and np.isfinite(candidate).all():
            x = candidate

    if x is None:
        if not error:
            error = "missing_or_nonfinite_solution"
        return {
            "time_s": elapsed,
            "status": status,
            "obj": None,
            "gap": None,
            "viol_max": None,
            "viol": None,
            "outer": _finite(status_fields.get("outer")),
            "primal_res": _finite(status_fields.get("primal")),
            "dual_res": _finite(status_fields.get("dual")),
            "feas_res": _finite(status_fields.get("feas")),
            "dykstra_iters": _finite(status_fields.get("dykstra")),
            "error": error[:240],
        }

    obj = original_objective(prob, x)
    return {
        "time_s": elapsed,
        "status": status,
        "obj": obj,
        "gap": _relative_gap(obj, reference_obj),
        "viol_max": max_violation(x, prob["A"], prob["l"], prob["u"]),
        "viol": _violation_sum(x, prob["A"], prob["l"], prob["u"]),
        "outer": _finite(status_fields.get("outer")),
        "primal_res": _finite(status_fields.get("primal")),
        "dual_res": _finite(status_fields.get("dual")),
        "feas_res": _finite(status_fields.get("feas")),
        "dykstra_iters": _finite(status_fields.get("dykstra")),
        "error": error[:240],
    }


def summarize_rows(
    n: int,
    periods: int,
    rows: list[dict[str, object]],
    feas_tol: float,
    gap_tol: float,
    requested_runs: int | None = None,
) -> dict[str, object]:
    expected_runs = len(rows) if requested_runs is None else requested_runs
    mosek_valid = [
        row for row in rows
        if row["MOSEK_status"] == "optimal"
        and _finite(row["MOSEK_s"]) is not None
        and _finite(row["MOSEK_obj"]) is not None
    ]
    cu_valid = [
        row for row in rows
        if row["cuOSQP_status"] == "converged"
        and _finite(row["cuOSQP_s"]) is not None
        and _finite(row["cuOSQP_obj"]) is not None
    ]
    paired = [
        row for row in rows
        if row["MOSEK_status"] == "optimal"
        and row["cuOSQP_status"] == "converged"
        and _finite(row["MOSEK_s"]) is not None
        and _finite(row["cuOSQP_s"]) is not None
        and float(row["cuOSQP_s"]) > 0.0
    ]

    accuracy_ok = [
        row for row in paired
        if _finite(row["cuOSQP_gap"]) is not None
        and _finite(row["cuOSQP_viol_max"]) is not None
        and float(row["cuOSQP_gap"]) <= gap_tol
        and float(row["cuOSQP_viol_max"]) <= feas_tol
    ]
    # Time summaries and their confidence intervals use the same paired,
    # accuracy-qualified sample set.
    mosek_times = [float(row["MOSEK_s"]) for row in accuracy_ok]
    cu_times = [float(row["cuOSQP_s"]) for row in accuracy_ok]
    speedups = [
        float(row["MOSEK_s"]) / float(row["cuOSQP_s"])
        for row in accuracy_ok
    ]

    failure_counts: Counter[str] = Counter()
    for row in rows:
        if row["MOSEK_status"] != "optimal":
            failure_counts[f"MOSEK:{row['MOSEK_status']}"] += 1
        if row["cuOSQP_status"] != "converged":
            failure_counts[f"cuOSQP:{row['cuOSQP_status']}"] += 1
        elif not (
            _finite(row["cuOSQP_gap"]) is not None
            and _finite(row["cuOSQP_viol_max"]) is not None
            and float(row["cuOSQP_gap"]) <= gap_tol
            and float(row["cuOSQP_viol_max"]) <= feas_tol
        ):
            failure_counts["cuOSQP:accuracy"] += 1
    failure_summary = "; ".join(
        f"{name}:{count}" for name, count in sorted(failure_counts.items())
    )

    def mean(values: list[float]) -> float | None:
        return statistics.fmean(values) if values else None

    def median(values: list[float]) -> float | None:
        return statistics.median(values) if values else None

    def std(values: list[float]) -> float | None:
        return statistics.pstdev(values) if len(values) > 1 else (
            0.0 if values else None
        )

    ci_low = ci_high = None
    if len(speedups) > 1:
        center = statistics.fmean(speedups)
        stderr = statistics.stdev(speedups) / np.sqrt(len(speedups))
        try:
            from scipy.stats import t as student_t

            critical = float(student_t.ppf(0.975, len(speedups) - 1))
        except ImportError:
            critical = 1.96
        ci_low = center - critical * stderr
        ci_high = center + critical * stderr

    return {
        "n": n,
        "N": periods,
        "requested_runs": expected_runs,
        "MOSEK_valid_runs": len(mosek_valid),
        "cuOSQP_valid_runs": len(cu_valid),
        "paired_runs": len(paired),
        "MOSEK_s_mean": mean(mosek_times),
        "MOSEK_s_median": median(mosek_times),
        "MOSEK_s_std": std(mosek_times),
        "cuOSQP_s_mean": mean(cu_times),
        "cuOSQP_s_median": median(cu_times),
        "cuOSQP_s_std": std(cu_times),
        "speedup_mean": mean(speedups),
        "speedup_median": median(speedups),
        "speedup_ci95_low": ci_low,
        "speedup_ci95_high": ci_high,
        "accuracy_ok_runs": len(accuracy_ok),
        "accuracy_excluded_runs": len(paired) - len(accuracy_ok),
        "all_pairs_accuracy_ok": (
            expected_runs > 0
            and len(paired) == expected_runs
            and len(accuracy_ok) == expected_runs
        ),
        "cuOSQP_gap_max": max(
            (
                value for row in cu_valid
                if (value := _finite(row["cuOSQP_gap"])) is not None
            ),
            default=None,
        ),
        "cuOSQP_viol_max": max(
            (
                value for row in cu_valid
                if (value := _finite(row["cuOSQP_viol_max"])) is not None
            ),
            default=None,
        ),
        "cuOSQP_failure_summary": failure_summary,
        "feas_tol": feas_tol,
        "gap_tol": gap_tol,
    }


def write_summaries(path: Path, summaries: list[dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_HEADER)
        writer.writeheader()
        for summary in summaries:
            writer.writerow({
                key: _raw_value(summary[key]) for key in SUMMARY_HEADER
            })


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ns", default="100,200,300,400,500")
    parser.add_argument(
        "--seeds",
        default="42,43,44,45,46,47,48,49,50,51",
        help="comma-separated seeds (not necessarily distinct numeric instances)",
    )
    parser.add_argument("--periods", type=int, default=1)
    parser.add_argument(
        "--downside-budget",
        type=float,
        default=None,
        help="Override the default per-asset downside budget (default: 0.10).",
    )
    parser.add_argument("--global-budget-low", type=float, default=None)
    parser.add_argument("--global-budget-high", type=float, default=None)
    parser.add_argument("--a5pair", type=float, default=0.05)
    parser.add_argument(
        "--precision",
        choices=("single", "double"),
        default="single",
    )
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=1800.0)
    parser.add_argument("--feas-tol", type=float, default=1e-5)
    parser.add_argument("--gap-tol", type=float, default=1e-4)
    parser.add_argument("--tau", type=float, default=0.2)
    parser.add_argument("--max-outer", type=int, default=8)
    parser.add_argument("--dykstra-iter", type=int, default=2000)
    parser.add_argument("--eps-abs", type=float, default=1e-5)
    parser.add_argument("--eps-rel", type=float, default=1e-4)
    parser.add_argument("--min-outer", type=int, default=2)
    parser.add_argument("--check-interval", type=int, default=1)
    parser.add_argument("--inner-check-interval", type=int, default=10)
    parser.add_argument("--out", default=None)
    parser.add_argument("--summary-out", default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--allow-incomplete",
        action="store_true",
        help="write diagnostic CSVs but return success when some runs fail",
    )
    args = parser.parse_args()
    if (args.global_budget_low is None) != (
        args.global_budget_high is None
    ):
        parser.error(
            "set both --global-budget-low and --global-budget-high"
        )

    scales = [int(value) for value in args.ns.split(",") if value]
    seeds = [int(value) for value in args.seeds.split(",") if value]
    if not scales:
        raise ValueError("--ns must contain at least one scale")
    if not seeds:
        raise ValueError("--seeds must contain at least one seed")
    if args.runs < 1:
        raise ValueError("--runs must be positive")
    if args.runs != len(seeds):
        raise ValueError("--runs must equal the number of distinct --seeds")
    if args.warmup < 0:
        raise ValueError("--warmup must be nonnegative")

    out = Path(args.out) if args.out else output_path("full5_speed_repeat.csv")
    summary_out = (
        Path(args.summary_out)
        if args.summary_out
        else out.with_name(out.stem + "_summary.csv")
    )
    if not args.overwrite and (out.exists() or summary_out.exists()):
        raise FileExistsError(
            f"output exists; pass --overwrite to replace: {out}, {summary_out}"
        )
    out.parent.mkdir(parents=True, exist_ok=True)
    summary_out.parent.mkdir(parents=True, exist_ok=True)

    dtype = precision_dtype(args.precision)
    variant = "double" if args.precision == "double" else "gpu"
    exe = str(find_cuosqp_binary("full5_gpu_solver", variant=variant))
    summaries: list[dict[str, object]] = []
    incomplete = False
    export_kwargs = {
        "tau": args.tau,
        "max_outer": args.max_outer,
        "dykstra_iter": args.dykstra_iter,
        "eps_abs": args.eps_abs,
        "eps_rel": args.eps_rel,
        "feas_tol": args.feas_tol,
        "min_outer": args.min_outer,
        "check_interval": args.check_interval,
        "inner_check_interval": args.inner_check_interval,
        "dtype": dtype,
    }

    with out.open("w", newline="", encoding="utf-8") as raw_handle:
        writer = csv.DictWriter(raw_handle, fieldnames=RAW_HEADER)
        writer.writeheader()

        for n in scales:
            print("\n" + "=" * 60)
            print(
                f"paired full5 n={n} N={args.periods} "
                f"seeds={len(seeds)}",
                flush=True,
            )

            with tempfile.TemporaryDirectory(prefix="full5_repeat_") as tmp:
                input_path = os.path.join(tmp, "problem.bin")
                solution_path = os.path.join(tmp, "solution.bin")
                rows: list[dict[str, object]] = []
                for run_index, seed in enumerate(seeds, start=1):
                    prob = build_full5(
                        n,
                        N=args.periods,
                        months=DEFAULT_FULL5_MONTHS,
                        seed=seed,
                        downside_budget=args.downside_budget,
                        a5pair=args.a5pair,
                        global_budget=(
                            None
                            if args.global_budget_low is None
                            else (
                                args.global_budget_low,
                                args.global_budget_high,
                            )
                        ),
                    )
                    reference = mosek_solve(prob)
                    if reference.get("x") is None:
                        raise RuntimeError(
                            f"MOSEK reference failed for n={n}, seed={seed}: "
                            f"{reference.get('status')}"
                        )
                    reference_obj = original_objective(prob, reference["x"])

                    if run_index == 1:
                        halfspaces = export_problem(
                            prob, input_path, **export_kwargs
                        )
                        print(
                            f"  vars={prob['n']} cons={prob['m']} "
                            f"halfspaces={halfspaces}",
                            flush=True,
                        )
                        for _ in range(args.warmup):
                            mosek_solve(prob)
                            warm = run_cuosqp_once(
                                exe,
                                input_path,
                                solution_path,
                                int(prob["n"]),
                                args.timeout,
                                reference_obj,
                                prob,
                                export_kwargs,
                                dtype,
                            )
                            if warm["status"] != "converged":
                                print(
                                    "  [warn] cuosqp warmup "
                                    f"status={warm['status']} "
                                    f"error={warm['error']}",
                                    flush=True,
                                )

                    if run_index % 2:
                        order = "MOSEK->cuOSQP"
                        mosek_result = run_mosek_once(prob, reference_obj)
                        cuosqp_result = run_cuosqp_once(
                            exe,
                            input_path,
                            solution_path,
                            int(prob["n"]),
                            args.timeout,
                            reference_obj,
                            prob,
                            export_kwargs,
                            dtype,
                        )
                    else:
                        order = "cuOSQP->MOSEK"
                        cuosqp_result = run_cuosqp_once(
                            exe,
                            input_path,
                            solution_path,
                            int(prob["n"]),
                            args.timeout,
                            reference_obj,
                            prob,
                            export_kwargs,
                            dtype,
                        )
                        mosek_result = run_mosek_once(prob, reference_obj)

                    mosek_time = _finite(mosek_result["time_s"])
                    cuosqp_time = _finite(cuosqp_result["time_s"])
                    speedup = (
                        mosek_time / cuosqp_time
                        if mosek_result["status"] == "optimal"
                        and cuosqp_result["status"] == "converged"
                        and mosek_time is not None
                        and cuosqp_time is not None
                        and cuosqp_time > 0
                        else None
                    )
                    error = " | ".join(
                        value for value in (
                            str(mosek_result["error"]),
                            str(cuosqp_result["error"]),
                        ) if value
                    )
                    row = {
                        "n": n,
                        "N": args.periods,
                        "run": run_index,
                        "seed": seed,
                        "order": order,
                        "MOSEK_s": mosek_result["time_s"],
                        "MOSEK_status": mosek_result["status"],
                        "MOSEK_obj": mosek_result["obj"],
                        "MOSEK_gap": mosek_result["gap"],
                        "MOSEK_viol_max": mosek_result["viol_max"],
                        "MOSEK_viol": mosek_result["viol"],
                        "cuOSQP_s": cuosqp_result["time_s"],
                        "cuOSQP_status": cuosqp_result["status"],
                        "cuOSQP_obj": cuosqp_result["obj"],
                        "cuOSQP_gap": cuosqp_result["gap"],
                        "cuOSQP_viol_max": cuosqp_result["viol_max"],
                        "cuOSQP_viol": cuosqp_result["viol"],
                        "outer": cuosqp_result["outer"],
                        "primal_res": cuosqp_result["primal_res"],
                        "dual_res": cuosqp_result["dual_res"],
                        "feas_res": cuosqp_result["feas_res"],
                        "dykstra_iters": cuosqp_result["dykstra_iters"],
                        "speedup": speedup,
                        "error": error,
                    }
                    rows.append(row)
                    writer.writerow({
                        key: _raw_value(row[key]) for key in RAW_HEADER
                    })
                    raw_handle.flush()
                    print(
                        f"  run {run_index}/{len(seeds)} seed={seed}: "
                        f"MOSEK={_fmt(mosek_time, 3)}s "
                        f"cuOSQP={_fmt(cuosqp_time, 3)}s "
                        f"status={cuosqp_result['status']} "
                        f"speedup={_fmt(speedup, 3)} "
                        f"gap={_fmt(cuosqp_result['gap'], 3)} "
                        f"viol_max={_fmt(cuosqp_result['viol_max'], 3)}",
                        flush=True,
                    )

            summary = summarize_rows(
                n,
                args.periods,
                rows,
                args.feas_tol,
                args.gap_tol,
            )
            summaries.append(summary)
            if not bool(summary["all_pairs_accuracy_ok"]):
                incomplete = True
            write_summaries(summary_out, summaries)
            print(
                f"  summary: paired={summary['paired_runs']}/{args.runs} "
                f"all_pairs_accuracy_ok={summary['all_pairs_accuracy_ok']} "
                f"speedup_mean={_fmt(summary['speedup_mean'], 3)} "
                f"CI95=[{_fmt(summary['speedup_ci95_low'], 3)}, "
                f"{_fmt(summary['speedup_ci95_high'], 3)}] "
                f"accuracy_ok={summary['accuracy_ok_runs']}/{args.runs} "
                f"failures={summary['cuOSQP_failure_summary'] or 'none'}",
                flush=True,
            )

    print(f"\nRaw results saved to {out}")
    print(f"Summary saved to {summary_out}")
    if incomplete and not args.allow_incomplete:
        print(
            "ERROR: at least one full5 scale is not complete and "
            "accuracy-comparable; inspect the status/failure columns."
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
