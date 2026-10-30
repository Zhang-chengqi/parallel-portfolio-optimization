#!/usr/bin/env python3
"""Exact constraint generation for the full5 downside rows.

Round 0 solves the relaxed problem without downside constraints.  The
orchestrator then checks every original downside row, adds violated rows to
the active set, and re-solves.  The process stops when no original downside
row is violated or after ``--max-rounds``.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from portfolio.benchmarks.full5_gpu_structured import (  # noqa: E402
    export_problem,
    parse_solver_status,
    precision_dtype,
    solver_environment,
)
from portfolio.benchmarks.full5_reference import mosek_solve  # noqa: E402
from portfolio.binaries import find_cuosqp_binary  # noqa: E402
from portfolio.methods.row_selection import (  # noqa: E402
    classify_downside_slack,
    diagnose_downside_rows,
)
from portfolio.methods.active_set import ActiveSetState  # noqa: E402
from portfolio.methods.row_groups import (  # noqa: E402
    full5_row_groups_dict,
)
from portfolio.methods.profiling import (  # noqa: E402
    parse_profile_metrics,
    persistent_consistency_errors,
    screen_consistency_errors,
)
from portfolio.methods.row_kernel_plan import build_row_kernel_plan  # noqa: E402
from portfolio.methods.row_plan_binary import (  # noqa: E402
    write_row_plan_binary,
)
from portfolio.methods.problem_binary import (  # noqa: E402
    g_slacks,
    read_problem_binary,
)
from portfolio.solvers.full5_problem import (  # noqa: E402
    DEFAULT_FULL5_MONTHS,
    build_full5,
    downside_slacks_in_row_order,
    max_violation,
    original_objective,
)


ROUND_HEADER = [
    "n_assets",
    "n_periods",
    "round",
    "included_downside",
    "new_rows",
    "stop_reason",
    "nh_used",
    "solver_status",
    "export_wall_s",
    "solver_process_wall_s",
    "obj",
    "max_violation",
    "min_slack",
    "active_1e-5",
    "near_active_1e-5",
    "inactive_1e-5",
    "violated_1e-5",
]


def accuracy_gate_ok(
    *,
    obj_gap: float,
    max_violation: float,
    violated_1e5: int,
    gap_tol: float,
    feas_tol: float,
) -> bool:
    """Return whether a generated solution satisfies the formal gates."""
    return bool(
        np.isfinite(obj_gap)
        and np.isfinite(max_violation)
        and float(obj_gap) <= float(gap_tol)
        and float(max_violation) <= float(feas_tol)
        and int(violated_1e5) == 0
    )


def finalize_generation_success(
    final: dict[str, object],
    success: bool,
) -> bool:
    """Persist the post-gate success flag back into the summary payload.

    The solver loop sets ``success`` before the feasibility and accuracy gates
    run. Any later gate failure only mutates the local variable, so the value
    must be written back before the summary is appended and the process exit
    code is derived from it.
    """
    final["success"] = bool(success)
    return bool(success)


def final_stop_reason(round_rows: list[dict[str, object]], state) -> str:
    """Return the actual terminal reason, including non-active-set failures."""
    for row in reversed(round_rows):
        reason = row.get("stop_reason")
        if reason and reason != "continue":
            return str(reason)
    if state.stopped and state.history:
        return str(state.history[-1].stop_reason or "max_rounds")
    return "max_rounds"


def should_fallback_full(step, *, round_index: int, max_rounds: int) -> bool:
    """Use all downside rows once when an active set stops admitting new rows."""
    return bool(
        step.stop_reason == "no_new_rows"
        and round_index + 1 < max_rounds
    )


def _parse_ns(value: str) -> list[int]:
    values = [int(item) for item in value.split(",") if item.strip()]
    if not values:
        raise argparse.ArgumentTypeError("expected a non-empty comma list")
    if len(values) != len(set(values)):
        raise argparse.ArgumentTypeError("values must be unique")
    return values


def _write_round_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=ROUND_HEADER,
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(rows)


def _solver_status(proc: subprocess.CompletedProcess[str]) -> dict[str, str]:
    return parse_solver_status(proc.stdout)


def _solver_command(
    exe: str,
    in_path: Path,
    out_path: Path,
    row_plan_path: Path | None,
) -> list[str]:
    command = [exe, str(in_path), str(out_path)]
    if row_plan_path is not None:
        command.append(str(row_plan_path))
    return command


def _generation_rows(metadata: dict) -> tuple[set[int], list[int]]:
    """Return non-downside G rows and the downside G-row mapping."""
    groups = metadata.get("groups") or {}
    base_rows: set[int] = set()
    for name in (
        "constraints_2",
        "constraints_3",
        "path_l1",
        "pair_l1",
        "global_budget",
    ):
        group = groups.get(name)
        if group:
            base_rows.update(
                int(row) for row in group["g_rows_original"]
            )
    downside = groups.get("downside") or {}
    downside_rows = [
        int(row) for row in downside.get("g_rows_original", [])
    ]
    return base_rows, downside_rows


def _profile_group_attribution(
    profile: dict[str, float | int],
    row_plan: dict[str, object],
) -> dict[str, object]:
    """Map positional CUDA buckets to row-plan metadata without relabeling."""
    row_groups: dict[int, str] = {}
    for segment in row_plan.get("segments", []):
        group = str(segment["group"])
        for row in segment["rows_exported"]:
            row_groups[int(row)] = group

    buckets: list[dict[str, object]] = []
    if "persistent_s" in profile:
        rows = sorted(row_groups)
        buckets.append({
            "profile_key": "persistent_s",
            "rows_exported": rows,
            "groups": sorted({row_groups[row] for row in rows}),
            "time_s": float(profile.get("persistent_s", 0.0)),
        })
        return {
            "method": "exported_row_plan_metadata_v2",
            "buckets": buckets,
        }

    if 0 in row_groups:
        buckets.append({
            "profile_key": "path_l1_s",
            "rows_exported": [0],
            "groups": [row_groups[0]],
            "time_s": float(profile.get("path_l1_s", 0.0)),
        })
    if 1 in row_groups:
        buckets.append({
            "profile_key": "pair_l1_s",
            "rows_exported": [1],
            "groups": [row_groups[1]],
            "time_s": float(profile.get("pair_l1_s", 0.0)),
        })
    tail_rows = sorted(row for row in row_groups if row >= 2)
    if tail_rows:
        tail_time = profile.get(
            "tail_halfspace_s",
            profile.get("downside_s", 0.0),
        )
        buckets.append({
            "profile_key": "tail_halfspace_s",
            "rows_exported": tail_rows,
            "groups": sorted({row_groups[row] for row in tail_rows}),
            "time_s": float(tail_time),
        })
    return {
        "method": "exported_row_plan_metadata_v2",
        "buckets": buckets,
    }


def _run_round(
    prob,
    active_downside: set[int],
    base_g_rows: set[int],
    downside_g_rows: list[int],
    args: argparse.Namespace,
    dtype,
    exe: str,
    work_dir: Path,
    round_index: int,
) -> tuple[dict[str, object], np.ndarray | None]:
    export_started = time.perf_counter()
    active_g_rows = set(base_g_rows)
    active_g_rows.update(
        downside_g_rows[i] for i in active_downside
    )
    in_path = work_dir / f"round_{round_index:02d}.bin"
    out_path = work_dir / f"round_{round_index:02d}.sol"
    metadata_path = work_dir / f"round_{round_index:02d}.meta.json"
    nh_used = export_problem(
        prob,
        in_path,
        tau=args.tau,
        max_outer=args.max_outer,
        dykstra_iter=args.dykstra_iter,
        eps_abs=args.eps_abs,
        eps_rel=args.eps_rel,
        feas_tol=args.feas_tol,
        min_outer=args.min_outer,
        check_interval=args.check_interval,
        inner_check_interval=args.inner_check_interval,
        dtype=dtype,
        active_g_rows=active_g_rows,
        metadata_out=metadata_path,
    )
    export_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    row_kernel_plan = build_row_kernel_plan(
        export_metadata,
        max_rows_per_batch=args.row_batch_size,
    )
    published_row_plan_path = None
    solver_row_plan_path = (
        work_dir / f"round_{round_index:02d}.solver.rpbin"
    )
    if args.row_plan_dir is not None:
        args.row_plan_dir.mkdir(parents=True, exist_ok=True)
        published_row_plan_path = (
            args.row_plan_dir / f"round_{round_index:02d}.rpbin"
        )
        write_row_plan_binary(row_kernel_plan, published_row_plan_path)
    write_row_plan_binary(row_kernel_plan, solver_row_plan_path)
    export_wall_s = time.perf_counter() - export_started

    started = time.perf_counter()
    try:
        proc = subprocess.run(
            _solver_command(exe, in_path, out_path, solver_row_plan_path),
            capture_output=True,
            text=True,
            timeout=args.timeout,
            env=solver_environment(
                persistent=args.persistent,
                profile=args.profile,
                active_diag=args.active_diag,
                graph=args.graph,
                # Screening must be enabled for the CUDA [screen] record to
                # exist.  Without it screen_consistency_errors() has nothing
                # to compare against and the host/CUDA row check silently
                # passes, so the audit field would be meaningless.
                screen=True,
                screen_tol=args.active_tol,
            ),
        )
    except subprocess.TimeoutExpired:
        return {
            "n_periods": int(prob["N"]),
            "round": round_index,
            "included_downside": len(active_downside),
            "new_rows": 0,
            "nh_used": nh_used,
            "solver_status": "timeout",
            "export_wall_s": export_wall_s,
            "solver_process_wall_s": time.perf_counter() - started,
            "obj": "nan",
            "max_violation": "nan",
            "min_slack": "nan",
            "violated_1e-5": "",
        }, None

    elapsed = time.perf_counter() - started
    status_fields = _solver_status(proc)
    solver_status = status_fields.get("status", "unknown")
    if proc.returncode != 0 or solver_status != "converged":
        solver_error = (proc.stderr or proc.stdout or "").strip()
        if solver_error:
            print(solver_error, file=sys.stderr, flush=True)
        return {
            "n_periods": int(prob["N"]),
            "round": round_index,
            "included_downside": len(active_downside),
            "new_rows": 0,
            "nh_used": nh_used,
            "solver_status": solver_status or f"error_code_{proc.returncode}",
            "export_wall_s": export_wall_s,
            "solver_process_wall_s": elapsed,
            "obj": "nan",
            "max_violation": "nan",
            "min_slack": "nan",
            "violated_1e-5": "",
            "solver_error": solver_error,
        }, None

    z = np.fromfile(out_path, dtype=dtype).astype(float)
    diagnostics = diagnose_downside_rows(prob, z, args.active_tol)
    slack = diagnostics.slack
    violated = diagnostics.violated
    profile_metrics = parse_profile_metrics(proc.stdout)
    binary_payload = read_problem_binary(in_path, dtype=dtype)
    exported_diagnostics = classify_downside_slack(
        g_slacks(binary_payload, z),
        args.active_tol,
    )
    screen_errors = screen_consistency_errors(
        profile_metrics,
        rows=exported_diagnostics.slack.size,
        violated=exported_diagnostics.violated.size,
        active=exported_diagnostics.active.size,
        near_active=exported_diagnostics.near_active.size,
        inactive=exported_diagnostics.inactive.size,
    )
    backend_errors = (
        persistent_consistency_errors(profile_metrics)
        if args.persistent
        else []
    )
    consistency_errors = screen_errors + backend_errors
    row = {
        "n_periods": int(prob["N"]),
        "round": round_index,
        "included_downside": len(active_downside),
        "new_rows": 0,
        "nh_used": nh_used,
        "solver_status": solver_status,
        "export_wall_s": export_wall_s,
        "solver_process_wall_s": elapsed,
        "obj": original_objective(prob, z),
        "max_violation": max_violation(
            z, prob["A"], prob["l"], prob["u"]
        ),
        "min_slack": float(np.min(slack)),
        "active_1e-5": int(diagnostics.active.size),
        "near_active_1e-5": int(diagnostics.near_active.size),
        "inactive_1e-5": int(diagnostics.inactive.size),
        "violated_1e-5": int(violated.size),
        "export_metadata": export_metadata,
        "row_kernel_plan": row_kernel_plan,
        "row_plan_binary": (
            None
            if published_row_plan_path is None
            else str(published_row_plan_path)
        ),
        "profile": profile_metrics,
        "profile_group_attribution": _profile_group_attribution(
            profile_metrics, row_kernel_plan
        ),
        "screen_consistency": {
            # "checked" must reflect whether a CUDA [screen] record was
            # actually parsed.  Deriving it from --persistent reported a
            # successful host/CUDA comparison for runs that never produced
            # screen data, which is exactly the audit gap this guards.
            "checked": "screen_rows" in profile_metrics,
            "ok": not consistency_errors,
            "errors": consistency_errors,
            "persistent_checked": bool(args.persistent),
        },
    }
    return row, z


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ns", type=_parse_ns, default=_parse_ns("1000"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--periods", type=int, default=1)
    parser.add_argument(
        "--precision",
        choices=("single", "double"),
        default="double",
    )
    parser.add_argument("--tau", type=float, default=0.2)
    parser.add_argument("--max-outer", type=int, default=12)
    parser.add_argument("--dykstra-iter", type=int, default=20000)
    parser.add_argument("--eps-abs", type=float, default=1e-7)
    parser.add_argument("--eps-rel", type=float, default=1e-6)
    parser.add_argument("--feas-tol", type=float, default=1e-7)
    parser.add_argument(
        "--gate-feas-tol",
        type=float,
        default=None,
        help=(
            "max_violation acceptance tolerance used by the host-side "
            "accuracy gate; defaults to --feas-tol"
        ),
    )
    parser.add_argument("--gap-tol", type=float, default=1e-4)
    parser.add_argument("--min-outer", type=int, default=2)
    parser.add_argument("--check-interval", type=int, default=1)
    parser.add_argument("--inner-check-interval", type=int, default=10)
    parser.add_argument("--global-budget-low", type=float, default=None)
    parser.add_argument("--global-budget-high", type=float, default=None)
    parser.add_argument("--downside-budget", type=float, default=None)
    parser.add_argument("--a5pair", type=float, default=0.05)
    parser.add_argument(
        "--alpha-spread",
        type=float,
        default=0.0,
        help=(
            "deterministic per-asset alpha spread for a heterogeneous "
            "constraint-generation stress test"
        ),
    )
    parser.add_argument("--max-rounds", type=int, default=8)
    parser.add_argument("--active-tol", type=float, default=1e-5)
    parser.add_argument(
        "--min-included-downside",
        type=int,
        default=0,
        help=(
            "Fail the run unless the final active set contains at least this "
            "many downside rows; use this for genuinely binding benchmarks."
        ),
    )
    parser.add_argument(
        "--row-batch-size",
        type=int,
        default=32,
        help="row batch size recorded in the CUDA row-kernel plan",
    )
    parser.add_argument(
        "--row-plan-dir",
        type=Path,
        default=None,
        help="optional directory for per-round binary row plans",
    )
    parser.add_argument("--timeout", type=float, default=14400.0)
    parser.add_argument("--persistent", action="store_true")
    parser.add_argument("--graph", action="store_true")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--active-diag", action="store_true")
    parser.add_argument("--skip-mosek", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--summary-out", type=Path, default=None)
    args = parser.parse_args()

    if args.gate_feas_tol is None:
        args.gate_feas_tol = args.feas_tol
    if (args.global_budget_low is None) != (
        args.global_budget_high is None
    ):
        parser.error(
            "set both --global-budget-low and --global-budget-high"
        )
    if args.max_rounds < 1:
        parser.error("--max-rounds must be positive")
    if args.min_included_downside < 0:
        parser.error("--min-included-downside must be nonnegative")
    if args.gap_tol < 0.0:
        parser.error("--gap-tol must be nonnegative")
    if args.gate_feas_tol < 0.0:
        parser.error("--gate-feas-tol must be nonnegative")
    if args.periods < 1:
        parser.error("--periods must be positive")
    if args.row_batch_size < 1:
        parser.error("--row-batch-size must be positive")
    if args.persistent and not args.profile:
        parser.error("--persistent requires --profile for launch-count audit")
    if args.persistent and args.graph:
        parser.error("--persistent and --graph are alternative backends")

    dtype = precision_dtype(args.precision)
    variant = "double" if args.precision == "double" else "gpu"
    exe = str(find_cuosqp_binary("full5_gpu_solver", variant=variant))
    summary_out = (
        args.summary_out
        if args.summary_out is not None
        else args.out.with_suffix(".json")
    )
    has_global_budget = args.global_budget_low is not None

    all_summaries: list[dict[str, object]] = []
    all_rounds: list[dict[str, object]] = []
    for n_assets in args.ns:
        problem_started = time.perf_counter()
        alpha = 1.0
        if args.alpha_spread != 0.0:
            alpha = 1.0 + args.alpha_spread * np.linspace(
                -1.0, 1.0, n_assets
            )
        prob = build_full5(
            n_assets,
            N=args.periods,
            months=DEFAULT_FULL5_MONTHS,
            seed=args.seed,
            alpha=alpha,
            downside_budget=args.downside_budget,
            global_budget=(
                None
                if not has_global_budget
                else (args.global_budget_low, args.global_budget_high)
            ),
            a5pair=args.a5pair,
        )
        with tempfile.TemporaryDirectory(
            prefix="full5_constraint_generation_"
        ) as tmp:
            work_dir = Path(tmp)
            full_metadata_path = work_dir / "full.meta.json"
            full_export_started = time.perf_counter()
            full_nh = export_problem(
                prob,
                work_dir / "full.bin",
                tau=args.tau,
                max_outer=args.max_outer,
                dykstra_iter=args.dykstra_iter,
                eps_abs=args.eps_abs,
                eps_rel=args.eps_rel,
                feas_tol=args.feas_tol,
                min_outer=args.min_outer,
                check_interval=args.check_interval,
                inner_check_interval=args.inner_check_interval,
                dtype=dtype,
                active_g_rows=None,
                metadata_out=full_metadata_path,
            )
            full_export_wall_s = time.perf_counter() - full_export_started
            full_metadata = json.loads(
                full_metadata_path.read_text(encoding="utf-8")
            )
            base_g_rows, downside_g_rows = _generation_rows(
                full_metadata
            )
            expected_downside_rows = (
                prob["N"] * int(prob["n_assets"])
            )
            if len(downside_g_rows) != expected_downside_rows:
                raise RuntimeError(
                    "unexpected downside row mapping: "
                    f"{len(downside_g_rows)} != {expected_downside_rows}"
                )

            mosek_obj = float("nan")
            mosek_active = None
            mosek_reference_s = float("nan")
            if not args.skip_mosek:
                reference = mosek_solve(prob)
                if reference.get("x") is None:
                    raise RuntimeError(
                        f"MOSEK failed for n={n_assets}: "
                        f"{reference.get('status')}"
                    )
                mosek_obj = original_objective(prob, reference["x"])
                mosek_reference_s = float(reference.get("time_s", 0.0))
                mosek_slack = downside_slacks_in_row_order(
                    prob, reference["x"]
                )
                mosek_active = int(
                    np.count_nonzero(mosek_slack <= args.active_tol)
                )

            active_state = ActiveSetState(
                max_rounds=args.max_rounds
            )
            final_z = None
            round_rows: list[dict[str, object]] = []
            success = False
            for round_index in range(args.max_rounds):
                row, z = _run_round(
                    prob,
                    active_state.active_rows,
                    base_g_rows,
                    downside_g_rows,
                    args,
                    dtype,
                    exe,
                    work_dir,
                    round_index,
                )
                if z is not None:
                    diagnostics = diagnose_downside_rows(
                        prob, z, args.active_tol
                    )
                    screen_check = row.get("screen_consistency") or {}
                    # The runner always enables FULL5_SCREEN, so a missing
                    # [screen] record is a failure condition too, not a reason
                    # to skip the check.  screen_consistency_errors() reports
                    # the missing record, and ok=false stops the round here.
                    if not screen_check.get("ok", True):
                        row["stop_reason"] = "screen_mismatch"
                        round_rows.append(row)
                        final_z = z
                        break
                    step = active_state.update(diagnostics)
                    row["new_rows"] = len(step.new_rows)
                    row["stop_reason"] = (
                        step.stop_reason or "continue"
                    )
                    round_rows.append(row)
                    final_z = z
                    if step.stop_reason == "converged":
                        success = True
                        break
                    if should_fallback_full(
                        step,
                        round_index=round_index,
                        max_rounds=args.max_rounds,
                    ):
                        fallback_rows = set(range(len(downside_g_rows)))
                        fallback_row, fallback_z = _run_round(
                            prob,
                            fallback_rows,
                            base_g_rows,
                            downside_g_rows,
                            args,
                            dtype,
                            exe,
                            work_dir,
                            round_index + 1,
                        )
                        fallback_row["new_rows"] = max(
                            0,
                            len(fallback_rows)
                            - len(active_state.active_rows),
                        )
                        fallback_row["stop_reason"] = "fallback_full"
                        round_rows.append(fallback_row)
                        final_z = fallback_z
                        active_state.active_rows = fallback_rows
                        if fallback_z is not None:
                            fallback_diagnostics = diagnose_downside_rows(
                                prob,
                                fallback_z,
                                args.active_tol,
                            )
                            fallback_screen = (
                                fallback_row.get("screen_consistency") or {}
                            )
                            success = bool(
                                fallback_screen.get("ok", False)
                                and fallback_diagnostics.violated.size == 0
                            )
                        break
                    if step.stop_reason is not None:
                        break
                else:
                    row["stop_reason"] = row.get(
                        "solver_status", "error"
                    )
                    round_rows.append(row)
                    break

            final: dict[str, object] = {
                "n_assets": n_assets,
                "n_periods": args.periods,
                "seed": args.seed,
                "row_group_layout_version": 1,
                "row_groups": full5_row_groups_dict(prob),
                "has_global_budget": has_global_budget,
                "global_budget": (
                    None
                    if not has_global_budget
                    else [args.global_budget_low, args.global_budget_high]
                ),
                "downside_budget": args.downside_budget,
                "alpha_spread": args.alpha_spread,
                "full_nh": full_nh,
                "mosek_objective": mosek_obj,
                "mosek_active_1e-5": mosek_active,
                "success": success,
                "rounds": round_rows,
                "stop_reason": final_stop_reason(
                    round_rows,
                    active_state,
                ),
                "active_set_history": [
                    asdict(step) for step in active_state.history
                ],
                "included_downside_final": sorted(
                    active_state.active_rows
                ),
            }
            export_wall_s = full_export_wall_s + sum(
                float(row.get("export_wall_s", 0.0))
                for row in round_rows
            )
            solver_process_wall_s = sum(
                float(row.get("solver_process_wall_s", 0.0))
                for row in round_rows
            )
            problem_total_wall_s = time.perf_counter() - problem_started
            final["timings"] = {
                "export_wall_s": export_wall_s,
                "mosek_reference_s": mosek_reference_s,
                "solver_process_wall_s": solver_process_wall_s,
                "problem_total_wall_s": problem_total_wall_s,
                "other_wall_s": max(
                    0.0,
                    problem_total_wall_s
                    - export_wall_s
                    - solver_process_wall_s
                    - (
                        mosek_reference_s
                        if np.isfinite(mosek_reference_s)
                        else 0.0
                    ),
                ),
            }
            final["min_included_downside_required"] = (
                args.min_included_downside
            )
            final["binding_gate_ok"] = (
                len(active_state.active_rows) >= args.min_included_downside
            )
            if not final["binding_gate_ok"]:
                success = False
                final["stop_reason"] = "binding_gate_failed"
            if final_z is not None:
                final_slack = downside_slacks_in_row_order(
                    prob, final_z
                )
                final_diagnostics = classify_downside_slack(
                    final_slack, args.active_tol
                )
                final_obj = original_objective(prob, final_z)
                final["objective"] = final_obj
                final["max_violation"] = max_violation(
                    final_z, prob["A"], prob["l"], prob["u"]
                )
                final["min_slack"] = float(np.min(final_slack))
                final["violated_1e-5"] = int(
                    final_diagnostics.violated.size
                )
                final["active_1e-5"] = int(
                    final_diagnostics.active.size
                )
                final["near_active_1e-5"] = int(
                    final_diagnostics.near_active.size
                )
                final["inactive_1e-5"] = int(
                    final_diagnostics.inactive.size
                )
                final["obj_gap"] = (
                    float("nan")
                    if not np.isfinite(mosek_obj)
                    else abs(final_obj - mosek_obj)
                    / max(1.0, abs(mosek_obj))
                )
                final["accuracy_gate_ok"] = accuracy_gate_ok(
                    obj_gap=float(final["obj_gap"]),
                    max_violation=float(final["max_violation"]),
                    violated_1e5=int(final["violated_1e-5"]),
                    gap_tol=args.gap_tol,
                    feas_tol=args.gate_feas_tol,
                )
                if not final["accuracy_gate_ok"]:
                    success = False
                    final["stop_reason"] = "accuracy_gate_failed"
            else:
                final["accuracy_gate_ok"] = False
                final["stop_reason"] = "accuracy_gate_failed"
            success = finalize_generation_success(final, success)
            all_summaries.append(final)
            all_rounds.extend(
                {"n_assets": n_assets, **row} for row in round_rows
            )

    _write_round_csv(args.out, all_rounds)

    from scripts.run_all import collect_environment, project_fingerprint

    summary = {
        "schema_version": 2,
        "project_fingerprint": project_fingerprint(),
        "command": sys.argv,
        "environment": collect_environment(),
        "config": {
            "ns": args.ns,
            "periods": args.periods,
            "months": DEFAULT_FULL5_MONTHS,
            "seed": args.seed,
            "precision": args.precision,
            "tau": args.tau,
            "max_outer": args.max_outer,
            "dykstra_iter": args.dykstra_iter,
            "eps_abs": args.eps_abs,
            "eps_rel": args.eps_rel,
            "feas_tol": args.feas_tol,
            "gate_feas_tol": args.gate_feas_tol,
            "gap_tol": args.gap_tol,
            "min_outer": args.min_outer,
            "check_interval": args.check_interval,
            "inner_check_interval": args.inner_check_interval,
            "global_budget_low": args.global_budget_low,
            "global_budget_high": args.global_budget_high,
            "downside_budget": args.downside_budget,
            "a5pair": args.a5pair,
            "alpha_spread": args.alpha_spread,
            "max_rounds": args.max_rounds,
            "active_tol": args.active_tol,
            "min_included_downside": args.min_included_downside,
            "row_batch_size": args.row_batch_size,
            "row_plan_dir": (
                None if args.row_plan_dir is None else str(args.row_plan_dir)
            ),
            "timeout": args.timeout,
            "persistent": args.persistent,
            "graph": args.graph,
            "skip_mosek": args.skip_mosek,
        },
        "runs": all_summaries,
    }
    summary_out.parent.mkdir(parents=True, exist_ok=True)
    summary_out.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Saved rounds: {args.out}")
    print(f"Saved summary: {summary_out}")
    return 0 if all(item.get("success") for item in all_summaries) else 1


if __name__ == "__main__":
    raise SystemExit(main())
