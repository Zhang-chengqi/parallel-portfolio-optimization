#!/usr/bin/env python3
"""Run the full5 constraint generator on automatically selected binding cases."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))


def _ranked_candidates(
    rows: list[dict[str, object]],
    n_assets: int,
    periods: int,
    target_cut_fraction: float,
) -> list[dict[str, object]]:
    candidates = [
        row
        for row in rows
        if int(row.get("n_assets", -1)) == n_assets
        and int(row.get("n_periods", -1)) == periods
        and row.get("binding_class") == "cut_required"
        and row.get("full_status") == "optimal"
        and row.get("relaxed_status") == "optimal"
    ]
    return sorted(
        candidates,
        key=lambda row: (
            abs(
                float(row.get("relaxed_cut_fraction", 0.0))
                - target_cut_fraction
            ),
            -float(row.get("relaxed_cut_fraction", 0.0)),
        ),
    )


def _select_candidate(
    rows: list[dict[str, object]],
    n_assets: int,
    periods: int,
    target_cut_fraction: float,
) -> dict[str, object] | None:
    candidates = _ranked_candidates(
        rows,
        n_assets,
        periods,
        target_cut_fraction,
    )
    return candidates[0] if candidates else None


def _candidate_command(
    candidate: dict[str, object],
    args: argparse.Namespace,
    n_assets: int,
    n_periods: int,
    csv_out: Path,
    json_out: Path,
) -> list[str]:
    return [
        sys.executable,
        "-m",
        "portfolio.benchmarks.full5_constraint_generation",
        "--ns",
        str(n_assets),
        "--periods",
        str(n_periods),
        "--seed",
        str(int(candidate["seed"])),
        "--alpha-spread",
        str(float(candidate["alpha_spread"])),
        "--downside-budget",
        str(float(candidate["downside_budget"])),
        "--global-budget-low",
        str(float(candidate["global_budget_low"])),
        "--global-budget-high",
        str(float(candidate["global_budget_high"])),
        "--a5pair",
        str(float(candidate["a5pair"])),
        "--dykstra-iter",
        str(args.dykstra_iter),
        "--max-outer",
        str(args.max_outer),
        "--eps-abs",
        str(args.eps_abs),
        "--eps-rel",
        str(args.eps_rel),
        "--feas-tol",
        str(args.feas_tol),
        "--gate-feas-tol",
        str(args.gate_feas_tol),
        "--max-rounds",
        "8",
        "--active-tol",
        "1e-5",
        "--min-included-downside",
        "1",
        "--timeout",
        str(args.timeout),
        "--active-diag",
        "--profile",
        "--out",
        str(csv_out),
        "--summary-out",
        str(json_out),
    ]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scan-summary", type=Path, required=True)
    parser.add_argument("--ns", default="20,50,100")
    parser.add_argument("--periods", default="1,3")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--summary-out", type=Path, required=True)
    parser.add_argument("--target-cut-fraction", type=float, default=0.02)
    parser.add_argument("--max-candidates", type=int, default=8)
    parser.add_argument("--dykstra-iter", type=int, default=20000)
    parser.add_argument("--max-outer", type=int, default=100)
    parser.add_argument("--eps-abs", type=float, default=1e-7)
    parser.add_argument("--eps-rel", type=float, default=1e-6)
    parser.add_argument(
        "--feas-tol",
        type=float,
        default=3e-8,
        help=(
            "solver-internal feasibility tolerance; kept stricter than the "
            "host-side acceptance gate so boundary rounding cannot fail the "
            "run"
        ),
    )
    parser.add_argument(
        "--gate-feas-tol",
        type=float,
        default=1e-7,
        help="host-side max_violation acceptance tolerance",
    )
    parser.add_argument("--timeout", type=float, default=14400.0)
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Stream every candidate subprocess output.",
    )
    args = parser.parse_args()
    if args.max_candidates < 1:
        parser.error("--max-candidates must be positive")
    if args.feas_tol < 0.0:
        parser.error("--feas-tol must be nonnegative")
    if args.gate_feas_tol < 0.0:
        parser.error("--gate-feas-tol must be nonnegative")

    ns = [int(value) for value in args.ns.split(",") if value.strip()]
    periods = [
        int(value) for value in args.periods.split(",") if value.strip()
    ]
    scan = json.loads(args.scan_summary.read_text(encoding="utf-8"))
    rows = [
        row
        for row in scan.get("runs", [])
        if isinstance(row, dict)
    ]
    args.out_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, object]] = []
    failed = False
    for n_assets in ns:
        for n_periods in periods:
            candidates = _ranked_candidates(
                rows,
                n_assets,
                n_periods,
                args.target_cut_fraction,
            )
            if not candidates:
                results.append(
                    {
                        "n_assets": n_assets,
                        "n_periods": n_periods,
                        "status": "no_binding_candidate",
                    }
                )
                failed = True
                continue

            csv_out = args.out_dir / (
                f"binding_n{n_assets}_N{n_periods}.csv"
            )
            json_out = args.out_dir / (
                f"binding_n{n_assets}_N{n_periods}.json"
            )
            attempts: list[dict[str, object]] = []
            selected = None
            selected_returncode = None
            for attempt_index, candidate in enumerate(
                candidates[: args.max_candidates],
                start=1,
            ):
                command = _candidate_command(
                    candidate,
                    args,
                    n_assets,
                    n_periods,
                    csv_out,
                    json_out,
                )
                print("+ " + " ".join(command), flush=True)
                completed = subprocess.run(
                    command,
                    text=True,
                    check=False,
                    capture_output=not args.verbose,
                )
                output = ""
                if not args.verbose:
                    output = "\n".join(
                        part
                        for part in (completed.stdout, completed.stderr)
                        if part
                    )
                attempts.append(
                    {
                        "attempt": attempt_index,
                        "returncode": completed.returncode,
                        "candidate": candidate,
                        "output_tail": (
                            output.splitlines()[-80:]
                            if output
                            else []
                        ),
                    }
                )
                print(
                    f"attempt {attempt_index}/{min(len(candidates), args.max_candidates)} "
                    f"returncode={completed.returncode}",
                    flush=True,
                )
                if completed.returncode == 0:
                    selected = candidate
                    selected_returncode = completed.returncode
                    break
            if selected is None:
                failed = True
                status = "failed"
            else:
                status = "completed"
            results.append(
                {
                    "n_assets": n_assets,
                    "n_periods": n_periods,
                    "status": status,
                    "returncode": selected_returncode,
                    "candidate": selected,
                    "attempts": attempts,
                    "csv": str(csv_out),
                    "summary": str(json_out),
                }
            )

    output = {
        "schema_version": 1,
        "scan_summary": str(args.scan_summary),
        "config": {
            "ns": ns,
            "periods": periods,
            "target_cut_fraction": args.target_cut_fraction,
            "max_candidates": args.max_candidates,
            "dykstra_iter": args.dykstra_iter,
            "max_outer": args.max_outer,
            "eps_abs": args.eps_abs,
            "eps_rel": args.eps_rel,
            "feas_tol": args.feas_tol,
            "gate_feas_tol": args.gate_feas_tol,
            "timeout": args.timeout,
        },
        "runs": results,
        "failed": failed,
    }
    args.summary_out.parent.mkdir(parents=True, exist_ok=True)
    args.summary_out.write_text(
        json.dumps(output, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Saved binding suite: {args.summary_out}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
