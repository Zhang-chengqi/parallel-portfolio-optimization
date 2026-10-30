#!/usr/bin/env python3
"""Find full5 instances whose downside rows are genuinely cut-required.

The full five-constraint problem and a copy without constraint group (5) are
both solved by MOSEK.  A row is ``cut_required`` when the relaxed solution
violates the original downside row beyond tolerance; such an instance cannot
be solved exactly by simply dropping the downside block.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from portfolio.benchmarks.full5_reference import (  # noqa: E402
    mosek_solve,
    relaxed_downside_problem,
)
from portfolio.methods.row_selection import binding_class_from_slack  # noqa: E402
from portfolio.solvers.full5_problem import (  # noqa: E402
    DEFAULT_FULL5_MONTHS,
    build_full5,
    downside_slacks_in_row_order,
    original_objective,
)


CSV_HEADER = [
    "n_assets",
    "n_periods",
    "seed",
    "alpha_spread",
    "downside_budget",
    "global_budget_low",
    "global_budget_high",
    "a5pair",
    "full_status",
    "relaxed_status",
    "full_active_1e-5",
    "full_min_slack",
    "relaxed_violated_1e-5",
    "relaxed_cut_fraction",
    "relaxed_min_slack",
    "binding_class",
    "full_objective",
    "relaxed_objective",
    "full_time_s",
    "relaxed_time_s",
]


def _parse_int_list(value: str) -> list[int]:
    values = [int(item) for item in value.split(",") if item.strip()]
    if not values:
        raise argparse.ArgumentTypeError("expected a non-empty integer list")
    return values


def _parse_float_list(value: str) -> list[float]:
    values = [float(item) for item in value.split(",") if item.strip()]
    if not values:
        raise argparse.ArgumentTypeError("expected a non-empty numeric list")
    return values


def _count(values: np.ndarray, predicate) -> int:
    return int(np.count_nonzero(predicate(values)))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ns", type=_parse_int_list, default=_parse_int_list("20,50"))
    parser.add_argument(
        "--periods",
        type=_parse_int_list,
        default=_parse_int_list("1,3"),
    )
    parser.add_argument("--seeds", type=_parse_int_list, default=_parse_int_list("42"))
    parser.add_argument(
        "--alpha-spreads",
        type=_parse_float_list,
        default=_parse_float_list("0,1,2,5"),
    )
    parser.add_argument(
        "--downside-budgets",
        type=_parse_float_list,
        default=_parse_float_list("0.002,0.01"),
    )
    parser.add_argument(
        "--global-budget-per-asset-highs",
        type=_parse_float_list,
        default=_parse_float_list("0.8,0.9"),
    )
    parser.add_argument("--global-budget-low", type=float, default=0.0)
    parser.add_argument("--a5pair", type=float, default=0.05)
    parser.add_argument("--active-tol", type=float, default=1e-5)
    parser.add_argument(
        "--progress",
        action="store_true",
        help="Print one line per scanned instance.",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--summary-out", type=Path, default=None)
    args = parser.parse_args()

    if args.active_tol < 0.0:
        parser.error("--active-tol must be nonnegative")
    summary_out = (
        args.summary_out
        if args.summary_out is not None
        else args.out.with_suffix(".json")
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, object]] = []
    with args.out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_HEADER)
        writer.writeheader()
        for n_assets in args.ns:
            for periods in args.periods:
                for seed in args.seeds:
                    for alpha_spread in args.alpha_spreads:
                        alpha = 1.0 + alpha_spread * np.linspace(
                            -1.0, 1.0, n_assets
                        )
                        for downside_budget in args.downside_budgets:
                            for high_per_asset in (
                                args.global_budget_per_asset_highs
                            ):
                                global_budget = (
                                    args.global_budget_low,
                                    high_per_asset * n_assets * periods,
                                )
                                prob = build_full5(
                                    n_assets,
                                    N=periods,
                                    months=DEFAULT_FULL5_MONTHS,
                                    seed=seed,
                                    alpha=alpha,
                                    downside_budget=downside_budget,
                                    global_budget=global_budget,
                                    a5pair=args.a5pair,
                                )
                                full = mosek_solve(prob)
                                relaxed = mosek_solve(
                                    relaxed_downside_problem(prob)
                                )
                                row: dict[str, object] = {
                                    "n_assets": n_assets,
                                    "n_periods": periods,
                                    "seed": seed,
                                    "alpha_spread": alpha_spread,
                                    "downside_budget": downside_budget,
                                    "global_budget_low": global_budget[0],
                                    "global_budget_high": global_budget[1],
                                    "a5pair": args.a5pair,
                                    "full_status": full["status"],
                                    "relaxed_status": relaxed["status"],
                                    "full_time_s": full["time_s"],
                                    "relaxed_time_s": relaxed["time_s"],
                                }
                                row_count = n_assets * periods
                                if full["x"] is not None:
                                    full_slack = downside_slacks_in_row_order(
                                        prob, full["x"]
                                    )
                                    row["full_active_1e-5"] = _count(
                                        full_slack,
                                        lambda values: (
                                            values <= args.active_tol
                                        ),
                                    )
                                    row["full_min_slack"] = float(
                                        np.min(full_slack)
                                    )
                                    row["full_objective"] = (
                                        original_objective(prob, full["x"])
                                    )
                                if relaxed["x"] is not None:
                                    relaxed_slack = downside_slacks_in_row_order(
                                        prob, relaxed["x"]
                                    )
                                    cut_rows = _count(
                                        relaxed_slack,
                                        lambda values: (
                                            values < -args.active_tol
                                        ),
                                    )
                                    row["relaxed_violated_1e-5"] = cut_rows
                                    row["relaxed_cut_fraction"] = (
                                        cut_rows / row_count
                                    )
                                    row["relaxed_min_slack"] = float(
                                        np.min(relaxed_slack)
                                    )
                                    row["relaxed_objective"] = (
                                        original_objective(prob, relaxed["x"])
                                    )
                                    row["binding_class"] = (
                                        binding_class_from_slack(
                                            relaxed_slack,
                                            args.active_tol,
                                        )
                                    )
                                writer.writerow(row)
                                handle.flush()
                                records.append(row)
                                if args.progress:
                                    print(row, flush=True)

    from scripts.run_all import collect_environment, project_fingerprint

    summary = {
        "schema_version": 1,
        "project_fingerprint": project_fingerprint(),
        "environment": collect_environment(),
        "command": sys.argv,
        "config": {
            "ns": args.ns,
            "periods": args.periods,
            "months": DEFAULT_FULL5_MONTHS,
            "seeds": args.seeds,
            "alpha_spreads": args.alpha_spreads,
            "downside_budgets": args.downside_budgets,
            "global_budget_per_asset_highs": (
                args.global_budget_per_asset_highs
            ),
            "global_budget_low": args.global_budget_low,
            "a5pair": args.a5pair,
            "active_tol": args.active_tol,
        },
        "runs": records,
        "recommended": sorted(
            (
                row
                for row in records
                if row.get("binding_class") == "cut_required"
            ),
            key=lambda row: (
                float(row.get("relaxed_cut_fraction", 0.0)),
                int(row["n_assets"]),
                int(row["seed"]),
            ),
        )[:20],
    }
    summary_out.parent.mkdir(parents=True, exist_ok=True)
    summary_out.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Saved scan: {args.out}")
    print(f"Saved summary: {summary_out}")
    binding_count = sum(
        row.get("binding_class") == "cut_required" for row in records
    )
    print(
        f"Scanned {len(records)} instances; "
        f"cut-required={binding_count}; "
        f"recommended={len(summary['recommended'])}"
    )
    if not any(
        row.get("full_status") == "optimal"
        and row.get("relaxed_status") == "optimal"
        for row in records
    ):
        print("No optimal full/relaxed MOSEK pair was produced.", file=sys.stderr)
        return 1
    if not summary["recommended"]:
        print(
            "No cut-required binding instance was found.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
