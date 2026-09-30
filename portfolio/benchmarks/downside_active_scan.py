#!/usr/bin/env python3
"""Scan downside-constraint activity at the MOSEK optimum."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from portfolio.benchmarks.full5_reference import mosek_solve
from portfolio.solvers.full5_problem import (
    build_full5,
    downside_slacks_in_row_order,
)


def count_at_most(values: np.ndarray, threshold: float) -> int:
    return int(np.count_nonzero(values <= threshold))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ns", default="100")
    parser.add_argument("--seeds", default="42")
    parser.add_argument("--global-budget-low", type=float, default=None)
    parser.add_argument("--global-budget-high", type=float, default=None)
    parser.add_argument("--downside-budget", type=float, default=None)
    parser.add_argument("--a5pair", type=float, default=0.05)
    parser.add_argument("--out", default="results/downside_active_scan.csv")
    args = parser.parse_args()

    ns = [int(value) for value in args.ns.split(",") if value]
    seeds = [int(value) for value in args.seeds.split(",") if value]
    if (args.global_budget_low is None) != (args.global_budget_high is None):
        raise SystemExit(
            "set both --global-budget-low and --global-budget-high"
        )
    global_budget = (
        None
        if args.global_budget_low is None
        else (args.global_budget_low, args.global_budget_high)
    )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    header = [
        "n",
        "seed",
        "global_low",
        "global_high",
        "downside_budget",
        "a5pair",
        "rows",
        "active_1e-5",
        "active_1e-4",
        "active_1e-3",
        "violated_1e-5",
        "violated_0",
        "min_slack",
        "sum_w",
    ]

    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=header)
        writer.writeheader()
        for n in ns:
            for seed in seeds:
                prob = build_full5(
                    n,
                    N=1,
                    seed=seed,
                    downside_budget=args.downside_budget,
                    global_budget=global_budget,
                    a5pair=args.a5pair,
                )
                reference = mosek_solve(prob)
                if reference.get("x") is None:
                    raise RuntimeError(
                        f"MOSEK failed for n={n}, seed={seed}: "
                        f"{reference.get('status')}"
                    )

                slack = downside_slacks_in_row_order(prob, reference["x"])
                off_w = prob["layout"]["w"]
                weights = np.asarray(reference["x"], dtype=float)
                weights = weights[off_w:off_w + n]
                row = {
                    "n": n,
                    "seed": seed,
                    "global_low": (
                        "" if global_budget is None else global_budget[0]
                    ),
                    "global_high": (
                        "" if global_budget is None else global_budget[1]
                    ),
                    "downside_budget": (
                        ""
                        if args.downside_budget is None
                        else args.downside_budget
                    ),
                    "a5pair": args.a5pair,
                    "rows": n,
                    "active_1e-5": count_at_most(slack, 1e-5),
                    "active_1e-4": count_at_most(slack, 1e-4),
                    "active_1e-3": count_at_most(slack, 1e-3),
                    "violated_1e-5": int(np.count_nonzero(slack < -1e-5)),
                    "violated_0": int(np.count_nonzero(slack < 0.0)),
                    "min_slack": float(np.min(slack)),
                    "sum_w": float(np.sum(weights)),
                }
                writer.writerow(row)
                handle.flush()
                print(row, flush=True)

    print(f"Saved {out}")


if __name__ == "__main__":
    main()
