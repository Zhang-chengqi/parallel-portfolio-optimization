#!/usr/bin/env python3
"""Run full5 paired timing across GPUs by sharding independent seeds.

This is experiment-level parallelism: each GPU owns a disjoint subset of
problem instances.  It does not pretend that the current single-instance
Dykstra implementation itself uses multiple GPUs.
"""

from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path


sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from portfolio.benchmarks.full5_speed_repeat import (  # noqa: E402
    RAW_HEADER,
    summarize_rows,
    write_summaries,
)


def parse_ints(value: str) -> list[int]:
    values = [int(item) for item in value.split(",") if item.strip()]
    if not values:
        raise argparse.ArgumentTypeError("expected a non-empty comma list")
    if len(values) != len(set(values)):
        raise argparse.ArgumentTypeError("values must be unique")
    return values


def shard_seeds(seeds: list[int], gpus: list[str]) -> list[tuple[str, list[int]]]:
    shards = [(gpu, []) for gpu in gpus]
    for index, seed in enumerate(seeds):
        shards[index % len(shards)][1].append(seed)
    return [(gpu, values) for gpu, values in shards if values]


def _load_worker_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != RAW_HEADER:
            raise ValueError(
                f"worker CSV header mismatch in {path}: {reader.fieldnames}"
            )
        return list(reader)


def merge_worker_outputs(
    worker_paths: list[Path],
    ns: list[int],
    seeds: list[int],
    periods: int,
    out_path: Path,
    summary_out: Path,
    feas_tol: float,
    gap_tol: float,
) -> list[dict[str, object]]:
    rows: list[dict[str, str]] = []
    for path in worker_paths:
        if path.is_file():
            rows.extend(_load_worker_rows(path))
    if not rows:
        raise RuntimeError("no worker rows were produced")

    periods_seen = {int(float(row["N"])) for row in rows}
    if periods_seen != {periods}:
        raise RuntimeError(
            f"worker periods mismatch: expected {periods}, got {periods_seen}"
        )

    rows.sort(key=lambda row: (int(float(row["n"])), int(float(row["seed"]))))
    keys = [(int(float(row["n"])), int(float(row["seed"]))) for row in rows]
    duplicates = [key for key, count in Counter(keys).items() if count > 1]
    if duplicates:
        raise RuntimeError(f"duplicate worker rows: {duplicates[:5]}")

    expected = {(n, seed) for n in ns for seed in seeds}
    missing = sorted(expected - set(keys))
    unexpected = sorted(set(keys) - expected)
    if missing or unexpected:
        raise RuntimeError(
            f"worker coverage mismatch: missing={missing[:5]} "
            f"unexpected={unexpected[:5]}"
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=RAW_HEADER)
        writer.writeheader()
        writer.writerows(rows)

    summaries = []
    for n in sorted(ns):
        scale_rows = [
            row for row in rows if int(float(row["n"])) == n
        ]
        summary = summarize_rows(
            n,
            periods,
            scale_rows,
            feas_tol,
            gap_tol,
            requested_runs=len(seeds),
        )
        summaries.append(summary)
    summary_out.parent.mkdir(parents=True, exist_ok=True)
    write_summaries(summary_out, summaries)
    return summaries


def summary_gate_errors(
    summaries: list[dict[str, object]],
) -> list[str]:
    """Return hard failures that must make the multi-GPU run fail."""
    errors: list[str] = []
    for summary in summaries:
        n = int(summary["n"])
        requested = int(summary["requested_runs"])
        paired = int(summary["paired_runs"])
        if paired != requested:
            errors.append(f"n={n}: paired_runs={paired}/{requested}")
        if not bool(summary["all_pairs_accuracy_ok"]):
            errors.append(
                f"n={n}: all_pairs_accuracy_ok=false "
                f"({summary['cuOSQP_failure_summary'] or 'no failure detail'})"
            )
    return errors


def _worker_command(
    args: argparse.Namespace,
    seeds: list[int],
    out_path: Path,
    summary_path: Path,
) -> list[str]:
    return [
        sys.executable,
        "-m",
        "portfolio.benchmarks.full5_speed_repeat",
        "--ns",
        ",".join(str(value) for value in args.ns),
        "--seeds",
        ",".join(str(value) for value in seeds),
        "--periods",
        str(args.periods),
        "--runs",
        str(len(seeds)),
        "--warmup",
        str(args.warmup),
        "--precision",
        args.precision,
        "--tau",
        str(args.tau),
        "--max-outer",
        str(args.max_outer),
        "--dykstra-iter",
        str(args.dykstra_iter),
        "--eps-abs",
        str(args.eps_abs),
        "--eps-rel",
        str(args.eps_rel),
        "--feas-tol",
        str(args.feas_tol),
        "--gap-tol",
        str(args.gap_tol),
        "--min-outer",
        str(args.min_outer),
        "--check-interval",
        str(args.check_interval),
        "--inner-check-interval",
        str(args.inner_check_interval),
        "--timeout",
        str(args.timeout),
        "--out",
        str(out_path),
        "--summary-out",
        str(summary_path),
        "--allow-incomplete",
        "--overwrite",
    ]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ns", type=parse_ints, default=parse_ints("750,1000"))
    parser.add_argument(
        "--seeds",
        type=parse_ints,
        default=parse_ints("42,43,44,45,46,47,48,49,50,51"),
    )
    parser.add_argument(
        "--gpus",
        default=os.environ.get("CUDA_VISIBLE_DEVICES", "0"),
        help="comma-separated physical GPU ids",
    )
    parser.add_argument("--periods", type=int, default=1)
    parser.add_argument(
        "--precision",
        choices=("single", "double"),
        default="double",
    )
    parser.add_argument("--tau", type=float, default=0.2)
    parser.add_argument("--max-outer", type=int, default=8)
    parser.add_argument("--dykstra-iter", type=int, default=2000)
    parser.add_argument("--eps-abs", type=float, default=1e-5)
    parser.add_argument("--eps-rel", type=float, default=1e-4)
    parser.add_argument("--feas-tol", type=float, default=1e-5)
    parser.add_argument("--gap-tol", type=float, default=1e-4)
    parser.add_argument("--min-outer", type=int, default=2)
    parser.add_argument("--check-interval", type=int, default=1)
    parser.add_argument("--inner-check-interval", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--timeout", type=float, default=14400.0)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--summary-out", type=Path, default=None)
    parser.add_argument("--work-dir", type=Path, default=None)
    parser.add_argument("--logs-dir", type=Path, default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    gpus = [item.strip() for item in args.gpus.split(",") if item.strip()]
    if not gpus:
        raise SystemExit("--gpus must contain at least one GPU id")
    if len(gpus) != len(set(gpus)):
        raise SystemExit("--gpus must not contain duplicates")

    summary_out = (
        args.summary_out
        if args.summary_out is not None
        else args.out.with_name(args.out.stem + "_summary.csv")
    )
    work_dir = (
        args.work_dir
        if args.work_dir is not None
        else args.out.with_name(args.out.stem + "_workers")
    )
    logs_dir = (
        args.logs_dir
        if args.logs_dir is not None
        else args.out.with_name(args.out.stem + "_logs")
    )
    for path in (args.out, summary_out):
        if path.exists() and not args.overwrite:
            raise SystemExit(f"output exists; pass --overwrite: {path}")
    work_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    workers = []
    for index, (gpu, seed_shard) in enumerate(shard_seeds(args.seeds, gpus)):
        raw_path = work_dir / f"worker_{index:02d}_gpu{gpu}.csv"
        worker_summary = work_dir / f"worker_{index:02d}_gpu{gpu}_summary.csv"
        log_path = logs_dir / f"worker_{index:02d}_gpu{gpu}.log"
        command = _worker_command(args, seed_shard, raw_path, worker_summary)
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = gpu
        env["PYTHONUNBUFFERED"] = "1"
        log_handle = log_path.open("w", encoding="utf-8")
        print(
            f"[gpu {gpu}] seeds={','.join(map(str, seed_shard))} "
            f"log={log_path}",
            flush=True,
        )
        process = subprocess.Popen(
            command,
            env=env,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            text=True,
        )
        workers.append(
            (gpu, seed_shard, raw_path, process, log_handle, log_path, time.time())
        )

    failed = False
    for gpu, seed_shard, raw_path, process, log_handle, log_path, started in workers:
        returncode = process.wait()
        log_handle.close()
        elapsed = time.time() - started
        print(
            f"[gpu {gpu}] returncode={returncode} elapsed={elapsed:.1f}s "
            f"seeds={','.join(map(str, seed_shard))}",
            flush=True,
        )
        if returncode != 0:
            failed = True
            print(f"[gpu {gpu}] see {log_path}", file=sys.stderr, flush=True)

    summaries = merge_worker_outputs(
        [item[2] for item in workers],
        args.ns,
        args.seeds,
        args.periods,
        args.out,
        summary_out,
        args.feas_tol,
        args.gap_tol,
    )
    gate_errors = summary_gate_errors(summaries)
    if gate_errors:
        failed = True
        for error in gate_errors:
            print(f"[gate] {error}", file=sys.stderr, flush=True)
    print(f"Merged raw results: {args.out}")
    print(f"Merged summary: {summary_out}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
