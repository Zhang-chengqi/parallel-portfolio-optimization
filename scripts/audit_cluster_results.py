#!/usr/bin/env python3
"""Audit the two cluster result directories and summarize key variables."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from portfolio.methods.profiling import launch_replay_invariant_errors
from scripts.verify_run import verify_run


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _compat(
    row: dict,
    key: str,
    fallback: str,
    default=None,
):
    value = row.get(key, row.get(fallback, default))
    return default if value is None else value


def summarize_generation(path: Path) -> list[dict[str, object]]:
    """Extract one compact record per problem from a generation summary."""
    data = _load_json(path)
    records: list[dict[str, object]] = []
    for run in data.get("runs", []):
        rounds = run.get("rounds", [])
        profiles = [
            row.get("profile") or {}
            for row in rounds
            if isinstance(row, dict)
        ]
        sequential_profile_checks = []
        persistent_profile_checks = []
        for row, profile in zip(
            [row for row in rounds if isinstance(row, dict)],
            profiles,
        ):
            sweeps = profile.get("sweeps")
            launches = profile.get("halfspace_kernel_launches")
            nh_used = row.get("nh_used")
            if (
                sweeps is None
                or launches is None
                or nh_used is None
            ):
                sequential_profile_checks.append(False)
                persistent_profile_checks.append(False)
                continue
            sweeps = int(sweeps)
            launches = int(launches)
            nh_used = int(nh_used)
            sequential_profile_checks.append(
                sweeps > 0 and launches == sweeps * nh_used
            )
            persistent_profile_checks.append(
                sweeps > 0 and launches == sweeps
            )
        times = [
            float(
                _compat(
                    row,
                    "solver_process_wall_s",
                    "time_s",
                )
            )
            for row in rounds
            if isinstance(row, dict)
            and isinstance(
                _compat(
                    row,
                    "solver_process_wall_s",
                    "time_s",
                ),
                (int, float),
            )
        ]
        final_active = run.get(
            "included_downside_final",
            run.get("active_downside_final"),
        )
        if isinstance(final_active, list):
            included_downside = len(final_active)
        else:
            round_rows = [
                row for row in rounds if isinstance(row, dict)
            ]
            included_downside = (
                int(
                    _compat(
                        round_rows[-1],
                        "included_downside",
                        "active_downside",
                        0,
                    )
                )
                if round_rows
                else 0
            )
        records.append(
            {
                "n_assets": int(_compat(run, "n_assets", "n")),
                "n_periods": int(_compat(run, "n_periods", "N", 1)),
                "full_nh": int(run["full_nh"]),
                "mosek_objective": run.get("mosek_objective"),
                "objective": run.get("objective"),
                "obj_gap": run.get("obj_gap"),
                "max_violation": run.get("max_violation"),
                "min_slack": run.get("min_slack"),
                "active_1e-5": run.get("active_1e-5"),
                "violated_1e-5": run.get("violated_1e-5"),
                "included_downside": included_downside,
                "binding_gate_ok": run.get("binding_gate_ok"),
                "stop_reason": run.get("stop_reason"),
                "solver_process_wall_s": sum(times),
                "export_wall_s": sum(
                    float(row.get("export_wall_s", 0.0))
                    for row in rounds
                    if isinstance(row, dict)
                ),
                "problem_total_wall_s": (
                    (run.get("timings") or {}).get("problem_total_wall_s")
                ),
                "mosek_reference_s": (
                    (run.get("timings") or {}).get("mosek_reference_s")
                ),
                "sweeps": sum(
                    int(profile.get("sweeps", 0))
                    for profile in profiles
                ),
                "halfspace_kernel_launches": sum(
                    int(profile.get("halfspace_kernel_launches", 0))
                    for profile in profiles
                ),
                "graph_replays": sum(
                    int(profile.get("graph_replays", 0))
                    for profile in profiles
                ),
                "sequential_profile_consistent": (
                    bool(sequential_profile_checks)
                    and all(sequential_profile_checks)
                ),
                "persistent_profile_consistent": (
                    bool(persistent_profile_checks)
                    and all(persistent_profile_checks)
                ),
            }
        )
    return records


def generation_invariant_errors(path: Path, *, mode: str) -> list[str]:
    """Validate launch/replay counts in every round of a generation summary."""
    errors: list[str] = []
    for run_index, run in enumerate(_load_json(path).get("runs", [])):
        for round_index, round_row in enumerate(run.get("rounds", [])):
            if not isinstance(round_row, dict):
                continue
            profile = round_row.get("profile") or {}
            where = (
                f"{path.name}:runs[{run_index}].rounds[{round_index}]"
            )
            errors.extend(
                f"{where}: {error}"
                for error in launch_replay_invariant_errors(
                    profile,
                    mode=mode,
                    nh_used=round_row.get("nh_used"),
                )
            )
    return errors


def compare_sequential_persistent(
    sequential: list[dict[str, object]],
    persistent: list[dict[str, object]],
) -> list[dict[str, object]]:
    """Pair records by (n, N) and compute time and launch ratios."""
    sequential_map = {
        (int(row["n_assets"]), int(row["n_periods"])): row
        for row in sequential
    }
    comparisons: list[dict[str, object]] = []
    for row in persistent:
        key = (int(row["n_assets"]), int(row["n_periods"]))
        baseline = sequential_map.get(key)
        if baseline is None:
            comparisons.append(
                {
                    "n_assets": key[0],
                    "n_periods": key[1],
                    "missing": True,
                }
            )
            continue
        seq_time = float(baseline["solver_process_wall_s"])
        pers_time = float(row["solver_process_wall_s"])
        seq_launch = int(baseline["halfspace_kernel_launches"])
        pers_launch = int(row["halfspace_kernel_launches"])
        comparisons.append(
            {
                "n_assets": key[0],
                "n_periods": key[1],
                "sequential_time_s": seq_time,
                "persistent_time_s": pers_time,
                "sequential_problem_total_s": baseline.get(
                    "problem_total_wall_s"
                ),
                "persistent_problem_total_s": row.get(
                    "problem_total_wall_s"
                ),
                "time_ratio": seq_time / pers_time
                if pers_time > 0.0
                else float("inf"),
                "sequential_launches": seq_launch,
                "persistent_launches": pers_launch,
                "launch_ratio": seq_launch / pers_launch
                if pers_launch > 0
                else float("inf"),
                "persistent_profile_consistent": (
                    bool(row["persistent_profile_consistent"])
                ),
                "sequential_profile_consistent": (
                    bool(baseline["sequential_profile_consistent"])
                ),
            }
        )
    return comparisons


def _write_report(
    output: Path,
    persistent_dir: Path,
    multiperiod_dir: Path,
    comparisons: list[dict[str, object]],
    multiperiod_records: list[dict[str, object]],
    binding_summary: dict | None = None,
    graph_records: list[dict[str, object]] | None = None,
) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Cluster Result Audit",
        "",
        f"- Persistent run: `{persistent_dir}`",
        f"- Multiperiod run: `{multiperiod_dir}`",
        "",
        "## Persistent Comparison",
        "",
        "| n | N | sequential solver process s | persistent solver process s | time ratio | sequential problem total s | persistent problem total s | sequential launches | persistent launches | launch ratio | sequential profile ok | persistent profile ok |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|",
    ]
    for row in comparisons:
        if row.get("missing"):
            lines.append(
                f"| {row['n_assets']} | {row['n_periods']} |  |  |  "
                "|  |  |  |  |  |  | no | no |"
            )
            continue
        lines.append(
                "| {n} | {N} | {sequential_time_s:.6f} | "
                "{persistent_time_s:.6f} | {time_ratio:.6f} | "
                "{sequential_total_s} | {persistent_total_s} | "
                "{sequential_launches} | {persistent_launches} | "
            "{launch_ratio:.6f} | {sequential_profile_ok} | "
            "{persistent_profile_ok} |".format(
                n=row["n_assets"],
                N=row["n_periods"],
                sequential_time_s=row["sequential_time_s"],
                persistent_time_s=row["persistent_time_s"],
                time_ratio=row["time_ratio"],
                sequential_total_s=(
                    ""
                    if row.get("sequential_problem_total_s") is None
                    else f"{row['sequential_problem_total_s']:.6f}"
                ),
                persistent_total_s=(
                    ""
                    if row.get("persistent_problem_total_s") is None
                    else f"{row['persistent_problem_total_s']:.6f}"
                ),
                sequential_launches=row["sequential_launches"],
                persistent_launches=row["persistent_launches"],
                launch_ratio=row["launch_ratio"],
                sequential_profile_ok="yes"
                if row["sequential_profile_consistent"]
                else "no",
                persistent_profile_ok="yes"
                if row["persistent_profile_consistent"]
                else "no",
            )
        )
    lines.extend(
        [
            "",
            "## Multiperiod Records",
            "",
            "| n | N | gap | max violation | included downside | host active rows | violated rows | stop reason | solver process wall s |",
            "|---:|---:|---:|---:|---:|---:|---:|---|---:|",
        ]
    )
    for row in multiperiod_records:
        lines.append(
            f"| {row['n_assets']} | {row['n_periods']} | {row['obj_gap']} | "
            f"{row['max_violation']} | {row['included_downside']} | "
            f"{row['active_1e-5']} | "
            f"{row['violated_1e-5']} | {row['stop_reason']} | "
            f"{float(row['solver_process_wall_s']):.6f} |"
        )
    if binding_summary is not None:
        lines.extend(
            [
                "",
                "## Binding Instance Suite",
                "",
                "| n | N | status | returncode | cut fraction | full active | relaxed violated |",
                "|---:|---:|---|---:|---:|---:|---:|",
            ]
        )
        for row in binding_summary.get("runs", []):
            candidate = row.get("candidate") or {}
            lines.append(
                f"| {row.get('n_assets', '')} | "
                f"{row.get('n_periods', '')} | {row.get('status', '')} | "
                f"{row.get('returncode', '')} | "
                f"{candidate.get('relaxed_cut_fraction', '')} | "
                f"{candidate.get('full_active_1e-5', '')} | "
                f"{candidate.get('relaxed_violated_1e-5', '')} |"
            )
    if graph_records:
        lines.extend(
            [
                "",
                "## CUDA Graph Records",
                "",
                "| n | N | solver process s | problem total s | graph replays | stop reason |",
                "|---:|---:|---:|---:|---:|---|",
            ]
        )
        for row in graph_records:
            total = row.get("problem_total_wall_s")
            lines.append(
                f"| {row['n_assets']} | {row['n_periods']} | "
                f"{float(row['solver_process_wall_s']):.6f} | "
                f"{'' if total is None else f'{float(total):.6f}'} | "
                f"{row.get('graph_replays', 0)} | {row.get('stop_reason', '')} |"
            )
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--persistent-run", type=Path, required=True)
    parser.add_argument("--multiperiod-run", type=Path, required=True)
    parser.add_argument("--binding-run", type=Path, default=None)
    parser.add_argument("--graph-run", type=Path, default=None)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--require-clean-git", action="store_true")
    parser.add_argument("--require-build-provenance", action="store_true")
    parser.add_argument("--require-external-run-root", action="store_true")
    args = parser.parse_args()

    errors: list[str] = []
    run_dirs = [
        ("persistent", args.persistent_run),
        ("multiperiod", args.multiperiod_run),
    ]
    if args.binding_run is not None:
        run_dirs.append(("binding", args.binding_run))
    if args.graph_run is not None:
        run_dirs.append(("graph", args.graph_run))
    for label, run_dir in run_dirs:
        errors.extend(
            f"{label}: {error}"
            for error in verify_run(
                run_dir.resolve(),
                None,
                check_source_fingerprint=True,
                require_build_provenance=args.require_build_provenance,
                require_clean_git=args.require_clean_git,
                require_external_run_root=args.require_external_run_root,
            )
        )
    if errors:
        for error in errors:
            print(error, file=sys.stderr)
        return 1

    invariant_checks = [
        (
            args.persistent_run
            / "portfolio"
            / "full5_constraint_generation_sequential.json",
            "sequential",
        ),
        (
            args.persistent_run
            / "portfolio"
            / "full5_constraint_generation_persistent.json",
            "persistent",
        ),
    ]
    if args.graph_run is not None:
        invariant_checks.append(
            (
                args.graph_run
                / "portfolio"
                / "full5_constraint_generation_graph.json",
                "graph",
            )
        )
    for path, mode in invariant_checks:
        errors.extend(generation_invariant_errors(path, mode=mode))
    if errors:
        for error in errors:
            print(error, file=sys.stderr)
        return 1

    persistent_portfolio = args.persistent_run / "portfolio"
    sequential = summarize_generation(
        persistent_portfolio / "full5_constraint_generation_sequential.json"
    )
    persistent = summarize_generation(
        persistent_portfolio / "full5_constraint_generation_persistent.json"
    )
    multiperiod = [
        *summarize_generation(
            args.multiperiod_run
            / "portfolio"
            / "full5_constraint_generation_N1.json"
        ),
        *summarize_generation(
            args.multiperiod_run
            / "portfolio"
            / "full5_constraint_generation_N3.json"
        ),
    ]
    comparisons = compare_sequential_persistent(sequential, persistent)
    binding_summary = None
    if args.binding_run is not None:
        binding_summary = _load_json(
            args.binding_run / "portfolio" / "full5_binding_suite.json"
        )
    graph_records = None
    if args.graph_run is not None:
        graph_records = summarize_generation(
            args.graph_run
            / "portfolio"
            / "full5_constraint_generation_graph.json"
        )
    _write_report(
        args.out,
        args.persistent_run,
        args.multiperiod_run,
        comparisons,
        multiperiod,
        binding_summary,
        graph_records,
    )
    print(f"Saved audit: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
