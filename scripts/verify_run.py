#!/usr/bin/env python3
"""Verify that a formal run is complete and internally consistent."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.registry import EXPERIMENTS
from portfolio.benchmarks.full5_summary import COMPARISON_HEADER
from portfolio.provenance import (
    PROVENANCE_BINARIES,
    build_binary_consistency_errors,
    sha256_file,
)
from scripts.run_all import project_fingerprint


FORMAL_PROFILES = {
    "main",
    "conformance",
    "stress",
    "cg",
    "binding_scan",
    "binding",
    "box",
    "persistent",
    "graph",
    "multiperiod",
}

PROFILE_REQUIRED_STEPS = {
    "conformance": [
        "conformance_reference_N1",
        "conformance_gpu_N1",
        "conformance_reference_N3",
        "conformance_gpu_N3",
    ],
    "main": [
        "full5_reference",
        "full5_baseline",
        "full5_gpu",
        "full5_summary",
    ],
    "persistent": [
        "full5_constraint_generation_sequential",
        "full5_constraint_generation_persistent",
    ],
    "multiperiod": [
        "full5_constraint_generation_multiperiod_1",
        "full5_constraint_generation_multiperiod_3",
    ],
    "binding": [
        "binding_instance_scan",
        "full5_binding_suite",
    ],
    "graph": [
        "full5_constraint_generation_sequential",
        "full5_constraint_generation_graph",
    ],
}


def full5_csv_gate_errors(run_dir: Path) -> list[str]:
    errors: list[str] = []
    portfolio = run_dir / "portfolio"
    gpu_path = portfolio / "full5_gpu_structured.csv"
    if gpu_path.is_file():
        try:
            with gpu_path.open(encoding="utf-8-sig", newline="") as handle:
                rows = list(csv.DictReader(handle))
        except (OSError, csv.Error) as exc:
            errors.append(f"cannot read {gpu_path.name}: {exc}")
        else:
            if not rows:
                errors.append(f"{gpu_path.name} has no run rows")
            for index, row in enumerate(rows, start=2):
                try:
                    requested = float(row["runs"])
                    valid = float(row["valid_runs"])
                    counts_ok = (
                        math.isfinite(requested) and requested.is_integer()
                        and requested > 0 and math.isfinite(valid)
                        and valid.is_integer() and valid == requested
                    )
                except (KeyError, TypeError, ValueError):
                    counts_ok = False
                    requested = row.get("runs", "missing")
                    valid = row.get("valid_runs", "missing")
                status = row.get("run_status", row.get("status", "unknown"))
                if status != "completed" or not counts_ok:
                    errors.append(
                        f"{gpu_path.name}[{index}]: "
                        f"status={status}, valid_runs={valid}/{requested}"
                    )

    summary_path = portfolio / "full5_summary.csv"
    if summary_path.is_file():
        try:
            with summary_path.open(encoding="utf-8-sig", newline="") as handle:
                rows = list(csv.DictReader(handle))
        except (OSError, csv.Error) as exc:
            errors.append(f"cannot read {summary_path.name}: {exc}")
        else:
            if not rows:
                errors.append("full5_summary.csv has no comparison rows")

    comparison_path = portfolio / "full5_comparison.csv"
    if comparison_path.is_file():
        try:
            with comparison_path.open(
                encoding="utf-8-sig",
                newline="",
            ) as handle:
                reader = csv.DictReader(handle)
                fieldnames = reader.fieldnames or []
                rows = list(reader)
        except (OSError, csv.Error) as exc:
            errors.append(f"cannot read full5_comparison.csv: {exc}")
        else:
            missing = sorted(set(COMPARISON_HEADER) - set(fieldnames))
            if missing:
                errors.append(
                    "full5_comparison.csv: missing columns "
                    + ", ".join(missing)
                )
            elif not rows:
                errors.append("full5_comparison.csv has no method rows")
            else:
                allowed = {
                    "mosek",
                    "original_cuosqp",
                    "structured_cuosqp",
                }
                bad_methods = sorted(
                    {
                        str(row.get("method", ""))
                        for row in rows
                        if row.get("method") not in allowed
                    }
                )
                if bad_methods:
                    errors.append(
                        "full5_comparison.csv has unknown method(s): "
                        + ", ".join(bad_methods)
                    )
                by_instance = {}
                for row in rows:
                    by_instance.setdefault(row["instance_id"], []).append(row["method"])
                for instance, methods in by_instance.items():
                    if set(methods) != allowed or len(methods) != len(allowed):
                        errors.append(
                            f"full5_comparison.csv[{instance}]: "
                            "requires each of the three methods exactly once"
                        )
    return errors


def summary_gate_errors(run_dir: Path) -> list[str]:
    """Re-check the per-run gate fields the runner already enforces.

    The runner's exit code is the primary gate, but an independent verifier
    should re-read the archived summaries so a future regression in the runner
    cannot silently publish an accuracy, binding or screening failure.
    """
    errors: list[str] = []
    portfolio = run_dir / "portfolio"
    candidates = sorted(portfolio.glob("full5_constraint_generation_*.json"))
    primary = portfolio / "full5_constraint_generation.json"
    if primary.is_file():
        candidates.append(primary)
    binding_dir = portfolio / "binding"
    if binding_dir.is_dir():
        candidates += sorted(binding_dir.glob("binding_*.json"))
    for path in candidates:
        try:
            summary = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f"cannot read summary {path.name}: {exc}")
            continue
        runs = summary.get("runs") if isinstance(summary, dict) else None
        if not isinstance(runs, list) or not runs:
            errors.append(f"{path.name}: no run records")
            continue
        for index, run in enumerate(runs):
            where = f"{path.name}[{index}]"
            if not isinstance(run, dict):
                errors.append(f"{where}: run record is not a mapping")
                continue
            if run.get("success") is not True:
                errors.append(f"{where}: success is not true")
            if run.get("accuracy_gate_ok") is not True:
                errors.append(f"{where}: accuracy_gate_ok is not true")
            if run.get("binding_gate_ok") is False:
                errors.append(f"{where}: binding_gate_ok=false")
            violated = run.get("violated_1e-5")
            if isinstance(violated, (int, float)) and violated > 0:
                errors.append(f"{where}: violated_1e-5={violated}")
            for round_row in run.get("rounds") or []:
                if not isinstance(round_row, dict):
                    continue
                screen = round_row.get("screen_consistency")
                if isinstance(screen, dict) and screen.get("checked"):
                    if screen.get("ok") is not True:
                        errors.append(
                            f"{where}: screen_consistency not ok"
                        )
    return errors


def verify_run(
    run_dir: Path,
    required_steps: list[str] | None,
    allow_skipped: bool = False,
    check_source_fingerprint: bool = True,
    require_build_provenance: bool = False,
    require_clean_git: bool = False,
    require_external_run_root: bool = False,
) -> list[str]:
    errors: list[str] = []
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.is_file():
        return [f"missing manifest: {manifest_path}"]

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return [f"cannot read manifest: {exc}"]

    profile = str(manifest.get("profile", ""))
    if required_steps is None:
        required_steps = PROFILE_REQUIRED_STEPS.get(profile)
        if required_steps is None:
            required_steps = [
                str(step["name"])
                for step in manifest.get("steps", [])
                if step.get("name") and not step.get("skipped")
            ]

    fingerprint = manifest.get("project_fingerprint")
    if not fingerprint:
        errors.append("manifest has no project_fingerprint")
    elif check_source_fingerprint:
        current_fingerprint = project_fingerprint()
        if current_fingerprint != fingerprint:
            errors.append(
                "current source fingerprint differs from manifest: "
                f"{current_fingerprint} != {fingerprint}"
            )
    if manifest.get("failed") is not False:
        errors.append("manifest does not report failed=false")

    environment = manifest.get("environment") or {}
    if not environment.get("cuda_toolkit"):
        errors.append("CUDA toolkit version is missing")
    mosek_version = environment.get("mosek")
    if not mosek_version or mosek_version == "unavailable":
        errors.append("MOSEK version is missing or unavailable")
    if require_clean_git and environment.get("git_dirty") is not False:
        errors.append("formal run was produced from a dirty Git worktree")

    if require_build_provenance:
        if int(manifest.get("manifest_schema_version", 1)) < 2:
            errors.append("manifest schema is older than provenance schema v2")
        build = environment.get("build")
        if not isinstance(build, dict):
            errors.append("manifest has no build provenance")
        else:
            if not build.get("metadata_sha256"):
                errors.append("build metadata SHA256 is missing")
            metadata = build.get("metadata")
            if not isinstance(metadata, dict):
                errors.append("build metadata payload is missing")
            else:
                selected_builds = set(metadata.get("selected_builds", []))
                if not {"gpu", "double"}.issubset(selected_builds):
                    errors.append(
                        "build metadata does not include gpu and double "
                        "variants"
                    )
                if not metadata.get("cuda_arch"):
                    errors.append("CUDA architecture is missing from build metadata")
                if not metadata.get("cuda_compiler"):
                    errors.append("CUDA compiler is missing from build metadata")
                if not metadata.get("builds"):
                    errors.append("build command records are missing")
            metadata_path = build.get("metadata_path")
            if metadata_path and Path(metadata_path).is_file():
                current_metadata_sha = sha256_file(metadata_path)
                if current_metadata_sha != build.get("metadata_sha256"):
                    errors.append(
                        "build metadata file changed after manifest creation"
                    )
            binaries = build.get("binaries")
            if not isinstance(binaries, dict):
                errors.append("solver binary hashes are missing")
            else:
                for label, _binary_name, _variant in PROVENANCE_BINARIES:
                    record = binaries.get(label)
                    if not isinstance(record, dict) or not record.get("sha256"):
                        errors.append(f"solver binary hash is missing: {label}")
            errors.extend(build_binary_consistency_errors(build))

    if require_external_run_root and not manifest.get(
        "run_root_outside_project"
    ):
        errors.append(
            "formal run root is inside the repository; use a run root "
            "outside the source checkout"
        )

    manifest_steps = {
        step.get("name"): step for step in manifest.get("steps", [])
    }
    if profile in FORMAL_PROFILES and not required_steps:
        errors.append("formal run has no required steps")
    if profile == "main":
        for name in (
            "full5_reference.csv",
            "full5_gpu_structured.csv",
            "full5_cuosqp_baseline.csv",
            "full5_summary.csv",
            "full5_comparison.csv",
        ):
            if not (run_dir / "portfolio" / name).is_file():
                errors.append(f"formal comparison is missing portfolio/{name}")
        errors.extend(full5_csv_gate_errors(run_dir))
    for name in required_steps:
        step = manifest_steps.get(name)
        if step is None:
            errors.append(f"manifest is missing required step: {name}")
            continue
        if not step.get("returncode_ok"):
            errors.append(f"required step failed: {name}")
        if step.get("skipped") and not allow_skipped:
            errors.append(f"required step was skipped: {name}")
        if fingerprint and step.get("project_fingerprint") not in (None, fingerprint):
            errors.append(f"step fingerprint differs from manifest: {name}")

        metadata = EXPERIMENTS.get(name)
        if metadata is not None:
            for output in metadata.outputs:
                output_path = run_dir / output
                if not output_path.is_file():
                    errors.append(f"missing output for {name}: {output}")

        state_path = run_dir / "state" / f"{name}.json"
        if not state_path.is_file():
            errors.append(f"missing state for {name}: {state_path}")
            continue
        try:
            state = json.loads(state_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f"cannot read state for {name}: {exc}")
            continue
        if state.get("status") != "ok":
            errors.append(f"state is not ok for {name}")
        if fingerprint and state.get("project_fingerprint") != fingerprint:
            errors.append(f"state fingerprint differs from manifest: {name}")

    if profile == "binding":
        binding_path = run_dir / "portfolio" / "full5_binding_suite.json"
        if not binding_path.is_file():
            errors.append("binding profile has no full5_binding_suite.json")
        else:
            try:
                binding = json.loads(
                    binding_path.read_text(encoding="utf-8")
                )
            except (OSError, json.JSONDecodeError) as exc:
                errors.append(f"cannot read binding suite summary: {exc}")
            else:
                if binding.get("failed") is not False:
                    errors.append("binding suite reports failed=true")
                runs = binding.get("runs")
                if not isinstance(runs, list) or not runs:
                    errors.append("binding suite has no run records")
                elif any(
                    not isinstance(item, dict)
                    or item.get("status") != "completed"
                    for item in runs
                ):
                    errors.append(
                        "binding suite contains a non-completed candidate"
                    )
                config = binding.get("config")
                if not isinstance(config, dict):
                    errors.append("binding suite has no config")
                elif isinstance(runs, list):
                    expected = {
                        (int(n_assets), int(periods))
                        for n_assets in config.get("ns", [])
                        for periods in config.get("periods", [])
                    }
                    completed = {
                        (
                            int(item.get("n_assets", -1)),
                            int(item.get("n_periods", -1)),
                        )
                        for item in runs
                        if isinstance(item, dict)
                        and item.get("status") == "completed"
                    }
                    missing = sorted(expected - completed)
                    if missing:
                        errors.append(
                            "binding suite missing completed (n,N): "
                            + ", ".join(f"{n},{N}" for n, N in missing)
                        )

    if profile == "graph":
        graph_path = (
            run_dir
            / "portfolio"
            / "full5_constraint_generation_graph.json"
        )
        if not graph_path.is_file():
            errors.append("graph profile has no graph summary JSON")
        else:
            try:
                graph = json.loads(
                    graph_path.read_text(encoding="utf-8")
                )
            except (OSError, json.JSONDecodeError) as exc:
                errors.append(f"cannot read graph summary: {exc}")
            else:
                replays = 0
                for run in graph.get("runs", []):
                    for round_row in run.get("rounds", []):
                        profile_row = round_row.get("profile") or {}
                        replays += int(profile_row.get("graph_replays", 0))
                if replays <= 0:
                    errors.append(
                        "graph profile recorded no CUDA Graph replays"
                    )

    errors.extend(summary_gate_errors(run_dir))
    return errors


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument(
        "--steps",
        default=None,
        help=(
            "comma-separated steps to verify; defaults to all non-skipped "
            "steps recorded in the manifest"
        ),
    )
    parser.add_argument("--allow-skipped", action="store_true")
    parser.add_argument(
        "--allow-source-drift",
        action="store_true",
        help="allow the manifest to describe an older source snapshot",
    )
    parser.add_argument(
        "--require-build-provenance",
        action="store_true",
        help="require recorded build commands, CUDA arch, and binary hashes",
    )
    parser.add_argument(
        "--require-clean-git",
        action="store_true",
        help="require git_dirty=false in the manifest environment",
    )
    parser.add_argument(
        "--require-external-run-root",
        action="store_true",
        help="require the formal run root to be outside the source checkout",
    )
    args = parser.parse_args()

    required_steps = (
        None
        if args.steps is None
        else [name for name in args.steps.split(",") if name]
    )
    errors = verify_run(
        args.run_dir.resolve(),
        required_steps,
        allow_skipped=args.allow_skipped,
        check_source_fingerprint=not args.allow_source_drift,
        require_build_provenance=args.require_build_provenance,
        require_clean_git=args.require_clean_git,
        require_external_run_root=args.require_external_run_root,
    )
    if errors:
        print("Run verification failed:")
        for error in errors:
            print(f"  - {error}")
        return 1
    print(f"Run verification passed: {args.run_dir.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
