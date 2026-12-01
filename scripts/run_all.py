#!/usr/bin/env python3
"""Run experiment profiles and archive outputs in the configured run root."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from functools import lru_cache
import os
import platform
import socket
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Iterable


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from portfolio.binaries import find_cuosqp_binary
from portfolio.instances import instance_family
from portfolio.paths import run_root as default_run_root
from portfolio.provenance import collect_build_provenance
from experiments.registry import EXPERIMENTS, dependency_order


@dataclass
class Step:
    name: str
    command: list[str]
    allowed_returncodes: tuple[int, ...] = (0,)
    env: dict[str, str] = field(default_factory=dict)
    group: str = "experiments"


RESUMABLE_STEPS = {
    "compare_all",
    "structure_scan",
    "form_decomposition",
    "precision_scan",
    "prox_large",
    "prox_pair",
    "full5_reference",
    "full5_baseline",
    "full5_gpu",
}

CPP_STEP_NAMES = {
    "bench_gpu",
    "bench_cpu",
    "bench_gpu_large",
    "bench_um",
    "bench_um_large",
}


def python_module(module: str, *args: str) -> list[str]:
    return [sys.executable, "-m", module, *args]


def result_file(run_dir: Path, name: str) -> str:
    return str(run_dir / "portfolio" / name)


def plot_commands() -> list[Step]:
    script_dir = PROJECT_ROOT / "report" / "scripts"
    if not script_dir.is_dir():
        print("[INFO] report/scripts is not present; plotting steps will be skipped.")
        return []
    modules = [
        "plot_bench",
        "plot_correctness",
        "plot_comparison",
        "plot_decomposition",
        "plot_full5",
        "plot_phase",
        "plot_precision",
        "plot_prox",
    ]
    return [
        Step(
            "plot_" + module.removeprefix("plot_"),
            [sys.executable, str(script_dir / f"{module}.py")],
        )
        for module in modules
    ]


def cpp_benchmark_steps(dry_run: bool = False) -> list[Step]:
    definitions = [
        # The CPU comparison uses double precision. For the large Portfolio
        # instance fp32 shows false convergence on some CUDA stacks, so the
        # formal 7-class GPU benchmark uses the double build as well.
        ("bench_gpu", "bench_gpu", "double", (0,)),
        ("bench_cpu", "bench_cpu", "cpu", (0,)),
        ("bench_gpu_large", "bench_gpu_large", "large", (0, 2)),
        ("bench_um", "bench_gpu", "um", (0,)),
        ("bench_um_large", "bench_gpu_large", "um_large", (0, 2)),
    ]
    steps = []
    for name, binary_name, variant, allowed in definitions:
        try:
            binary = find_cuosqp_binary(binary_name, variant=variant)
        except FileNotFoundError:
            if not dry_run:
                raise
            binary = Path(f"<{variant}>/{binary_name}")
        steps.append(
            Step(
                name,
                [str(binary)],
                allowed_returncodes=allowed,
            )
        )
    return steps


def profile_steps(
    profile: str,
    run_dir: Path,
    dry_run: bool = False,
    include_plots: bool = True,
    only: set[str] | None = None,
    groups: set[str] | None = None,
) -> list[Step]:
    only = only or set()
    groups = groups or set()
    if profile == "smoke":
        steps = [
            Step(
                "compare_smoke",
                python_module(
                    "portfolio.benchmarks.compare_all",
                    "--scales",
                    "10,30",
                    "--runs",
                    "1",
                    "--max-n",
                    "30",
                    "--out",
                    result_file(run_dir, "solver_comparison_smoke.csv"),
                ),
                group="smoke",
            ),
            Step(
                "structure_smoke",
                python_module(
                    "portfolio.benchmarks.structure_scan",
                    "--levels",
                    "sparse,factor,pair",
                    "--ns",
                    "10,30",
                    "--runs",
                    "1",
                    "--max-n",
                    "30",
                    "--out",
                    result_file(run_dir, "structure_scan_smoke.csv"),
                ),
                group="smoke",
            ),
            Step(
                "full5_reference_smoke",
                python_module(
                    "portfolio.benchmarks.full5_reference",
                    "--ns",
                    "5,10",
                    "--runs",
                    "1",
                    "--warmup",
                    "0",
                    "--out",
                    result_file(run_dir, "full5_reference_smoke.csv"),
                ),
                group="smoke",
            ),
            Step(
                "full5_gpu_smoke",
                python_module(
                    "portfolio.benchmarks.full5_gpu_structured",
                    "--ns",
                    "5,10",
                    "--runs",
                    "1",
                    "--warmup",
                    "0",
                    "--out",
                    result_file(run_dir, "full5_gpu_structured_smoke.csv"),
                ),
                group="smoke",
            ),
        ]
        return steps

    if profile == "conformance":
        steps = []
        for periods in (1, 3):
            steps.extend(
                [
                    Step(
                        f"conformance_reference_N{periods}",
                        python_module(
                            "portfolio.benchmarks.full5_reference",
                            "--ns",
                            "5,10,20",
                            "--N",
                            str(periods),
                            "--a5pair",
                            "0.05",
                            "--runs",
                            "1",
                            "--warmup",
                            "0",
                            "--out",
                            result_file(
                                run_dir,
                                f"conformance_reference_N{periods}.csv",
                            ),
                        ),
                        group="conformance",
                    ),
                    Step(
                        f"conformance_gpu_N{periods}",
                        python_module(
                            "portfolio.benchmarks.full5_gpu_structured",
                            "--ns",
                            "5,10,20",
                            "--periods",
                            str(periods),
                            "--a5pair",
                            "0.05",
                            "--runs",
                            "1",
                            "--warmup",
                            "0",
                            "--precision",
                            "double",
                            "--out",
                            result_file(
                                run_dir,
                                f"conformance_gpu_N{periods}.csv",
                            ),
                        ),
                        group="conformance",
                    ),
                ]
            )
        return steps

    if profile == "stress":
        return [
            Step(
                "prox_large_stress",
                python_module(
                    "portfolio.benchmarks.run_large_scale",
                    "--ns",
                    "5000000",
                    "--runs",
                    "3",
                    "--mosek-max-n",
                    "0",
                    "--out",
                    result_file(run_dir, "cuosqp_large_scale_stress.csv"),
                ),
            ),
            Step(
                "full5_reference_stress",
                python_module(
                    "portfolio.benchmarks.full5_reference",
                    "--ns",
                    "800,1000",
                    "--runs",
                    "1",
                    "--warmup",
                    "0",
                    "--out",
                    result_file(run_dir, "full5_reference_stress.csv"),
                ),
            ),
            Step(
                "full5_gpu_stress",
                python_module(
                    "portfolio.benchmarks.full5_gpu_structured",
                    "--ns",
                    "800,1000",
                    "--runs",
                    "1",
                    "--warmup",
                    "0",
                    "--timeout",
                    "3600",
                    "--out",
                    result_file(run_dir, "full5_gpu_structured_stress.csv"),
                ),
            ),
        ]

    if profile == "cg":
        return [
            Step(
                "full5_constraint_generation",
                python_module(
                    "portfolio.benchmarks.full5_constraint_generation",
                    "--ns",
                    "1000",
                    "--seed",
                    "42",
                    "--global-budget-low",
                    "0",
                    "--global-budget-high",
                    "0.80",
                    "--downside-budget",
                    "0.000201",
                    "--a5pair",
                    "0.05",
                    "--dykstra-iter",
                    "20000",
                    "--max-outer",
                    "12",
                    "--eps-abs",
                    "1e-7",
                    "--eps-rel",
                    "1e-6",
                    "--feas-tol",
                    "1e-7",
                    "--max-rounds",
                    "8",
                    "--active-tol",
                    "1e-5",
                    "--timeout",
                    "14400",
                    "--active-diag",
                    "--out",
                    result_file(
                        run_dir, "full5_constraint_generation.csv"
                    ),
                    "--summary-out",
                    result_file(
                        run_dir, "full5_constraint_generation.json"
                    ),
                ),
                group="full5",
            ),
            Step(
                "full5_constraint_generation_hetero",
                python_module(
                    "portfolio.benchmarks.full5_constraint_generation",
                    "--ns",
                    "12",
                    "--seed",
                    "42",
                    "--global-budget-low",
                    "0",
                    "--global-budget-high",
                    "0.80",
                    "--downside-budget",
                    "0.016666666666666666",
                    "--a5pair",
                    "0.05",
                    "--alpha-spread",
                    "2.0",
                    "--dykstra-iter",
                    "20000",
                    "--max-outer",
                    "50",
                    "--eps-abs",
                    "1e-7",
                    "--eps-rel",
                    "1e-6",
                    "--feas-tol",
                    "1e-7",
                    "--max-rounds",
                    "8",
                    "--active-tol",
                    "1e-5",
                    "--timeout",
                    "14400",
                    "--active-diag",
                    "--out",
                    result_file(
                        run_dir, "full5_constraint_generation_hetero.csv"
                    ),
                    "--summary-out",
                    result_file(
                        run_dir, "full5_constraint_generation_hetero.json"
                    ),
                ),
                group="full5",
            ),
        ]

    if profile == "binding_scan":
        binding_instance = instance_family("binding_n20")
        return [
            Step(
                "binding_instance_scan",
                python_module(
                    "portfolio.benchmarks.binding_instance_scan",
                    "--ns",
                    ",".join(str(value) for value in binding_instance["ns"]),
                    "--periods",
                    ",".join(
                        str(value)
                        for value in binding_instance["periods"]
                    ),
                    "--seeds",
                    str(binding_instance["seed"]),
                    "--alpha-spreads",
                    ",".join(
                        str(value)
                        for value in binding_instance["alpha_spreads"]
                    ),
                    "--downside-budgets",
                    ",".join(
                        str(value)
                        for value in binding_instance["downside_budgets"]
                    ),
                    "--global-budget-per-asset-highs",
                    ",".join(
                        str(value)
                        for value in binding_instance[
                            "global_budget_per_asset_highs"
                        ]
                    ),
                    "--a5pair",
                    str(binding_instance["a5pair"]),
                    "--active-tol",
                    str(binding_instance["active_tol"]),
                    "--out",
                    result_file(run_dir, "binding_instance_scan.csv"),
                    "--summary-out",
                    result_file(run_dir, "binding_instance_scan.json"),
                ),
                group="full5",
            )
        ]

    if profile == "binding":
        binding_instance = instance_family("binding_n20")
        return [
            Step(
                "binding_instance_scan",
                python_module(
                    "portfolio.benchmarks.binding_instance_scan",
                    "--ns",
                    ",".join(str(value) for value in binding_instance["ns"]),
                    "--periods",
                    ",".join(
                        str(value)
                        for value in binding_instance["periods"]
                    ),
                    "--seeds",
                    str(binding_instance["seed"]),
                    "--alpha-spreads",
                    ",".join(
                        str(value)
                        for value in binding_instance["alpha_spreads"]
                    ),
                    "--downside-budgets",
                    ",".join(
                        str(value)
                        for value in binding_instance["downside_budgets"]
                    ),
                    "--global-budget-per-asset-highs",
                    ",".join(
                        str(value)
                        for value in binding_instance[
                            "global_budget_per_asset_highs"
                        ]
                    ),
                    "--a5pair",
                    str(binding_instance["a5pair"]),
                    "--active-tol",
                    str(binding_instance["active_tol"]),
                    "--out",
                    result_file(run_dir, "binding_instance_scan.csv"),
                    "--summary-out",
                    result_file(run_dir, "binding_instance_scan.json"),
                ),
                group="full5",
            ),
            Step(
                "full5_binding_suite",
                python_module(
                    "portfolio.benchmarks.full5_binding_suite",
                    "--scan-summary",
                    result_file(run_dir, "binding_instance_scan.json"),
                    "--ns",
                    ",".join(str(value) for value in binding_instance["ns"]),
                    "--periods",
                    ",".join(
                        str(value)
                        for value in binding_instance["periods"]
                    ),
                    "--target-cut-fraction",
                    str(binding_instance["target_cut_fraction"]),
                    "--max-candidates",
                    str(binding_instance["max_candidates"]),
                    "--max-outer",
                    "100",
                    "--out-dir",
                    str(run_dir / "portfolio" / "binding"),
                    "--summary-out",
                    result_file(run_dir, "full5_binding_suite.json"),
                ),
                group="full5",
            ),
        ]

    if profile == "persistent":
        common = [
            "--ns",
            "1000",
            "--seed",
            "42",
            "--global-budget-low",
            "0",
            "--global-budget-high",
            "0.80",
            "--downside-budget",
            "0.000201",
            "--a5pair",
            "0.05",
            "--dykstra-iter",
            "20000",
            "--max-outer",
            "12",
            "--eps-abs",
            "1e-7",
            "--eps-rel",
            "1e-6",
            "--feas-tol",
            "1e-7",
            "--max-rounds",
            "8",
            "--active-tol",
            "1e-5",
            "--timeout",
            "14400",
            "--active-diag",
        ]
        return [
            Step(
                "full5_constraint_generation_sequential",
                python_module(
                    "portfolio.benchmarks.full5_constraint_generation",
                    *common,
                    "--profile",
                    "--out",
                    result_file(
                        run_dir,
                        "full5_constraint_generation_sequential.csv",
                    ),
                    "--summary-out",
                    result_file(
                        run_dir,
                        "full5_constraint_generation_sequential.json",
                    ),
                ),
                group="full5",
            ),
            Step(
                "full5_constraint_generation_persistent",
                python_module(
                    "portfolio.benchmarks.full5_constraint_generation",
                    *common,
                    "--persistent",
                    "--profile",
                    "--out",
                    result_file(
                        run_dir,
                        "full5_constraint_generation_persistent.csv",
                    ),
                    "--summary-out",
                    result_file(
                        run_dir,
                        "full5_constraint_generation_persistent.json",
                    ),
                ),
                group="full5",
            ),
        ]

    if profile == "graph":
        common = [
            "--ns",
            "1000",
            "--seed",
            "42",
            "--global-budget-low",
            "0",
            "--global-budget-high",
            "0.80",
            "--downside-budget",
            "0.000201",
            "--a5pair",
            "0.05",
            "--dykstra-iter",
            "20000",
            "--max-outer",
            "12",
            "--eps-abs",
            "1e-7",
            "--eps-rel",
            "1e-6",
            "--feas-tol",
            "1e-7",
            "--max-rounds",
            "8",
            "--active-tol",
            "1e-5",
            "--timeout",
            "14400",
            "--active-diag",
        ]
        return [
            Step(
                "full5_constraint_generation_sequential",
                python_module(
                    "portfolio.benchmarks.full5_constraint_generation",
                    *common,
                    "--profile",
                    "--out",
                    result_file(
                        run_dir,
                        "full5_constraint_generation_sequential.csv",
                    ),
                    "--summary-out",
                    result_file(
                        run_dir,
                        "full5_constraint_generation_sequential.json",
                    ),
                ),
                group="full5",
            ),
            Step(
                "full5_constraint_generation_graph",
                python_module(
                    "portfolio.benchmarks.full5_constraint_generation",
                    *common,
                    "--graph",
                    "--profile",
                    "--out",
                    result_file(
                        run_dir,
                        "full5_constraint_generation_graph.csv",
                    ),
                    "--summary-out",
                    result_file(
                        run_dir,
                        "full5_constraint_generation_graph.json",
                    ),
                ),
                group="full5",
            ),
        ]

    if profile == "multiperiod":
        multiperiod_instance = instance_family("multiperiod_n100")
        common = [
            "--ns",
            str(multiperiod_instance["points"][0]["n"]),
            "--seed",
            str(multiperiod_instance["points"][0]["seed"]),
            "--global-budget-low",
            str(multiperiod_instance["global_budget_low"]),
            "--downside-budget",
            str(multiperiod_instance["downside_budget"]),
            "--a5pair",
            str(multiperiod_instance["a5pair"]),
            "--dykstra-iter",
            "20000",
            "--max-outer",
            "12",
            "--eps-abs",
            "1e-7",
            "--eps-rel",
            "1e-6",
            "--feas-tol",
            "1e-7",
            "--max-rounds",
            "8",
            "--active-tol",
            "1e-5",
            "--timeout",
            "14400",
            "--active-diag",
        ]
        return [
            Step(
                "full5_constraint_generation_multiperiod_1",
                python_module(
                    "portfolio.benchmarks.full5_constraint_generation",
                    *common,
                    "--periods",
                    "1",
                    "--global-budget-high",
                    str(
                        multiperiod_instance["global_budget_high"]["1"]
                    ),
                    "--out",
                    result_file(
                        run_dir,
                        "full5_constraint_generation_N1.csv",
                    ),
                    "--summary-out",
                    result_file(
                        run_dir,
                        "full5_constraint_generation_N1.json",
                    ),
                ),
                group="full5",
            ),
            Step(
                "full5_constraint_generation_multiperiod_3",
                python_module(
                    "portfolio.benchmarks.full5_constraint_generation",
                    *common,
                    "--periods",
                    "3",
                    "--global-budget-high",
                    str(
                        multiperiod_instance["global_budget_high"]["3"]
                    ),
                    "--out",
                    result_file(
                        run_dir,
                        "full5_constraint_generation_N3.csv",
                    ),
                    "--summary-out",
                    result_file(
                        run_dir,
                        "full5_constraint_generation_N3.json",
                    ),
                ),
                group="full5",
            ),
        ]

    if profile == "box":
        return [
            Step(
                "full5_box_sequential",
                python_module(
                    "portfolio.benchmarks.full5_speed_repeat",
                    "--ns",
                    "500,750,1000",
                    "--seeds",
                    "42,43,44,45,46,47,48,49,50,51",
                    "--runs",
                    "10",
                    "--warmup",
                    "0",
                    "--precision",
                    "double",
                    "--dykstra-iter",
                    "2000",
                    "--timeout",
                    "14400",
                    "--out",
                    result_file(run_dir, "full5_box_sequential.csv"),
                    "--summary-out",
                    result_file(
                        run_dir, "full5_box_sequential_summary.csv"
                    ),
                ),
                group="full5",
            )
        ]

    if profile != "main":
        raise ValueError(f"unknown profile {profile!r}")

    main_instance = instance_family("main_ff5_n1000")
    main_point = main_instance["points"][0]
    main_values = {
        "n": str(main_point["n"]),
        "N": str(main_point["N"]),
        "seed": str(main_point["seed"]),
        "global_low": str(main_instance["global_budget_low"]),
        "global_high": str(main_instance["global_budget_high"]),
        "downside": str(main_instance["downside_budget"]),
        "a5pair": str(main_instance["a5pair"]),
    }

    run_cpp = (
        (not only and not groups)
        or bool(only & CPP_STEP_NAMES)
        or "correctness" in groups
    )
    steps = cpp_benchmark_steps(dry_run=dry_run) if run_cpp else []
    steps.extend(
        [
            Step(
                "compare_all",
                python_module(
                    "portfolio.benchmarks.compare_all",
                    "--scales",
                    "10,30,50,100,200,300,500,1000,1500,2000",
                    "--runs",
                    "10",
                    "--max-n",
                    "2000",
                    "--out",
                    result_file(run_dir, "solver_comparison.csv"),
                ),
            ),
            Step(
                "structure_scan",
                python_module(
                    "portfolio.benchmarks.structure_scan",
                    "--runs",
                    "10",
                    "--max-n",
                    "500000",
                    "--out",
                    result_file(run_dir, "structure_scan.csv"),
                ),
            ),
            Step(
                "form_decomposition",
                python_module(
                    "portfolio.benchmarks.form_decomposition",
                    "--ns",
                    "100,200,500,1000,1500,2000",
                    "--runs",
                    "10",
                    "--max-n",
                    "2000",
                    "--out",
                    result_file(run_dir, "form_decomposition.csv"),
                ),
            ),
            Step(
                "precision_scan",
                python_module(
                    "portfolio.benchmarks.precision_scan",
                    "--runs",
                    "10",
                    "--max-n",
                    "1000000",
                    "--out",
                    result_file(run_dir, "precision_scan.csv"),
                ),
            ),
            Step(
                "prox_large",
                python_module(
                    "portfolio.benchmarks.run_large_scale",
                    "--ns",
                    "5000,10000,50000,100000,500000,1000000,2000000",
                    "--runs",
                    "10",
                    "--mosek-max-n",
                    "1000000",
                    "--out",
                    result_file(run_dir, "cuosqp_large_scale.csv"),
                ),
            ),
            Step(
                "prox_pair",
                python_module(
                    "portfolio.benchmarks.run_prox_pair",
                    "--ns",
                    "50,100,200,300,500",
                    "--runs",
                    "10",
                    "--timeout",
                    "1800",
                    "--out",
                    result_file(run_dir, "cuosqp_prox_pair.csv"),
                ),
            ),
            Step(
                "full5_reference",
                python_module(
                    "portfolio.benchmarks.full5_reference",
                    "--ns",
                    main_values["n"],
                    "--N",
                    main_values["N"],
                    "--a5pair",
                    main_values["a5pair"],
                    "--downside-budget",
                    main_values["downside"],
                    "--global-budget-low",
                    main_values["global_low"],
                    "--global-budget-high",
                    main_values["global_high"],
                    "--runs",
                    "10",
                    "--large-n-threshold",
                    "100000",
                    "--large-runs",
                    "10",
                    "--large-warmup",
                    "1",
                    "--out",
                    result_file(run_dir, "full5_reference.csv"),
                ),
            ),
            Step(
                "full5_baseline",
                python_module(
                    "portfolio.benchmarks.full5_cuosqp_baseline",
                    "--ns",
                    main_values["n"],
                    "--N",
                    main_values["N"],
                    "--a5pair",
                    main_values["a5pair"],
                    "--downside-budget",
                    main_values["downside"],
                    "--global-budget-low",
                    main_values["global_low"],
                    "--global-budget-high",
                    main_values["global_high"],
                    "--precision",
                    "double",
                    "--timeout",
                    "3600",
                    "--out",
                    result_file(run_dir, "full5_cuosqp_baseline.csv"),
                ),
            ),
            Step(
                "full5_gpu",
                python_module(
                    "portfolio.benchmarks.full5_gpu_structured",
                    "--ns",
                    main_values["n"],
                    "--periods",
                    main_values["N"],
                    "--a5pair",
                    main_values["a5pair"],
                    "--downside-budget",
                    main_values["downside"],
                    "--global-budget-low",
                    main_values["global_low"],
                    "--global-budget-high",
                    main_values["global_high"],
                    "--runs",
                    "10",
                    "--large-n-threshold",
                    "100000",
                    "--large-runs",
                    "10",
                    "--large-warmup",
                    "1",
                    "--timeout",
                    "3600",
                    "--precision",
                    "double",
                    "--dykstra-iter",
                    "2000",
                    "--feas-tol",
                    "1e-5",
                    "--gap-tol",
                    "1e-4",
                    "--out",
                    result_file(run_dir, "full5_gpu_structured.csv"),
                ),
            ),
            Step(
                "full5_speed_repeat",
                python_module(
                    "portfolio.benchmarks.full5_speed_repeat",
                    "--ns",
                    main_values["n"],
                    "--seeds",
                    main_values["seed"],
                    "--periods",
                    main_values["N"],
                    "--a5pair",
                    main_values["a5pair"],
                    "--downside-budget",
                    main_values["downside"],
                    "--global-budget-low",
                    main_values["global_low"],
                    "--global-budget-high",
                    main_values["global_high"],
                    "--runs",
                    "10",
                    "--warmup",
                    "1",
                    "--precision",
                    "double",
                    "--dykstra-iter",
                    "2000",
                    "--timeout",
                    "1800",
                    "--feas-tol",
                    "1e-5",
                    "--gap-tol",
                    "1e-4",
                    "--out",
                    result_file(run_dir, "full5_speed_repeat.csv"),
                    "--summary-out",
                    result_file(run_dir, "full5_speed_repeat_summary.csv"),
                    "--overwrite",
                ),
            ),
            Step(
                "full5_summary",
                python_module(
                    "portfolio.benchmarks.full5_summary",
                    "--out",
                    result_file(run_dir, "full5_summary.csv"),
                    "--comparison-out",
                    result_file(run_dir, "full5_comparison.csv"),
                ),
            ),
        ]
    )
    if include_plots:
        steps.extend(plot_commands())
    return steps


def command_output(command: list[str], timeout: float = 10.0) -> str | None:
    try:
        return subprocess.check_output(
            command,
            cwd=PROJECT_ROOT,
            text=True,
            stderr=subprocess.STDOUT,
            timeout=timeout,
        ).strip()
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return None


def fingerprint_input_paths() -> list[Path]:
    """Return the files that define an experiment source/data snapshot."""
    suffixes = {
        ".py",
        ".c",
        ".cu",
        ".h",
        ".sh",
        ".txt",
        ".toml",
        ".csv",
        ".ini",
        ".in",
        ".cmake",
    }
    # Only inputs that can change a numeric result belong to the fingerprint:
    # the problem builder, the solver, the experiment registry, and the two
    # orchestration scripts that define the experiment commands and the build.
    # Report, verification, audit and validation-wrapper scripts are deliberately
    # excluded, so editing them cannot invalidate an unchanged snapshot.
    included_roots = (
        "portfolio",
        "experiments",
        "cuosqp",
    )
    included_scripts = (
        "scripts/run_all.py",
        "scripts/build.py",
    )
    top_level_files = ("requirements.txt", "pytest.ini", "pyproject.toml")
    excluded_parts = {
        ".git",
        ".codex",
        "__pycache__",
        ".pytest_cache",
        "temp",
        "temp_file",
        "build",
        "build_double",
        "build_linux",
        "results",
        "figures",
    }
    paths: set[Path] = set()
    for relative_root in included_roots:
        root = PROJECT_ROOT / relative_root
        if not root.exists():
            continue
        if root.is_file():
            paths.add(root)
        else:
            paths.update(path for path in root.rglob("*") if path.is_file())
    for relative_path in included_scripts:
        path = PROJECT_ROOT / relative_path
        if path.is_file():
            paths.add(path)
    for relative_path in top_level_files:
        path = PROJECT_ROOT / relative_path
        if path.is_file():
            paths.add(path)

    selected = []
    for path in sorted(paths, key=lambda item: item.relative_to(PROJECT_ROOT).as_posix()):
        relative_parts = path.relative_to(PROJECT_ROOT).parts
        if any(part in excluded_parts for part in relative_parts):
            continue
        # CMake build trees are generated artifacts and must not affect the
        # source fingerprint.  Apply the prefix only to directory components so
        # versioned helpers such as scripts/build.py remain covered.
        if any(part.startswith("build") for part in relative_parts[:-1]):
            continue
        if path.name in {"qdldl_types.h", "qdldl_version.h"}:
            continue
        is_instance_manifest = (
            path.relative_to(PROJECT_ROOT).as_posix()
            == "portfolio/data/instance_manifest.json"
        )
        if (path.name != "CMakeLists.txt" and path.suffix not in suffixes
                and not is_instance_manifest):
            continue
        selected.append(path)
    return selected


def fingerprint_bytes(path: Path) -> bytes:
    """Read a fingerprint input with text line endings normalized to LF.

    The fingerprint must be identical whether the repository was checked out
    on Windows (CRLF) or Linux (LF).  Without this normalization the same
    revision records different provenance on two machines.  Binary inputs are
    hashed verbatim.
    """
    data = path.read_bytes()
    if b"\x00" in data[:8192]:
        return data
    return data.replace(b"\r\n", b"\n").replace(b"\r", b"\n")


@lru_cache(maxsize=1)
def project_fingerprint() -> str:
    digest = hashlib.sha256()
    for path in fingerprint_input_paths():
        try:
            digest.update(path.relative_to(PROJECT_ROOT).as_posix().encode())
            digest.update(fingerprint_bytes(path))
        except OSError:
            continue
    return digest.hexdigest()


def package_version(name: str) -> str | None:
    metadata = command_output(
        [
            sys.executable,
            "-c",
            (
                "import importlib.metadata as metadata\n"
                f"print(metadata.version({name!r}))"
            ),
        ]
    )
    if metadata:
        return metadata
    if name == "mosek":
        return command_output(
            [
                sys.executable,
                "-c",
                (
                    "import mosek\n"
                    "value = getattr(mosek, '__version__', None)\n"
                    "if value is None:\n"
                    "    try:\n"
                    "        value = mosek.Env.getversion()\n"
                    "    except Exception:\n"
                    "        env = mosek.Env()\n"
                    "        try:\n"
                    "            value = env.getversion()\n"
                    "        finally:\n"
                    "            env.dispose()\n"
                    "print(value if value is not None else '')\n"
                ),
            ]
        )
    if importlib.util.find_spec(name) is None:
        return None
    return command_output(
        [
            sys.executable,
            "-c",
            f"import {name}; print(getattr({name}, '__version__', ''))",
        ]
    )


def collect_environment() -> dict:
    git_commit = command_output(
        [
            "git",
            "-c",
            f"safe.directory={PROJECT_ROOT.as_posix()}",
            "-C",
            str(PROJECT_ROOT),
            "rev-parse",
            "HEAD",
        ]
    )
    git_status = command_output(
        [
            "git",
            "-c",
            f"safe.directory={PROJECT_ROOT.as_posix()}",
            "-C",
            str(PROJECT_ROOT),
            "status",
            "--short",
        ]
    )
    git_status_text = git_status or ""
    return {
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python": sys.version,
        "git_commit": git_commit,
        "git_dirty": bool(git_status_text),
        "git_status_sha256": hashlib.sha256(
            git_status_text.encode("utf-8")
        ).hexdigest(),
        "git_status_lines": len(git_status_text.splitlines()),
        "gpu": command_output(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.total,compute_cap",
                "--format=csv,noheader",
            ]
        ),
        "gpu_driver": command_output(
            [
                "nvidia-smi",
                "--query-gpu=driver_version",
                "--format=csv,noheader",
            ]
        ),
        "cuda_toolkit": command_output(["nvcc", "--version"]),
        "mosek": package_version("mosek") or "unavailable",
        "packages": {
            name: package_version(name)
            for name in ("numpy", "scipy", "torch", "matplotlib")
        },
        "build": collect_build_provenance(),
    }


def write_manifest(path: Path, manifest: dict) -> None:
    path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def step_state_path(run_dir: Path, step_name: str) -> Path:
    return run_dir / "state" / f"{step_name}.json"


def matching_step_state(run_dir: Path, step_name: str, command=None):
    """Reuse rows only when both the numeric inputs and command agree."""
    path = step_state_path(run_dir, step_name)
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(state, dict):
        return None
    if state.get("project_fingerprint") != project_fingerprint():
        return None
    if command is not None:
        previous = state.get("command")
        if not isinstance(previous, list):
            return None
        # --resume changes execution strategy, not the generated instance.
        if ([item for item in previous if item != "--resume"]
                != [item for item in command if item != "--resume"]):
            return None
    return state


def step_is_complete(run_dir: Path, step_name: str, command=None) -> bool:
    metadata = EXPERIMENTS.get(step_name)
    if metadata is not None and metadata.outputs:
        if any(not (run_dir / output).exists() for output in metadata.outputs):
            return False
    state = matching_step_state(run_dir, step_name, command)
    return state is not None and state.get("status") == "ok"


def write_step_state(
    run_dir: Path,
    step: Step,
    ok: bool,
    elapsed: float,
    log_path: Path,
) -> None:
    path = step_state_path(run_dir, step.name)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "name": step.name,
        "group": step.group,
        "status": "ok" if ok else "failed",
        "command": step.command,
        "elapsed_s": elapsed,
        "log": str(log_path),
        "project_fingerprint": project_fingerprint(),
        "git_commit": command_output(
            [
                "git",
                "-c",
                f"safe.directory={PROJECT_ROOT.as_posix()}",
                "-C",
                str(PROJECT_ROOT),
                "rev-parse",
                "HEAD",
            ]
        ),
        "git_dirty": bool(
            command_output(
                [
                    "git",
                    "-c",
                    f"safe.directory={PROJECT_ROOT.as_posix()}",
                    "-C",
                    str(PROJECT_ROOT),
                    "status",
                    "--short",
                ]
            )
        ),
        "finished_at": datetime.now().isoformat(timespec="seconds"),
    }
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def stream_command(
    step: Step,
    env: dict[str, str],
    log_path: Path,
    dry_run: bool,
) -> tuple[bool, float]:
    started = time.perf_counter()
    print("\n" + "=" * 72)
    print(f"[{step.name}]")
    print("+ " + " ".join(step.command), flush=True)
    if dry_run:
        return True, 0.0

    with open(log_path, "w", encoding="utf-8") as log:
        try:
            process = subprocess.Popen(
                step.command,
                cwd=PROJECT_ROOT,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                errors="replace",
                bufsize=1,
            )
        except OSError as exc:
            message = f"failed to start: {exc}\n"
            print(message, end="")
            log.write(message)
            return False, time.perf_counter() - started

        assert process.stdout is not None
        try:
            for line in process.stdout:
                print(line, end="")
                log.write(line)
            returncode = process.wait()
        except KeyboardInterrupt:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            raise

    elapsed = time.perf_counter() - started
    ok = returncode in step.allowed_returncodes
    print(
        f"[{step.name}] returncode={returncode} elapsed={elapsed:.2f}s",
        flush=True,
    )
    return ok, elapsed


def selected_steps(
    steps: Iterable[Step],
    only: set[str],
    groups: set[str],
    include_dependencies: bool = True,
) -> list[Step]:
    available = {step.name: step for step in steps}
    known_groups = {
        EXPERIMENTS[step.name].group if step.name in EXPERIMENTS else step.group
        for step in available.values()
    }
    unknown_only = sorted(only - available.keys())
    if unknown_only:
        raise ValueError(
            f"unknown --only experiment(s): {', '.join(unknown_only)}"
        )
    unknown_groups = sorted(groups - known_groups)
    if unknown_groups:
        raise ValueError(f"unknown --group(s): {', '.join(unknown_groups)}")

    requested = []
    for step in available.values():
        metadata = EXPERIMENTS.get(step.name)
        group = metadata.group if metadata else step.group
        if only and step.name not in only:
            continue
        if groups and group not in groups:
            continue
        requested.append(step.name)

    if (only or groups) and not requested:
        raise ValueError("experiment selection matched no steps")
    if not include_dependencies or (not only and not groups):
        return [available[name] for name in requested]

    ordered_names = dependency_order(requested)
    missing = [
        name for name in ordered_names
        if name in EXPERIMENTS and name not in available
    ]
    if missing:
        raise ValueError(
            "selected steps require experiment(s) unavailable in this "
            f"profile: {', '.join(missing)}"
        )
    return [available[name] for name in ordered_names if name in available]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--profile",
        choices=(
            "smoke",
            "conformance",
            "main",
            "stress",
            "cg",
            "binding_scan",
            "binding",
            "box",
            "persistent",
            "graph",
            "multiperiod",
        ),
        default="main",
        help="experiment profile; use 'smoke' explicitly for quick checks",
    )
    parser.add_argument("--run-root", default=None)
    parser.add_argument(
        "--run-id",
        default=None,
        help="result directory name; defaults to the selected profile",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="reuse an existing run and skip already completed tasks",
    )
    parser.add_argument(
        "--overwrite",
        "--force",
        action="store_true",
        dest="overwrite",
        help="rerun selected tasks and overwrite their outputs",
    )
    parser.add_argument("--skip-build", action="store_true")
    parser.add_argument("--gpu", default=None)
    parser.add_argument("--only", default=None)
    parser.add_argument("--group", default=None)
    parser.add_argument(
        "--no-deps",
        action="store_true",
        help="run only explicitly selected steps without dependency expansion",
    )
    parser.add_argument("--skip-plots", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    run_root = (
        Path(args.run_root).expanduser().resolve()
        if args.run_root
        else default_run_root()
    )
    run_id = args.run_id or args.profile
    run_dir = run_root / run_id
    if run_dir.exists() and not (args.resume or args.overwrite):
        raise SystemExit(
            f"{run_dir} already exists; pass --resume to continue or "
            "--overwrite to rerun"
        )

    if not args.dry_run:
        for subdir in ("cuosqp", "portfolio", "figures", "logs", "state"):
            (run_dir / subdir).mkdir(parents=True, exist_ok=True)

    only = {item for item in (args.only or "").split(",") if item}
    groups = {item for item in (args.group or "").split(",") if item}
    build_step = (
        None
        if args.skip_build
        else Step(
            "build",
            [sys.executable, str(PROJECT_ROOT / "scripts" / "build.py")],
        )
    )

    child_env = os.environ.copy()
    child_env["DYAN_RUN_ID"] = run_id
    child_env["DYAN_RUN_ROOT"] = str(run_root)
    child_env["DYAN_RUN_DIR"] = str(run_dir)
    child_env["CUOSQP_RESULTS_DIR"] = str(run_dir / "cuosqp")
    child_env["MPLBACKEND"] = "Agg"
    child_env["PYTHONPATH"] = (
        str(PROJECT_ROOT)
        + os.pathsep
        + child_env.get("PYTHONPATH", "")
    ).rstrip(os.pathsep)
    if args.gpu is not None:
        child_env["CUDA_VISIBLE_DEVICES"] = args.gpu
        child_env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

    manifest = {
        "manifest_schema_version": 2,
        "run_id": run_id,
        "profile": args.profile,
        "run_dir": str(run_dir),
        "run_root": str(run_root),
        "run_root_outside_project": not run_root.is_relative_to(PROJECT_ROOT),
        "command": sys.argv,
        "selected_gpus": args.gpu,
        "environment": collect_environment(),
        "project_fingerprint": project_fingerprint(),
        "steps": [],
    }
    manifest_path = run_dir / "manifest.json"
    if not args.dry_run:
        write_manifest(manifest_path, manifest)

    failed = False
    step_number = 1

    def run_step(step: Step) -> bool:
        nonlocal failed, step_number
        metadata = EXPERIMENTS.get(step.name)
        if metadata is not None:
            step.group = metadata.group
        if (args.resume and not args.overwrite and step.name in RESUMABLE_STEPS
                and matching_step_state(run_dir, step.name, step.command) is not None):
            if "--resume" not in step.command:
                step.command.append("--resume")
        step_env = child_env.copy()
        step_env.update(step.env)
        log_path = run_dir / "logs" / f"{step_number:02d}_{step.name}.log"
        if args.resume and not args.overwrite and step_is_complete(
            run_dir, step.name, command=step.command
        ):
            print(f"\n[reuse] {step.name}: completed state found")
            completed_state = matching_step_state(run_dir, step.name, step.command)
            manifest["steps"].append(
                {
                    "name": step.name,
                    "command": step.command,
                    "returncode_ok": True,
                    "elapsed_s": completed_state.get("elapsed_s", 0.0),
                    "log": completed_state.get("log", str(log_path)),
                    "project_fingerprint": completed_state["project_fingerprint"],
                    "reused": True,
                }
            )
            if not args.dry_run:
                write_manifest(manifest_path, manifest)
            step_number += 1
            return True
        ok, elapsed = stream_command(step, step_env, log_path, args.dry_run)
        manifest["steps"].append(
            {
                "name": step.name,
                "command": step.command,
                "returncode_ok": ok,
                "elapsed_s": elapsed,
                "log": str(log_path),
            }
        )
        if not args.dry_run:
            write_step_state(run_dir, step, ok, elapsed, log_path)
            write_manifest(manifest_path, manifest)
        if not ok:
            failed = True
        step_number += 1
        return ok

    if args.dry_run:
        if build_step is not None:
            run_step(build_step)
        for step in selected_steps(
            profile_steps(
                args.profile,
                run_dir,
                dry_run=True,
                include_plots=not args.skip_plots,
                only=only,
                groups=groups,
            ),
            only,
            groups,
            include_dependencies=not args.no_deps,
        ):
            run_step(step)
    else:
        if build_step is not None:
            build_ok = run_step(build_step)
            if not build_ok:
                manifest["completed_at"] = datetime.now().isoformat(timespec="seconds")
                manifest["failed"] = True
                write_manifest(manifest_path, manifest)
                print("\nBuild failed; experiment steps were not started.")
                return 1
            # The initial manifest is written before the build step so that a
            # failed build is still auditable.  Refresh provenance now that
            # build.py has written the compiler recipe and binary hashes.
            manifest["environment"] = collect_environment()
            manifest["project_fingerprint"] = project_fingerprint()
            if not args.dry_run:
                write_manifest(manifest_path, manifest)
        for step in selected_steps(
            profile_steps(
                args.profile,
                run_dir,
                dry_run=False,
                include_plots=not args.skip_plots,
                only=only,
                groups=groups,
            ),
            only,
            groups,
            include_dependencies=not args.no_deps,
        ):
            run_step(step)

    manifest["completed_at"] = datetime.now().isoformat(timespec="seconds")
    manifest["failed"] = failed
    if not args.dry_run:
        write_manifest(manifest_path, manifest)
    print(f"\nResults: {run_dir}")
    print(f"Manifest: {manifest_path}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
