"""Registry of experiment steps exposed by the command-line runners."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class Experiment:
    name: str
    group: str
    description: str
    profile: str = "main"
    outputs: tuple[str, ...] = ()
    depends_on: tuple[str, ...] = ()


EXPERIMENTS: dict[str, Experiment] = {
    "bench_gpu": Experiment(
        "bench_gpu", "correctness", "7-class GPU stress/correctness benchmark",
        outputs=("cuosqp/gpu_result.csv",),
    ),
    "bench_cpu": Experiment(
        "bench_cpu", "correctness", "7-class CPU reference benchmark",
        outputs=("cuosqp/cpu_result.csv",),
    ),
    "bench_gpu_large": Experiment(
        "bench_gpu_large", "correctness", "Large Control stress benchmark",
        outputs=("cuosqp/gpu_large_result.csv",),
    ),
    "bench_um": Experiment(
        "bench_um", "correctness", "Unified-memory 7-class benchmark",
        outputs=("cuosqp/um_normal_result.csv",),
    ),
    "bench_um_large": Experiment(
        "bench_um_large", "correctness", "Unified-memory large benchmark",
        outputs=("cuosqp/um_large_result.csv",),
    ),
    "compare_all": Experiment(
        "compare_all", "experiments", "MOSEK/cuosqp/PyADMM/ReLU-QP comparison",
        outputs=("portfolio/solver_comparison.csv",),
    ),
    "structure_scan": Experiment(
        "structure_scan", "experiments", "Structure-by-size phase scan",
        outputs=("portfolio/structure_scan.csv",),
    ),
    "form_decomposition": Experiment(
        "form_decomposition", "experiments", "Expanded/proximal and precision decomposition",
        outputs=("portfolio/form_decomposition.csv",),
    ),
    "precision_scan": Experiment(
        "precision_scan", "experiments", "Single-versus-double precision scan",
        outputs=("portfolio/precision_scan.csv",),
    ),
    "prox_large": Experiment(
        "prox_large", "experiments", "Large proximal ADMM comparison",
        outputs=("portfolio/cuosqp_large_scale.csv",),
    ),
    "prox_pair": Experiment(
        "prox_pair", "experiments", "Pair-penalty proximal ADMM convergence",
        outputs=("portfolio/cuosqp_prox_pair.csv",),
    ),
    "full5_reference": Experiment(
        "full5_reference", "full5", "MOSEK reference for full five constraints",
        outputs=("portfolio/full5_reference.csv",),
    ),
    "conformance_reference_N1": Experiment(
        "conformance_reference_N1",
        "conformance",
        "MOSEK conformance reference for N=1",
        profile="conformance",
        outputs=("portfolio/conformance_reference_N1.csv",),
    ),
    "conformance_gpu_N1": Experiment(
        "conformance_gpu_N1",
        "conformance",
        "Structured GPU conformance run for N=1",
        profile="conformance",
        outputs=("portfolio/conformance_gpu_N1.csv",),
    ),
    "conformance_reference_N3": Experiment(
        "conformance_reference_N3",
        "conformance",
        "MOSEK conformance reference for N=3",
        profile="conformance",
        outputs=("portfolio/conformance_reference_N3.csv",),
    ),
    "conformance_gpu_N3": Experiment(
        "conformance_gpu_N3",
        "conformance",
        "Structured GPU conformance run for N=3",
        profile="conformance",
        outputs=("portfolio/conformance_gpu_N3.csv",),
    ),
    "full5_baseline": Experiment(
        "full5_baseline", "full5", "Original cuosqp failure boundary",
        outputs=("portfolio/full5_cuosqp_baseline.csv",),
    ),
    "full5_gpu": Experiment(
        "full5_gpu", "full5", "Structured GPU full-five-constraint solver",
        outputs=("portfolio/full5_gpu_structured.csv",),
        depends_on=("full5_reference",),
    ),
    "full5_speed_repeat": Experiment(
        "full5_speed_repeat", "full5",
        "Paired repeated timing for structured full-five cuosqp",
        outputs=(
            "portfolio/full5_speed_repeat.csv",
            "portfolio/full5_speed_repeat_summary.csv",
        ),
        depends_on=("full5_reference",),
    ),
    "full5_summary": Experiment(
        "full5_summary", "full5", "Summary of full-five-constraint results",
        outputs=(
            "portfolio/full5_summary.csv",
            "portfolio/full5_comparison.csv",
        ),
        depends_on=("full5_reference", "full5_baseline", "full5_gpu"),
    ),
    "full5_constraint_generation": Experiment(
        "full5_constraint_generation", "full5",
        "Exact active-set constraint generation for full5 downside rows",
        profile="cg",
        outputs=(
            "portfolio/full5_constraint_generation.csv",
            "portfolio/full5_constraint_generation.json",
        ),
    ),
    "full5_constraint_generation_hetero": Experiment(
        "full5_constraint_generation_hetero", "full5",
        "Repeated synthetic check that actually exercises constraint cuts",
        profile="cg",
        outputs=(
            "portfolio/full5_constraint_generation_hetero.csv",
            "portfolio/full5_constraint_generation_hetero.json",
        ),
    ),
    "binding_instance_scan": Experiment(
        "binding_instance_scan",
        "full5",
        "MOSEK scan for downside rows that are cut-required in the relaxed QP",
        profile="binding_scan",
        outputs=(
            "portfolio/binding_instance_scan.csv",
            "portfolio/binding_instance_scan.json",
        ),
    ),
    "full5_binding_suite": Experiment(
        "full5_binding_suite",
        "full5",
        "Automatic cut-required instance selection and solver validation",
        profile="binding",
        outputs=("portfolio/full5_binding_suite.json",),
        depends_on=("binding_instance_scan",),
    ),
    "full5_constraint_generation_sequential": Experiment(
        "full5_constraint_generation_sequential",
        "full5",
        "Sequential halfspace-launch baseline for the persistent comparison",
        profile="persistent",
        outputs=(
            "portfolio/full5_constraint_generation_sequential.csv",
            "portfolio/full5_constraint_generation_sequential.json",
        ),
    ),
    "full5_constraint_generation_persistent": Experiment(
        "full5_constraint_generation_persistent",
        "full5",
        "Exact persistent-block halfspace projection with launch-count audit",
        profile="persistent",
        outputs=(
            "portfolio/full5_constraint_generation_persistent.csv",
            "portfolio/full5_constraint_generation_persistent.json",
        ),
    ),
    "full5_constraint_generation_graph": Experiment(
        "full5_constraint_generation_graph",
        "full5",
        "Captured CUDA Graph replay for halfspace projection",
        profile="graph",
        outputs=(
            "portfolio/full5_constraint_generation_graph.csv",
            "portfolio/full5_constraint_generation_graph.json",
        ),
    ),
    "full5_constraint_generation_multiperiod_1": Experiment(
        "full5_constraint_generation_multiperiod_1",
        "full5",
        "Single-period constraint-generation reference",
        profile="multiperiod",
        outputs=(
            "portfolio/full5_constraint_generation_N1.csv",
            "portfolio/full5_constraint_generation_N1.json",
        ),
    ),
    "full5_constraint_generation_multiperiod_3": Experiment(
        "full5_constraint_generation_multiperiod_3",
        "full5",
        "Three-period constraint-generation reference",
        profile="multiperiod",
        outputs=(
            "portfolio/full5_constraint_generation_N3.csv",
            "portfolio/full5_constraint_generation_N3.json",
        ),
    ),
    "full5_box_sequential": Experiment(
        "full5_box_sequential", "full5",
        "Formal single-GPU 10-seed timing for the box-bound full5 path",
        profile="box",
        outputs=(
            "portfolio/full5_box_sequential.csv",
            "portfolio/full5_box_sequential_summary.csv",
        ),
    ),
    "plot_bench": Experiment(
        "plot_bench", "plots", "cuosqp benchmark figures",
        outputs=("figures/fig_runtime_a.pdf",),
        depends_on=("bench_gpu", "bench_cpu"),
    ),
    "plot_correctness": Experiment(
        "plot_correctness", "plots", "Structure correctness figure",
        outputs=("figures/fig_correctness.pdf",),
        depends_on=("structure_scan",),
    ),
    "plot_comparison": Experiment(
        "plot_comparison", "plots", "Solver comparison figures",
        outputs=("figures/fig_comparison_time.pdf",),
        depends_on=("compare_all",),
    ),
    "plot_decomposition": Experiment(
        "plot_decomposition", "plots", "Form/precision decomposition figure",
        outputs=("figures/fig_decomposition.pdf",),
        depends_on=("form_decomposition",),
    ),
    "plot_full5": Experiment(
        "plot_full5", "plots", "Full-five-constraint scaling figure",
        outputs=("figures/fig_full5_scaling.pdf",),
        depends_on=("full5_summary", "full5_speed_repeat"),
    ),
    "plot_phase": Experiment(
        "plot_phase", "plots", "Structure phase map",
        outputs=("figures/fig_phase.pdf",),
        depends_on=("structure_scan",),
    ),
    "plot_precision": Experiment(
        "plot_precision", "plots", "Precision scan figure",
        outputs=("figures/fig_precision.pdf",),
        depends_on=("precision_scan",),
    ),
    "plot_prox": Experiment(
        "plot_prox", "plots", "Proximal ADMM figures",
        outputs=("figures/fig_prox_time.pdf",),
        depends_on=("prox_large", "prox_pair"),
    ),
}


def experiments_in_group(group: str) -> set[str]:
    return {
        name
        for name, experiment in EXPERIMENTS.items()
        if experiment.group == group
    }


def dependency_closure(names: Iterable[str]) -> set[str]:
    """Return selected experiment names plus all transitive dependencies."""
    closure: set[str] = set()
    visiting: set[str] = set()

    def visit(name: str) -> None:
        if name in closure:
            return
        if name in visiting:
            raise ValueError(f"cyclic experiment dependency involving {name!r}")
        visiting.add(name)
        experiment = EXPERIMENTS.get(name)
        if experiment is not None:
            for dependency in experiment.depends_on:
                visit(dependency)
        visiting.remove(name)
        closure.add(name)

    for name in names:
        visit(name)
    return closure


def dependency_order(names: Iterable[str]) -> list[str]:
    """Return dependencies before dependents in deterministic registry order."""
    closure = dependency_closure(names)
    ordered: list[str] = []
    visiting: set[str] = set()

    def visit(name: str) -> None:
        if name in ordered:
            return
        if name in visiting:
            raise ValueError(f"cyclic experiment dependency involving {name!r}")
        visiting.add(name)
        experiment = EXPERIMENTS.get(name)
        if experiment is not None:
            for dependency in experiment.depends_on:
                visit(dependency)
        visiting.remove(name)
        ordered.append(name)

    known = [name for name in EXPERIMENTS if name in closure]
    extras = sorted(closure.difference(known))
    for name in known + extras:
        visit(name)
    return ordered


def describe() -> list[tuple[str, str, str]]:
    return [
        (experiment.name, experiment.group, experiment.description)
        for experiment in EXPERIMENTS.values()
    ]
