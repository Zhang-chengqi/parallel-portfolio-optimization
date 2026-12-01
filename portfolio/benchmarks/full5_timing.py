"""Measure MOSEK and structured GPU calls from the same prepared portfolio QP."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import tempfile
import time

import numpy as np
from importlib.metadata import version

from portfolio.benchmarks.full5_gpu_structured import (
    export_problem, parse_solver_status, solver_environment,
)
from portfolio.benchmarks.full5_reference import mosek_solve
from portfolio.binaries import find_cuosqp_binary
from portfolio.methods.portfolio_metrics import holdings_metrics
from portfolio.solvers.full5_problem import build_full5


def structured_call(problem):
    exe = find_cuosqp_binary("full5_gpu_solver", variant="double")
    start = time.perf_counter()
    with tempfile.TemporaryDirectory() as tmp:
        payload, solution = Path(tmp) / "input.bin", Path(tmp) / "solution.bin"
        export_problem(problem, payload, tau=0.2, max_outer=8, dykstra_iter=2000,
                       eps_abs=1e-5, eps_rel=1e-4, feas_tol=1e-5, min_outer=2,
                       inner_check_interval=10, dtype=np.float64)
        exported = time.perf_counter()
        proc = subprocess.run([exe, payload, solution], env=solver_environment(),
                              capture_output=True, text=True, check=True, timeout=3600)
        solved = time.perf_counter()
        x = np.fromfile(solution, dtype=np.float64)
        status = parse_solver_status(proc.stdout)["status"]
    return x, dict(status=status, export_s=exported-start, process_s=solved-exported,
                   total_s=time.perf_counter()-start)


def reference_call(problem):
    start = time.perf_counter()
    result = mosek_solve(problem)
    elapsed = time.perf_counter()-start
    if result["x"] is None:
        raise RuntimeError(result["status"])
    return result["x"], dict(status=result["status"], export_s=0.,
                            process_s=result["solve_s"], total_s=elapsed,
                            setup_s=result["setup_s"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--assets", type=int, default=1000)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    inputs = dict(n_assets=args.assets, N=1, seed=42, global_budget=[0., 0.8],
                  downside_budget=0.000201, a5pair=0.05)
    problem = build_full5(**inputs)
    exe = find_cuosqp_binary("full5_gpu_solver", variant="double")
    gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    metadata = dict(inputs=inputs, repeats=args.repeats, warmup=1,
                    python=platform.python_version(),
                    packages={p: version(p) for p in ("numpy", "scipy", "Mosek")},
                    gpu=subprocess.check_output(["nvidia-smi", "-i", gpu,
                        "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
                        text=True).strip(),
                    cpu=next(s.split(":", 1)[1].strip() for s in Path("/proc/cpuinfo").read_text().splitlines()
                             if s.startswith("model name")),
                    binary_sha256=hashlib.sha256(Path(exe).read_bytes()).hexdigest(),
                    runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    data_sha256=hashlib.sha256(Path("portfolio/data/ff1000_returns.csv").read_bytes()).hexdigest(),
                    timing_scope="Prepared QP to returned primal vector; input construction and metric evaluation outside timing")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", newline="") as stream:
        fields = ["assets", "repeat", "method", "status", "setup_s", "export_s", "process_s",
                  "total_s", "holdings_objective", "original_violation", "qp_violation"]
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        args.output.with_suffix(".json").write_text(json.dumps(metadata, indent=2)+"\n")
        for repeat in range(args.repeats+1):
            order = ("MOSEK", "structured") if repeat % 2 else ("structured", "MOSEK")
            for method in order:
                print("start", repeat, method, flush=True)
                x, timing = (reference_call(problem) if method == "MOSEK" else structured_call(problem))
                quality = holdings_metrics(problem, x)
                if repeat:
                    writer.writerow(dict(assets=args.assets, repeat=repeat, method=method,
                                         **timing, **{k: quality[k] for k in (
                                             "holdings_objective", "original_violation", "qp_violation")}))
                    stream.flush()
                print("done", repeat, method, timing, "violation",
                      quality["original_violation"], flush=True)


if __name__ == "__main__":
    main()
