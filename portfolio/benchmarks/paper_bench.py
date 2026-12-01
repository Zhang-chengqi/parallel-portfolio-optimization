"""Replicate two OSQP benchmark families from the 2019 public generators.

QP construction follows osqp/osqp_benchmarks at 5c79e870, problem_classes/
portfolio.py and random_qp.py (Apache-2.0). No modelling interface is needed.
Run as python -m portfolio.benchmarks.paper_bench from the project root.
"""
import argparse
import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import scipy
import scipy.sparse as sp

from portfolio.binaries import find_cuosqp_binary
from portfolio.solvers.cuosqp_solver import solve
from portfolio.solvers.full5_problem import build_full5
from portfolio.benchmarks.full5_reference import mosek_solve


SIZES = {"Portfolio": (15, 40, 107, 208, 402), "Random": (70, 187, 503, 972, 1877)}


def make_problem(family, size, seed):
    # Upstream uses NumPy's legacy global RNG for sparse locations and values.
    np.random.seed(seed)
    if family == "Full5":
        return build_full5(size, N=1, seed=seed, global_budget=(0.9, 0.9))
    if family == "Portfolio":
        k = size
        n = 100 * k
        F = sp.random(n, k, density=0.5, data_rvs=np.random.randn, format="csc")
        diagonal = np.random.rand(n) * np.sqrt(k)
        q = np.r_[-np.random.randn(n), np.zeros(k)]
        P = sp.diags(np.r_[2 * diagonal, 2 * np.ones(k)], format="csc")
        A = sp.bmat([[sp.csc_matrix(np.ones((1, n))), sp.csc_matrix((1, k))],
                     [F.T, -sp.eye(k)], [sp.eye(n), sp.csc_matrix((n, k))]], format="csc")
        l = np.r_[1., np.zeros(k + n)]
        u = np.r_[1., np.zeros(k), np.ones(n)]
    elif family == "Random":
        n = size
        m = 10 * n
        G = sp.random(n, n, density=0.15, data_rvs=np.random.randn, format="csc")
        P = (G @ G.T + 0.01 * sp.eye(n)).tocsc()
        q = np.random.randn(n)
        A = sp.random(m, n, density=0.15, data_rvs=np.random.randn, format="csc")
        u = A @ np.random.randn(n) + np.random.rand(m)
        l = np.full(m, -np.inf)
    else:
        raise ValueError(f"Unknown family {family}")
    P.sort_indices()
    A.sort_indices()
    return dict(P=P, q=q, A=A, l=l, u=u, n=len(q), m=len(u))


def run_solver(prob, method):
    if method == "MOSEK":
        return mosek_solve(prob)
    # The native OSQP interface uses a finite sentinel for one-sided bounds.
    result = solve(prob["P"], prob["q"], prob["A"], np.maximum(prob["l"], -1e20),
                   np.minimum(prob["u"], 1e20), gpu=method != "QDLDL",
                   precision="single" if method == "GPU" else "double", return_x=True)
    return result


def summarize_solution(prob, result):
    x = result.get("x")
    if x is None or not np.isfinite(x).all():
        return {}, result["status"]
    x = np.asarray(x, dtype=float)
    ax = prob["A"] @ x
    return dict(objective=float(0.5 * x @ (prob["P"] @ x) + prob["q"] @ x),
                violation=float(max(0, (prob["l"] - ax).max(), (ax - prob["u"]).max()))), result["status"]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def benchmark(output, families, seeds, sizes=None):
    output.mkdir(parents=True, exist_ok=True)
    binaries = {key: sha(find_cuosqp_binary("solver_cli", key)) for key in ("gpu", "cpu", "double")}
    metadata = dict(generator_revision="5c79e870c4bd697383f66f5dff26aea29dc1ebfa",
                    python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                    binary_sha256=binaries, runner_sha256=sha(__file__), cpu=platform.machine(),
                    sizes={f: list(sizes or SIZES[f]) for f in families}, seeds=seeds,
                    cpu_name=next((s.split(":", 1)[1].strip() for s in Path("/proc/cpuinfo").read_text().splitlines()
                                   if s.startswith("model name")), ""), gpu=subprocess.check_output(
                        ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                        text=True).splitlines()[0], iteration_cap=os.getenv("CUOSQP_MAX_ITER", "20000"))
    csv_path = output / "instances.csv"
    with csv_path.open("x", newline="") as stream:
        (output / "environment.json").write_text(json.dumps(metadata, indent=2) + "\n")
        fields = ["family", "size", "seed", "n", "m", "nnz", "method", "status", "iter",
                  "setup_s", "solve_s", "solver_total_s", "wall_s", "objective", "violation"]
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        for family in families:
            for size in sizes or SIZES[family]:
                for seed in seeds:
                    prob = make_problem(family, size, seed)
                    order = ("QDLDL", "GPU") if seed % 2 else ("GPU", "QDLDL")
                    for method in order:
                        result = run_solver(prob, method)
                        metrics, status = summarize_solution(prob, result)
                        row = dict(family=family, size=size, seed=seed, n=prob["n"], m=prob["m"],
                                   nnz=prob["P"].nnz + prob["A"].nnz, method=method, status=status)
                        row.update({k: result[k] for k in fields if k in result})
                        writer.writerow({**row, **metrics})
                        stream.flush()
                print(f"{family} {size} complete", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--family", choices=list(SIZES), action="append")
    parser.add_argument("--sizes", nargs="+", type=int)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(1, 11)))
    args = parser.parse_args()
    if args.sizes and len(args.family or []) != 1:
        parser.error("--sizes requires a single --family")
    benchmark(args.output, args.family or list(SIZES), args.seeds, args.sizes)


if __name__ == "__main__":
    main()

