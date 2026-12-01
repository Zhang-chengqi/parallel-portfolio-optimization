"""Run the seven cuOSQP benchmark families with paired CPU/GPU inputs."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import time

import numpy as np
import scipy

from portfolio.benchmarks.benchmark_problems import FAMILIES, make_problem
from portfolio.benchmarks.paper_bench import sha, summarize_solution
from portfolio.binaries import find_cuosqp_binary
from portfolio.checkpoint import completed_keys, key_for, open_resumable_csv
from portfolio.solvers.cuosqp_solver import solve


SIZES = {
    "Control": (25, 34, 48, 67, 93, 129, 179, 249, 347, 482, 670, 931, 1294, 1799, 2500),
    "Equality": (100, 138, 193, 268, 372, 517, 719, 1000, 1389, 1930, 2682, 3727, 5179, 7196, 10000),
    "Huber": (20, 28, 39, 56, 79, 112, 158, 223, 315, 445, 629, 888, 1254, 1770, 2500),
    "Lasso": (20, 28, 39, 56, 79, 112, 158, 223, 315, 445, 629, 888, 1254, 1770, 2500),
    "Portfolio": (15, 20, 28, 40, 55, 77, 107, 150, 208, 289, 402, 559, 776, 1079, 1500),
    "Random": (70, 97, 135, 187, 260, 362, 503, 700, 972, 1351, 1877, 2609, 3625, 5037, 7000),
    "SVM": (20, 28, 39, 56, 79, 112, 158, 223, 315, 445, 629, 888, 1254, 1770, 2500),
}
FIELDS = ["family", "size", "seed", "n", "m", "nnz", "method", "status", "iter",
          "setup_s", "solve_s", "solver_total_s", "wall_s", "objective", "violation",
          "problem_sha256", "diagnostic", "record_complete"]


def problem_hash(problem):
    digest = hashlib.sha256()
    for name in ("P", "A"):
        matrix = problem[name]
        for values in (np.asarray(matrix.shape, dtype=np.int64), matrix.data,
                       matrix.indices.astype(np.int64), matrix.indptr.astype(np.int64)):
            digest.update(values.tobytes())
    for name in ("q", "l", "u"):
        digest.update(np.asarray(problem[name], dtype=np.float64).tobytes())
    return digest.hexdigest()


def environment(args, sizes):
    return dict(generator_revision="5c79e870c4bd697383f66f5dff26aea29dc1ebfa",
                python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                sizes=sizes, seeds=args.seeds, precision={"QDLDL": "double", "GPU": "single"},
                absolute_tolerance=1e-3, relative_tolerance=1e-3,
                iteration_cap=os.getenv("CUOSQP_MAX_ITER", "4000"), timeout_s=args.timeout,
                check_interval=5, timing_scope="native initialization plus solve",
                cpu_name=next(line.split(":", 1)[1].strip() for line in
                              Path("/proc/cpuinfo").read_text().splitlines() if line.startswith("model name")),
                gpu=subprocess.check_output(["nvidia-smi", "-i", os.environ["CUDA_VISIBLE_DEVICES"],
                      "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"], text=True).strip(),
                binary_sha256={key: sha(find_cuosqp_binary("solver_cli", key)) for key in ("gpu", "cpu")},
                runner_sha256=sha(__file__),
                generator_sha256=sha(Path(__file__).with_name("benchmark_problems.py")),
                threads={name: os.getenv(name) for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")})



def benchmark(args):
    sizes = {family: list(args.sizes or SIZES[family]) for family in args.family or FAMILIES}
    args.output.mkdir(parents=True, exist_ok=True)
    metadata = environment(args, sizes)
    manifest = args.output / "environment.json"
    path = args.output / "instances.csv"
    if args.resume:
        if json.loads(manifest.read_text()) != metadata:
            raise ValueError("Resume source, settings or environment differs from the archived run")
    else:
        if path.exists() or manifest.exists():
            raise FileExistsError("Use a fresh output directory or --resume")
        manifest.write_text(json.dumps(metadata, indent=2)+"\n")
    completed = {row[:4] for row in completed_keys(
        path, ("family", "size", "seed", "method", "record_complete"))}
    handle, writer, _ = open_resumable_csv(path, FIELDS, resume=args.resume)
    with handle:
        for family, dimensions in sizes.items():
            for size in dimensions:
                for seed in args.seeds:
                    methods = ("QDLDL", "GPU") if seed % 2 else ("GPU", "QDLDL")
                    remaining = [method for method in methods if key_for((family, size, seed, method)) not in completed]
                    if not remaining:
                        continue
                    print("generate", family, size, seed, flush=True)
                    try:
                        problem = make_problem(family, size, seed)
                        fingerprint = problem_hash(problem)
                    except (ValueError, MemoryError, np.linalg.LinAlgError) as error:
                        for method in remaining:
                            row = dict(family=family, size=size, seed=seed, method=method,
                                       status="generation_error", diagnostic=str(error), record_complete=1)
                            writer.writerow([row.get(field, "") for field in FIELDS])
                        handle.flush()
                        continue
                    for method in remaining:
                        row = dict(family=family, size=size, seed=seed, n=problem["n"], m=problem["m"],
                                   nnz=problem["P"].nnz+problem["A"].nnz, method=method,
                                   problem_sha256=fingerprint, record_complete=1)
                        print("solve", family, size, seed, method, flush=True)
                        started = time.perf_counter()
                        try:
                            result = solve(problem["P"], problem["q"], problem["A"],
                                           np.maximum(problem["l"], -1e20), np.minimum(problem["u"], 1e20),
                                           gpu=method == "GPU", precision="single" if method == "GPU" else "double",
                                           timeout=args.timeout, return_x=True)
                            quality, status = summarize_solution(problem, result)
                            row.update({field: result[field] for field in FIELDS if field in result})
                            row.update(status=status, **quality)
                        except subprocess.TimeoutExpired:
                            row.update(status="timeout", wall_s=time.perf_counter()-started)
                        except RuntimeError as error:
                            row.update(status="error", wall_s=time.perf_counter()-started, diagnostic=str(error)[:1000])
                        writer.writerow([row.get(field, "") for field in FIELDS])
                        handle.flush()
                        print("saved", family, size, seed, method, row["status"],
                              row.get("solver_total_s", row.get("wall_s")), flush=True)
                print("scale complete", family, size, flush=True)
    print("benchmark complete", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--family", choices=FAMILIES, action="append")
    parser.add_argument("--sizes", nargs="+", type=int)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(1, 11)))
    parser.add_argument("--timeout", type=float, default=3600)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.sizes and len(args.family or []) != 1:
        parser.error("--sizes requires exactly one --family")
    benchmark(args)


if __name__ == "__main__":
    main()
