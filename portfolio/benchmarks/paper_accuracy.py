"""Compare CPU and GPU at tighter tolerances against the same portfolio reference."""
import argparse
import csv
import os
from pathlib import Path

from portfolio.benchmarks.paper_bench import make_problem, summarize_solution
from portfolio.benchmarks.full5_reference import mosek_solve
from portfolio.solvers.cuosqp_solver import solve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--factors", type=int, default=208)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    problem = make_problem("Portfolio", args.factors, args.seed)
    os.environ["CUOSQP_MAX_ITER"] = "20000"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", newline="") as stream:
        fields = ["factors", "seed", "method", "status", "iter", "setup_s", "solve_s",
                  "total_s", "objective", "violation", "relative_gap"]
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        reference = None
        for method in ("MOSEK", "QDLDL", "GPU64"):
            if method == "MOSEK":
                result = mosek_solve(problem)
            else:
                result = solve(problem["P"], problem["q"], problem["A"], problem["l"], problem["u"],
                               gpu=method == "GPU64", precision="double", eps=1e-6, return_x=True)
            metrics, status = summarize_solution(problem, result)
            if method == "MOSEK":
                if status != "optimal":
                    raise RuntimeError(f"Reference status: {status}")
                reference = metrics["objective"]
            gap = abs(metrics["objective"] - reference) / max(abs(reference), 1e-12)
            writer.writerow(dict(factors=args.factors, seed=args.seed, method=method, status=status,
                                 iter=result.get("iter"), setup_s=result["setup_s"], solve_s=result["solve_s"],
                                 total_s=result["setup_s"] + result["solve_s"], relative_gap=gap, **metrics))
            stream.flush()
            print(method, status, flush=True)


if __name__ == "__main__":
    main()
