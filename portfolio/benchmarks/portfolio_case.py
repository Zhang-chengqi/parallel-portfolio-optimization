"""Compare portfolio holdings from a five-constraint model or a factor model."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from portfolio.benchmarks.full5_reference import mosek_solve
from portfolio.benchmarks.full5_gpu_structured import export_problem, parse_solver_status, solver_environment
from portfolio.benchmarks.paper_bench import make_problem, summarize_solution
from portfolio.binaries import find_cuosqp_binary
from portfolio.solvers.cuosqp_solver import solve
from portfolio.solvers.full5_problem import build_full5


def solve_structured(problem):
    exe = find_cuosqp_binary("full5_gpu_solver", variant="double")
    with tempfile.TemporaryDirectory() as tmp:
        payload = Path(tmp) / "problem.bin"
        solution = Path(tmp) / "solution.bin"
        export_problem(problem, payload, tau=0.2, max_outer=500, dykstra_iter=2000,
                       eps_abs=1e-7, eps_rel=1e-6, feas_tol=1e-7, min_outer=2,
                       inner_check_interval=10, dtype=np.float64)
        run = subprocess.run([exe, payload, solution], env=solver_environment(),
                             capture_output=True, text=True, check=True, timeout=600)
        status = parse_solver_status(run.stdout)
        x = np.fromfile(solution, dtype=np.float64)
        if x.size != problem["n"]:
            raise ValueError("Structured solver returned an incomplete solution")
        return {"status": status["status"], "x": x}


def solve_gpu(problem, rho=0.1, sigma=1e-4):
    return solve(problem["P"], problem["q"], problem["A"], problem["l"], problem["u"],
                 gpu=True, precision="double", rho=rho, sigma=sigma, eps=1e-6, return_x=True)


def five_asset_case():
    inputs = dict(n_assets=5, N=1, months=240, seed=42, alpha=[0.8, 0.9, 1.0, 1.1, 1.2],
                  delta=0.2, kappa_dev=0.02, kappa_pair=0.01, path_budget=0.24,
                  pair_budget=0.30, downside_budget=0.10, global_budget=[1., 1.])
    problem = build_full5(**inputs)
    reference = mosek_solve(problem)
    # Keep the application benchmark's settings and the five-constraint baseline's
    # rho and sigma. Both GPU runs use the same tolerance and iteration limit.
    methods = {"MOSEK": reference}
    for name, rho, sigma in (("GPU64", 0.1, 1e-4), ("GPU64_full5", 1., 1.)):
        methods[name] = solve_gpu(problem, rho, sigma)
    methods["structured"] = solve_structured(problem)
    output = dict(inputs=inputs, shape=list(problem["A"].shape), methods={})
    n = inputs["n_assets"]
    pairs = np.triu_indices(n, k=1)
    for method, result in methods.items():
        metrics, status = summarize_solution(problem, result)
        if not metrics:
            raise RuntimeError(f"{method} returned no finite primal solution ({status})")
        x = np.asarray(result["x"], dtype=float)
        w = x[:n]
        # Evaluate the unregularized financial objective directly from holdings.
        objective = (-np.dot(inputs["alpha"], w)
                     + np.dot(problem["risk_matrices"][:, 0, 0], w**2)
                     + inputs["kappa_dev"] * np.abs(w - problem["v"]).sum()
                     + inputs["kappa_pair"] * np.abs(w[pairs[0]] - w[pairs[1]]).sum())
        output["methods"][method] = dict(status=status, iterations=result.get("iter"),
                                         weights=w.tolist(), primal=x.tolist(), weight_sum=float(w.sum()),
                                         holdings_objective=float(objective), **metrics)
    return output


def factor_case():
    factors, seed = 40, 42
    n = 100 * factors
    problem = make_problem("Portfolio", factors, seed)
    results = {"MOSEK": mosek_solve(problem), "GPU64": solve_gpu(problem)}
    metrics = {}
    weights = {}
    for method, result in results.items():
        values, status = summarize_solution(problem, result)
        if not values:
            raise RuntimeError(f"{method} returned no finite primal solution ({status})")
        weights[method] = np.asarray(result["x"][:n], dtype=float)
        metrics[method] = dict(status=status, weight_sum=float(weights[method].sum()), **values)
    # Rank by the reference alone so both columns describe the same assets.
    indices = np.argsort(-weights["MOSEK"], kind="stable")[:5]
    top = [dict(asset=int(i + 1), **{m: float(w[i]) for m, w in weights.items()})
           for i in indices]
    delta = np.abs(weights["GPU64"] - weights["MOSEK"])
    return dict(factors=factors, assets=n, seed=seed, methods=metrics, largest_holdings=top,
                max_weight_difference=float(delta.max()), total_absolute_difference=float(delta.sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["five-asset", "factor"], default="five-asset")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.environ["CUOSQP_MAX_ITER"] = "20000"
    output = factor_case() if args.model == "factor" else five_asset_case()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(output, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
