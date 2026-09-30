#!/usr/bin/env python3
"""Legacy ReLU-QP comparison against cuosqp and PyADMM.
Outputs results to portfolio/results/legacy_reluqp.csv."""

import sys, os, time, csv
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

from portfolio.solvers.portfolio_problem import generate_problem
from portfolio.solvers.cuosqp_solver import solve as cuosqp_solve
from portfolio.pytorch_admm.admm import solve_pytorch
from portfolio.relu_qp.relu_qp import solve_relu_qp


def norm_diff(x1, x2):
    if hasattr(x1, 'cpu'): x1 = x1.cpu().numpy()
    if hasattr(x2, 'cpu'): x2 = x2.cpu().numpy()
    return np.linalg.norm(x1 - x2) / (np.linalg.norm(x2) + 1e-10)


def main():
    print("ReLU-QP Solver Test")
    print("=" * 60)

    OUT = os.path.join(
        os.path.dirname(__file__), "..", "..", "results", "legacy_reluqp.csv"
    )
    SCALES = [50, 100, 200, 300, 500, 1000]

    with open(OUT, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["n", "vars", "cons", "cuOSQP_s", "PyADMM_s", "ReLUQP_s",
                    "cuOSQP_iter", "PyADMM_iter", "ReLUQP_iter",
                    "py_vs_cu", "rq_vs_cu"])

        for na in SCALES:
            t0 = time.perf_counter()
            prob = generate_problem(na, simple=True)
            nv, nc = prob["n"], prob["m"]
            print(f"\nn={na}: vars={nv}, cons={nc}")

            rc = cuosqp_solve(prob["P"], prob["q"], prob["A"],
                              prob["l"], prob["u"], gpu=True, return_x=True)
            print(f"  cuOSQP:  {rc['time_s']:.4f}s  iter={rc.get('iter',0)}")

            rp = solve_pytorch(prob, max_iter=20000, device='cuda')
            print(f"  PyADMM:  {rp['time_s']:.4f}s  iter={rp.get('iter',0)}")

            rr = solve_relu_qp(prob, max_iter=20000, device='cuda')
            print(f"  ReLU-QP: {rr['time_s']:.4f}s  iter={rr.get('iter',0)}")

            cu_x = rc.get("x")
            rp_x = rp.get("x")
            rr_x = rr.get("x")
            if hasattr(rp_x, 'cpu'): rp_x = rp_x.cpu().numpy()
            if hasattr(rr_x, 'cpu'): rr_x = rr_x.cpu().numpy()

            py_off = norm_diff(rp_x, cu_x) * 100 if cu_x is not None else 0
            rq_off = norm_diff(rr_x, cu_x) * 100 if cu_x is not None else 0
            print(f"  PyADMM  vs cuOSQP: {py_off:.2f}%")
            print(f"  ReLU-QP vs cuOSQP: {rq_off:.2f}%")

            w.writerow([na, nv, nc,
                        f"{rc['time_s']:.4f}", f"{rp['time_s']:.4f}", f"{rr['time_s']:.4f}",
                        rc.get("iter", 0), rp.get("iter", 0), rr.get("iter", 0),
                        f"{py_off:.4f}", f"{rq_off:.4f}"])

    print(f"\nTotal: {time.perf_counter()-t0:.1f}s")
    print(f"Results saved to {OUT}")


if __name__ == "__main__":
    main()
