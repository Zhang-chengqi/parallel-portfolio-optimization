#!/usr/bin/env python3
"""kappa_pair>0 convergence test: cuosqp proximal ADMM vs MOSEK, 10-run average."""
import argparse
import sys, os, csv
import numpy as np
import scipy.sparse as sp
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from portfolio.paths import output_path
from portfolio.checkpoint import completed_keys, key_for, open_resumable_csv
from portfolio.benchmarks.run_large_scale import generate_large_problem, mosek_solve, INF
from portfolio.solvers.cuosqp_solver import solve as cuosqp_solve
from portfolio.solvers.portfolio_problem import _pair_index
from portfolio.solvers.scan_problems import max_violation


def generate_mosek_pair(prob):
    """MOSEK formulation with both dev and pair slack variables."""
    n = prob["n_assets"]; nv = prob["n"]; v = prob["v"]; kd = prob["kappa_dev"]
    kp = prob["kappa_pair"]
    Pairs = n * (n - 1) // 2
    nv_total = nv + n + Pairs

    P_diag = np.zeros(nv_total); P_diag[:nv] = prob["P"].diagonal()
    P = sp.diags(P_diag, format="csc")
    q = np.zeros(nv_total); q[:nv] = prob["q"]
    q[nv:nv + n] = kd
    q[nv + n:] = kp

    rows, cols, vals = [], [], []
    lb, ub = [], []

    Ac = prob["A"].tocoo()
    for rr, cc, vv in zip(Ac.row, Ac.col, Ac.data):
        rows.append(int(rr)); cols.append(int(cc)); vals.append(float(vv))
    lb.extend(prob["l"].tolist()); ub.extend(prob["u"].tolist())

    ri = len(lb); off_s = nv
    # dev slack constraints
    for i in range(n):
        rows.append(ri); cols.append(i); vals.append(1.0)
        rows.append(ri); cols.append(off_s + i); vals.append(-1.0)
        lb.append(-INF); ub.append(v[i]); ri += 1
        rows.append(ri); cols.append(i); vals.append(-1.0)
        rows.append(ri); cols.append(off_s + i); vals.append(-1.0)
        lb.append(-INF); ub.append(-v[i]); ri += 1
    for i in range(n):
        rows.append(ri); cols.append(off_s + i); vals.append(1.0)
        lb.append(0.0); ub.append(INF); ri += 1

    # pair slack constraints
    off_sp = nv + n
    if kp > 0:
        for i in range(n):
            for j in range(i + 1, n):
                pk = _pair_index(i, j, n)
                rows.append(ri); cols.append(i); vals.append(1.0)
                rows.append(ri); cols.append(j); vals.append(-1.0)
                rows.append(ri); cols.append(off_sp + pk); vals.append(-1.0)
                lb.append(-INF); ub.append(0.0); ri += 1
                rows.append(ri); cols.append(i); vals.append(-1.0)
                rows.append(ri); cols.append(j); vals.append(1.0)
                rows.append(ri); cols.append(off_sp + pk); vals.append(-1.0)
                lb.append(-INF); ub.append(0.0); ri += 1
        for pk in range(Pairs):
            rows.append(ri); cols.append(off_sp + pk); vals.append(1.0)
            lb.append(0.0); ub.append(INF); ri += 1

    A = sp.csr_matrix((vals, (rows, cols)), shape=(len(lb), nv_total)).tocsc()
    return {"P": P, "q": q, "A": A, "l": np.array(lb, dtype=float),
            "u": np.array(ub, dtype=float), "n": nv_total, "m": A.shape[0],
            "n_assets": n}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ns", default="50,100,200,300,500")
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--timeout", type=float, default=1800.0)
    parser.add_argument("--out", default=None)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    scales = [int(x) for x in args.ns.split(",") if x]
    out = args.out or str(output_path("cuosqp_prox_pair.csv"))
    completed = completed_keys(out, ("n",)) if args.resume else set()

    header = [
        "n", "prox_vars", "mosek_vars", "MOSEK_obj",
        "MOSEK_s", "MOSEK_std", "cuOSQP_obj", "cuOSQP_s",
        "cuOSQP_std", "cuOSQP_iter", "gap", "viol", "viol_max",
        "requested_runs", "MOSEK_valid_runs", "cuOSQP_valid_runs",
        "cuOSQP_approx_runs", "cuOSQP_returned_runs",
        "failure_summary",
    ]
    with open_resumable_csv(out, header, args.resume)[0] as f:
        writer = csv.writer(f)
        for na in scales:
            if key_for((na,)) in completed:
                print("\nSkipping completed n=%d" % na)
                continue
            print("\n" + "=" * 60 + "\nn=" + str(na), flush=True)
            prob = generate_large_problem(na, kappa_pair=0.15)
            n = prob["n_assets"]
            nv = prob["n"]
            v = prob["v"]
            kd = prob["kappa_dev"]
            I_block = sp.eye(n, nv, format="csc")
            A_exp = sp.vstack([I_block, prob["A"]], format="csc")
            l_exp = np.concatenate([np.full(n, -INF), prob["l"]])
            u_exp = np.concatenate([np.full(n, +INF), prob["u"]])
            mprob = generate_mosek_pair(prob)
            print(
                f"  prox_vars={nv}  mosek_vars={mprob['n']}  "
                f"pairs={n*(n-1)//2}",
                flush=True,
            )

            mosek_times = []
            mosek_valid = 0
            failures = []
            rm = None
            for _ in range(args.runs):
                rm = mosek_solve(mprob)
                if rm and rm.get("status") in ("optimal", "solved"):
                    mosek_times.append(rm["time_s"])
                    mosek_valid += 1
                else:
                    failures.append(
                        "mosek:" + str(rm.get("status") if rm else "failed"))
            mosek_mean = float(np.mean(mosek_times)) if mosek_times else 0
            mosek_std = float(np.std(mosek_times)) if mosek_times else 0
            rm_ok = bool(rm) and rm.get("status") in ("optimal", "solved")
            if rm_ok:
                print(
                    f"  MOSEK: obj={rm['obj']:.6f}  "
                    f"{mosek_mean:.3f}+-{mosek_std:.3f}s",
                    flush=True,
                )
            else:
                print("  MOSEK: failed (%s)" % (rm.get("status") if rm else "no result"),
                      flush=True)

            cu_times = []
            cu_valid = 0
            cu_approx = 0
            cu_returned = 0
            rc = None
            metric_rc = None
            for _ in range(args.runs):
                try:
                    current = cuosqp_solve(
                        prob["P"],
                        prob["q"],
                        A_exp,
                        l_exp,
                        u_exp,
                        gpu=True,
                        return_x=True,
                        rho=1.0,
                        sigma=1.0,
                        prox_v=v[:n],
                        n_prox=n,
                        kappa_dev=kd,
                        kappa_pair=0.15,
                        timeout=args.timeout,
                    )
                except Exception as exc:
                    failures.append("cuOSQP:" + str(exc)[:120])
                    continue
                rc = current
                cu_returned += 1
                status = rc.get("status")
                if status in ("solved", "optimal"):
                    cu_times.append(rc["time_s"])
                    cu_valid += 1
                    if rc.get("x") is None:
                        failures.append("cuOSQP:missing_solution")
                    else:
                        metric_rc = rc
                elif status == "solved inaccurate":
                    cu_approx += 1
                    failures.append("cuOSQP:solved inaccurate")
                else:
                    failures.append("cuOSQP:" + str(status or "failed"))
            cu_mean = float(np.mean(cu_times)) if cu_times else 0
            cu_std = float(np.std(cu_times)) if cu_times else 0
            print(
                f"  cuOSQP: status={rc.get('status') if rc else 'failed'} "
                f"iter={rc.get('iter', 0) if rc else 0} "
                f"{cu_mean:.3f}+-{cu_std:.3f}s "
                f"(valid={cu_valid}, approx={cu_approx}, "
                f"returned={cu_returned}/{args.runs})",
                flush=True,
            )

            if metric_rc is not None:
                x = metric_rc["x"][:nv]
                w_sol = x[:n]
                P_diag = prob["P"].diagonal()
                obj = 0.5 * np.dot(P_diag * x, x) + np.dot(prob["q"], x)
                obj += kd * np.sum(np.abs(w_sol - v))
                obj += (
                    0.15
                    * np.sum(np.abs(w_sol[:, None] - w_sol[None, :]))
                    / 2.0
                )
                gap = (
                    abs(obj - rm["obj"]) / (abs(rm["obj"]) + 1e-10)
                    if rm_ok else float("nan")
                )
                Ax = prob["A"] @ x
                viol = float(
                    np.sum(np.maximum(0, Ax - prob["u"]))
                    + np.sum(np.maximum(0, prob["l"] - Ax))
                )
                viol_max = max_violation(
                    x, prob["A"], prob["l"], prob["u"]
                )
                print(
                    f"  obj={obj:.6f}  gap={gap:.2e}  viol={viol:.2e}  "
                    f"viol_max={viol_max:.2e}",
                    flush=True,
                )
            else:
                obj = gap = viol = viol_max = float("nan")

            writer.writerow(
                [
                    na,
                    nv,
                    mprob["n"],
                    f"{rm['obj']:.6f}" if rm_ok else "N/A",
                    f"{mosek_mean:.3f}" if rm_ok else "N/A",
                    f"{mosek_std:.3f}" if rm_ok else "N/A",
                    f"{obj:.6f}" if obj == obj else "N/A",
                    f"{cu_mean:.3f}" if cu_valid else "N/A",
                    f"{cu_std:.3f}" if cu_valid else "N/A",
                    rc.get("iter", 0) if rc else 0,
                    f"{gap:.2e}" if gap == gap else "N/A",
                    f"{viol:.2e}" if viol == viol else "N/A",
                    f"{viol_max:.2e}" if viol_max == viol_max else "N/A",
                    args.runs,
                    mosek_valid,
                    cu_valid,
                    cu_approx,
                    cu_returned,
                    " | ".join(failures),
                ]
            )
            f.flush()
    print(f"\nResults saved to {out}")


if __name__ == "__main__":
    main()
