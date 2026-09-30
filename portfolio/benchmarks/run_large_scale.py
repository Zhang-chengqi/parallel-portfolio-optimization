#!/usr/bin/env python3
"""Large-scale benchmark: cuosqp proximal ADMM (kappa_pair=0) vs MOSEK."""
import argparse
import sys, os, csv
import numpy as np
import scipy.sparse as sp
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from portfolio.paths import output_path
from portfolio.checkpoint import completed_keys, key_for, open_resumable_csv
from portfolio.solvers.prox_admm_solver import mosek_solve, INF
from portfolio.solvers.cuosqp_solver import solve as cuosqp_solve
from portfolio.solvers.scan_problems import max_violation

def generate_large_problem(n, kappa_dev=0.5, kappa_pair=0.0,
                           alpha=1.0, risk_gamma=0.1, k_factors=None, seed=42):
    rng = np.random.RandomState(seed)
    if k_factors is None: k_factors = min(max(n // 5, 3), 20)
    k = min(k_factors, n - 1)
    F = rng.randn(n, k) * 0.1
    D_diag = rng.rand(n) * 0.01 + 0.01
    r = rng.randn(n) * 0.02
    delta = max(0.10, 10.0 / n)
    w0 = np.ones(n) / n; v = w0.copy()
    nv = n + k; off_w, off_f = 0, n
    two_g = 2.0 * risk_gamma
    P_diag = np.zeros(nv)
    P_diag[off_w:off_w+n] = two_g * D_diag
    P_diag[off_f:off_f+k] = two_g
    P_diag += 1e-4
    P = sp.diags(P_diag, format="csc")
    q = np.zeros(nv); q[off_w:off_w+n] = -alpha
    rows, cols, vals = [], [], []; lb, ub = [], []
    def add(items, lo, hi):
        ri = len(lb)
        for c, val in items: rows.append(ri); cols.append(c); vals.append(val)
        lb.append(lo); ub.append(hi)
    eps2 = max(0.5/n, 0.02)
    for i in range(n): add([(off_w+i, 1.0)], max(0.0, w0[i]-delta), w0[i]+delta)
    for i in range(n): add([(off_w+i, 1.0)], w0[i]-eps2, w0[i]+eps2)
    for i in range(n):
        ret0 = w0[i] * r[i]; eps3 = max(abs(ret0)*0.5, 1e-3)
        add([(off_w+i, r[i])], ret0-eps3, ret0+eps3)
    for j in range(k):
        items = [(off_f+j, -1.0)]
        for i in range(n):
            if F[i,j] != 0.0: items.append((off_w+i, F[i,j]))
        add(items, 0.0, 0.0)
    A = sp.csr_matrix((vals, (rows, cols)), shape=(len(lb), nv)).tocsc()
    return {"P": P, "q": q, "A": A, "l": np.array(lb, dtype=float), "u": np.array(ub, dtype=float),
            "n": nv, "m": A.shape[0], "n_assets": n, "k_factors": k, "w0": w0, "v": v, "r": r,
            "kappa_dev": kappa_dev, "kappa_pair": kappa_pair, "F": F, "D_diag": D_diag, "off_w": off_w, "off_f": off_f}

def generate_mosek_large(prob):
    n = prob["n_assets"]; nv = prob["n"]; v = prob["v"]; kd = prob["kappa_dev"]
    nv_total = nv + n
    P_diag = np.zeros(nv_total); P_diag[:nv] = prob["P"].diagonal()
    P = sp.diags(P_diag, format="csc")
    q = np.zeros(nv_total); q[:nv] = prob["q"]; q[nv:nv+n] = kd
    rows, cols, vals = [], [], []; lb, ub = [], []
    Ac = prob["A"].tocoo()
    for rr, cc, vv in zip(Ac.row, Ac.col, Ac.data):
        rows.append(int(rr)); cols.append(int(cc)); vals.append(float(vv))
    lb.extend(prob["l"].tolist()); ub.extend(prob["u"].tolist())
    ri = len(lb); off_s = nv
    for i in range(n):
        rows.append(ri); cols.append(i); vals.append(1.0)
        rows.append(ri); cols.append(off_s+i); vals.append(-1.0)
        lb.append(-INF); ub.append(v[i]); ri += 1
        rows.append(ri); cols.append(i); vals.append(-1.0)
        rows.append(ri); cols.append(off_s+i); vals.append(-1.0)
        lb.append(-INF); ub.append(-v[i]); ri += 1
    for i in range(n):
        rows.append(ri); cols.append(off_s+i); vals.append(1.0)
        lb.append(0.0); ub.append(INF); ri += 1
    A = sp.csr_matrix((vals, (rows, cols)), shape=(len(lb), nv_total)).tocsc()
    return {"P": P, "q": q, "A": A, "l": np.array(lb, dtype=float), "u": np.array(ub, dtype=float),
            "n": nv_total, "m": A.shape[0], "n_assets": n}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ns",
        default="5000,10000,50000,100000,500000,1000000,2000000",
        help="comma-separated asset counts",
    )
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument(
        "--mosek-max-n",
        type=int,
        default=1000000,
        help="skip MOSEK above this size; use 0 to skip MOSEK entirely",
    )
    parser.add_argument("--out", default=None)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    SCALES = [int(x) for x in args.ns.split(",") if x]
    OUT = args.out or str(output_path("cuosqp_large_scale.csv"))
    completed = completed_keys(OUT, ("n",)) if args.resume else set()

    header = ["n","prox_vars","mosek_vars","MOSEK_obj","MOSEK_s",
              "MOSEK_std","cuOSQP_obj","cuOSQP_s","cuOSQP_std",
              "cuOSQP_iter","gap","viol","viol_max","speedup",
              "requested_runs","MOSEK_valid_runs","cuOSQP_valid_runs",
              "cuOSQP_approx_runs","cuOSQP_returned_runs",
              "failure_summary"]
    with open_resumable_csv(OUT, header, args.resume)[0] as f:
        w = csv.writer(f)
        for na in SCALES:
            if key_for((na,)) in completed:
                print(f"\nSkipping completed n={na}", flush=True)
                continue
            print("\n"+"="*60+"\nn="+str(na), flush=True)
            prob = generate_large_problem(na, kappa_pair=0.0)
            n = prob["n_assets"]; nv = prob["n"]; v = prob["v"]; kd = prob["kappa_dev"]
            I_block = sp.eye(n, nv, format="csc")
            A_exp = sp.vstack([I_block, prob["A"]], format="csc")
            l_exp = np.concatenate([np.full(n, -INF), prob["l"]])
            u_exp = np.concatenate([np.full(n, +INF), prob["u"]])
            run_mosek = args.mosek_max_n > 0 and na <= args.mosek_max_n
            mprob = generate_mosek_large(prob) if run_mosek else None
            mosek_vars = mprob["n"] if mprob else "N/A"
            print(
                f"  prox_vars={nv}  mosek_vars={mosek_vars}  "
                f"A_rows={n+prob['m']}",
                flush=True,
            )
            mosek_times = []
            mosek_valid = 0 if run_mosek else "N/A"
            failures = []
            rm = None
            if run_mosek:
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
            elif run_mosek:
                print("  MOSEK: failed (%s)" % (rm.get("status") if rm else "no result"),
                      flush=True)
            else:
                print("  MOSEK: skipped by --mosek-max-n", flush=True)
            cu_times = []
            cu_valid = 0
            cu_approx = 0
            cu_returned = 0
            rc = None
            metric_rc = None
            for _ in range(args.runs):
                try:
                    current = cuosqp_solve(
                        prob["P"], prob["q"], A_exp, l_exp, u_exp,
                        gpu=True, return_x=True, rho=1.0, sigma=1.0,
                        prox_v=v[:n], n_prox=n, kappa_dev=kd,
                        kappa_pair=0.0, timeout=args.timeout)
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
                x = metric_rc["x"][:nv]; w_sol = x[:n]
                P_diag = prob["P"].diagonal()
                obj = 0.5*np.dot(P_diag*x,x)+np.dot(prob["q"],x)+kd*np.sum(np.abs(w_sol-v))
                gap = (
                    abs(obj - rm["obj"]) / (abs(rm["obj"]) + 1e-10)
                    if rm_ok else float("nan")
                )
                Ax = prob["A"]@x
                viol = float(np.sum(np.maximum(0,Ax-prob["u"]))+np.sum(np.maximum(0,prob["l"]-Ax)))
                viol_max = max_violation(x, prob["A"], prob["l"], prob["u"])
                sp_ = mosek_mean/cu_mean if rm_ok and cu_mean>0 else float("nan")
                speedup_text = f"{sp_:.2f}x" if np.isfinite(sp_) else "N/A"
                print(f"  obj={obj:.6f}  gap={gap:.2e}  viol={viol:.2e}  "
                      f"viol_max={viol_max:.2e}  speedup={speedup_text}",
                      flush=True)
            else:
                obj = gap = viol = viol_max = sp_ = float("nan")
            w.writerow([na, nv, mosek_vars, f"{rm['obj']:.6f}" if rm_ok else "N/A",
                        f"{mosek_mean:.3f}" if rm_ok else "N/A", f"{mosek_std:.3f}" if rm_ok else "N/A",
                        f"{obj:.6f}" if obj == obj else "N/A",
                        f"{cu_mean:.3f}" if cu_valid else "N/A",
                        f"{cu_std:.3f}" if cu_valid else "N/A",
                        rc.get("iter", 0) if rc else 0,
                        f"{gap:.2e}" if gap == gap else "N/A",
                        f"{viol:.2e}" if viol == viol else "N/A",
                        f"{viol_max:.2e}" if viol_max == viol_max else "N/A",
                        f"{sp_:.2f}" if np.isfinite(sp_) else "N/A",
                        args.runs, mosek_valid, cu_valid,
                        cu_approx, cu_returned, " | ".join(failures)])
            f.flush()
    print(f"\nResults saved to {OUT}")
