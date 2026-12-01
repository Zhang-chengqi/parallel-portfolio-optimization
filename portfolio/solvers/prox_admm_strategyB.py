#!/usr/bin/env python3
"""Strategy B: proximal ADMM with the five portfolio constraint types.

Extends Strategy A by adding hard constraints (4a)(4b)(5) as projection
operators in the z-update.  Key simplification: since v = u = w0, the
L1 penalty prox and the L1-ball constraint projection are both centered
at the same point, so they compose into a single soft-threshold with an
adaptive parameter (no Dykstra needed for penalty+constraint of same L1).

Constraints added vs Strategy A:
  (4a)  sum_i |w_i - u_i| <= T1        -> L1-ball projection on (w - w0)
  (4b)  sum_{i<j} |w_i - w_j| <= T2    -> pairwise L1-ball via SLOPE + bisection
  (5)   a5 * neg(w_i - u_i) <= S_i     -> linear lower bound on w_i (a5pair=0)
"""

import os, sys, time
import numpy as np
import scipy.sparse as sp

sys.path.insert(0, os.path.dirname(__file__))
from prox_admm_solver import (
    _load_returns, _factor_decompose, _pair_index,
    slope_prox,
    pair_l1_norm_fast,
    INF,
)

# === Combined prox + constraint projection ===

def soft_threshold_with_l1_ball(z, v, lam, T1):
    """Soft-threshold (prox of lam*||w-v||_1) + L1-ball (||w-v||_1 <= T1).

    Since both center at v, the composition is soft-threshold with
    adaptive parameter: if the penalty prox already satisfies the
    constraint, use it; otherwise increase the threshold until it does.
    """
    diff = z - v
    abs_diff = np.abs(diff)
    w_st = v + np.sign(diff) * np.maximum(abs_diff - lam, 0.0)
    l1_norm = np.sum(np.maximum(abs_diff - lam, 0.0))
    if l1_norm <= T1 or T1 >= INF:
        return w_st
    # Binary search for tau > lam such that sum max(|diff|-tau, 0) = T1
    lo, hi = lam, np.max(abs_diff)
    for _ in range(20):
        mid = (lo + hi) / 2
        s = np.sum(np.maximum(abs_diff - mid, 0.0))
        if s > T1: lo = mid
        else: hi = mid
    return v + np.sign(diff) * np.maximum(abs_diff - (lo + hi) / 2, 0.0)


def slope_prox_with_constraint(z, lam, T2):
    """SLOPE prox (penalty) + pairwise L1-ball (constraint).

    If the SLOPE prox already satisfies sum|w_i-w_j| <= T2, use it;
    otherwise binary-search for a larger lambda that enforces the constraint.
    """
    if T2 < 0:
        raise ValueError("pairwise L1 budget must be nonnegative")
    if T2 == 0:
        return np.full_like(z, np.mean(z), dtype=float)
    w_sl = slope_prox(z, lam)
    if T2 >= INF:
        return w_sl
    pair_l1 = pair_l1_norm_fast(w_sl)
    if pair_l1 <= T2:
        return w_sl
    # Binary search for lambda > lam
    lo, hi = lam, max(lam + 1.0, float(np.ptp(z)))
    while pair_l1_norm_fast(slope_prox(z, hi)) > T2:
        hi *= 2.0
    for _ in range(60):
        mid = (lo + hi) / 2
        w_test = slope_prox(z, mid)
        s = pair_l1_norm_fast(w_test)
        if s > T2: lo = mid
        else: hi = mid
        if hi - lo <= 1e-12 * max(1.0, hi):
            break
    # The upper endpoint is feasible; the midpoint can exceed the budget.
    return slope_prox(z, hi)


def combined_prox_b(z, v, kappa_dev, kappa_pair, rho, T1, T2, max_dykstra=5):
    """Combined prox for Strategy B: penalty + constraint for both L1 terms.

    Uses Dykstra to compose:
      P1 = soft_threshold_with_l1_ball  (|w-v| penalty + ||w-v||_1 <= T1)
      P2 = slope_prox_with_constraint   (sum|w_i-w_j| penalty + constraint)
    """
    ld = kappa_dev / rho
    lp = kappa_pair / rho
    if lp == 0 and T2 >= INF:
        return soft_threshold_with_l1_ball(z, v, ld, T1)
    if ld == 0 and T1 >= INF:
        return slope_prox_with_constraint(z, lp, T2)
    # Dykstra
    w = z.copy()
    p = np.zeros_like(z)
    q = np.zeros_like(z)
    for _ in range(max_dykstra):
        w_prev = w.copy()
        t = w + p
        w = soft_threshold_with_l1_ball(t, v, ld, T1)
        p = t - w
        t = w + q
        w = slope_prox_with_constraint(t, lp, T2)
        q = t - w
        if np.max(np.abs(w - w_prev)) < 1e-8:
            break
    return w


# === Problem generation for Strategy B ===

def generate_core_problem_b(n_assets, alpha=1.0, kappa_dev=0.5, kappa_pair=0.15,
                            delta=None, risk_gamma=0.1, k_factors=None,
                            months=120, seed=42, a4=1.0, a4pair=0.3,
                            a5=1.0, S=0.01):
    """Core problem with ALL 5 constraint types (Strategy B).

    Adds vs Strategy A:
      (4a) L1-ball: sum|w-u| <= T1   (handled by projection, not in A)
      (4b) pairwise L1-ball: sum|w_i-w_j| <= T2  (projection)
      (5)  downside risk: w_i >= u_i - S/a5  (linear, added to A)
    """
    n = n_assets
    mu, Sigma, rets = _load_returns(n, months)
    if k_factors is None:
        k_factors = min(max(n // 5, 3), 20)
    k = min(k_factors, n - 1)
    F, D_diag = _factor_decompose(Sigma, k)
    r = rets[-1, :]
    if delta is None:
        delta = max(0.10, 10.0 / n)
    w0 = np.ones(n) / n
    v = w0.copy()
    u = w0.copy()

    nv = n + k
    off_w, off_f = 0, n
    two_g = 2.0 * risk_gamma
    P_diag = np.zeros(nv)
    P_diag[off_w:off_w + n] = two_g * D_diag
    P_diag[off_f:off_f + k] = two_g
    P_diag += 1e-4
    P = sp.diags(P_diag, format="csc")
    q = np.zeros(nv)
    q[off_w:off_w + n] = -alpha

    rows, cols, vals = [], [], []
    lb, ub = [], []

    def add(row_items, lo, hi):
        ri = len(lb)
        for c, val in row_items:
            rows.append(ri); cols.append(c); vals.append(val)
        lb.append(lo); ub.append(hi)

    eps2 = max(0.5 / n, 0.02)

    # (1) weight bounds
    for i in range(n):
        add([(off_w + i, 1.0)], max(0.0, w0[i] - delta), w0[i] + delta)
    # (2) cumulative weight
    for i in range(n):
        add([(off_w + i, 1.0)], w0[i] - eps2, w0[i] + eps2)
    # (3) return contribution
    for i in range(n):
        ret0 = w0[i] * r[i]
        eps3 = max(abs(ret0) * 0.5, 1e-3)
        add([(off_w + i, r[i])], ret0 - eps3, ret0 + eps3)
    # (6) factor equality
    for j in range(k):
        items = [(off_f + j, -1.0)]
        for i in range(n):
            if F[i, j] != 0.0:
                items.append((off_w + i, F[i, j]))
        add(items, 0.0, 0.0)
    # (5) downside risk (a5pair=0): w_i >= u_i - S/a5
    for i in range(n):
        add([(off_w + i, 1.0)], u[i] - S / a5, INF)

    A = sp.csr_matrix((vals, (rows, cols)), shape=(len(lb), nv)).tocsc()

    # Constraint budgets for (4a) and (4b) — handled by projection, not in A
    T1 = a4 * delta * n * 0.5
    T2 = a4pair * (2.0 * delta) * (n * (n - 1) // 2) * 0.5

    return {
        "P": P, "q": q, "A": A,
        "l": np.array(lb, dtype=float), "u": np.array(ub, dtype=float),
        "n": nv, "m": A.shape[0],
        "n_assets": n, "k_factors": k,
        "w0": w0, "v": v, "u_ref": u, "r": r,
        "kappa_dev": kappa_dev, "kappa_pair": kappa_pair,
        "F": F, "D_diag": D_diag,
        "off_w": off_w, "off_f": off_f,
        "T1": T1, "T2": T2,
        "a4": a4, "a4pair": a4pair, "a5": a5, "S": S,
    }


# === Proximal ADMM solver for Strategy B ===

def prox_admm_solve_b(prob, rho=10.0, sigma=1.0, alpha_relax=1.0,
                      max_iter=20000, tol=1e-6, pcg_max=200, pcg_tol=1e-8,
                      verbose=False):
    """Solve with proximal ADMM including hard L1 constraints (4a)(4b)."""
    P = prob["P"]; q = prob["q"]
    A_orig = prob["A"]
    l_orig = prob["l"].copy(); u_orig = prob["u"].copy()
    nv = prob["n"]; n = prob["n_assets"]
    off_w = prob["off_w"]; v = prob["v"]
    kappa_dev = prob["kappa_dev"]; kappa_pair = prob["kappa_pair"]
    T1 = prob.get("T1", INF); T2 = prob.get("T2", INF)
    m = A_orig.shape[0]
    nz = n + m

    # Row-scale A
    A_csr = A_orig.tocsr()
    row_scale = np.ones(m)
    for i in range(m):
        row = A_csr[i, :]
        if row.nnz > 0:
            row_scale[i] = 1.0 / max(np.max(np.abs(row.data)), 1e-12)
    S_diag = sp.diags(row_scale, format="csc")
    A = (S_diag @ A_orig).tocsr()
    l = l_orig * row_scale
    u = u_orig * row_scale

    AtA_diag = np.zeros(nv)
    for j in range(nv):
        col = A[:, j]
        AtA_diag[j] = np.sum(col.data ** 2) if col.nnz > 0 else 0.0

    P_diag = P.diagonal()
    w_mask = np.zeros(nv); w_mask[off_w:off_w + n] = 1.0
    diag_K = P_diag + sigma + rho * w_mask + rho * AtA_diag
    inv_diag_K = 1.0 / np.maximum(diag_K, 1e-15)

    def matvec_K(vv):
        out = P_diag * vv + sigma * vv
        out[off_w:off_w + n] += rho * vv[off_w:off_w + n]
        out += rho * (A.T @ (A @ vv))
        return out

    def M_x(xv):
        out = np.zeros(nz)
        out[:n] = xv[off_w:off_w + n]
        out[n:] = A @ xv
        return out

    def pcg(rhs):
        xs = np.zeros(nv)
        r = rhs - matvec_K(xs)
        zp = inv_diag_K * r
        p = zp.copy()
        rsold = np.dot(r, zp)
        r0 = np.linalg.norm(rhs) + 1e-12
        for _ in range(pcg_max):
            Kp = matvec_K(p)
            pKp = np.dot(p, Kp)
            if pKp <= 0 or not np.isfinite(pKp): break
            a = rsold / (pKp + 1e-15)
            xs += a * p
            r -= a * Kp
            rn = np.dot(r, r)
            if np.sqrt(rn) < pcg_tol * r0: break
            zp = inv_diag_K * r
            rsnew = np.dot(r, zp)
            p = zp + (rsnew / (rsold + 1e-15)) * p
            rsold = rsnew
        return xs

    x = np.zeros(nv)
    z = np.zeros(nz)
    y = np.zeros(nz)
    t0 = time.perf_counter()
    primal_res = dual_res = INF
    for it in range(max_iter):
        x_prev = x.copy()
        rhs = np.zeros(nv)
        rhs[:n] = rho * z[:n] - y[:n]
        rhs += rho * (A.T @ z[n:]) - A.T @ y[n:]
        rhs += sigma * x_prev - q
        x_tilde = pcg(rhs)
        if not np.all(np.isfinite(x_tilde)):
            print(f"  WARNING: PCG diverged at iter {it}")
            break
        x = alpha_relax * x_tilde + (1 - alpha_relax) * x_prev
        Mx = M_x(x)
        z_new = np.zeros(nz)
        # z_w: combined prox + constraint projection (Strategy B)
        z_new[:n] = combined_prox_b(Mx[:n] + y[:n] / rho, v,
                                     kappa_dev, kappa_pair, rho, T1, T2)
        z_new[n:] = np.clip(Mx[n:] + y[n:] / rho, l, u)
        y[:n] += rho * (Mx[:n] - z_new[:n])
        y[n:] += rho * (Mx[n:] - z_new[n:])
        z = z_new
        primal_res = np.linalg.norm(Mx - z, np.inf)
        stationarity = P_diag * x + q + A.T @ y[n:]
        stationarity[off_w:off_w + n] += y[:n]
        dual_res = np.linalg.norm(stationarity, np.inf)
        if verbose and (it % 1000 == 0 or it < 5):
            print(f"  iter {it}: primal_res={primal_res:.2e}", flush=True)
        if primal_res < tol and dual_res < tol and it > 10:
            break
    elapsed = time.perf_counter() - t0
    w = x[off_w:off_w + n]
    obj_quad = 0.5 * np.dot(P_diag * x, x) + np.dot(q, x)
    obj_l1_dev = kappa_dev * np.sum(np.abs(w - v))
    obj_l1_pair = kappa_pair * pair_l1_norm_fast(w) if kappa_pair > 0 else 0.0
    obj = obj_quad + obj_l1_dev + obj_l1_pair
    Ax_orig = A_orig @ x
    viol = float(np.sum(np.maximum(0, Ax_orig - u_orig)) +
                 np.sum(np.maximum(0, l_orig - Ax_orig)))
    # Check L1-ball constraint violations
    l1_dev = np.sum(np.abs(w - prob.get("u_ref", v)))
    l1_pair = pair_l1_norm_fast(w) if kappa_pair > 0 or T2 < INF else 0.0
    viol_4a = max(0, l1_dev - T1) if T1 < INF else 0
    viol_4b = max(0, l1_pair - T2) if T2 < INF else 0
    return {
        "status": "solved" if primal_res < tol and dual_res < tol else "max_iter",
        "iter": it + 1, "time_s": elapsed,
        "x": x, "w": w, "obj": obj, "viol": viol,
        "viol_4a": viol_4a, "viol_4b": viol_4b,
        "primal_res": primal_res,
        "dual_res": dual_res,
    }


# === MOSEK reference for Strategy B ===

def generate_mosek_problem_b(n_assets, alpha=1.0, kappa_dev=0.5, kappa_pair=0.15,
                             delta=None, risk_gamma=0.1, k_factors=None,
                             months=120, seed=42, a4=1.0, a4pair=0.3,
                             a5=1.0, S=0.01):
    """MOSEK reference with ALL constraints (4a)(4b)(5) + L1 slacks."""
    core = generate_core_problem_b(n_assets, alpha, kappa_dev, kappa_pair,
                                    delta, risk_gamma, k_factors, months, seed,
                                    a4, a4pair, a5, S)
    n = core["n_assets"]
    nv_core = core["n"]
    v = core["v"]
    T1 = core["T1"]; T2 = core["T2"]
    use_pairs = kappa_pair > 0 or T2 < INF
    Pairs = n * (n - 1) // 2 if use_pairs else 0
    nv_total = nv_core + n + Pairs

    P_diag = np.zeros(nv_total)
    P_diag[:nv_core] = core["P"].diagonal()
    P = sp.diags(P_diag, format="csc")

    q = np.zeros(nv_total)
    q[:nv_core] = core["q"]
    q[nv_core:nv_core + n] = kappa_dev
    if use_pairs:
        q[nv_core + n:] = kappa_pair

    rows, cols, vals = [], [], []
    lb, ub = [], []
    Ac = core["A"].tocoo()
    for rr, cc, vv in zip(Ac.row, Ac.col, Ac.data):
        rows.append(int(rr)); cols.append(int(cc)); vals.append(float(vv))
    lb.extend(core["l"].tolist()); ub.extend(core["u"].tolist())
    ri = len(lb)

    off_sdev = nv_core
    off_spair = nv_core + n

    # |w_i - v_i| <= s_dev_i
    for i in range(n):
        rows.append(ri); cols.append(i); vals.append(1.0)
        rows.append(ri); cols.append(off_sdev + i); vals.append(-1.0)
        lb.append(-INF); ub.append(v[i]); ri += 1
        rows.append(ri); cols.append(i); vals.append(-1.0)
        rows.append(ri); cols.append(off_sdev + i); vals.append(-1.0)
        lb.append(-INF); ub.append(-v[i]); ri += 1

    # |w_i - w_j| <= s_pair_ij
    if use_pairs:
        for i in range(n):
            for j in range(i + 1, n):
                pk = _pair_index(i, j, n)
                rows.append(ri); cols.append(i); vals.append(1.0)
                rows.append(ri); cols.append(j); vals.append(-1.0)
                rows.append(ri); cols.append(off_spair + pk); vals.append(-1.0)
                lb.append(-INF); ub.append(0.0); ri += 1
                rows.append(ri); cols.append(i); vals.append(-1.0)
                rows.append(ri); cols.append(j); vals.append(1.0)
                rows.append(ri); cols.append(off_spair + pk); vals.append(-1.0)
                lb.append(-INF); ub.append(0.0); ri += 1

    # (4a) sum s_dev <= T1
    for i in range(n):
        rows.append(ri); cols.append(off_sdev + i); vals.append(1.0)
    lb.append(-INF); ub.append(T1); ri += 1

    # (4b) sum s_pair <= T2
    if use_pairs:
        for pk in range(Pairs):
            rows.append(ri); cols.append(off_spair + pk); vals.append(1.0)
        lb.append(-INF); ub.append(T2); ri += 1

    # s >= 0
    for i in range(n):
        rows.append(ri); cols.append(off_sdev + i); vals.append(1.0)
        lb.append(0.0); ub.append(INF); ri += 1
    if use_pairs:
        for pk in range(Pairs):
            rows.append(ri); cols.append(off_spair + pk); vals.append(1.0)
            lb.append(0.0); ub.append(INF); ri += 1

    A = sp.csr_matrix((vals, (rows, cols)), shape=(len(lb), nv_total)).tocsc()
    return {
        "P": P, "q": q, "A": A,
        "l": np.array(lb, dtype=float), "u": np.array(ub, dtype=float),
        "n": nv_total, "m": A.shape[0],
        "n_assets": n, "k_factors": core["k_factors"],
    }
