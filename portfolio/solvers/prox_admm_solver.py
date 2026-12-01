#!/usr/bin/env python3
"""Proximal ADMM solver for portfolio optimization (Strategy A).

Replaces O(n^2) L1 slack variables with proximal operators in the ADMM
z-update, keeping the problem O(n + nk) and A sparse.
"""

import os, time, sys
import numpy as np
import scipy.sparse as sp

sys.path.insert(0, os.path.dirname(__file__))
from portfolio_problem import _load_returns, _factor_decompose, _pair_index

INF = 1e10

# Optional C extension for fast PAV and pair L1 norm.
try:
    import ctypes as _ctypes
    _lib_names = {
        "win32": ("pav_fast.dll",),
        "darwin": ("libpav_fast.dylib", "pav_fast.dylib"),
    }.get(sys.platform, ("libpav_fast.so", "pav_fast.so"))
    _lib_dir = os.path.join(os.path.dirname(__file__), "..", "ext")
    _dll = None
    for _name in _lib_names:
        _candidate = os.path.join(_lib_dir, _name)
        if os.path.exists(_candidate):
            _dll = _ctypes.CDLL(_candidate)
            break
    if _dll is None:
        raise OSError("pav_fast shared library not found")
    _dll.pav_isotonic_c.argtypes = [_ctypes.POINTER(_ctypes.c_double), _ctypes.c_int,
                                    _ctypes.POINTER(_ctypes.c_double)]
    _dll.pav_isotonic_c.restype = None
    _dll.pair_l1_norm_c.argtypes = [_ctypes.POINTER(_ctypes.c_double), _ctypes.c_int,
                                    _ctypes.POINTER(_ctypes.c_double)]
    _dll.pair_l1_norm_c.restype = None
    _HAVE_C = True
except Exception:
    _HAVE_C = False

# === Proximal operators ===

def soft_threshold(z, v, lam):
    diff = z - v
    return v + np.sign(diff) * np.maximum(np.abs(diff) - lam, 0.0)

def pav_isotonic(y):
    n = len(y)
    if n <= 1:
        return y.copy()
    if _HAVE_C:
        result = np.empty(n, dtype=np.float64)
        yc = np.ascontiguousarray(y, dtype=np.float64)
        _dll.pav_isotonic_c(yc.ctypes.data_as(_ctypes.POINTER(_ctypes.c_double)),
                            n, result.ctypes.data_as(_ctypes.POINTER(_ctypes.c_double)))
        return result
    if np.all(np.diff(y) >= 0):
        return y.copy()
    vals = np.empty(n)
    wts = np.empty(n)
    starts = np.empty(n, dtype=np.intp)
    sp = 0
    for i in range(n):
        v, w, s = y[i], 1.0, i
        while sp > 0 and vals[sp - 1] > v:
            sp -= 1
            tw = w + wts[sp]
            v = (v * w + vals[sp] * wts[sp]) / tw
            w = tw
            s = starts[sp]
        vals[sp] = v
        wts[sp] = w
        starts[sp] = s
        sp += 1
    result = np.empty(n)
    for j in range(sp):
        result[starts[j]:starts[j] + int(round(wts[j]))] = vals[j]
    return result

def slope_prox(z, lam):
    n = len(z)
    if lam == 0 or n <= 1:
        return z.copy()
    perm = np.argsort(z)
    z_s = z[perm]
    c = np.arange(n) * 2 + 1 - n
    target = z_s - lam * c
    w_s = pav_isotonic(target)
    w = np.empty(n)
    w[perm] = w_s
    return w

def pair_l1_norm_fast(w):
    """O(n log n) compute sum_{i<j} |w_i - w_j| via sorting."""
    n = len(w)
    if n <= 1:
        return 0.0
    if _HAVE_C:
        nr = np.array([0.0], dtype=np.float64)
        wc = np.ascontiguousarray(w, dtype=np.float64)
        _dll.pair_l1_norm_c(wc.ctypes.data_as(_ctypes.POINTER(_ctypes.c_double)),
                            n, nr.ctypes.data_as(_ctypes.POINTER(_ctypes.c_double)))
        return float(nr[0])
    w_s = np.sort(w)
    c = np.arange(n, dtype=np.float64) * 2.0 + 1.0 - n
    return float(np.dot(c, w_s))

def combined_prox(z, v, kappa_dev, kappa_pair, rho, max_dykstra=20):
    ld = kappa_dev / rho
    lp = kappa_pair / rho
    if ld == 0 and lp == 0:
        return z.copy()
    if lp == 0:
        return soft_threshold(z, v, ld)
    if ld == 0:
        return slope_prox(z, lp)
    w = z.copy()
    p = np.zeros_like(z)
    q = np.zeros_like(z)
    for _ in range(max_dykstra):
        w_prev = w.copy()
        t = w + p
        w = soft_threshold(t, v, ld)
        p = t - w
        t = w + q
        w = slope_prox(t, lp)
        q = t - w
        if np.max(np.abs(w - w_prev)) < 1e-8:
            break
    return w

# === Problem generation ===

def generate_core_problem(n_assets, alpha=1.0, kappa_dev=0.5, kappa_pair=0.15,
                          delta=None, risk_gamma=0.1, k_factors=None,
                          months=120, seed=42):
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
    for i in range(n):
        add([(off_w + i, 1.0)], max(0.0, w0[i] - delta), w0[i] + delta)
    for i in range(n):
        add([(off_w + i, 1.0)], w0[i] - eps2, w0[i] + eps2)
    for i in range(n):
        ret0 = w0[i] * r[i]
        eps3 = max(abs(ret0) * 0.5, 1e-3)
        add([(off_w + i, r[i])], ret0 - eps3, ret0 + eps3)
    for j in range(k):
        items = [(off_f + j, -1.0)]
        for i in range(n):
            if F[i, j] != 0.0:
                items.append((off_w + i, F[i, j]))
        add(items, 0.0, 0.0)
    A = sp.csr_matrix((vals, (rows, cols)), shape=(len(lb), nv)).tocsc()
    return {
        "P": P, "q": q, "A": A,
        "l": np.array(lb, dtype=float), "u": np.array(ub, dtype=float),
        "n": nv, "m": A.shape[0],
        "n_assets": n, "k_factors": k,
        "w0": w0, "v": v, "r": r,
        "kappa_dev": kappa_dev, "kappa_pair": kappa_pair,
        "F": F, "D_diag": D_diag,
        "off_w": off_w, "off_f": off_f,
    }

def generate_mosek_problem(n_assets, alpha=1.0, kappa_dev=0.5, kappa_pair=0.15,
                           delta=None, risk_gamma=0.1, k_factors=None,
                           months=120, seed=42):
    core = generate_core_problem(n_assets, alpha, kappa_dev, kappa_pair,
                                 delta, risk_gamma, k_factors, months, seed)
    n = core["n_assets"]
    nv_core = core["n"]
    v = core["v"]
    use_pairs = kappa_pair > 0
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
    for i in range(n):
        rows.append(ri); cols.append(i); vals.append(1.0)
        rows.append(ri); cols.append(off_sdev + i); vals.append(-1.0)
        lb.append(-INF); ub.append(v[i]); ri += 1
        rows.append(ri); cols.append(i); vals.append(-1.0)
        rows.append(ri); cols.append(off_sdev + i); vals.append(-1.0)
        lb.append(-INF); ub.append(-v[i]); ri += 1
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
        "off_w": 0, "off_f": n,
        "off_sdev": off_sdev, "off_spair": off_spair,
        "use_pairs": use_pairs, "Pairs": Pairs,
    }

# === Proximal ADMM solver ===

def prox_admm_solve(prob, rho=1.0, sigma=1.0, alpha_relax=1.6,
                    max_iter=10000, tol=1e-6, pcg_max=200, pcg_tol=1e-8,
                    verbose=False, rho_w=None, rho_a=None):
    """Proximal ADMM with row-scaled constraints and block-wise rho."""
    P = prob["P"]; q = prob["q"]
    A_orig = prob["A"]
    l_orig = prob["l"].copy(); u_orig = prob["u"].copy()
    nv = prob["n"]; n = prob["n_assets"]
    off_w = prob["off_w"]; v = prob["v"]
    kappa_dev = prob["kappa_dev"]; kappa_pair = prob["kappa_pair"]
    m = A_orig.shape[0]
    nz = n + m
    if rho_w is None: rho_w = rho
    if rho_a is None: rho_a = rho

    # Row-scale A so every row has max|entry| = 1 (Ruiz equilibration).
    # This is critical: without it, return-contribution rows (coeff ~ 0.01)
    # are invisible next to weight-bound rows (coeff = 1.0), and ADMM
    # cannot enforce them.
    A_csr = A_orig.tocsr()
    row_scale = np.ones(m)
    for i in range(m):
        row = A_csr[i, :]
        if row.nnz > 0:
            row_scale[i] = 1.0 / max(np.max(np.abs(row.data)), 1e-12)
    S = sp.diags(row_scale, format="csc")
    A = (S @ A_orig).tocsr()
    l = l_orig * row_scale
    u = u_orig * row_scale

    # Precompute A'A diagonal for Jacobi preconditioner
    AtA_diag = np.zeros(nv)
    for j in range(nv):
        col = A[:, j]
        AtA_diag[j] = np.sum(col.data ** 2) if col.nnz > 0 else 0.0

    P_diag = P.diagonal()
    # diag(K) = P + sigma + rho_w (on w-block) + rho_a * A'A diag
    w_mask = np.zeros(nv); w_mask[off_w:off_w + n] = 1.0
    diag_K = P_diag + sigma + rho_w * w_mask + rho_a * AtA_diag
    inv_diag_K = 1.0 / np.maximum(diag_K, 1e-15)

    def matvec_K(vv):
        out = P_diag * vv + sigma * vv
        out[off_w:off_w + n] += rho_w * vv[off_w:off_w + n]
        out += rho_a * (A.T @ (A @ vv))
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
            if pKp <= 0 or not np.isfinite(pKp):
                break
            a = rsold / (pKp + 1e-15)
            xs += a * p
            r -= a * Kp
            rn = np.dot(r, r)
            if np.sqrt(rn) < pcg_tol * r0:
                break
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
        rhs[:n] = rho_w * z[:n] - y[:n]
        rhs += rho_a * (A.T @ z[n:]) - A.T @ y[n:]
        rhs += sigma * x_prev - q
        x_tilde = pcg(rhs)
        if not np.all(np.isfinite(x_tilde)):
            print(f"  WARNING: PCG diverged at iter {it}")
            break
        x = alpha_relax * x_tilde + (1 - alpha_relax) * x_prev
        Mx = M_x(x)
        z_new = np.zeros(nz)
        z_new[:n] = combined_prox(Mx[:n] + y[:n] / rho_w, v,
                                   kappa_dev, kappa_pair, rho_w)
        z_new[n:] = np.clip(Mx[n:] + y[n:] / rho_a, l, u)
        y[:n] += rho_w * (Mx[:n] - z_new[:n])
        y[n:] += rho_a * (Mx[n:] - z_new[n:])
        z = z_new
        primal_res = np.linalg.norm(Mx - z, np.inf)
        # KKT stationarity also detects feasible iterates still moving under
        # the proximal regularization in the x-update.
        stationarity = P_diag * x + q + A.T @ y[n:]
        stationarity[off_w:off_w + n] += y[:n]
        dual_res = np.linalg.norm(stationarity, np.inf)
        if verbose and (it % 500 == 0 or it < 5):
            print(f"  iter {it}: primal_res={primal_res:.2e}", flush=True)
        if primal_res < tol and dual_res < tol and it > 10:
            break
    elapsed = time.perf_counter() - t0
    w = x[off_w:off_w + n]
    obj_quad = 0.5 * np.dot(P_diag * x, x) + np.dot(q, x)
    obj_l1_dev = kappa_dev * np.sum(np.abs(w - v))
    obj_l1_pair = kappa_pair * pair_l1_norm_fast(w) if kappa_pair > 0 else 0.0
    obj = obj_quad + obj_l1_dev + obj_l1_pair
    # Violation with original (unscaled) constraints
    Ax_orig = A_orig @ x
    viol = float(np.sum(np.maximum(0, Ax_orig - u_orig)) +
                 np.sum(np.maximum(0, l_orig - Ax_orig)))
    return {
        "status": "solved" if primal_res < tol and dual_res < tol else "max_iter",
        "iter": it + 1, "time_s": elapsed,
        "x": x, "w": w, "obj": obj, "viol": viol,
        "primal_res": primal_res,
        "dual_res": dual_res,
    }
# === MOSEK solver ===

def mosek_solve(prob):
    try:
        import mosek
    except ImportError:
        return None
    P, q, A, lb, ub = prob["P"], prob["q"], prob["A"], prob["l"], prob["u"]
    nv, nc = prob["n"], prob["m"]
    t0 = time.perf_counter()
    try:
        with mosek.Task() as task:
            task.putintparam(mosek.iparam.log, 0)
            task.appendvars(nv)
            for j in range(nv):
                task.putvarbound(j, mosek.boundkey.fr, 0, 0)
            task.appendcons(nc)
            Ac = A.tocoo()
            task.putaijlist(Ac.row.astype(int).tolist(),
                            Ac.col.astype(int).tolist(), Ac.data.tolist())
            for i in range(nc):
                lo, hi = float(lb[i]), float(ub[i])
                lf = np.isfinite(lo) and lo > -1e6
                hf = np.isfinite(hi) and hi < 1e6
                if lf and hf: task.putconbound(i, mosek.boundkey.ra, lo, hi)
                elif lf: task.putconbound(i, mosek.boundkey.lo, lo, 1.0)
                elif hf: task.putconbound(i, mosek.boundkey.up, 0.0, hi)
                else: task.putconbound(i, mosek.boundkey.fr, 0, 0)
            task.putobjsense(mosek.objsense.minimize)
            task.putclist(list(range(nv)), q.tolist())
            Pc = P.tocoo(); mask = Pc.row >= Pc.col
            if Pc.nnz > 0:
                task.putqobj(Pc.row[mask].astype(int).tolist(),
                             Pc.col[mask].astype(int).tolist(),
                             Pc.data[mask].tolist())
            task.optimize()
            t = time.perf_counter() - t0
            if task.getsolsta(mosek.soltype.itr) != mosek.solsta.optimal:
                return {"status": "not_optimal", "obj": float("nan"),
                        "x": None, "time_s": t}
            x = np.zeros(nv)
            task.getxx(mosek.soltype.itr, x)
            obj = float(0.5 * x @ P @ x + q @ x)
            return {"status": "solved", "obj": obj, "x": x, "time_s": t}
    except Exception as exc:
        return {"status": "error:%s" % exc, "obj": float("nan"),
                "x": None, "time_s": time.perf_counter() - t0}
