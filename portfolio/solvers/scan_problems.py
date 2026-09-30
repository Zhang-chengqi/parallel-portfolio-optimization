#!/usr/bin/env python3
"""Unified problem builder for the structure scan (E3) and the
form/hardware decomposition (E4) experiments.

All solvers compare on the SAME generated QP in the SAME form:
  build_expanded -> the expanded problem (L1 terms linearized with slack
                    variables); used by both MOSEK and cuosqp.
  build_compact  -> the compact prox form (L1 terms handled by proximal
                    operators, no slacks); used by cuosqp only.

Structure ladder (density of constraint coupling):
  sparse: bound/budget/return + deviation slack, O(n) nonzeros
  factor: + factor equality constraints, O(nk) nonzeros
  pair:   + pairwise L1 slacks, O(n^2) nonzeros
"""

import os
import sys
import numpy as np
import scipy.sparse as sp

sys.path.insert(0, os.path.dirname(__file__))
from portfolio_problem import _load_returns, _factor_decompose, _pair_index

INF = 1e10

LEVELS = {
    "sparse": {"factor_eq": False, "kappa_pair": 0.0},
    "factor": {"factor_eq": True, "kappa_pair": 0.0},
    "pair": {"factor_eq": True, "kappa_pair": 0.15},
}


def _factor_count(n, factor_eq):
    if not factor_eq:
        return 0
    k = min(max(n // 5, 3), 20)
    return min(k, n - 1)


def _base_model(n, factor_eq, alpha, risk_gamma, months):
    """Shared data/model: returns (F, D_diag, mu, w0, v, r_diag)."""
    mu, Sigma, rets = _load_returns(n, months)
    k = _factor_count(n, factor_eq)
    if k > 0:
        F, D_diag = _factor_decompose(Sigma, k)
    else:
        F = None
        D_diag = np.diag(Sigma)
    w0 = np.ones(n) / n
    return F, D_diag, mu, w0, w0.copy(), None


def _synthetic_model(n, factor_eq, seed=42):
    """Synthetic single-period factor model (matches run_large_scale.py).

    Real Fama-French data caps at n=1000 assets; large-scale phase-map
    cells use this generator so n can reach 1e5+.
    """
    rng = np.random.RandomState(seed)
    k = _factor_count(n, factor_eq)
    F = rng.randn(n, k) * 0.1 if k > 0 else None
    D_diag = rng.rand(n) * 0.01 + 0.01
    r = rng.randn(n) * 0.02
    w0 = np.ones(n) / n
    return F, D_diag, r, w0, w0.copy()


def build_expanded(n, level, alpha=1.0, risk_gamma=0.1, kappa_dev=0.5,
                   months=120, source="ff", seed=42):
    """Expanded QP with slack variables, identical for every solver.

    Variable layout: w (n), f (k), x (n, deviation slack), y (Pairs, pair slack).
    """
    if level not in LEVELS:
        raise ValueError("unknown structure level: %s" % level)
    cfg = LEVELS[level]
    factor_eq = cfg["factor_eq"]
    kappa_pair = cfg["kappa_pair"]

    if source == "ff":
        F, D_diag, mu, w0, v, _ = _base_model(n, factor_eq, alpha, risk_gamma, months)
    else:
        F, D_diag, mu, w0, v = _synthetic_model(n, factor_eq, seed)
    k = 0 if F is None else F.shape[1]
    use_pairs = kappa_pair > 0
    Pairs = n * (n - 1) // 2 if use_pairs else 0

    nv = n + k + n + Pairs
    off_f = n
    off_x = n + k
    off_y = n + k + n

    two_g = 2.0 * risk_gamma
    P_diag = np.zeros(nv)
    P_diag[:n] = two_g * D_diag
    if k > 0:
        P_diag[off_f:off_f + k] = two_g
    P_diag += 1e-4  # regularize ALL diagonal entries (keeps an explicit
                    # diagonal for every variable so the PCG preconditioner's
                    # diagonal index array stays in bounds)

    q = np.zeros(nv)
    q[:n] = -alpha
    q[off_x:off_x + n] = kappa_dev
    if use_pairs:
        q[off_y:off_y + Pairs] = kappa_pair

    delta = max(0.10, 10.0 / n)
    mu0 = float(mu @ w0)

    rows, cols, vals = [], [], []
    lb, ub = [], []

    def add(items, lo, hi):
        ri = len(lb)
        for c, val in items:
            rows.append(ri)
            cols.append(c)
            vals.append(val)
        lb.append(lo)
        ub.append(hi)

    # (1) per-weight bounds
    for i in range(n):
        add([(i, 1.0)], max(0.0, w0[i] - delta), w0[i] + delta)
    # (2) total budget
    add([(i, 1.0) for i in range(n)], 0.95, 1.05)
    # (3) total expected return
    add([(i, mu[i]) for i in range(n)], mu0, INF)
    # (4) factor equality f = F' w
    if k > 0:
        for j in range(k):
            items = [(off_f + j, -1.0)]
            for i in range(n):
                if abs(F[i, j]) > 1e-12:
                    items.append((i, F[i, j]))
            add(items, 0.0, 0.0)
    # (5) deviation slack |w_i - v_i| <= x_i, x_i >= 0
    for i in range(n):
        add([(i, 1.0), (off_x + i, -1.0)], -INF, v[i])
        add([(i, -1.0), (off_x + i, -1.0)], -INF, -v[i])
        add([(off_x + i, 1.0)], 0.0, INF)
    # (6) pair slack |w_i - w_j| <= y_ij, y_ij >= 0
    if use_pairs:
        for i in range(n):
            for j in range(i + 1, n):
                pk = off_y + _pair_index(i, j, n)
                add([(i, 1.0), (j, -1.0), (pk, -1.0)], -INF, 0.0)
                add([(i, -1.0), (j, 1.0), (pk, -1.0)], -INF, 0.0)
                add([(pk, 1.0)], 0.0, INF)

    A = sp.csr_matrix((vals, (rows, cols)), shape=(len(lb), nv)).tocsc()
    return {
        "P": sp.diags(P_diag, format="csc"),
        "q": q,
        "A": A,
        "l": np.array(lb, dtype=float),
        "u": np.array(ub, dtype=float),
        "n": nv,
        "m": A.shape[0],
        "level": level,
        "source": source,
        "n_assets": n,
        "k_factors": k,
        "use_pairs": use_pairs,
        "Pairs": Pairs,
        "off_f": off_f,
        "off_x": off_x,
        "off_y": off_y,
        "v": v,
        "w0": w0,
        "mu0": mu0,
        "kappa_dev": kappa_dev,
        "kappa_pair": kappa_pair,
    }


def build_compact(n, level="factor", alpha=1.0, risk_gamma=0.1,
                  kappa_dev=0.5, months=120, source="ff", seed=42):
    """Compact prox form of the same instance (no slack variables).

    A starts with an n x n identity block so that cuosqp's proximal step
    operates on the w block (first n entries of z), matching the L1 term
    kappa_dev * ||w - v||_1 in the expanded form.
    """
    if LEVELS[level]["kappa_pair"] != 0.0:
        raise ValueError("compact prox form only defined for kappa_pair=0 levels")
    expanded = build_expanded(n, level, alpha, risk_gamma, kappa_dev,
                              months, source, seed)
    k = expanded["k_factors"]
    n_core = n + k

    # constraints without slack rows: bounds, budget, return, factor equality.
    # rebuild from scratch for the core variables (w + f).
    if source == "ff":
        F, D_diag, mu, w0, v, _ = _base_model(n, k > 0, alpha, risk_gamma, months)
    else:
        F, D_diag, mu, w0, v = _synthetic_model(n, k > 0, seed)
    delta = max(0.10, 10.0 / n)
    mu0 = float(mu @ w0)

    P_diag = np.zeros(n_core)
    P_diag[:n] = 2.0 * risk_gamma * D_diag
    if k > 0:
        P_diag[n:n + k] = 2.0 * risk_gamma
    P_diag += 1e-4

    q = np.zeros(n_core)
    q[:n] = -alpha

    rows, cols, vals = [], [], []
    lb, ub = [], []

    def add(items, lo, hi):
        ri = len(lb)
        for c, val in items:
            rows.append(ri)
            cols.append(c)
            vals.append(val)
        lb.append(lo)
        ub.append(hi)

    for i in range(n):
        add([(i, 1.0)], max(0.0, w0[i] - delta), w0[i] + delta)
    add([(i, 1.0) for i in range(n)], 0.95, 1.05)
    add([(i, mu[i]) for i in range(n)], mu0, INF)
    if k > 0:
        for j in range(k):
            items = [(n + j, -1.0)]
            for i in range(n):
                if abs(F[i, j]) > 1e-12:
                    items.append((i, F[i, j]))
            add(items, 0.0, 0.0)

    A_constr = sp.csr_matrix((vals, (rows, cols)), shape=(len(lb), n_core)).tocsc()
    A = sp.vstack([sp.eye(n, n_core, format="csc"), A_constr], format="csc")
    l_free = np.full(n, -INF)
    u_free = np.full(n, INF)

    return {
        "P": sp.diags(P_diag, format="csc"),
        "q": q,
        "A": A,
        "l": np.concatenate([l_free, expanded["l"][: A_constr.shape[0]]]),
        "u": np.concatenate([u_free, expanded["u"][: A_constr.shape[0]]]),
        "n": n_core,
        "m": A.shape[0],
        "level": level,
        "source": source,
        "n_assets": n,
        "k_factors": k,
        "off_f": n,
        "n_prox": n,
        "v": v,
        "w0": w0,
        "mu0": mu0,
        "kappa_dev": kappa_dev,
        "kappa_pair": 0.0,
    }


def relative_offset(x, x_ref):
    """Relative L2 offset against a reference solution."""
    x = np.asarray(x, dtype=float)
    x_ref = np.asarray(x_ref, dtype=float)
    nr = np.linalg.norm(x_ref)
    if nr < 1e-10 or x.shape != x_ref.shape:
        return float("nan")
    return float(np.linalg.norm(x - x_ref) / nr)


def objective(prob, x):
    """Evaluate the QP objective for an expanded/compact problem dict."""
    x = np.asarray(x, dtype=float)
    P = prob["P"]
    return float(0.5 * x @ (P @ x) + prob["q"] @ x)


def violation(x, A, l, u):
    """Sum of absolute constraint violations, unscaled."""
    Ax = A @ np.asarray(x, dtype=float)
    return float(np.sum(np.maximum(0.0, Ax - u)) +
                 np.sum(np.maximum(0.0, l - Ax)))


def max_violation(x, A, l, u):
    """Maximum single-constraint violation, comparable across problem sizes."""
    Ax = A @ np.asarray(x, dtype=float)
    lower = np.maximum(0.0, l - Ax)
    upper = np.maximum(0.0, Ax - u)
    return float(max(np.max(lower) if lower.size else 0.0,
                     np.max(upper) if upper.size else 0.0))
