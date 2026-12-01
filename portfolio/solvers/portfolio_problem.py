#!/usr/bin/env python3
"""Full multi-period portfolio optimization (P) -> smoothed QP (P').

Implements a factor-risk variant of the five-constraint portfolio model:
  Decision variable w_i in R^N (asset i weight over N periods), n assets.
  Objective: max sum_i alpha_i . w_i - sum_m w^(m)^T Sigma w^(m)
             - sum_i a_i|w_i - v_i| - sum_{i<j} b_ij|w_i - w_j|
  Constraints:
    (1) per-period weight bound   a_i^(1)(m) <= w_i^(m) <= b_i^(1)(m)
    (2) cumulative weight         a_i^(2) <= sum_m w_i^(m) <= b_i^(2)
    (3) cumulative return contrib a_i^(3) <= sum_m w_i^(m) r_i^(m) <= b_i^(3)   (w_i . r_i)
    (4) path deviation            sum_i a_i^(4)|w_i-u_i| <= T1, sum_{i<j} a_ij^(4)|w_i-w_j| <= T2
    (5) downside risk             a_i^(5) neg(w_i-u_i) + sum_{j!=i} a_ij^(5) neg(w_j-w_i) <= S_i

L1 slacks: x_i (|w_i-v_i|), y_ij (|w_i-w_j|), z_i (|w_i-u_i|).
neg(xi) = (|xi|-xi)/2 is linearized into z, w, y terms.

Reference-portfolio method: w0 = 1/n every period, all bounds set around w0
so the slacked problem is feasible and w0 is strictly interior on the
weight/return constraints. N=1 is the single-period legal special case;
N>1 exercises the full multi-period formulation.

The current numerical experiments use a common scalar coefficient
alpha_i = alpha for every asset instead of a separately supplied alpha_i.
Constraint (3) returns r_i remain a separate parameter.
"""

import os
import numpy as np
import scipy.sparse as sp
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

_DATA_DIR = os.path.join(os.path.dirname(__file__), "..")
INF = 1e10


def _parse_ff_csv(filename):
    """Parse a Fama-French CSV -> ndarray[yyyymm, returns...]."""
    path = os.path.join(_DATA_DIR, filename)
    with open(path, "r") as f:
        raw = f.readlines()
    data_start = 0
    for i, l in enumerate(raw):
        l = l.strip()
        if l.startswith(",") or l.startswith(" ,"):
            if i + 1 < len(raw):
                try:
                    int(raw[i + 1].strip().split(",")[0])
                    data_start = i
                    break
                except ValueError:
                    continue
    rows = []
    for line in raw[data_start + 1:]:
        line = line.strip()
        if not line or "Copyright" in line or "annual" in line.lower():
            break
        parts = [p.strip() for p in line.split(",")]
        try:
            vals = [int(parts[0])]
            for p in parts[1:]:
                try:
                    v = float(p)
                    vals.append(v if v > -99.0 else 0.0)
                except ValueError:
                    vals.append(0.0)
            rows.append(vals)
        except ValueError:
            continue
    return np.array(rows)


def _load_returns(n_assets, months, seed=None):
    """Return (mu[n], Sigma[n,n], rets[T,n]) with monthly returns as fractions.

    Sigma is kept for MOSEK validation; the QP itself uses the factor
    decomposition (F, D) returned by _factor_decompose so that P stays
    diagonal and sparse.  When ``seed`` is provided, it selects a
    deterministic asset subset (and controls synthetic extensions), which
    allows repeated benchmark columns to represent distinct instances.
    """
    rng = np.random.RandomState(42 if seed is None else int(seed))
    gen_path = os.path.join(_DATA_DIR, "data", "ff1000_returns.csv")
    if os.path.exists(gen_path):
        gen = pd.read_csv(gen_path, index_col=0)
        available = min(gen.shape[1], n_assets)
        if seed is None or int(seed) == 42:
            columns = np.arange(available)
        else:
            columns = np.sort(rng.choice(gen.shape[1], size=available,
                                          replace=False))
        real = gen.iloc[-months:, columns].values.astype(float) / 100.0
        if available == n_assets:
            rets = real
        else:
            # The bundled factor data has 1000 assets.  Larger stress
            # instances use a deterministic synthetic extension so the
            # benchmark scale is not silently truncated.
            extra = rng.randn(real.shape[0], n_assets - available) * 0.02
            rets = np.hstack([real, extra])
    else:
        raw = _parse_ff_csv("data/100_Portfolios.csv")
        available = min(raw.shape[1] - 1, n_assets)
        if seed is None or int(seed) == 42:
            columns = np.arange(available)
        else:
            columns = np.sort(rng.choice(raw.shape[1] - 1, size=available,
                                          replace=False))
        real = raw[-months:, 1 + columns].astype(float) / 100.0
        if available == n_assets:
            rets = real
        else:
            extra = rng.randn(real.shape[0], n_assets - available) * 0.02
            rets = np.hstack([real, extra])
    mu = rets.mean(axis=0)
    Sigma = np.cov(rets.T) + np.eye(n_assets) * 0.01
    return mu, Sigma, rets


def _pair_index(i, j, n):
    """Row-major pair index for i<j, 0 <= k < n(n-1)/2."""
    return i * (n - 1) - i * (i - 1) // 2 + (j - i - 1)


def _factor_decompose(Sigma, k):
    """Decompose Sigma = F F^T + D via top-k eigendecomposition."""
    eigvals, eigvecs = np.linalg.eigh(Sigma)
    idx = np.argsort(eigvals)[::-1][:k]
    top_vals = np.maximum(eigvals[idx], 0.0)
    F = eigvecs[:, idx] * np.sqrt(top_vals)
    D_diag = np.maximum(np.diag(Sigma) - np.sum(F ** 2, axis=1), 1e-6)
    return F, D_diag


def generate_problem(n_assets, N=1, months=120, alpha=1.0, kappa_dev=0.5,
                     kappa_pair=0.15, delta=None, risk_gamma=0.1, seed=42,
                     k_factors=None, simple=False):
    """Build the factor-risk portfolio QP (P').

    simple=True  -> simplified single-period version: dense Sigma on P,
                    only constraints (1)(2)(3) + two L1 slack types
                    (x for |w-v|, y for |w_i-w_j|).  No factor variables,
                    no path-deviation (z), no downside-risk (5).
    simple=False -> full version with factor decomposition and all 5
                    constraint types (used by proximal ADMM experiments).

    Factor-model variant: Sigma = F F' + D (k factors).  An auxiliary
    variable f_m = F' w_m is introduced per period so the quadratic
    objective risk_gamma*(w' D w + f' f) yields a *diagonal* P matrix
    instead of a dense n*n block.  The full version includes all five
    constraint types defined in the module documentation.

    Returns dict with keys P, q, A, l, u, n, m, n_assets, N, w0, mu0, r0, layout.
    """
    n = n_assets
    mu, Sigma, rets = _load_returns(n, months, seed=seed)
    if k_factors is None:
        k_factors = min(max(n // 5, 3), 20)
    k = min(k_factors, n - 1)
    if simple:
        k = 0
    F, D_diag = _factor_decompose(Sigma, k)
    T = rets.shape[0]
    # per-period returns r[i, m]: asset i return in period m (last N months)
    r = np.zeros((n, N))
    for m in range(N):
        r[:, m] = rets[T - N + m, :] if T - N + m >= 0 else rets[m % T, :]

    if delta is None:
        delta = max(0.10, 10.0 / n)

    # reference portfolio w0_i = 1/n every period (feasible by construction)
    w0 = np.ones(n) / n
    v = w0.copy()   # target for |w - v| deviation penalty
    u = w0.copy()   # path target for |w - u| and neg(w - u)

    # constraint coefficients (document notation)
    a4 = 1.0          # a_i^(4)
    a4pair = 0.3      # a_ij^(4)
    a5 = 1.0          # a_i^(5)
    a5pair = 0.0      # a_ij^(5)  — set to 0 to keep constraint (5) sparse;
                      #             the downside-risk row then couples only
                      #             z_i and w_i (diagonal), not all w_j.

    # ---- variable layout ----
    # When pairwise penalty and pairwise constraint are both zero, skip
    # the O(n^2) pairwise slack variables entirely.  Constraint (4b)
    # is trivially satisfied (0 <= T2) and the objective has no y term,
    # so y_ij would be unconstrained dead weight.  This keeps the problem
    # O(n + nk) instead of O(n^2).
    use_pairs = (kappa_pair > 0) or (a4pair > 0 and not simple)
    nv_w = n * N
    nv_f = k * N
    nv_x = n * N
    nv_z = 0 if simple else n * N
    Pairs = n * (n - 1) // 2 if use_pairs else 0
    nv_y = Pairs * N
    nv = nv_w + nv_f + nv_x + nv_z + nv_y
    off_w = 0
    off_f = nv_w
    off_x = nv_w + nv_f
    off_z = nv_w + nv_f + nv_x
    off_y = nv_w + nv_f + nv_x + nv_z

    def widx(i, m): return off_w + m * n + i
    def fidx(j, m): return off_f + m * k + j       # factor return j in period m
    def xidx(i, m): return off_x + m * n + i
    def zidx(i, m): return off_z + m * n + i
    def yidx(i, j, m): return off_y + m * Pairs + _pair_index(i, j, n)

    # ---- objective: min -alpha*sum w + risk_gamma*sum_m (w' D w + f' f)
    #                  + kappa_dev*sum x + kappa_pair*sum y   (z has no obj term)
    # P is now DIAGONAL: 2*gamma*D on w-blocks, 2*gamma*1 on f-blocks.
    two_g = 2.0 * risk_gamma
    if simple:
        diag_blocks = [sp.csc_matrix(two_g * Sigma) for _ in range(N)]
        rest = nv - nv_w
        if rest > 0:
            diag_blocks.append(sp.csc_matrix((rest, rest)))
        Pmat = sp.block_diag(diag_blocks, format="csc")
    else:
        P_diag = np.zeros(nv)
        for m in range(N):
            wb = off_w + m * n
            fb = off_f + m * k
            P_diag[wb:wb + n] = two_g * D_diag
            P_diag[fb:fb + k] = two_g
        Pmat = sp.diags(P_diag, format="csc")
    Pmat = Pmat + sp.eye(nv, format="csc") * 1e-4   # numerical regularization

    q = np.zeros(nv)
    for m in range(N):
        for i in range(n):
            q[widx(i, m)] = -alpha
    # f has no linear cost
    q[off_x:off_x + nv_x] = kappa_dev
    if use_pairs:
        for m in range(N):
            q[off_y + m * Pairs:off_y + (m + 1) * Pairs] = kappa_pair
    if not simple:
        # z is absent from the document objective, so without a nudge MOSEK leaves
        # it loose (z > |w-u|). A 1e-6 regularizer tightens the slack to |w-u|
        # without materially moving w* (far below the 1e-4 P regularization).
        q[off_z:off_z + nv_z] = 1e-6

    # ---- constraints l <= A x <= u ----
    rows, cols, vals = [], [], []
    lb, ub = [], []

    def add(row_items, lo, hi):
        ri = len(lb)
        for c, val in row_items:
            rows.append(ri); cols.append(c); vals.append(val)
        lb.append(lo); ub.append(hi)

    # (1) w_i^(m) in [max(0,1/n-delta), 1/n+delta]
    for m in range(N):
        for i in range(n):
            add([(widx(i, m), 1.0)], max(0.0, w0[i] - delta), w0[i] + delta)

    # (2) sum_m w_i^(m) in [N/n - eps2, N/n + eps2]
    if simple:
        # total budget: 1^T w in [0.95, 1.05]
        add([(widx(i, m), 1.0) for m in range(N) for i in range(n)], 0.95, 1.05)
    else:
        eps2 = max(0.5 / n, 0.02) * N
        for i in range(n):
            add([(widx(i, m), 1.0) for m in range(N)],
                N * w0[i] - eps2, N * w0[i] + eps2)

    # (3) sum_m w_i^(m) r_i^(m) in [ret0 - eps3, ret0 + eps3]   (w_i . r_i)
    if simple:
        # total return: mu^T w >= mu^T w0
        add([(widx(i, m), mu[i]) for m in range(N) for i in range(n)],
            float(mu @ w0), INF)
    else:
        for i in range(n):
            ret0 = sum(w0[i] * r[i, m] for m in range(N))
            eps3 = max(abs(ret0) * 0.5, 1e-3)
            add([(widx(i, m), r[i, m]) for m in range(N)],
                ret0 - eps3, ret0 + eps3)

    # (4a) sum_i a4 * z_i^(m) <= T1
    if not simple:
        T1 = a4 * delta * n * 0.5
        for m in range(N):
            add([(zidx(i, m), a4) for i in range(n)], -INF, T1)

    # (4b) sum_{i<j} a4pair * y_ij^(m) <= T2
    if use_pairs and not simple:
        T2 = a4pair * (2.0 * delta) * Pairs * 0.5
        for m in range(N):
            add([(off_y + m * Pairs + pk, a4pair) for pk in range(Pairs)], -INF, T2)

    # (4z) z_i^(m) >= |w_i^(m) - u_i|
    if not simple:
        for m in range(N):
            for i in range(n):
                add([(widx(i, m), 1.0), (zidx(i, m), -1.0)], -INF, u[i])
                add([(widx(i, m), -1.0), (zidx(i, m), -1.0)], -INF, -u[i])

    # (5) downside risk, linearized (multiply original by 2):
    #   a5(z_i - w_i + u_i) + sum_{j!=i} a5pair(y_ij - w_j + w_i) <= 2 S_i
    # vars: z_i:+a5, w_i:-a5+(n-1)a5pair, w_j:-a5pair, y_ij:+a5pair
    # rhs:  2*S - a5*u_i
    if not simple:
        S = 0.01
        for m in range(N):
            for i in range(n):
                items = [(zidx(i, m), a5),
                         (widx(i, m), -a5 + (n - 1) * a5pair)]
                if use_pairs:
                    for j in range(n):
                        if j == i:
                            continue
                        items.append((widx(j, m), -a5pair))
                        items.append((yidx(min(i, j), max(i, j), m), a5pair))
                add(items, -INF, 2.0 * S - a5 * u[i])

    # (8x) x_i^(m) >= |w_i^(m) - v_i|
    for m in range(N):
        for i in range(n):
            add([(widx(i, m), 1.0), (xidx(i, m), -1.0)], -INF, v[i])
            add([(widx(i, m), -1.0), (xidx(i, m), -1.0)], -INF, -v[i])

    # (8y) y_ij^(m) >= |w_i^(m) - w_j^(m)|
    if use_pairs:
        for m in range(N):
            for ii in range(n):
                for jj in range(ii + 1, n):
                    yk = off_y + m * Pairs + _pair_index(ii, jj, n)
                    add([(widx(ii, m), 1.0), (widx(jj, m), -1.0), (yk, -1.0)], -INF, 0.0)
                    add([(widx(ii, m), -1.0), (widx(jj, m), 1.0), (yk, -1.0)], -INF, 0.0)

    # nonnegativity: x, y, z >= 0
    for m in range(N):
        for i in range(n):
            add([(xidx(i, m), 1.0)], 0.0, INF)
            if not simple:
                add([(zidx(i, m), 1.0)], 0.0, INF)
    if use_pairs:
        for m in range(N):
            for pk in range(Pairs):
                add([(off_y + m * Pairs + pk, 1.0)], 0.0, INF)

    # (6) factor equality: f_m = F' w_m  (introduces O(nk) nonzeros, keeps P diagonal)
    if not simple:
        for m in range(N):
            for j in range(k):
                items = [(fidx(j, m), -1.0)]
                for i in range(n):
                    if F[i, j] != 0.0:
                        items.append((widx(i, m), F[i, j]))
                add(items, 0.0, 0.0)

    A = sp.csr_matrix((vals, (rows, cols)), shape=(len(lb), nv)).tocsc()

    return {
        "P": Pmat, "q": q, "A": A,
        "l": np.array(lb, dtype=float), "u": np.array(ub, dtype=float),
        "n": nv, "m": A.shape[0],
        "n_assets": n, "N": N, "k_factors": k,
        "w0": w0, "mu0": float(mu @ w0), "r0": r,
        "layout": {"w": off_w, "f": off_f, "x": off_x, "z": off_z, "y": off_y,
                   "nv_w": nv_w, "nv_f": nv_f, "nv_x": nv_x, "nv_z": nv_z,
                   "Pairs": Pairs},
    }


if __name__ == "__main__":
    for na in [10, 30, 50, 100]:
        for Np in [1, 3]:
            prob = generate_problem(na, N=Np)
            print(f"n_assets={na:3d} N={Np}  vars={prob['n']:6d}  cons={prob['m']:7d}  "
                  f"P_nnz={prob['P'].nnz:6d}  A_nnz={prob['A'].nnz:8d}  k={prob['k_factors']}")
