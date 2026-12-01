#!/usr/bin/env python3
"""Exact full five-constraint portfolio QP builder.

This module implements the five-constraint portfolio model in report/report.tex:

  objective:
    -sum_i alpha_i' w_i + sum_i w_i' A_i w_i
    + kappa_dev * sum_i |w_i - v_i|
    + kappa_pair * sum_{i<j} |w_i - w_j|

  ``alpha_i`` may be supplied per asset and period; each asset may also
  supply an ``N``-by-``N`` risk matrix ``A_i`` across its periods.
  The default risk matrix is the positive-semidefinite ``var(r_i) I_N``.
  Objective scores ``alpha_i`` and the constraint (3) return vector ``r_i``
  are independent parameters.  The model permits separate references
  ``v_i`` in the objective and ``u_i`` in constraints (4)-(5).  This builder
  uses the explicit instance policy ``v_i = u_i = w0`` so the same exact
  positive/negative decomposition can be shared by both groups.

  Objective and constraint coefficients may similarly be scalars, per-asset
  vectors, per-pair vectors, or period-indexed matrices.  They are normalized
  to ``*_values`` matrices in the returned problem dictionary.

  constraints:
    (1) per-period weight bounds
    (2) cumulative weight bounds
    (3) cumulative return-contribution bounds
    (4a) path deviation L1 ball
    (4b) pair deviation L1 ball
    (5) downside-risk rows, including the pairwise neg(...) coupling

The L1 terms are represented with nonnegative positive/negative parts:

  s_plus - s_minus = w - v
  q_plus - q_minus = w_i - w_j

Because kappa_dev and kappa_pair are positive, the objective drives the
positive/negative parts to the exact positive/negative decomposition.
This avoids loose slacks such as z >= |w-u|, which can make constraint (4a)
stricter than the original problem.

The returned problem is in the standard OSQP/MOSEK form

  minimize 0.5 x' P x + q' x
  subject to l <= A x <= u
"""

from __future__ import annotations

import os
import sys

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, os.path.dirname(__file__))
from portfolio_problem import _load_returns, _pair_index


DEFAULT_FULL5_MONTHS = 240


INF = 1e10


def _as_period_vector(value, N, default):
    if value is None:
        return np.full(N, float(default), dtype=float)
    arr = np.asarray(value, dtype=float)
    if arr.ndim == 0:
        return np.full(N, float(arr), dtype=float)
    if arr.size != N:
        raise ValueError("expected %d period values, got %d" % (N, arr.size))
    return arr.reshape(N)


def _as_alpha_matrix(alpha, n_assets, periods):
    arr = np.asarray(alpha, dtype=float)
    if arr.ndim == 0:
        result = np.full((n_assets, periods), float(arr), dtype=float)
    elif arr.shape == (n_assets,):
        result = np.repeat(arr.reshape(n_assets, 1), periods, axis=1)
    elif arr.shape == (periods,):
        result = np.tile(arr.reshape(1, periods), (n_assets, 1))
    elif arr.shape == (n_assets, periods):
        result = arr.copy()
    else:
        raise ValueError(
            "alpha must be scalar, length n_assets, length N, or shape "
            "(n_assets, N)"
        )
    if not np.isfinite(result).all():
        raise ValueError("alpha must be finite")
    return result


def _as_asset_matrix(value, n_assets, periods, name):
    """Normalize an asset coefficient to shape ``(n_assets, periods)``."""
    arr = np.asarray(value, dtype=float)
    if arr.ndim == 0:
        result = np.full((n_assets, periods), float(arr), dtype=float)
    elif arr.shape == (n_assets,):
        result = np.repeat(arr.reshape(n_assets, 1), periods, axis=1)
    elif arr.shape == (periods,):
        result = np.tile(arr.reshape(1, periods), (n_assets, 1))
    elif arr.shape == (n_assets, periods):
        result = arr.copy()
    else:
        raise ValueError(
            f"{name} must be scalar, length {n_assets}, length {periods}, "
            f"or shape ({n_assets}, {periods})"
        )
    if not np.isfinite(result).all():
        raise ValueError(f"{name} must be finite")
    return result


def _as_pair_matrix(value, n_assets, periods, name):
    """Normalize a pair coefficient to shape ``(Pairs, periods)``."""
    pairs = n_assets * (n_assets - 1) // 2
    arr = np.asarray(value, dtype=float)
    if arr.ndim == 0:
        result = np.full((pairs, periods), float(arr), dtype=float)
    elif arr.shape == (pairs,):
        result = np.repeat(arr.reshape(pairs, 1), periods, axis=1)
    elif arr.shape == (periods,):
        result = np.tile(arr.reshape(1, periods), (pairs, 1))
    elif arr.shape == (pairs, periods):
        result = arr.copy()
    elif arr.shape == (n_assets, n_assets):
        if not np.allclose(arr, arr.T, rtol=1e-10, atol=1e-12):
            raise ValueError(f"{name} matrix must be symmetric")
        pair_values = np.asarray(
            [
                arr[i, j]
                for i in range(n_assets)
                for j in range(i + 1, n_assets)
            ],
            dtype=float,
        )
        result = np.repeat(pair_values.reshape(pairs, 1), periods, axis=1)
    elif arr.shape == (periods, n_assets, n_assets):
        if not np.allclose(
            arr, np.swapaxes(arr, 1, 2), rtol=1e-10, atol=1e-12
        ):
            raise ValueError(f"{name} matrices must be symmetric")
        result = np.asarray(
            [
                [
                    arr[m, i, j]
                    for i in range(n_assets)
                    for j in range(i + 1, n_assets)
                ]
                for m in range(periods)
            ],
            dtype=float,
        ).T
    else:
        raise ValueError(
            f"{name} must be scalar, shape ({pairs},), shape ({periods},), "
            f"shape ({pairs}, {periods}), shape ({n_assets}, {n_assets}), "
            f"or shape ({periods}, {n_assets}, {n_assets})"
        )
    if not np.isfinite(result).all():
        raise ValueError(f"{name} must be finite")
    return result


def _default_asset_risk_matrices(returns, periods):
    variances = np.var(returns, axis=0, ddof=1)
    matrices = np.zeros(
        (returns.shape[1], periods, periods), dtype=float
    )
    for i, variance in enumerate(variances):
        matrices[i] = np.eye(periods) * max(float(variance), 1e-12)
    return matrices


def _as_risk_matrices(risk_matrices, returns, periods):
    if risk_matrices is None:
        return _default_asset_risk_matrices(returns, periods)
    matrices = np.asarray(risk_matrices, dtype=float)
    expected = (returns.shape[1], periods, periods)
    if matrices.shape != expected:
        raise ValueError(
            "risk_matrices must have shape (n_assets, N, N); got %s"
            % (matrices.shape,)
        )
    if not np.isfinite(matrices).all():
        raise ValueError("risk_matrices must be finite")
    if not np.allclose(matrices, np.swapaxes(matrices, 1, 2)):
        raise ValueError("each A_i must be symmetric")
    for i, matrix in enumerate(matrices):
        min_eig = float(np.linalg.eigvalsh(matrix).min())
        if min_eig < -1e-10:
            raise ValueError(
                "risk_matrices[%d] must be positive semidefinite" % i
            )
    return matrices.copy()


def build_full5(
    n_assets,
    N=1,
    months=DEFAULT_FULL5_MONTHS,
    alpha=1.0,
    risk_gamma=1.0,
    risk_matrices=None,
    kappa_dev=0.5,
    kappa_pair=0.15,
    delta=None,
    a4=1.0,
    a4pair=0.3,
    a5=1.0,
    a5pair=0.05,
    path_budget=None,
    pair_budget=None,
    downside_budget=None,
    global_budget=None,
    seed=42,
):
    """Build the exact five-constraint QP.

    Parameters are scalar unless documented otherwise.  ``path_budget``,
    ``pair_budget`` and ``downside_budget`` may be scalars or length-N arrays.
    ``global_budget`` is an optional ``(lower, upper)`` stress-test bound on
    the total weight ``sum_{i,m} w_i(m)``.
    """
    if n_assets < 2:
        raise ValueError("n_assets must be at least 2")
    if N < 1:
        raise ValueError("N must be positive")

    mu, Sigma, rets = _load_returns(n_assets, months, seed=seed)
    n = int(n_assets)
    N = int(N)
    T = rets.shape[0]
    alpha_values = _as_alpha_matrix(alpha, n, N)
    risk_matrices = _as_risk_matrices(risk_matrices, rets, N)
    kappa_dev_values = _as_asset_matrix(
        kappa_dev, n, N, "kappa_dev"
    )
    kappa_pair_values = _as_pair_matrix(
        kappa_pair, n, N, "kappa_pair"
    )
    a4_i = _as_asset_matrix(a4, n, N, "a4")
    a4_pair = _as_pair_matrix(a4pair, n, N, "a4pair")
    a5_i = _as_asset_matrix(a5, n, N, "a5")
    a5_pair = _as_pair_matrix(a5pair, n, N, "a5pair")
    if np.any(kappa_dev_values < 0.0) or np.any(kappa_pair_values < 0.0):
        raise ValueError("L1 objective coefficients must be nonnegative")
    if (
        np.any(a4_i < 0.0)
        or np.any(a4_pair < 0.0)
        or np.any(a5_i < 0.0)
        or np.any(a5_pair < 0.0)
    ):
        raise ValueError("constraint coefficients must be nonnegative")

    r = np.zeros((n, N), dtype=float)
    for m in range(N):
        r[:, m] = rets[T - N + m, :] if T - N + m >= 0 else rets[m % T, :]

    if delta is None:
        delta = max(0.10, 10.0 / n)
    delta = float(delta)
    if not np.isfinite(delta) or delta < 0.0:
        raise ValueError("delta must be finite and nonnegative")
    if not np.isfinite(float(risk_gamma)) or float(risk_gamma) < 0.0:
        raise ValueError("risk_gamma must be finite and nonnegative")

    w0 = np.ones(n, dtype=float) / n
    # The lifted layout has one shared deviation decomposition. Sharing it is
    # exact for the documented instance policy v_i = u_i = w0.
    v = w0.copy()
    u_ref = w0.copy()

    Pairs = n * (n - 1) // 2
    n_w = n * N
    n_s = n * N
    n_q = Pairs * N
    nv = n_w + 2 * n_s + 2 * n_q

    off_w = 0
    off_sp = n_w
    off_sm = off_sp + n_s
    off_qp = off_sm + n_s
    off_qm = off_qp + n_q

    def widx(i, m):
        return off_w + m * n + i

    def spidx(i, m):
        return off_sp + m * n + i

    def smidx(i, m):
        return off_sm + m * n + i

    def qpidx(i, j, m):
        return off_qp + m * Pairs + _pair_index(i, j, n)

    def qmidx(i, j, m):
        return off_qm + m * Pairs + _pair_index(i, j, n)

    # Objective: per-asset temporal risk on w and linear costs on all slacks.
    p_rows = []
    p_cols = []
    p_vals = []
    for i in range(n):
        for m in range(N):
            for mp in range(N):
                value = 2.0 * float(risk_gamma) * risk_matrices[i, m, mp]
                if value != 0.0:
                    p_rows.append(widx(i, m))
                    p_cols.append(widx(i, mp))
                    p_vals.append(value)
    P = sp.csc_matrix(
        (p_vals, (p_rows, p_cols)), shape=(nv, nv), dtype=float
    )
    P = P + sp.eye(nv, format="csc") * 1e-8

    q = np.zeros(nv, dtype=float)
    for m in range(N):
        for i in range(n):
            q[widx(i, m)] = -alpha_values[i, m]
    # Coefficient matrices are period-major in the QP variable layout.
    q[off_sp:off_sp + n_s] = kappa_dev_values.T.reshape(-1)
    q[off_sm:off_sm + n_s] = kappa_dev_values.T.reshape(-1)
    q[off_qp:off_qp + n_q] = kappa_pair_values.T.reshape(-1)
    q[off_qm:off_qm + n_q] = kappa_pair_values.T.reshape(-1)

    # Default budgets are positive and scale with the feasible reference box.
    # The reference portfolio itself has zero L1 deviation and zero downside
    # terms, so these budgets guarantee at least one feasible point.
    path_budget = _as_period_vector(
        path_budget, N, 0.02 * n * delta
    )
    pair_budget = _as_period_vector(
        pair_budget, N, 0.01 * Pairs * 2.0 * delta
    )
    if not np.isfinite(path_budget).all() or np.any(path_budget < 0.0):
        raise ValueError("path_budget must be finite and nonnegative")
    if not np.isfinite(pair_budget).all() or np.any(pair_budget < 0.0):
        raise ValueError("pair_budget must be finite and nonnegative")
    if downside_budget is None:
        downside_budget = np.full((n, N), 0.10, dtype=float)
    else:
        downside_budget = np.asarray(downside_budget, dtype=float)
        if downside_budget.ndim == 0:
            downside_budget = np.full((n, N), float(downside_budget), dtype=float)
        elif downside_budget.shape == (N,):
            downside_budget = np.tile(downside_budget.reshape(1, N), (n, 1))
        elif downside_budget.shape != (n, N):
            raise ValueError(
                "downside_budget must be scalar, length N, or shape (n_assets, N)"
            )
    if (
        not np.isfinite(downside_budget).all()
        or np.any(downside_budget < 0.0)
    ):
        raise ValueError(
            "downside_budget must be finite and nonnegative"
        )

    if global_budget is not None:
        lower, upper = (float(value) for value in global_budget)
        if (
            not np.isfinite(lower)
            or not np.isfinite(upper)
            or lower > upper
        ):
            raise ValueError(
                "global_budget must be finite and ordered lower <= upper"
            )

    rows = []
    cols = []
    vals = []
    lb = []
    ub = []

    def add(items, lo, hi):
        ri = len(lb)
        for col, val in items:
            if val == 0.0:
                continue
            rows.append(ri)
            cols.append(col)
            vals.append(float(val))
        lb.append(float(lo))
        ub.append(float(hi))

    # (1) per-period weight bounds.
    for m in range(N):
        for i in range(n):
            add(
                [(widx(i, m), 1.0)],
                max(0.0, w0[i] - delta),
                w0[i] + delta,
            )

    # (2) cumulative weight bounds.
    eps2 = max(0.5 / n, 0.02) * N
    for i in range(n):
        add(
            [(widx(i, m), 1.0) for m in range(N)],
            N * w0[i] - eps2,
            N * w0[i] + eps2,
        )

    # (3) cumulative return-contribution bounds.
    for i in range(n):
        ret0 = float(sum(w0[i] * r[i, m] for m in range(N)))
        eps3 = max(abs(ret0) * 0.5, 1e-3)
        add(
            [(widx(i, m), r[i, m]) for m in range(N)],
            ret0 - eps3,
            ret0 + eps3,
        )

    # Equality decomposition for deviation slacks:
    #   s_plus - s_minus = w - v
    for m in range(N):
        for i in range(n):
            add(
                [
                    (widx(i, m), -1.0),
                    (spidx(i, m), 1.0),
                    (smidx(i, m), -1.0),
                ],
                -v[i],
                -v[i],
            )

    # Equality decomposition for pair slacks:
    #   q_plus - q_minus = w_i - w_j
    for m in range(N):
        for i in range(n):
            for j in range(i + 1, n):
                add(
                    [
                        (widx(i, m), -1.0),
                        (widx(j, m), 1.0),
                        (qpidx(i, j, m), 1.0),
                        (qmidx(i, j, m), -1.0),
                    ],
                    0.0,
                    0.0,
                )

    # (4a) path-deviation L1 ball.
    for m in range(N):
        add(
            [
                (spidx(i, m), a4_i[i, m])
                for i in range(n)
            ]
            + [
                (smidx(i, m), a4_i[i, m])
                for i in range(n)
            ],
            -INF,
            path_budget[m],
        )

    # (4b) pairwise-deviation L1 ball.
    for m in range(N):
        add(
            [
                (qpidx(i, j, m), a4_pair[_pair_index(i, j, n), m])
                for i in range(n)
                for j in range(i + 1, n)
            ]
            + [
                (qmidx(i, j, m), a4_pair[_pair_index(i, j, n), m])
                for i in range(n)
                for j in range(i + 1, n)
            ],
            -INF,
            pair_budget[m],
        )

    # (5) downside-risk rows, including all pairwise neg(w_j - w_i) terms.
    #
    # For the sorted pair (a, b), a < b:
    #   q_plus(a, b)  = neg(w_b - w_a)
    #   q_minus(a, b) = neg(w_a - w_b)
    # Therefore row i uses q_plus for j > i and q_minus for j < i.
    for m in range(N):
        for i in range(n):
            items = [(smidx(i, m), a5_i[i, m])]
            for j in range(n):
                if i == j:
                    continue
                a, b = (i, j) if i < j else (j, i)
                pair_col = qpidx(a, b, m) if i < j else qmidx(a, b, m)
                items.append(
                    (
                        pair_col,
                        a5_pair[_pair_index(a, b, n), m],
                    )
                )
            add(items, -INF, downside_budget[i, m])

    # Optional stress-test variant: total weight bound for all periods.
    if global_budget is not None:
        lower, upper = (float(value) for value in global_budget)
        add(
            [(widx(i, m), 1.0) for m in range(N) for i in range(n)],
            lower,
            upper,
        )

    # Nonnegativity of all positive/negative decomposition variables.
    for col in range(off_sp, nv):
        add([(col, 1.0)], 0.0, INF)

    A = sp.csr_matrix((vals, (rows, cols)), shape=(len(lb), nv)).tocsc()
    lower = np.asarray(lb, dtype=float)
    upper = np.asarray(ub, dtype=float)

    x0 = np.zeros(nv, dtype=float)
    for m in range(N):
        for i in range(n):
            x0[widx(i, m)] = w0[i]

    return {
        "months": int(months),
        "P": P,
        "q": q,
        "A": A,
        "l": lower,
        "u": upper,
        "n": nv,
        "m": A.shape[0],
        "n_assets": n,
        "N": N,
        "Pairs": Pairs,
        "w0": w0,
        "v": v,
        "u_ref": u_ref,
        "reference_policy": "common_v_u",
        "r": r,
        "mu": mu,
        "Sigma": Sigma,
        "delta": delta,
        "alpha": alpha_values.copy(),
        "alpha_values": alpha_values,
        "seed": None if seed is None else int(seed),
        "risk_gamma": float(risk_gamma),
        "risk_matrices": risk_matrices,
        "kappa_dev": (
            float(kappa_dev)
            if np.asarray(kappa_dev).ndim == 0
            else kappa_dev_values
        ),
        "kappa_pair": (
            float(kappa_pair)
            if np.asarray(kappa_pair).ndim == 0
            else kappa_pair_values
        ),
        "a4": float(a4) if np.asarray(a4).ndim == 0 else a4_i,
        "a4pair": (
            float(a4pair)
            if np.asarray(a4pair).ndim == 0
            else a4_pair
        ),
        "a5": float(a5) if np.asarray(a5).ndim == 0 else a5_i,
        "a5pair": (
            float(a5pair)
            if np.asarray(a5pair).ndim == 0
            else a5_pair
        ),
        "kappa_dev_values": kappa_dev_values,
        "kappa_pair_values": kappa_pair_values,
        "a4_values": a4_i,
        "a4pair_values": a4_pair,
        "a5_values": a5_i,
        "a5pair_values": a5_pair,
        "path_budget": path_budget,
        "pair_budget": pair_budget,
        "downside_budget": downside_budget,
        "global_budget": global_budget,
        "layout": {
            "w": off_w,
            "s_plus": off_sp,
            "s_minus": off_sm,
            "q_plus": off_qp,
            "q_minus": off_qm,
        },
        "x0": x0,
    }


def max_violation(x, A, l, u):
    """Return the maximum absolute constraint violation."""
    Ax = np.asarray(A @ np.asarray(x, dtype=float)).ravel()
    lower = np.maximum(0.0, l - Ax)
    upper = np.maximum(0.0, Ax - u)
    return float(max(np.max(lower) if lower.size else 0.0,
                     np.max(upper) if upper.size else 0.0))


def original_objective(prob, x):
    """Evaluate the original minimization objective at a full5 solution."""
    x = np.asarray(x, dtype=float)
    n = prob["n_assets"]
    N = prob["N"]
    Pairs = prob["Pairs"]
    off_w = prob["layout"]["w"]
    off_sp = prob["layout"]["s_plus"]
    off_sm = prob["layout"]["s_minus"]
    off_qp = prob["layout"]["q_plus"]
    off_qm = prob["layout"]["q_minus"]

    w = x[off_w:off_w + n * N].reshape(N, n).T
    smooth = -float(np.sum(prob["alpha_values"] * w))
    for i in range(n):
        smooth += prob["risk_gamma"] * float(
            w[i] @ prob["risk_matrices"][i] @ w[i]
        )

    s_plus = x[off_sp:off_sp + n * N]
    s_minus = x[off_sm:off_sm + n * N]
    q_plus = x[off_qp:off_qp + Pairs * N]
    q_minus = x[off_qm:off_qm + Pairs * N]

    dev_coefficients = prob.get("kappa_dev_values")
    pair_coefficients = prob.get("kappa_pair_values")
    if dev_coefficients is None:
        dev_coefficients = np.full(
            (n, N), float(prob["kappa_dev"]), dtype=float
        )
    if pair_coefficients is None:
        pair_coefficients = np.full(
            (Pairs, N), float(prob["kappa_pair"]), dtype=float
        )
    return float(
        smooth
        + np.dot(
            dev_coefficients.T.reshape(-1),
            s_plus + s_minus,
        )
        + np.dot(
            pair_coefficients.T.reshape(-1),
            q_plus + q_minus,
        )
    )


def decomposition_residuals(prob, x):
    """Return max residuals of the exact positive/negative decompositions."""
    x = np.asarray(x, dtype=float)
    n = prob["n_assets"]
    N = prob["N"]
    Pairs = prob["Pairs"]
    off_w = prob["layout"]["w"]
    off_sp = prob["layout"]["s_plus"]
    off_sm = prob["layout"]["s_minus"]
    off_qp = prob["layout"]["q_plus"]
    off_qm = prob["layout"]["q_minus"]

    w = x[off_w:off_w + n * N].reshape(N, n).T
    spart = x[off_sp:off_sp + n * N].reshape(N, n).T
    sminu = x[off_sm:off_sm + n * N].reshape(N, n).T
    res_s = spart - sminu - (w - prob["v"][:, None])

    qp = x[off_qp:off_qp + Pairs * N].reshape(N, Pairs).T
    qm = x[off_qm:off_qm + Pairs * N].reshape(N, Pairs).T
    res_q = np.zeros_like(qp)
    for m in range(N):
        for i in range(n):
            for j in range(i + 1, n):
                k = _pair_index(i, j, n)
                res_q[k, m] = (
                    qp[k, m]
                    - qm[k, m]
                    - (w[i, m] - w[j, m])
                )
    return {
        "s": float(np.max(np.abs(res_s))),
        "q": float(np.max(np.abs(res_q))) if res_q.size else 0.0,
    }


def downside_matrix(prob):
    """Return the sparse matrix of downside rows in original row order."""
    from portfolio.methods.row_groups import full5_row_groups

    downside = full5_row_groups(prob).downside
    return prob["A"][downside.start:downside.stop].tocsr()


def downside_slacks(prob, x):
    """Return per-asset downside slack ``S_i(m) - downside_expression``."""
    x = np.asarray(x, dtype=float)
    n = int(prob["n_assets"])
    periods = int(prob["N"])
    budget = np.asarray(prob["downside_budget"], dtype=float)
    if x.size != int(prob["n"]):
        raise ValueError("solution has incorrect dimension")
    rhs = budget.T.reshape(-1)
    slack = rhs - np.asarray(downside_matrix(prob) @ x).ravel()
    return slack.reshape(periods, n).T


def downside_slacks_in_row_order(prob, x):
    """Return downside slacks in the same order as the sparse constraint rows.

    ``downside_slacks`` exposes a user-facing ``(n_assets, periods)`` matrix.
    Constraint rows are stored period-major, so callers that index active rows
    must flatten back to ``(period, asset)`` order rather than using C-order
    ``reshape(-1)`` on the user-facing matrix.
    """
    return downside_slacks(prob, x).reshape(-1, order="F")
