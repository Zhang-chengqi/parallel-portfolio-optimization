"""Structure-aware evaluation of pairwise portfolio terms.

The complete graph of pairwise differences contains O(n^2) entries.  Sorting
the weights lets us evaluate the negative pair sums for all assets with one
prefix/suffix scan, which is the first building block for dense-row
constraint generation.
"""

from __future__ import annotations

import numpy as np


def _as_weights(weights: np.ndarray) -> np.ndarray:
    values = np.asarray(weights, dtype=float)
    if values.ndim != 1:
        raise ValueError("weights must be one-dimensional")
    if not np.isfinite(values).all():
        raise ValueError("weights must be finite")
    return values


def pairwise_negative_sums(weights: np.ndarray) -> np.ndarray:
    """Return ``sum_{j != i} neg(w_j - w_i)`` for every asset.

    Since ``neg(x) = max(-x, 0)``, this is equivalently
    ``sum_{j != i} max(0, w_i - w_j)``.
    """
    values = _as_weights(weights)
    n = values.size
    if n == 0:
        return np.empty(0, dtype=float)

    order = np.argsort(values, kind="stable")
    sorted_values = values[order]
    prefix = np.concatenate([[0.0], np.cumsum(sorted_values)])
    lower = np.searchsorted(sorted_values, sorted_values, side="left")
    sums_sorted = lower * sorted_values - prefix[lower]

    result = np.empty(n, dtype=float)
    result[order] = sums_sorted
    return result


def pairwise_negative_sums_weighted(
    weights: np.ndarray,
    pair_weights: np.ndarray,
) -> np.ndarray:
    """Return weighted negative pair sums for arbitrary pair coefficients."""
    values = _as_weights(weights)
    coefficients = np.asarray(pair_weights, dtype=float).reshape(-1)
    n = values.size
    pairs = n * (n - 1) // 2
    if coefficients.size != pairs:
        raise ValueError("pair_weights has incorrect length")
    if not np.isfinite(coefficients).all() or np.any(coefficients < 0.0):
        raise ValueError("pair_weights must be finite and nonnegative")

    result = np.zeros(n, dtype=float)
    cursor = 0
    for i in range(n):
        for j in range(i + 1, n):
            coefficient = coefficients[cursor]
            delta = values[i] - values[j]
            if delta > 0.0:
                result[i] += coefficient * delta
            elif delta < 0.0:
                result[j] -= coefficient * delta
            cursor += 1
    return result


def pairwise_negative_sums_bruteforce(weights: np.ndarray) -> np.ndarray:
    """Reference O(n^2) implementation used for tests and diagnostics."""
    values = _as_weights(weights)
    result = np.zeros(values.size, dtype=float)
    for i, value in enumerate(values):
        result[i] = np.maximum(value - values, 0.0).sum()
    return result


def pairwise_absolute_sum(weights: np.ndarray) -> float:
    """Return ``sum_{i < j} |w_i - w_j|`` using the sorted representation."""
    values = _as_weights(weights)
    sorted_values = np.sort(values)
    coefficients = 2.0 * np.arange(values.size) - (values.size - 1)
    return float(np.dot(coefficients, sorted_values))


def downside_expression_from_weights(
    weights: np.ndarray,
    reference: np.ndarray,
    a5: float,
    a5pair: float,
) -> np.ndarray:
    """Evaluate the downside expression without materializing q variables."""
    values = _as_weights(weights)
    ref = _as_weights(reference)
    if values.shape != ref.shape:
        raise ValueError("weights and reference must have the same shape")
    return (
        float(a5) * np.maximum(ref - values, 0.0)
        + float(a5pair) * pairwise_negative_sums(values)
    )


def downside_slacks_structured(prob, x: np.ndarray) -> np.ndarray:
    """Evaluate full5 downside slacks without explicit q/s pair scans.

    The returned array has shape ``(n_assets, N)`` and matches the original
    inequality when the decomposition variables are exact.
    """
    values = np.asarray(x, dtype=float)
    n = int(prob["n_assets"])
    periods = int(prob["N"])
    layout = prob["layout"]
    off_w = int(layout["w"])
    off_sm = int(layout["s_minus"])
    if values.size != int(prob["n"]):
        raise ValueError("solution has incorrect dimension")

    weights = values[off_w:off_w + n * periods].reshape(periods, n).T
    s_minus = values[off_sm:off_sm + n * periods].reshape(periods, n).T
    budget = np.asarray(prob["downside_budget"], dtype=float)
    a5_values = prob.get("a5_values")
    if a5_values is None:
        a5_values = np.full((n, periods), float(prob["a5"]), dtype=float)
    a5_pair_values = prob.get("a5pair_values")
    if a5_pair_values is None:
        a5_pair_values = np.full(
            (n * (n - 1) // 2, periods),
            float(prob["a5pair"]),
            dtype=float,
        )
    expression = np.empty((n, periods), dtype=float)
    for m in range(periods):
        expression[:, m] = (
            a5_values[:, m] * s_minus[:, m]
            + pairwise_negative_sums_weighted(
                weights[:, m],
                a5_pair_values[:, m],
            )
        )
    return budget - expression


def downside_row_linearization(
    weights: np.ndarray,
    index: int,
) -> tuple[float, np.ndarray, float]:
    """Return value, subgradient, and squared norm of one downside row.

    The row is

        g_i(w) = sum_{j != i} max(w_i - w_j, 0).

    For distinct values this is the usual gradient.  At ties we select the
    zero subgradient contribution for the tied pair; this is a valid
    subgradient, but relying on it for a projection requires a separate
    tie-handling argument.
    """
    values = _as_weights(weights)
    if index < 0 or index >= values.size:
        raise IndexError("downside row index is out of range")

    lower = values < values[index]
    count = int(np.count_nonzero(lower))
    value = count * values[index] - float(np.sum(values[lower]))

    gradient = np.zeros(values.size, dtype=float)
    gradient[index] = float(count)
    gradient[lower] = -1.0
    norm2 = float(count * count + count)
    return value, gradient, norm2


def project_downside_row(
    weights: np.ndarray,
    index: int,
    budget: float,
) -> np.ndarray:
    """Project one weight vector onto one downside-row set.

    The set is

        C_i(S) = {w : sum_{j != i} max(w_i - w_j, 0) <= S}.

    For a violated row, the projection is piecewise linear.  Let

        d_j = w_i - w_j,  j != i.

    The function enumerates the possible strict-active prefix and the
    possible tied plateau.  For fixed ``m`` strict-active coordinates and
    ``q`` tied coordinates, the KKT equations reduce to a 2-by-2 linear
    system in the projected row value ``t`` and multiplier ``lambda``.
    Valid candidates are scored by squared distance; this is an O(n^2)
    reference implementation.  It deliberately handles ties, where the
    projection is non-differentiable and a single subgradient formula is not
    sufficient.
    """
    values = _as_weights(weights)
    n = values.size
    if index < 0 or index >= n:
        raise IndexError("downside row index is out of range")
    rhs = float(budget)
    if not np.isfinite(rhs) or rhs < 0.0:
        raise ValueError("budget must be finite and nonnegative")

    current = float(np.maximum(values[index] - values, 0.0).sum())
    if current <= rhs:
        return values.copy()

    mask = np.ones(n, dtype=bool)
    mask[index] = False
    other_indices = np.flatnonzero(mask)
    order = np.argsort(values[other_indices], kind="stable")
    sorted_indices = other_indices[order]
    sorted_values = values[sorted_indices]
    prefix = np.cumsum(sorted_values)
    scale = max(1.0, float(np.max(np.abs(values))), abs(rhs))
    tol = 1e-10 * scale

    best_candidate = None
    best_distance = float("inf")
    # m is the number of coordinates strictly below t, q is the number that
    # tie with t.  The sorted-order prefix argument is why only these two
    # contiguous groups need to be considered.
    for m in range(1, sorted_values.size + 1):
        sum_strict = float(prefix[m - 1])
        a = (rhs + sum_strict) / m
        for q in range(0, sorted_values.size - m + 1):
            sum_tied = (
                0.0
                if q == 0
                else float(prefix[m + q - 1] - prefix[m - 1])
            )
            b = values[index] + sum_tied
            denominator = float(1 + m + q)
            t = (b + m * a) / denominator
            lam = t - a
            if lam < -tol:
                continue

            # Active coordinates may land exactly on the boundary t.  That
            # boundary case is represented by a valid tie subgradient.
            if sorted_values[m - 1] + lam > t + tol:
                continue

            # Tied coordinates lie on the plateau between t-lambda and t.
            if q:
                tied = sorted_values[m:m + q]
                if np.any(tied < t - lam - tol):
                    continue
                if np.any(tied > t + tol):
                    continue

            # Remaining coordinates stay strictly above t.
            if m + q < sorted_values.size:
                if sorted_values[m + q] < t - tol:
                    continue

            # The row value is identically equal to rhs for a valid
            # candidate, but retain a numerical check before scoring.
            projected_value = float(
                m * t
                - np.sum(sorted_values[:m])
                - m * lam
            )
            if projected_value > rhs + 100.0 * tol:
                continue
            tied_distance = (
                0.0
                if q == 0
                else float(
                    np.sum((t - sorted_values[m:m + q]) ** 2)
                )
            )
            distance = 0.5 * (
                (t - values[index]) ** 2
                + m * lam * lam
                + tied_distance
            )
            if distance < best_distance:
                best_candidate = (m, q, t, lam)
                best_distance = distance

    if best_candidate is not None:
        m, q, t, lam = best_candidate
        result = values.copy()
        result[index] = t
        result[sorted_indices[:m]] = sorted_values[:m] + lam
        if q:
            result[sorted_indices[m:m + q]] = t
        return result

    raise RuntimeError(
        "failed to find a downside-row projection candidate; "
        "check tolerances and input conditioning"
    )


def downside_row_value_with_reference(
    weights: np.ndarray,
    index: int,
    reference: float,
    c_reference: float,
    c_pair: float,
) -> float:
    """Evaluate ``c_ref * neg(v-w_i) + c_pair * sum_j neg(w_j-w_i)``."""
    values = _as_weights(weights)
    if index < 0 or index >= values.size:
        raise IndexError("downside row index is out of range")
    if c_reference < 0.0 or c_pair < 0.0:
        raise ValueError("downside coefficients must be nonnegative")
    return float(
        float(c_reference) * max(float(reference) - values[index], 0.0)
        + float(c_pair)
        * np.maximum(values[index] - values, 0.0).sum()
    )


def project_downside_row_with_reference(
    weights: np.ndarray,
    index: int,
    reference: float,
    budget: float,
    c_reference: float,
    c_pair: float,
) -> np.ndarray:
    """Project onto the full downside set with reference loss.

    The set is

        c_ref * max(v - w_i, 0)
        + c_pair * sum_{j != i} max(w_i - w_j, 0) <= S.

    The implementation enumerates the reference state (below, above, or on
    the plateau), the strict pair-active prefix, and the pair-tied plateau.
    For each state, the KKT equations reduce to a 2-by-2 linear system.  This
    is an exact O(n^2) reference implementation intended for tie/boundary
    validation and as the specification for a later GPU implementation.
    """
    values = _as_weights(weights)
    n = values.size
    if index < 0 or index >= n:
        raise IndexError("downside row index is out of range")
    rhs = float(budget)
    ref = float(reference)
    ref_coef = float(c_reference)
    pair_coef = float(c_pair)
    if not np.isfinite(rhs) or rhs < 0.0:
        raise ValueError("budget must be finite and nonnegative")
    if not np.isfinite(ref):
        raise ValueError("reference must be finite")
    if ref_coef < 0.0 or pair_coef <= 0.0:
        raise ValueError(
            "c_reference must be nonnegative and c_pair must be positive"
        )
    if (
        downside_row_value_with_reference(
            values, index, ref, ref_coef, pair_coef
        )
        <= rhs
    ):
        return values.copy()

    ratio = ref_coef / pair_coef
    normalized_budget = rhs / pair_coef
    other_indices = np.flatnonzero(np.arange(n) != index)
    order = other_indices[
        np.argsort(values[other_indices], kind="stable")
    ]
    sorted_values = values[order]
    prefix = np.cumsum(sorted_values)
    scale = max(
        1.0,
        float(np.max(np.abs(values))),
        abs(ref),
        abs(normalized_budget),
    )
    tolerance = 1e-11 * scale
    best = None
    best_distance = float("inf")

    def consider(
        m: int,
        q: int,
        sum_strict: float,
        projected_i: float,
        multiplier: float,
    ) -> None:
        nonlocal best, best_distance
        if not np.isfinite(projected_i) or not np.isfinite(multiplier):
            return
        if multiplier < -tolerance:
            return
        if m and sorted_values[m - 1] + multiplier > projected_i + tolerance:
            return
        if q:
            tied = sorted_values[m:m + q]
            if np.any(tied < projected_i - multiplier - tolerance):
                return
            if np.any(tied > projected_i + tolerance):
                return
        if (
            m + q < sorted_values.size
            and sorted_values[m + q] < projected_i - tolerance
        ):
            return

        normalized_value = (
            ratio * max(ref - projected_i, 0.0)
            + m * projected_i
            - sum_strict
            - m * multiplier
        )
        if normalized_value > normalized_budget + 100.0 * tolerance:
            return
        distance = 0.5 * (
            (projected_i - values[index]) ** 2
            + m * multiplier * multiplier
            + (
                0.0
                if q == 0
                else np.sum(
                    (projected_i - sorted_values[m:m + q]) ** 2
                )
            )
        )
        if distance >= best_distance:
            return

        candidate = values.copy()
        candidate[index] = projected_i
        candidate[order[:m]] = sorted_values[:m] + multiplier
        if q:
            candidate[order[m:m + q]] = projected_i
        best = candidate
        best_distance = distance

    for m in range(0, sorted_values.size + 1):
        sum_strict = 0.0 if m == 0 else float(prefix[m - 1])
        for q in range(0, sorted_values.size - m + 1):
            sum_tied = (
                0.0
                if q == 0
                else float(
                    prefix[m + q - 1]
                    - (prefix[m - 1] if m > 0 else 0.0)
                )
            )
            b1 = values[index] + sum_tied

            for state, beta in (("inactive", 0.0), ("active", 1.0)):
                a11 = 1.0 + q
                a12 = m - ratio * beta
                a21 = m - ratio if state == "active" else m
                a22 = -m
                b2 = normalized_budget + sum_strict
                if state == "active":
                    b2 -= ratio * ref
                determinant = a11 * a22 - a12 * a21
                if abs(determinant) <= 1e-13:
                    continue
                projected_i = (
                    b1 * a22 - a12 * b2
                ) / determinant
                multiplier = (
                    a11 * b2 - b1 * a21
                ) / determinant
                if state == "active" and projected_i > ref + tolerance:
                    continue
                if state == "inactive" and projected_i < ref - tolerance:
                    continue
                consider(
                    m,
                    q,
                    sum_strict,
                    projected_i,
                    multiplier,
                )

            if m > 0 and abs(ratio) > tolerance:
                multiplier = (
                    m * ref - sum_strict - normalized_budget
                ) / m
                if multiplier > tolerance:
                    beta = (
                        m
                        - (b1 - (1.0 + q) * ref) / multiplier
                    ) / ratio
                    if -tolerance <= beta <= 1.0 + tolerance:
                        consider(
                            m,
                            q,
                            sum_strict,
                            ref,
                            multiplier,
                        )

    if best is not None:
        return best

    raise RuntimeError(
        "failed to find a reference-loss downside projection candidate; "
        "check tolerances and input conditioning"
    )
