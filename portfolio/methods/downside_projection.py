"""CPU reference Dykstra projection for weight-space downside rows."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from portfolio.methods.structured_pairwise import (
    downside_row_value_with_reference,
    project_downside_row_with_reference,
)


@dataclass(frozen=True)
class DownsideProjectionResult:
    weights: np.ndarray
    iterations: int
    converged: bool
    max_change: float
    max_violation: float


def project_downside_rows_dykstra(
    weights: np.ndarray,
    references: np.ndarray,
    budgets: np.ndarray,
    c_reference: np.ndarray,
    c_pair: float,
    *,
    tolerance: float = 1e-10,
    max_iter: int = 1000,
) -> DownsideProjectionResult:
    """Project onto the intersection of all weight-space downside rows.

    The row order is ``i = 0, ..., n-1``.  Each row uses the exact
    single-row projection from :mod:`structured_pairwise`; corrections are
    kept per row, so this is standard sequential Dykstra, not a Jacobi or
    averaged-projection approximation.
    """
    values = np.asarray(weights, dtype=float)
    ref = np.asarray(references, dtype=float)
    rhs = np.asarray(budgets, dtype=float)
    ref_coef = np.asarray(c_reference, dtype=float)
    if values.ndim != 1:
        raise ValueError("weights must be one-dimensional")
    n = values.size
    if ref.shape != (n,) or rhs.shape != (n,) or ref_coef.shape != (n,):
        raise ValueError("references, budgets, and coefficients must be 1-D")
    if not (
        np.isfinite(values).all()
        and np.isfinite(ref).all()
        and np.isfinite(rhs).all()
        and np.isfinite(ref_coef).all()
    ):
        raise ValueError("inputs must be finite")
    if np.any(rhs < 0.0) or np.any(ref_coef < 0.0):
        raise ValueError("budgets and reference coefficients must be nonnegative")
    if not np.isfinite(c_pair) or c_pair <= 0.0:
        raise ValueError("c_pair must be finite and positive")
    if tolerance < 0.0 or max_iter < 1:
        raise ValueError("invalid tolerance or iteration limit")

    result = values.copy()
    corrections = np.zeros((n, n), dtype=float)
    max_change = float("inf")
    max_violation = float("inf")
    for iteration in range(1, max_iter + 1):
        max_change = 0.0
        for row in range(n):
            y = result + corrections[row]
            updated = project_downside_row_with_reference(
                y,
                row,
                ref[row],
                rhs[row],
                ref_coef[row],
                c_pair,
            )
            corrections[row] = y - updated
            max_change = max(
                max_change,
                float(np.max(np.abs(updated - result))),
            )
            result = updated

        violations = np.asarray(
            [
                downside_row_value_with_reference(
                    result,
                    row,
                    ref[row],
                    ref_coef[row],
                    c_pair,
                )
                - rhs[row]
                for row in range(n)
            ],
            dtype=float,
        )
        max_violation = max(0.0, float(np.max(violations)))
        scale = max(1.0, float(np.max(np.abs(values))))
        if (
            max_change <= tolerance * scale
            and max_violation <= tolerance * scale
        ):
            return DownsideProjectionResult(
                weights=result,
                iterations=iteration,
                converged=True,
                max_change=max_change,
                max_violation=max_violation,
            )

    return DownsideProjectionResult(
        weights=result,
        iterations=max_iter,
        converged=False,
        max_change=max_change,
        max_violation=max_violation,
    )
