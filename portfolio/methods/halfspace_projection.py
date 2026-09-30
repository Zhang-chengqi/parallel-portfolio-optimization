"""Reference Dykstra projection with row generation.

This module is deliberately small and CPU-only.  It provides an executable
reference for the GPU row-screening/projection logic before that logic is
folded into the CUDA solver.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ProjectionResult:
    x: np.ndarray
    active_rows: tuple[int, ...]
    rounds: tuple[tuple[int, ...], ...]
    max_violation: float
    converged: bool


def halfspace_slacks(
    x: np.ndarray,
    G: np.ndarray,
    h: np.ndarray,
) -> np.ndarray:
    """Return ``h - G x`` for each halfspace."""
    values = np.asarray(x, dtype=float)
    matrix = np.asarray(G, dtype=float)
    bounds = np.asarray(h, dtype=float)
    if matrix.ndim != 2 or values.ndim != 1:
        raise ValueError("G must be a matrix and x must be a vector")
    if matrix.shape[1] != values.size or matrix.shape[0] != bounds.size:
        raise ValueError("incompatible halfspace dimensions")
    return bounds - matrix @ values


def _project_rows_dykstra(
    x: np.ndarray,
    G: np.ndarray,
    h: np.ndarray,
    rows: list[int],
    tol: float,
    max_iter: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Project onto a fixed row subset with Dykstra's algorithm."""
    if not rows:
        return x.copy(), np.zeros_like(G, dtype=float)

    result = x.copy()
    corrections = np.zeros_like(G, dtype=float)
    for _ in range(max_iter):
        change = 0.0
        for row in rows:
            normal = G[row]
            norm2 = float(normal @ normal)
            if norm2 <= 0.0:
                continue
            y = result + corrections[row]
            residual = float(normal @ y - h[row])
            if residual > 0.0:
                step = residual / norm2
                updated = y - step * normal
                corrections[row] = y - updated
                change = max(change, abs(step) * np.sqrt(norm2))
                result = updated
            else:
                corrections[row] = 0.0
        if change <= tol:
            break
    return result, corrections


def project_with_row_generation(
    x0: np.ndarray,
    G: np.ndarray,
    h: np.ndarray,
    *,
    active_tol: float = 1e-8,
    projection_tol: float = 1e-10,
    max_rounds: int = 20,
    max_iter: int = 10000,
) -> ProjectionResult:
    """Project onto all halfspaces while generating violated rows.

    Each round projects onto the current active rows with a fresh Dykstra
    correction state, checks every original row, and adds any newly violated
    rows.  This is the projection-level analogue of constraint generation.
    """
    x = np.asarray(x0, dtype=float).copy()
    matrix = np.asarray(G, dtype=float)
    bounds = np.asarray(h, dtype=float)
    if active_tol < 0.0 or projection_tol < 0.0:
        raise ValueError("tolerances must be nonnegative")
    if max_rounds < 1 or max_iter < 1:
        raise ValueError("iteration limits must be positive")

    active: set[int] = set()
    history: list[tuple[int, ...]] = []
    for _ in range(max_rounds):
        active_rows = sorted(active)
        x, _ = _project_rows_dykstra(
            x, matrix, bounds, active_rows, projection_tol, max_iter
        )
        slack = halfspace_slacks(x, matrix, bounds)
        violated = np.flatnonzero(slack < -active_tol)
        history.append(tuple(int(index) for index in violated))
        before = len(active)
        active.update(int(index) for index in violated)
        if violated.size == 0:
            final_slack = halfspace_slacks(x, matrix, bounds)
            return ProjectionResult(
                x=x,
                active_rows=tuple(sorted(active)),
                rounds=tuple(history),
                max_violation=float(max(0.0, -final_slack.min())),
                converged=True,
            )
        if len(active) == before:
            break

    final_slack = halfspace_slacks(x, matrix, bounds)
    return ProjectionResult(
        x=x,
        active_rows=tuple(sorted(active)),
        rounds=tuple(history),
        max_violation=float(max(0.0, -final_slack.min())),
        converged=False,
    )


def project_with_row_batches(
    x0: np.ndarray,
    G: np.ndarray,
    h: np.ndarray,
    batches: list[list[int]],
    *,
    projection_tol: float = 1e-10,
    max_iter: int = 10000,
) -> np.ndarray:
    """Project through batch-at-a-time Dykstra updates.

    The rows inside each batch are still applied sequentially.  The only
    difference from :func:`_project_rows_dykstra` is that residuals are
    evaluated with one matrix-vector product per batch, matching a future
    CUDA segmented-reduction implementation.
    """
    x = np.asarray(x0, dtype=float).copy()
    matrix = np.asarray(G, dtype=float)
    bounds = np.asarray(h, dtype=float)
    flat = [int(row) for batch in batches for row in batch]
    if len(flat) != len(set(flat)):
        raise ValueError("row batches must not overlap")
    if set(flat) != set(range(matrix.shape[0])):
        raise ValueError("row batches must cover every halfspace exactly once")
    if projection_tol < 0.0 or max_iter < 1:
        raise ValueError("invalid projection settings")

    corrections = np.zeros_like(matrix, dtype=float)
    for _ in range(max_iter):
        change = 0.0
        for batch in batches:
            rows = np.asarray(batch, dtype=int)
            if rows.size == 0:
                continue
            # Dykstra is sequential inside a batch: each row projection
            # changes x before the next row is evaluated.
            for row in rows:
                normal = matrix[row]
                norm2 = float(normal @ normal)
                if norm2 <= 0.0:
                    continue
                y = x + corrections[row]
                residual = float(normal @ y - bounds[row])
                if residual > 0.0:
                    step = residual / norm2
                    updated = y - step * normal
                    corrections[row] = y - updated
                    change = max(change, abs(step) * np.sqrt(norm2))
                    x = updated
                else:
                    corrections[row] = 0.0
        if change <= projection_tol:
            break
    return x
