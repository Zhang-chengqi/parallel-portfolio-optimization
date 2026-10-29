"""Row diagnostics and active-set updates for full5 downside constraints."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from portfolio.solvers.full5_problem import downside_slacks_in_row_order


@dataclass(frozen=True)
class DownsideRowDiagnostics:
    slack: np.ndarray
    violated: np.ndarray
    active: np.ndarray
    near_active: np.ndarray
    inactive: np.ndarray


def classify_downside_slack(
    slack: np.ndarray,
    tolerance: float,
) -> DownsideRowDiagnostics:
    """Classify row slacks using explicit positive and negative tolerances.

    ``violated`` means the original inequality is violated beyond tolerance.
    ``active`` means the row is at the boundary within tolerance.
    ``near_active`` means the row is either active or weakly satisfied within
    tolerance.  These sets must not be conflated.
    """
    values = np.asarray(slack, dtype=float).reshape(-1)
    if not np.isfinite(values).all():
        raise ValueError("slack values must be finite")
    tol = float(tolerance)
    if tol < 0.0:
        raise ValueError("tolerance must be nonnegative")

    return DownsideRowDiagnostics(
        slack=values,
        violated=np.flatnonzero(values < -tol),
        active=np.flatnonzero(np.abs(values) <= tol),
        near_active=np.flatnonzero(values <= tol),
        inactive=np.flatnonzero(values > tol),
    )


def binding_class_from_slack(
    slack: np.ndarray,
    tolerance: float,
) -> str:
    """Classify a relaxed solution as requiring cuts or not."""
    diagnostics = classify_downside_slack(slack, tolerance)
    return "cut_required" if diagnostics.violated.size else "none"


def diagnose_downside_rows(
    prob,
    x: np.ndarray,
    tolerance: float,
) -> DownsideRowDiagnostics:
    """Compute full5 downside diagnostics from the exact sparse rows."""
    slack = downside_slacks_in_row_order(prob, x)
    return classify_downside_slack(slack, tolerance)


def update_active_downside(
    active: set[int],
    violated: np.ndarray,
) -> tuple[set[int], int]:
    """Return a new active set and the number of newly admitted rows."""
    updated = set(active)
    before = len(updated)
    updated.update(int(index) for index in np.asarray(violated).reshape(-1))
    return updated, len(updated) - before
