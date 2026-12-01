"""Shared repeated-run timing helper with explicit validity accounting."""

from __future__ import annotations

from collections.abc import Callable
import math

from portfolio.benchmarks.full5_stats import summarize_times


def run_repeated(
    func: Callable,
    *args,
    runs: int = 10,
    warmup: bool = True,
    success_statuses=("optimal", "solved", "converged"),
    **kwargs,
):
    """Run a solver and report both timing statistics and failure accounting."""
    if runs < 1:
        raise ValueError("runs must be at least 1")
    times = []
    failures = []
    last_any = None
    last_success = None
    if warmup:
        try:
            func(*args, **kwargs)
        except Exception as exc:
            failures.append("warmup: " + str(exc))
    for _ in range(runs):
        try:
            result = func(*args, **kwargs)
        except Exception as exc:
            failures.append(str(exc))
            continue
        last_any = result
        status = result.get("status", "unknown") if result else "missing"
        try:
            timing = float(result.get("time_s")) if result else float("nan")
        except (TypeError, ValueError):
            timing = float("nan")
        if status in success_statuses and math.isfinite(timing) and timing >= 0:
            times.append(timing)
            last_success = result
        else:
            failures.append("invalid timing" if status in success_statuses else status)
    mean, std = summarize_times(times) if times else (0.0, 0.0)
    return {
        "result": last_success if last_success is not None else last_any,
        "last_success": last_success,
        "last_any": last_any,
        "time_mean_s": mean,
        "time_std_s": std,
        "valid_runs": len(times),
        "requested_runs": runs,
        "failed_runs": runs - len(times),
        "failures": failures,
    }


def failure_text(failures) -> str:
    if not failures:
        return ""
    counts = {}
    for failure in failures:
        counts[failure] = counts.get(failure, 0) + 1
    return "; ".join(f"{key}:{value}" for key, value in counts.items())


def result_is_success(result) -> bool:
    """Return whether a solver result contains at least one valid run."""
    if not result:
        return False
    if "valid_runs" in result:
        try:
            return float(result["valid_runs"]) > 0
        except (TypeError, ValueError):
            return False
    return result.get("status") in ("optimal", "solved", "converged")


def _as_count(value):
    try:
        parsed = float(value)
        return int(parsed) if math.isfinite(parsed) and parsed.is_integer() else None
    except (TypeError, ValueError):
        return None


def is_complete_run(
    row,
    valid_key: str = "valid_runs",
    requested_key: str = "requested_runs",
) -> bool:
    """Return True only when every requested run is valid.

    Legacy rows without an explicit requested count are accepted only when
    the valid count is positive.  Newer CSV outputs should always include
    both columns.
    """
    valid = _as_count(row.get(valid_key))
    requested = _as_count(row.get(requested_key))
    if valid is None or valid <= 0:
        return False
    if requested is None:
        return row.get(requested_key) in (None, "")
    return valid == requested
