"""Stateful exact active-row updates for downside constraints."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from portfolio.methods.row_selection import DownsideRowDiagnostics


@dataclass(frozen=True)
class ActiveSetStep:
    round_index: int
    active_before: int
    active_after: int
    new_rows: tuple[int, ...]
    stop_reason: str | None


@dataclass
class ActiveSetState:
    max_rounds: int
    active_rows: set[int] = field(default_factory=set)
    round_index: int = 0
    history: list[ActiveSetStep] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.max_rounds < 1:
            raise ValueError("max_rounds must be positive")

    def update(self, diagnostics: DownsideRowDiagnostics) -> ActiveSetStep:
        """Consume one round of diagnostics and update the active set."""
        if self.history and self.history[-1].stop_reason is not None:
            raise RuntimeError("active-set state machine already stopped")
        if self.round_index >= self.max_rounds:
            step = ActiveSetStep(
                round_index=self.round_index,
                active_before=len(self.active_rows),
                active_after=len(self.active_rows),
                new_rows=(),
                stop_reason="max_rounds",
            )
            self.history.append(step)
            return step

        violated = {int(index) for index in diagnostics.violated}
        before = set(self.active_rows)
        new_rows = tuple(sorted(violated - before))
        self.active_rows.update(violated)
        stop_reason = None
        if not violated:
            stop_reason = "converged"
        elif not new_rows:
            stop_reason = "no_new_rows"
        self.round_index += 1
        step = ActiveSetStep(
            round_index=self.round_index - 1,
            active_before=len(before),
            active_after=len(self.active_rows),
            new_rows=new_rows,
            stop_reason=stop_reason,
        )
        self.history.append(step)
        return step

    @property
    def stopped(self) -> bool:
        return bool(self.history and self.history[-1].stop_reason is not None)


def update_active_set_from_slack(
    active_rows: set[int],
    slack: np.ndarray,
    tolerance: float,
) -> tuple[set[int], ActiveSetStep]:
    """Convenience wrapper for callers that already have slack values."""
    from portfolio.methods.row_selection import classify_downside_slack

    diagnostics = classify_downside_slack(slack, tolerance)
    state = ActiveSetState(
        max_rounds=1,
        active_rows=set(active_rows),
    )
    step = state.update(diagnostics)
    return state.active_rows, step
