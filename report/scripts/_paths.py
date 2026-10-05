"""Shared result and figure paths for report scripts."""

from __future__ import annotations

import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from portfolio.paths import figures_dir, results_dir  # noqa: F401

__all__ = ["figures_dir", "portfolio_results", "cuosqp_results"]


def portfolio_results() -> Path:
    return results_dir("portfolio", create=False)


def cuosqp_results() -> Path:
    return results_dir("cuosqp", create=False)
