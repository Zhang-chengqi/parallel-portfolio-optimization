"""Shared paths for experiment inputs and run outputs."""

from __future__ import annotations

import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def run_root() -> Path:
    """Return the root containing per-run output directories."""
    configured = os.environ.get("DYAN_RUN_ROOT")
    if configured:
        return Path(configured).expanduser().resolve()
    return (PROJECT_ROOT / "results" / "runs").resolve()


def run_dir(create: bool = False) -> Path:
    """Return the current run directory.

    ``scripts/run_all.py`` sets ``DYAN_RUN_DIR`` for every child process.
    Standalone commands fall back to ``results/runs/manual`` in the project.
    """
    configured = os.environ.get("DYAN_RUN_DIR")
    path = (
        Path(configured).expanduser().resolve()
        if configured
        else run_root() / "manual"
    )
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


def results_dir(group: str = "portfolio", create: bool = True) -> Path:
    """Return the result directory for one experiment group."""
    path = run_dir(create=create) / group
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


def figures_dir(create: bool = True) -> Path:
    """Return the figure directory for the current run."""
    path = run_dir(create=create) / "figures"
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


def output_path(filename: str, group: str = "portfolio") -> Path:
    """Return and prepare an output path inside the current run."""
    path = results_dir(group=group, create=True) / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    return path
