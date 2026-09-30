#!/usr/bin/env python3
"""Validate cluster prerequisites before starting a long formal run."""

from __future__ import annotations

import argparse
import importlib.util
import shutil
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def run_root_is_external(project_root: Path, run_root: Path) -> bool:
    project = project_root.expanduser().resolve()
    target = run_root.expanduser().resolve()
    return not target.is_relative_to(project)


def check_command(name: str) -> str | None:
    return shutil.which(name)


def check_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def check_mosek_license() -> tuple[bool, str]:
    """Run a one-variable LP so license failures happen before the suite."""
    try:
        import mosek
    except ImportError as exc:
        return False, f"cannot import MOSEK: {exc}"
    try:
        with mosek.Task() as task:
            task.putintparam(mosek.iparam.log, 0)
            task.appendvars(1)
            task.putvarbound(0, mosek.boundkey.lo, 0.0, 0.0)
            task.appendcons(1)
            task.putconbound(0, mosek.boundkey.lo, 1.0, 1.0)
            task.putaijlist([0], [0], [1.0])
            task.putobjsense(mosek.objsense.minimize)
            task.putclist([0], [1.0])
            task.optimize()
            status = task.getsolsta(mosek.soltype.itr)
    except Exception as exc:
        return False, f"MOSEK license/optimization check failed: {exc}"
    if status != mosek.solsta.optimal:
        return False, f"unexpected MOSEK status: {status}"
    return True, "available"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--gpu", required=True)
    args = parser.parse_args()

    errors: list[str] = []
    if sys.version_info < (3, 10):
        errors.append("Python 3.10 or newer is required")
    if not args.gpu.strip():
        errors.append("GPU selection is empty")
    if not run_root_is_external(args.project_root, args.run_root):
        errors.append("RUN_ROOT must be outside the source checkout")

    for command in ("cmake", "nvcc", "nvidia-smi", "git"):
        path = check_command(command)
        if path is None:
            errors.append(f"required command is missing: {command}")
        else:
            print(f"[preflight] {command}: {path}")

    for module in ("pytest", "pyflakes", "numpy", "scipy", "mosek"):
        if not check_module(module):
            errors.append(f"required Python module is missing: {module}")
        else:
            print(f"[preflight] module {module}: available")
    if check_module("mosek"):
        ok, detail = check_mosek_license()
        if ok:
            print(f"[preflight] MOSEK license: {detail}")
        else:
            errors.append(detail)

    if errors:
        for error in errors:
            print(f"[preflight] error: {error}", file=sys.stderr)
        return 1
    print("[preflight] all prerequisites satisfied")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
