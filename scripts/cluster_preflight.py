#!/usr/bin/env python3
"""Validate cluster prerequisites before starting a long formal run."""

from __future__ import annotations

import argparse
import importlib.util
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def run_root_is_external(project_root: Path, run_root: Path) -> bool:
    project = project_root.expanduser().resolve()
    target = run_root.expanduser().resolve()
    return not target.is_relative_to(project)


def parse_os_release(text: str) -> dict[str, str]:
    values = {}
    for line in text.splitlines():
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip().strip('"')
    return values


def run_root_is_writable(run_root: Path) -> bool:
    try:
        run_root.expanduser().resolve().mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            prefix=".preflight_",
            dir=run_root.expanduser().resolve(),
            delete=True,
        ):
            pass
    except OSError:
        return False
    return True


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
    parser.add_argument("--cuda-version", default="12.2")
    parser.add_argument("--min-free-gb", type=float, default=5.0)
    args = parser.parse_args()

    errors: list[str] = []
    if platform.system() != "Linux":
        errors.append("formal preflight must run on the Linux cluster")
    release_path = Path("/etc/os-release")
    if release_path.is_file():
        release = parse_os_release(
            release_path.read_text(encoding="utf-8")
        )
        print(
            "[preflight] OS: "
            f"{release.get('NAME', 'unknown')} "
            f"{release.get('VERSION_ID', '')}".rstrip()
        )
        if release.get("ID") != "ubuntu":
            errors.append("formal environment must be Ubuntu")
    else:
        errors.append("cannot read /etc/os-release")
    if sys.version_info < (3, 10):
        errors.append("Python 3.10 or newer is required")
    if not args.gpu.strip():
        errors.append("GPU selection is empty")
    if not run_root_is_external(args.project_root, args.run_root):
        errors.append("RUN_ROOT must be outside the source checkout")
    if not run_root_is_writable(args.run_root):
        errors.append(f"RUN_ROOT is not writable: {args.run_root}")
    else:
        free_gb = shutil.disk_usage(args.run_root).free / (1024 ** 3)
        print(f"[preflight] RUN_ROOT free space: {free_gb:.1f} GiB")
        if free_gb < args.min_free_gb:
            errors.append(
                f"RUN_ROOT has less than {args.min_free_gb:.1f} GiB free"
            )

    for command in (
        "cmake",
        "nvcc",
        "nvidia-smi",
        "git",
        "rsync",
        "tmux",
    ):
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

    nvcc = shutil.which("nvcc")
    if nvcc:
        try:
            nvcc_output = subprocess.check_output(
                [nvcc, "--version"],
                text=True,
                stderr=subprocess.STDOUT,
            )
        except (OSError, subprocess.CalledProcessError) as exc:
            errors.append(f"cannot run nvcc --version: {exc}")
        else:
            print("[preflight] " + nvcc_output.strip().splitlines()[-1])
            if f"release {args.cuda_version}" not in nvcc_output:
                errors.append(
                    f"CUDA {args.cuda_version} toolkit is required"
                )

    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi:
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = args.gpu
        try:
            gpu_output = subprocess.check_output(
                [
                    nvidia_smi,
                    "--query-gpu=name,memory.total,compute_cap",
                    "--format=csv,noheader",
                ],
                text=True,
                stderr=subprocess.STDOUT,
                env=env,
            ).strip()
        except (OSError, subprocess.CalledProcessError) as exc:
            errors.append(f"cannot query selected GPU: {exc}")
        else:
            if not gpu_output:
                errors.append("selected GPU is not visible")
            else:
                print(f"[preflight] GPU: {gpu_output}")

    if errors:
        for error in errors:
            print(f"[preflight] error: {error}", file=sys.stderr)
        return 1
    print("[preflight] all prerequisites satisfied")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
