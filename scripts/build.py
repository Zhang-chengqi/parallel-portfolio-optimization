#!/usr/bin/env python3
"""Build all cuosqp variants with one cross-platform command."""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CUOSQP_ROOT = PROJECT_ROOT / "cuosqp"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from portfolio.binaries import find_cuosqp_binary, platform_tag
from portfolio.provenance import sha256_file

BUILDS = {
    "gpu": {
        "CUDA_SUPPORT": "ON",
        "DFLOAT": "ON",
        "DLONG": "OFF",
    },
    "cpu": {
        "CUDA_SUPPORT": "OFF",
        "DFLOAT": "OFF",
        "DLONG": "ON",
    },
    "double": {
        "CUDA_SUPPORT": "ON",
        "DFLOAT": "OFF",
        # Keep the GPU binary protocol on int32 indices; DLONG is for CPU.
        "DLONG": "OFF",
    },
    "um": {
        "CUDA_SUPPORT": "ON",
        "DFLOAT": "ON",
        "DLONG": "OFF",
        "UNIFIED_MEMORY": "ON",
    },
}


def run(command: list[str], cwd: Path, dry_run: bool = False) -> None:
    print("+ " + " ".join(command), flush=True)
    if not dry_run:
        subprocess.run(command, cwd=cwd, check=True)


def command_version(command: list[str]) -> str | None:
    try:
        output = subprocess.check_output(
            command,
            cwd=PROJECT_ROOT,
            text=True,
            stderr=subprocess.STDOUT,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    return output.splitlines()[0] if output else None


def collect_built_binaries() -> dict[str, object]:
    result: dict[str, object] = {}
    for label, binary_name, variant in (
        ("full5_gpu_solver_single", "full5_gpu_solver", "gpu"),
        ("full5_gpu_solver_double", "full5_gpu_solver", "double"),
    ):
        try:
            binary = find_cuosqp_binary(binary_name, variant=variant)
        except FileNotFoundError:
            continue
        result[label] = {
            "variant": variant,
            "path": str(binary),
            "sha256": sha256_file(binary),
            "size_bytes": binary.stat().st_size,
        }
    return result


def detect_cuda_arch() -> str | None:
    executable = shutil.which("nvidia-smi")
    if not executable:
        return None
    try:
        output = subprocess.check_output(
            [
                executable,
                "--query-gpu=compute_cap",
                "--format=csv,noheader",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    first = output.splitlines()[0].strip() if output else ""
    if "." in first:
        major, minor = first.split(".", 1)
        if major.isdigit() and minor.isdigit():
            return major + minor
    return first or None


def detect_cuda_root(explicit: str | None = None) -> Path | None:
    if explicit:
        return Path(explicit).expanduser().resolve()
    for variable in ("CUDAToolkit_ROOT", "CUDA_HOME", "CUDA_PATH"):
        value = os.environ.get(variable)
        if value:
            candidate = Path(value).expanduser().resolve()
            if candidate.is_dir():
                return candidate
    nvcc = shutil.which("nvcc")
    if nvcc:
        return Path(nvcc).resolve().parents[1]
    return None


def build_native_helpers(dry_run: bool) -> None:
    if os.name == "nt":
        return
    compiler = shutil.which(os.environ.get("CC", "cc")) or shutil.which("gcc")
    if not compiler:
        print("[WARN] no C compiler found; the NumPy fallback will be used.")
        return
    source = PROJECT_ROOT / "portfolio" / "ext" / "pav_fast.c"
    output = PROJECT_ROOT / "portfolio" / "ext" / "pav_fast.so"
    run(
        [
            compiler,
            "-O3",
            "-shared",
            "-fPIC",
            str(source),
            "-o",
            str(output),
        ],
        cwd=PROJECT_ROOT,
        dry_run=dry_run,
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cuda-arch", default=None)
    parser.add_argument("--cuda-root", default=None)
    parser.add_argument("--jobs", type=int, default=max(os.cpu_count() or 1, 1))
    parser.add_argument("--skip-cpu", action="store_true")
    parser.add_argument("--skip-double", action="store_true")
    parser.add_argument("--skip-um", action="store_true")
    parser.add_argument("--skip-native-helpers", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--metadata-out",
        type=Path,
        default=CUOSQP_ROOT / "build" / "build_metadata.json",
        help="JSON file recording the exact build recipe and binary hashes.",
    )
    args = parser.parse_args()

    if not shutil.which("cmake"):
        raise SystemExit("cmake was not found in PATH")

    selected = dict(BUILDS)
    if args.skip_cpu:
        selected.pop("cpu", None)
    if args.skip_double:
        selected.pop("double", None)
    if args.skip_um:
        selected.pop("um", None)

    cuda_compiler = shutil.which("nvcc")
    cuda_root = detect_cuda_root(args.cuda_root)
    needs_cuda = any(
        options["CUDA_SUPPORT"] == "ON" for options in selected.values()
    )
    if needs_cuda and not cuda_compiler and not args.dry_run:
        raise SystemExit(
            "nvcc was not found. Load the CUDA module first, for example:\n"
            "  source /etc/profile.d/lmod.sh\n"
            "  ml CUDA/12.2.0"
        )
    if needs_cuda and not cuda_root and not args.dry_run:
        raise SystemExit(
            "CUDA toolkit root could not be detected. Pass --cuda-root "
            "/path/to/cuda."
        )
    if cuda_compiler:
        print(f"CUDA compiler: {cuda_compiler}")
    if cuda_root:
        print(f"CUDA toolkit root: {cuda_root}")

    cuda_arch = args.cuda_arch or detect_cuda_arch()
    if cuda_arch:
        print(f"Detected CUDA compute capability: {cuda_arch}")
    else:
        print("CUDA compute capability not detected; using the CMake default.")

    build_records: dict[str, object] = {}
    for build_name, options in selected.items():
        build_dir = CUOSQP_ROOT / "build" / platform_tag() / build_name
        configure = [
            "cmake",
            "-S",
            str(CUOSQP_ROOT),
            "-B",
            str(build_dir),
        ]
        for key, value in options.items():
            configure.append(f"-D{key}={value}")
        if os.name != "nt":
            configure.append("-DCMAKE_BUILD_TYPE=Release")
        if options["CUDA_SUPPORT"] == "ON" and cuda_arch:
            configure.append(f"-DCMAKE_CUDA_ARCHITECTURES={cuda_arch}")
        if options["CUDA_SUPPORT"] == "ON":
            if cuda_compiler:
                configure.append(f"-DCMAKE_CUDA_COMPILER={cuda_compiler}")
            if cuda_root:
                configure.append(f"-DCUDAToolkit_ROOT={cuda_root}")
                configure.append(
                    f"-DCMAKE_CUDA_COMPILER_TOOLKIT_ROOT={cuda_root}"
                )

        run(configure, cwd=PROJECT_ROOT, dry_run=args.dry_run)
        build = [
            "cmake",
            "--build",
            str(build_dir),
            "--config",
            "Release",
            "--parallel",
            str(args.jobs),
        ]
        run(build, cwd=PROJECT_ROOT, dry_run=args.dry_run)
        build_records[build_name] = {
            "options": options,
            "build_dir": str(build_dir),
            "configure": configure,
            "build": build,
        }

    if not args.skip_native_helpers:
        build_native_helpers(args.dry_run)

    metadata = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "python": sys.version,
        "cmake": command_version(["cmake", "--version"]),
        "cuda_arch": cuda_arch,
        "cuda_compiler": str(cuda_compiler) if cuda_compiler else None,
        "cuda_toolkit_root": str(cuda_root) if cuda_root else None,
        "jobs": int(args.jobs),
        "dry_run": bool(args.dry_run),
        "selected_builds": list(selected),
        "builds": build_records,
        "binaries": collect_built_binaries(),
    }
    if not args.dry_run:
        metadata_out = args.metadata_out.expanduser().resolve()
        metadata_out.parent.mkdir(parents=True, exist_ok=True)
        metadata_out.write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"Build metadata: {metadata_out}")

    print("\nBuild complete.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
