"""Locate cuosqp executables across platforms and CMake layouts."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Iterable

from .paths import PROJECT_ROOT


_VARIANT_DIRS = {
    "gpu": "gpu",
    "single": "gpu",
    "double": "double",
    "cpu": "cpu",
    "um": "um",
    "large": "gpu",
    "um_large": "um",
}


def platform_tag() -> str:
    if sys.platform.startswith("win"):
        return "windows"
    if sys.platform == "darwin":
        return "macos"
    return "linux"


def _executable_names(name: str) -> tuple[str, ...]:
    if sys.platform.startswith("win"):
        return (name + ".exe", name)
    return (name,)


def _legacy_build_names(variant: str) -> tuple[str, ...]:
    mapping = {
        "gpu": ("build",),
        "single": ("build",),
        "double": ("build_double",),
        "cpu": ("build_cpu",),
        "um": ("build_um",),
        "large": ("build",),
        "um_large": ("build_um",),
    }
    return mapping[variant]


def _candidate_dirs(variant: str) -> Iterable[Path]:
    configured = os.environ.get("CUOSQP_BUILD_DIR")
    if configured:
        yield Path(configured).expanduser().resolve()

    root = PROJECT_ROOT / "cuosqp"
    variant_dir = root / "build" / platform_tag() / _VARIANT_DIRS[variant]
    yield variant_dir
    yield variant_dir / "Release"

    for legacy_name in _legacy_build_names(variant):
        build = root / legacy_name
        yield build
        yield build / "Release"
        yield build / "bin"
        yield build / "bin" / "Release"
        yield build / "out" / "Release"


def find_cuosqp_binary(name: str, variant: str = "gpu") -> Path:
    """Find a cuosqp binary without assuming a Windows or Linux build layout."""
    direct = os.environ.get("CUOSQP_BIN_DIR")
    if direct:
        direct_path = Path(direct).expanduser().resolve()
        for executable in _executable_names(name):
            candidate = direct_path / executable
            if candidate.is_file():
                return candidate

    if variant not in _VARIANT_DIRS:
        choices = ", ".join(sorted(_VARIANT_DIRS))
        raise ValueError(
            f"unknown cuosqp variant {variant!r}; choose from {choices}"
        )

    searched: list[Path] = []
    for directory in _candidate_dirs(variant):
        for executable in _executable_names(name):
            candidate = directory / executable
            searched.append(candidate)
            if candidate.is_file():
                if os.name != "nt" and not os.access(candidate, os.X_OK):
                    continue
                return candidate

    paths = "\n  ".join(str(path) for path in searched)
    raise FileNotFoundError(
        f"Could not find cuosqp executable {name!r} for variant {variant!r}. "
        f"Run scripts/build.py first. Searched:\n  {paths}"
    )
