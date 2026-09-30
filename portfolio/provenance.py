"""Build and binary provenance helpers for reproducible experiment manifests."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from .binaries import find_cuosqp_binary
from .paths import PROJECT_ROOT


DEFAULT_BUILD_METADATA = PROJECT_ROOT / "cuosqp" / "build" / "build_metadata.json"
PROVENANCE_BINARIES = (
    ("full5_gpu_solver_single", "full5_gpu_solver", "gpu"),
    ("full5_gpu_solver_double", "full5_gpu_solver", "double"),
)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_metadata_path() -> Path:
    configured = os.environ.get("CUOSQP_BUILD_METADATA")
    if configured:
        return Path(configured).expanduser().resolve()
    return DEFAULT_BUILD_METADATA


def collect_build_provenance() -> dict[str, object]:
    """Collect the build recipe and hashes of the binaries used by the run.

    Missing build metadata is recorded as an error instead of raising so that
    old diagnostic runs remain readable.  Formal runs can require this record
    through ``scripts/verify_run.py --require-build-provenance``.
    """
    metadata_path = build_metadata_path()
    result: dict[str, object] = {
        "metadata_path": str(metadata_path),
        "metadata_sha256": None,
        "metadata": None,
        "binaries": {},
        "errors": [],
    }
    if metadata_path.is_file():
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            result["metadata"] = metadata
            result["metadata_sha256"] = sha256_file(metadata_path)
        except (OSError, json.JSONDecodeError) as exc:
            result["errors"].append(f"cannot read build metadata: {exc}")
    else:
        result["errors"].append(f"missing build metadata: {metadata_path}")

    for label, binary_name, variant in PROVENANCE_BINARIES:
        try:
            binary = find_cuosqp_binary(binary_name, variant=variant)
        except FileNotFoundError as exc:
            result["errors"].append(f"missing {label}: {exc}")
            continue
        result["binaries"][label] = {
            "path": str(binary),
            "variant": variant,
            "sha256": sha256_file(binary),
            "size_bytes": binary.stat().st_size,
        }
    return result

