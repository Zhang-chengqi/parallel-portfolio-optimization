"""Versioned full5 instance-family metadata."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
INSTANCE_MANIFEST_PATH = PROJECT_ROOT / "portfolio" / "data" / "instance_manifest.json"


def normalized_sha256(path: str | Path) -> str:
    """Hash UTF-8 text after normalizing CRLF to LF."""
    target = Path(path)
    if not target.is_absolute():
        target = PROJECT_ROOT / target
    payload = target.read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(payload).hexdigest()


def load_instance_manifest() -> dict:
    return json.loads(INSTANCE_MANIFEST_PATH.read_text(encoding="utf-8"))


def instance_family(name: str) -> dict:
    try:
        return load_instance_manifest()["families"][name]
    except KeyError as exc:
        raise KeyError(f"unknown full5 instance family: {name}") from exc
