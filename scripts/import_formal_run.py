#!/usr/bin/env python3
"""Import a verified external run into results/formal without overwriting."""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.verify_run import verify_run  # noqa: E402


def destination_for(destination_root: Path, run_id: str) -> Path:
    candidate = Path(run_id)
    if (
        not run_id
        or candidate.is_absolute()
        or len(candidate.parts) != 1
        or candidate.name in (".", "..")
    ):
        raise ValueError("run_id must be a single path component")
    return Path(destination_root).expanduser().resolve() / run_id


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument(
        "--destination-root",
        type=Path,
        default=PROJECT_ROOT / "results" / "formal",
    )
    parser.add_argument("--run-id", default=None)
    parser.add_argument(
        "--allow-source-drift",
        action="store_true",
        help="allow importing a historical run that does not match current code",
    )
    args = parser.parse_args()

    source = args.source.expanduser().resolve()
    if not source.is_dir():
        raise SystemExit(f"source run directory does not exist: {source}")
    destination = destination_for(
        args.destination_root,
        args.run_id or source.name,
    )
    if destination.exists():
        raise SystemExit(f"destination already exists: {destination}")

    errors = verify_run(
        source,
        None,
        check_source_fingerprint=not args.allow_source_drift,
        require_build_provenance=True,
        require_clean_git=not args.allow_source_drift,
        require_external_run_root=True,
    )
    if errors:
        print("Source run verification failed:", file=sys.stderr)
        for error in errors:
            print(f"  - {error}", file=sys.stderr)
        return 1

    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source, destination)
    copied_errors = verify_run(
        destination,
        None,
        check_source_fingerprint=not args.allow_source_drift,
        require_build_provenance=True,
        require_clean_git=not args.allow_source_drift,
        require_external_run_root=True,
    )
    if copied_errors:
        print("Copied run verification failed:", file=sys.stderr)
        for error in copied_errors:
            print(f"  - {error}", file=sys.stderr)
        return 1
    print(f"Imported verified run: {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
