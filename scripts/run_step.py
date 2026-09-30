#!/usr/bin/env python3
"""Run one registered experiment without invoking the full suite."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.registry import EXPERIMENTS


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("name", nargs="?", help="registered experiment name")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--run-id", default="main")
    parser.add_argument("--run-root", default=None)
    parser.add_argument("--gpu", default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--no-deps", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.list:
        print("name\tgroup\tdescription")
        for experiment in EXPERIMENTS.values():
            print(
                f"{experiment.name}\t{experiment.group}\t"
                f"{experiment.description}"
            )
        return 0
    if not args.name:
        parser.error("provide an experiment name or use --list")
    if args.name not in EXPERIMENTS:
        parser.error(
            f"unknown experiment {args.name!r}; use --list to see valid names"
        )

    command = [
        sys.executable,
        str(PROJECT_ROOT / "scripts" / "run_all.py"),
        "--profile",
        EXPERIMENTS[args.name].profile,
        "--run-id",
        args.run_id,
        "--only",
        args.name,
    ]
    if args.run_root:
        command.extend(["--run-root", args.run_root])
    if args.gpu is not None:
        command.extend(["--gpu", args.gpu])
    if args.resume:
        command.append("--resume")
    if args.force:
        command.append("--force")
    if not args.build:
        command.append("--skip-build")
    if args.no_deps:
        command.append("--no-deps")
    if args.dry_run:
        command.append("--dry-run")
    return subprocess.call(command, cwd=PROJECT_ROOT)


if __name__ == "__main__":
    sys.exit(main())
