"""Plan row batches for a future CUDA row-kernel interface."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class RowBatchSegment:
    group: str
    rows_exported: tuple[int, ...]
    rows_original: tuple[int, ...]
    total_nnz: int
    batch_count: int


def validate_row_kernel_plan(plan: dict) -> None:
    """Validate the JSON-facing row-plan schema."""
    if int(plan.get("schema_version", -1)) != 1:
        raise ValueError("unsupported row-kernel plan schema")
    for key in ("max_rows_per_batch", "row_count", "segments"):
        if key not in plan:
            raise ValueError(f"row-kernel plan is missing {key}")
    if int(plan["max_rows_per_batch"]) < 1:
        raise ValueError("max_rows_per_batch must be positive")
    if int(plan["row_count"]) < 0:
        raise ValueError("row_count must be nonnegative")
    if not isinstance(plan["segments"], list):
        raise ValueError("segments must be a list")
    row_count = int(plan["row_count"])
    max_rows_per_batch = int(plan["max_rows_per_batch"])
    exported_rows: set[int] = set()
    original_rows: set[int] = set()
    for segment in plan["segments"]:
        for key in (
            "group",
            "rows_exported",
            "rows_original",
            "total_nnz",
            "batch_count",
        ):
            if key not in segment:
                raise ValueError(f"row segment is missing {key}")
        if (
            not isinstance(segment["rows_exported"], list)
            or not isinstance(segment["rows_original"], list)
        ):
            raise ValueError("row segment mappings must be lists")
        if len(segment["rows_exported"]) != len(segment["rows_original"]):
            raise ValueError("row segment mapping is inconsistent")
        for row in segment["rows_exported"]:
            row_id = int(row)
            if row_id < 0 or row_id >= row_count:
                raise ValueError("rows_exported contains an out-of-range row")
            if row_id in exported_rows:
                raise ValueError("rows_exported contains a duplicate row")
            exported_rows.add(row_id)
        for row in segment["rows_original"]:
            row_id = int(row)
            if row_id < 0:
                raise ValueError("rows_original contains a negative row")
            if row_id in original_rows:
                raise ValueError("rows_original contains a duplicate row")
            original_rows.add(row_id)
        if int(segment["total_nnz"]) < 0:
            raise ValueError("row segment total_nnz must be nonnegative")
        expected_batches = (
            0
            if not segment["rows_exported"]
            else (
                len(segment["rows_exported"]) + max_rows_per_batch - 1
            )
            // max_rows_per_batch
        )
        if int(segment["batch_count"]) != expected_batches:
            raise ValueError("row segment batch_count is inconsistent")
    if len(exported_rows) != row_count:
        raise ValueError("row_count does not match exported row coverage")


def write_row_kernel_plan(plan: dict, path: str | Path) -> None:
    validate_row_kernel_plan(plan)
    Path(path).write_text(
        json.dumps(plan, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def read_row_kernel_plan(path: str | Path) -> dict:
    plan = json.loads(Path(path).read_text(encoding="utf-8"))
    validate_row_kernel_plan(plan)
    return plan


def build_row_kernel_plan(
    metadata: dict,
    max_rows_per_batch: int = 32,
) -> dict[str, object]:
    """Convert export metadata into deterministic row batches."""
    if int(metadata.get("schema_version", -1)) != 1:
        raise ValueError("unsupported export metadata schema")
    for key in ("row_nnz", "n_halfspaces", "groups"):
        if key not in metadata:
            raise ValueError(f"export metadata is missing {key}")
    if max_rows_per_batch < 1:
        raise ValueError("max_rows_per_batch must be positive")

    row_nnz = [int(value) for value in metadata["row_nnz"]]
    n_rows = int(metadata["n_halfspaces"])
    if len(row_nnz) != n_rows:
        raise ValueError("row nnz metadata does not match n_halfspaces")

    segments: list[dict[str, object]] = []
    for group_name in (
        "constraints_2",
        "constraints_3",
        "path_l1",
        "pair_l1",
        "downside",
        "global_budget",
    ):
        group = metadata["groups"].get(group_name)
        if group is None:
            continue
        exported = [int(value) for value in group["g_rows_exported"]]
        original = [int(value) for value in group["g_rows_original"]]
        if len(exported) != len(original):
            raise ValueError(f"{group_name} row mapping is inconsistent")
        total_nnz = sum(row_nnz[row] for row in exported)
        batch_count = (
            0
            if not exported
            else (len(exported) + max_rows_per_batch - 1)
            // max_rows_per_batch
        )
        segments.append({
            "group": group_name,
            "rows_exported": exported,
            "rows_original": original,
            "total_nnz": total_nnz,
            "batch_count": batch_count,
        })

    plan = {
        "schema_version": 1,
        "max_rows_per_batch": int(max_rows_per_batch),
        "row_count": n_rows,
        "segments": segments,
    }
    validate_row_kernel_plan(plan)
    return plan
