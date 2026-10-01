"""Compact binary encoding for a CUDA row-kernel plan."""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

from portfolio.methods.row_kernel_plan import validate_row_kernel_plan


ROW_PLAN_MAGIC = 0x4E4C5052  # "RPLN" little-endian
ROW_PLAN_VERSION = 1
ROW_PLAN_HEADER = "<Iiiq"
# Keep total_nnz as int64: the CUDA reader consumes the same fixed-width
# field directly and validates the complete binary payload.
ROW_PLAN_SEGMENT_HEADER = "<iiqq"
GROUP_CODES = {
    "constraints_2": 0,
    "constraints_3": 1,
    "path_l1": 2,
    "pair_l1": 3,
    "downside": 4,
    "global_budget": 5,
}
GROUP_NAMES = {value: key for key, value in GROUP_CODES.items()}


def write_row_plan_binary(plan: dict, path: str | Path) -> None:
    validate_row_kernel_plan(plan)
    segments = plan["segments"]
    with Path(path).open("wb") as handle:
        handle.write(struct.pack(
            ROW_PLAN_HEADER,
            ROW_PLAN_MAGIC,
            ROW_PLAN_VERSION,
            len(segments),
            int(plan["max_rows_per_batch"]),
        ))
        for segment in segments:
            code = GROUP_CODES.get(str(segment["group"]))
            if code is None:
                raise ValueError(f"unknown row group: {segment['group']}")
            exported = np.asarray(segment["rows_exported"], dtype=np.int32)
            original = np.asarray(segment["rows_original"], dtype=np.int32)
            if exported.size != original.size:
                raise ValueError("row segment mapping is inconsistent")
            handle.write(struct.pack(
                ROW_PLAN_SEGMENT_HEADER,
                code,
                int(exported.size),
                int(segment["total_nnz"]),
                int(segment["batch_count"]),
            ))
            handle.write(exported.tobytes())
            handle.write(original.tobytes())


def read_row_plan_binary(path: str | Path) -> dict:
    data = Path(path).read_bytes()
    header_size = struct.calcsize(ROW_PLAN_HEADER)
    if len(data) < header_size:
        raise ValueError("row-plan binary is shorter than its header")
    magic, version, n_segments, max_rows_per_batch = struct.unpack(
        ROW_PLAN_HEADER, data[:header_size]
    )
    if magic != ROW_PLAN_MAGIC:
        raise ValueError(f"unexpected row-plan magic: 0x{magic:x}")
    if version != ROW_PLAN_VERSION:
        raise ValueError(f"unsupported row-plan version: {version}")
    if n_segments < 0 or max_rows_per_batch <= 0:
        raise ValueError("row-plan binary header contains invalid dimensions")

    cursor = header_size
    segments = []
    segment_header_size = struct.calcsize(ROW_PLAN_SEGMENT_HEADER)
    for _ in range(n_segments):
        if cursor + segment_header_size > len(data):
            raise ValueError("truncated row-plan segment header")
        code, count, total_nnz, batch_count = struct.unpack(
            ROW_PLAN_SEGMENT_HEADER,
            data[cursor:cursor + segment_header_size],
        )
        cursor += segment_header_size
        if count < 0 or total_nnz < 0 or batch_count < 0:
            raise ValueError(
                "row-plan segment contains invalid dimensions"
            )
        byte_count = count * 4
        if cursor + 2 * byte_count > len(data):
            raise ValueError("truncated row-plan row ids")
        exported = np.frombuffer(
            data, dtype=np.int32, count=count, offset=cursor
        ).copy()
        cursor += byte_count
        original = np.frombuffer(
            data, dtype=np.int32, count=count, offset=cursor
        ).copy()
        cursor += byte_count
        group = GROUP_NAMES.get(code)
        if group is None:
            raise ValueError(f"unknown row group code: {code}")
        segments.append({
            "group": group,
            "rows_exported": exported.tolist(),
            "rows_original": original.tolist(),
            "total_nnz": int(total_nnz),
            "batch_count": int(batch_count),
        })
    if cursor != len(data):
        raise ValueError(f"row-plan binary has {len(data) - cursor} trailing bytes")
    plan = {
        "schema_version": 1,
        "max_rows_per_batch": int(max_rows_per_batch),
        "row_count": sum(len(item["rows_exported"]) for item in segments),
        "segments": segments,
    }
    validate_row_kernel_plan(plan)
    return plan
