"""Read the FUL8 problem binary shared by Python and CUDA."""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.sparse as sp


FULL5_MAGIC = 0x46554C38
HEADER_FORMAT = "<11i4f3i"
HEADER_SIZE = struct.calcsize(HEADER_FORMAT)


@dataclass(frozen=True)
class ProblemBinaryHeader:
    magic: int
    n_variables: int
    n_halfspaces: int
    p_nnz: int
    g_nnz: int
    max_outer: int
    dykstra_iter: int
    nonnegative_start: int
    nonnegative_count: int
    n_assets: int
    n_periods: int
    tau: float
    eps_abs: float
    eps_rel: float
    feas_tol: float
    min_outer: int
    check_interval: int
    inner_check_interval: int


@dataclass(frozen=True)
class ProblemBinary:
    header: ProblemBinaryHeader
    p_ptr: np.ndarray
    p_idx: np.ndarray
    p_val: np.ndarray
    q: np.ndarray
    x0: np.ndarray
    v: np.ndarray
    g_ptr: np.ndarray
    g_idx: np.ndarray
    g_val: np.ndarray
    h: np.ndarray
    gn: np.ndarray
    eq: np.ndarray
    box_lower: np.ndarray
    box_upper: np.ndarray


def read_problem_binary(
    path: str | Path,
    dtype=np.float32,
) -> ProblemBinary:
    """Parse a FUL8 binary and validate every payload length."""
    data = Path(path).read_bytes()
    if len(data) < HEADER_SIZE:
        raise ValueError("problem binary is shorter than its header")

    values = struct.unpack(HEADER_FORMAT, data[:HEADER_SIZE])
    header = ProblemBinaryHeader(*values)
    if header.magic != FULL5_MAGIC:
        raise ValueError(f"unexpected problem magic: 0x{header.magic:x}")
    if (
        header.n_variables <= 0
        or header.n_halfspaces < 0
        or header.p_nnz < 0
        or header.g_nnz < 0
        or header.max_outer <= 0
        or header.dykstra_iter <= 0
        or header.nonnegative_start < 0
        or header.nonnegative_count < 0
        or header.nonnegative_start + header.nonnegative_count
        > header.n_variables
        or header.n_assets <= 0
        or header.n_assets > header.n_variables
        or header.n_periods <= 0
        or header.check_interval <= 0
        or header.inner_check_interval <= 0
        or not np.isfinite(header.tau)
        or header.tau <= 0.0
        or not np.isfinite(header.eps_abs)
        or header.eps_abs < 0.0
        or not np.isfinite(header.eps_rel)
        or header.eps_rel < 0.0
        or not np.isfinite(header.feas_tol)
        or header.feas_tol < 0.0
    ):
        raise ValueError("problem binary header contains invalid dimensions")

    cursor = HEADER_SIZE

    def take_int(count: int) -> np.ndarray:
        nonlocal cursor
        byte_count = count * 4
        if cursor + byte_count > len(data):
            raise ValueError("truncated integer payload")
        result = np.frombuffer(data, dtype=np.int32, count=count, offset=cursor)
        cursor += byte_count
        return result

    def take_float(count: int) -> np.ndarray:
        nonlocal cursor
        byte_count = count * np.dtype(dtype).itemsize
        if cursor + byte_count > len(data):
            raise ValueError("truncated floating-point payload")
        result = np.frombuffer(data, dtype=dtype, count=count, offset=cursor)
        cursor += byte_count
        return result

    p_ptr = take_int(header.n_variables + 1)
    p_idx = take_int(header.p_nnz)
    p_val = take_float(header.p_nnz)
    q = take_float(header.n_variables)
    x0 = take_float(header.n_variables)
    v = take_float(header.n_assets)
    g_ptr = take_int(header.n_halfspaces + 1)
    g_idx = take_int(header.g_nnz)
    g_val = take_float(header.g_nnz)
    h = take_float(header.n_halfspaces)
    gn = take_float(header.n_halfspaces)
    eq = take_int(header.n_halfspaces)
    box_lower = take_float(header.n_variables)
    box_upper = take_float(header.n_variables)
    if cursor != len(data):
        raise ValueError(
            f"problem binary has {len(data) - cursor} trailing bytes"
        )
    return ProblemBinary(
        header=header,
        p_ptr=p_ptr,
        p_idx=p_idx,
        p_val=p_val,
        q=q,
        x0=x0,
        v=v,
        g_ptr=g_ptr,
        g_idx=g_idx,
        g_val=g_val,
        h=h,
        gn=gn,
        eq=eq,
        box_lower=box_lower,
        box_upper=box_upper,
    )


def g_matrix(payload: ProblemBinary) -> sp.csr_matrix:
    """Reconstruct the exported G matrix from a parsed binary."""
    header = payload.header
    return sp.csr_matrix(
        (payload.g_val, payload.g_idx, payload.g_ptr),
        shape=(header.n_halfspaces, header.n_variables),
    )


def g_slacks(payload: ProblemBinary, x: np.ndarray) -> np.ndarray:
    """Return ``h - G x`` for every exported halfspace."""
    values = np.asarray(x, dtype=float)
    if values.size != payload.header.n_variables:
        raise ValueError("solution has incorrect dimension")
    return payload.h.astype(float) - np.asarray(
        g_matrix(payload) @ values
    ).ravel()
