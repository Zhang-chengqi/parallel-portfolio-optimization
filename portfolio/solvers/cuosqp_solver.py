#!/usr/bin/env python3
"""cuOSQP solver via subprocess CLI (binary I/O)."""

import subprocess, struct, tempfile, os, time
import numpy as np
import scipy.sparse as sp

from portfolio.binaries import find_cuosqp_binary


MAGIC = 0x43555150


def _find_cli(precision="single", cpu=False):
    if cpu:
        variant = "cpu"
    elif precision == "double":
        variant = "double"
    else:
        variant = "single"
    return str(find_cuosqp_binary("solver_cli", variant=variant))


def _triu_csc(mat):
    if mat.nnz == 0: return mat.tocsc()
    coo = mat.tocoo(); mask = coo.row <= coo.col
    return sp.csc_matrix((coo.data[mask], (coo.row[mask], coo.col[mask])), shape=mat.shape)


def solve(P_csc, q_vec, A_csc, l_vec, u_vec, gpu=True, rho=None, sigma=None,
          return_x=False, precision="single", timeout=600,
          prox_v=None, n_prox=0, kappa_dev=0.0, kappa_pair=0.0,
          eps=None):
    """Solve a QP via cuOSQP CLI.

    precision: "single" (default) or "double" (uses the double build).
    Double precision uses an end-to-end float64 binary payload.

    prox_v: reference portfolio vector (n_prox float32) for proximal ADMM.
    n_prox: number of w-block elements (first n_prox of z).
    kappa_dev, kappa_pair: L1 penalty weights.
    """
    wall_t0 = time.perf_counter()
    if precision not in ("single", "double"):
        raise ValueError("precision must be 'single' or 'double'")
    cli = _find_cli(precision=precision, cpu=not gpu)
    P = _triu_csc(P_csc); A = A_csc.tocsc()
    n, m = P.shape[1], A.shape[0]
    value_dtype = np.float64 if precision == "double" else np.float32
    dtype_code = 1 if precision == "double" else 0

    use_prox = prox_v is not None and n_prox > 0
    custom_settings = any(value is not None for value in (rho, sigma, eps))
    rho_value = float(0.1 if rho is None else rho)
    sigma_value = float((0.1 if use_prox else 1e-4) if sigma is None else sigma)
    eps_value = float(-1.0 if eps is None else eps)
    header_a_nnz = -2 if use_prox else (
        -1 if custom_settings else A.nnz
    )

    temp_file = tempfile.NamedTemporaryFile(
        prefix="cuqp_",
        suffix=".bin",
        delete=False,
    )
    tmp = temp_file.name
    temp_file.close()
    try:
        with open(tmp, "wb") as f:
            f.write(struct.pack(
                "<iiiiii", MAGIC, n, m, P.nnz, header_a_nnz, dtype_code))
            if use_prox:
                f.write(struct.pack("<ii", 1, n_prox))
                f.write(struct.pack("<fffff", float(kappa_dev), float(kappa_pair),
                                    rho_value, sigma_value, eps_value))
                f.write(struct.pack("<i", A.nnz))
                prox_v.astype(value_dtype).tofile(f)
            elif custom_settings:
                f.write(struct.pack("<fffi", rho_value, sigma_value,
                                    eps_value, A.nnz))
            q_vec.astype(value_dtype).tofile(f)
            P.data.astype(value_dtype).tofile(f); P.indices.astype(np.int32).tofile(f); P.indptr.astype(np.int32).tofile(f)
            l_vec.astype(value_dtype).tofile(f); u_vec.astype(value_dtype).tofile(f)
            A.data.astype(value_dtype).tofile(f); A.indices.astype(np.int32).tofile(f); A.indptr.astype(np.int32).tofile(f)
        r = subprocess.run(
            [cli, tmp],
            capture_output=True,
            timeout=timeout,
            cwd=os.path.dirname(cli),
        )
    finally:
        try: os.unlink(tmp)
        except OSError: pass

    stderr = r.stderr.decode("utf-8", errors="replace").strip()
    stdout_text = r.stdout.decode("latin-1", errors="replace").strip()
    if r.returncode != 0:
        detail = stderr or stdout_text or "(no diagnostic output)"
        raise RuntimeError(
            f"cuOSQP solver_cli failed with return code {r.returncode}: "
            f"{detail}"
        )

    stdout = r.stdout

    binary_len = n * np.dtype(value_dtype).itemsize
    if len(stdout) >= binary_len + 1:
        binary = stdout[:binary_len]
        text = stdout[binary_len:].decode('ascii', errors='replace').strip().lstrip('\n')
    else:
        binary = b''
        text = stdout.decode('ascii', errors='replace').strip()

    parts = text.split(",")
    if len(parts) < 3:
        detail = stderr or stdout_text or "(no diagnostic output)"
        raise RuntimeError(
            "cuOSQP solver_cli returned no valid status line: "
            f"{detail}"
        )

    status = parts[0]
    iterations = int(parts[1])
    if len(parts) >= 5:
        setup_s = float(parts[2]) / 1000.0
        solve_s = float(parts[3]) / 1000.0
        solver_total_s = float(parts[4]) / 1000.0
    else:
        # Backward compatibility with older solver_cli builds.
        solve_s = float(parts[2]) / 1000.0
        setup_s = 0.0
        solver_total_s = solve_s

    # time_s is deliberately the complete Python-side call wall time. This
    # includes model serialization and subprocess startup, matching the
    # end-to-end timing scope used by the other solver wrappers.
    wall_s = time.perf_counter() - wall_t0
    result = {
        "status": status,
        "iter": iterations,
        "setup_s": setup_s,
        "solve_s": solve_s,
        "solver_total_s": solver_total_s,
        "time_s": wall_s,
        "wall_s": wall_s,
    }
    if return_x and len(binary) >= binary_len:
        xv = np.frombuffer(binary[:binary_len], dtype=value_dtype)
        result["x"] = xv if len(xv) == n else np.zeros(n, dtype=value_dtype)
    return result
