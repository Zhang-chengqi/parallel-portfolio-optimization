"""Parsing and schema helpers for full5 CUDA profiling output."""

from __future__ import annotations

import re


FLOAT_KEYS = {
    "solver_wall_s",
    "sweep_stream_s",
    "equality_s",
    "box_s",
    "path_l1_s",
    "pair_l1_s",
    "downside_s",
    "tail_halfspace_s",
    "persistent_s",
    "nonneg_s",
    "check_s",
    "screen_tol",
}

INT_KEYS = {
    "graph_replays",
    "graph_chunk_sweeps",
    "sweeps",
    "n_assets",
    "n_periods",
    "halfspace_kernel_launches",
    "row0_nnz",
    "expected_path",
    "row1_nnz",
    "expected_pair",
    "screen_rows",
    "screen_violated",
    "screen_active",
    "screen_near_active",
    "screen_inactive",
}

PROFILE_KEYS = FLOAT_KEYS | INT_KEYS


def profile_schema() -> dict[str, str]:
    """Return the stable type schema used in run JSON files."""
    result = {key: "float" for key in sorted(FLOAT_KEYS)}
    result.update({key: "int" for key in sorted(INT_KEYS)})
    return result


def _number(value: str, *, integer: bool):
    return int(value) if integer else float(value)


def parse_profile_metrics(stdout: str) -> dict[str, float | int]:
    """Parse ``FULL5_PROFILE=1`` output into a JSON-serializable mapping."""
    result: dict[str, float | int] = {}
    if not stdout:
        return result

    for raw_line in stdout.splitlines():
        line = raw_line.strip()
        if line.startswith("[profile] graph_replays="):
            for key, raw in re.findall(
                r"(graph_replays|graph_chunk_sweeps|solver_wall)=([0-9.eE+-]+)",
                line,
            ):
                if key == "solver_wall":
                    result["solver_wall_s"] = float(raw)
                else:
                    result[key] = int(raw)
            continue

        if line.startswith("[screen] "):
            reason = re.search(r"stop_reason=([A-Za-z_]+)", line)
            if reason:
                result["screen_stop_reason"] = reason.group(1)
            for key, raw in re.findall(
                r"(rows|violated|active|near_active|inactive|tol)="
                r"([0-9.eE+-]+)",
                line,
            ):
                normalized = f"screen_{key}"
                result[normalized] = _number(
                    raw, integer=normalized in INT_KEYS
                )
            continue

        if line.startswith("[profile] sweeps="):
            for key, raw in re.findall(
                r"(sweeps|sweep_stream|solver_wall|n_assets|n_periods|n|N)="
                r"([0-9.eE+-]+)",
                line,
            ):
                normalized = {
                    "sweep_stream": "sweep_stream_s",
                    "solver_wall": "solver_wall_s",
                    "n": "n_assets",
                    "N": "n_periods",
                }.get(key, key)
                result[normalized] = _number(
                    raw, integer=normalized in INT_KEYS
                )
            continue

        phase = re.match(
            r"(equality|box|path-L1|pair-L1|downside|tail-HS|persistent|"
            r"nonneg|check)\s+"
            r"([0-9.eE+-]+)s",
            line,
        )
        if phase:
            name = phase.group(1).replace("-", "_").lower()
            value = float(phase.group(2))
            if name in ("downside", "tail_hs"):
                result["tail_halfspace_s"] = value
                # Keep the legacy field for old reports while new code uses
                # the semantically neutral name.
                result["downside_s"] = value
            else:
                result[f"{name}_s"] = value
            continue

        if line.startswith("halfspace_kernel_launches="):
            result["halfspace_kernel_launches"] = int(line.split("=", 1)[1])
            continue

        if line.startswith("row0_nnz="):
            for key, raw in re.findall(
                r"(row0_nnz|expected_path|row1_nnz|expected_pair)=([0-9]+)",
                line,
            ):
                result[key] = int(raw)

    return result


def screen_consistency_errors(
    metrics: dict[str, float | int],
    *,
    rows: int,
    violated: int,
    active: int,
    near_active: int,
    inactive: int,
) -> list[str]:
    """Compare parsed CUDA screening counts with host-side diagnostics.

    The host classifier in portfolio/methods/row_selection.py defines
    ``active`` as ``|slack| <= tol`` and ``near_active`` as ``slack <= tol``.
    The CUDA screening kernel mirrors those definitions, and the three buckets
    ``violated`` / ``active`` / ``inactive`` partition the exported rows.

    The formal runner always enables ``FULL5_SCREEN``.  A missing ``[screen]``
    record therefore means the flag did not reach the solver, the binary is
    stale, or profiling output was lost -- all of which invalidate the audit
    claim, so the absence itself is reported as an error.
    """
    expected = {
        "screen_rows": int(rows),
        "screen_violated": int(violated),
        "screen_active": int(active),
        "screen_near_active": int(near_active),
        "screen_inactive": int(inactive),
    }
    present = {key for key in expected if key in metrics}
    if not present:
        return ["screen_rows: missing (FULL5_SCREEN did not take effect)"]

    # A partial [screen] record is not trustworthy.  Treat missing fields as
    # a hard consistency failure instead of silently skipping them.
    errors = [f"{key}: missing" for key in expected if key not in present]
    errors.sort()
    for key, expected_value in expected.items():
        if key not in present:
            continue
        if int(metrics[key]) != expected_value:
            errors.append(
                f"{key}: cuda={int(metrics[key])} host={expected_value}"
            )
    return errors


def launch_replay_invariant_errors(
    metrics: dict[str, float | int],
    *,
    mode: str,
    nh_used: int | None = None,
) -> list[str]:
    """Validate deterministic launch/replay counts for one execution mode."""
    sweeps = metrics.get("sweeps")
    if sweeps is None:
        return ["sweeps: missing"]

    sweeps = int(sweeps)
    if sweeps <= 0:
        return [f"sweeps: must be positive, got {sweeps}"]

    if mode == "sequential":
        launches = metrics.get("halfspace_kernel_launches")
        if launches is None:
            return ["halfspace_kernel_launches: missing"]
        if nh_used is None:
            nh_used = metrics.get("nh_used")
        if nh_used is None:
            return ["nh_used: missing"]
        launches = int(launches)
        nh_used = int(nh_used)
        if nh_used <= 0:
            return [f"nh_used: must be positive, got {nh_used}"]
        expected = sweeps * nh_used
        if launches != expected:
            return [
                "halfspace_kernel_launches: "
                f"sequential={launches} expected={expected} "
                f"sweeps={sweeps} nh_used={nh_used}"
            ]
        return []

    if mode == "persistent":
        launches = metrics.get("halfspace_kernel_launches")
        if launches is None:
            return ["halfspace_kernel_launches: missing"]
        if nh_used is None:
            nh_used = metrics.get("nh_used")
        if nh_used is None:
            return ["nh_used: missing"]
        nh_used = int(nh_used)
        if nh_used <= 0:
            return [f"nh_used: must be positive, got {nh_used}"]
        launches = int(launches)
        if launches != sweeps:
            return [
                "halfspace_kernel_launches: "
                f"persistent={launches} expected={sweeps} sweeps={sweeps}"
            ]
        return []

    if mode == "graph":
        replays = metrics.get("graph_replays")
        chunk_sweeps = metrics.get("graph_chunk_sweeps")
        missing = [
            key
            for key, value in (
                ("graph_replays", replays),
                ("graph_chunk_sweeps", chunk_sweeps),
            )
            if value is None
        ]
        if missing:
            return [f"{key}: missing" for key in missing]
        replays = int(replays)
        chunk_sweeps = int(chunk_sweeps)
        if chunk_sweeps <= 0:
            return [
                f"graph_chunk_sweeps: must be positive, got {chunk_sweeps}"
            ]
        covered = replays * chunk_sweeps
        if covered != sweeps:
            return [
                "graph_replays: "
                f"graph={covered} expected={sweeps} "
                f"chunk_sweeps={chunk_sweeps} sweeps={sweeps}"
            ]
        return []

    raise ValueError(f"unknown launch/replay mode: {mode}")


def persistent_consistency_errors(
    metrics: dict[str, float | int],
) -> list[str]:
    """Validate the profile invariants of the persistent halfspace path."""
    required = ("sweeps", "halfspace_kernel_launches", "persistent_s")
    missing = [key for key in required if key not in metrics]
    if missing:
        return [f"{key}: missing" for key in missing]

    sweeps = int(metrics["sweeps"])
    launches = int(metrics["halfspace_kernel_launches"])
    if launches != sweeps:
        return [
            "halfspace_kernel_launches: "
            f"persistent={launches} sweeps={sweeps}"
        ]
    return []
