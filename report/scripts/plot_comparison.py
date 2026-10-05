#!/usr/bin/env python3
"""Four-solver comparison figures (read from solver_comparison.csv)."""

import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from _paths import figures_dir, portfolio_results
from portfolio.benchmarks.repeat import is_complete_run

plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "cm"

out_dir = figures_dir()
csv_path = portfolio_results() / "solver_comparison.csv"

COLORS = ["#2b3e50", "#e31a1c", "#4daf4a", "#377eb8"]
LABELS = ["MOSEK", "cuosqp", "PyADMM", "ReLU-QP"]


def f(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return 0.0


if not csv_path.exists():
    print("[skip] %s not found" % csv_path)
    raise SystemExit(0)

with open(csv_path, encoding="utf-8-sig") as fh:
    rows = list(csv.DictReader(fh))

nn = [int(r["n"]) for r in rows]
complete = {
    "cuosqp": [is_complete_run(r, "cu_valid_runs", "repeats") for r in rows],
    "PyADMM": [is_complete_run(r, "py_valid_runs", "repeats") for r in rows],
    "ReLU-QP": [is_complete_run(r, "rq_valid_runs", "repeats") for r in rows],
}
times = {
    "MOSEK": [f(r["MOSEK_s"]) for r in rows],
    "cuosqp": [f(r["cu_s"]) for r in rows],
    "PyADMM": [f(r["py_s"]) for r in rows],
    "ReLU-QP": [f(r["rq_s"]) for r in rows],
}
sp = {
    "cuosqp": [
        f(r["cu_speedup"]) if is_complete_run(r, "cu_valid_runs", "repeats")
        else np.nan for r in rows
    ],
    "PyADMM": [
        f(r["py_speedup"]) if is_complete_run(r, "py_valid_runs", "repeats")
        else np.nan for r in rows
    ],
    "ReLU-QP": [
        f(r["rq_speedup"]) if is_complete_run(r, "rq_valid_runs", "repeats")
        else np.nan for r in rows
    ],
}
off = {
    "cuosqp": [
        f(r["cu_offset"]) * 100
        if is_complete_run(r, "cu_valid_runs", "repeats") else np.nan
        for r in rows
    ],
    "PyADMM": [
        f(r["py_offset"]) * 100
        if is_complete_run(r, "py_valid_runs", "repeats") else np.nan
        for r in rows
    ],
    "ReLU-QP": [
        f(r["rq_offset"]) * 100
        if is_complete_run(r, "rq_valid_runs", "repeats") else np.nan
        for r in rows
    ],
}

# Fig A: solve time
fig, ax = plt.subplots(figsize=(8, 5))
for key, c in zip(LABELS, COLORS):
    mask = np.array(times[key]) > 0
    if key in complete:
        mask &= np.array(complete[key])
    if mask.sum() > 0:
        ax.loglog(np.array(nn)[mask], np.array(times[key])[mask],
                  "o-", color=c, label=key, markersize=6)
ax.set_xlabel("assets $n$")
ax.set_ylabel("time (s)")
ax.set_title("Solver time (identical QP, 10-run mean)")
ax.legend()
ax.grid(True, which="both", ls="--", alpha=0.3)
fig.tight_layout()
fig.savefig(str(out_dir / "fig_comparison_time.pdf"), bbox_inches="tight")
plt.close(fig)
print("  fig_comparison_time.pdf")

# Fig A2: cuosqp speedup line for the portfolio-scale table
fig, ax = plt.subplots(figsize=(7.2, 4.2))
ax.semilogx(nn, sp["cuosqp"], "o-", color=COLORS[1],
            label="cuosqp", markersize=6)
ax.axhline(1, color="gray", ls="--", lw=0.8, label="$S=1$")
ax.set_xlabel("assets $n$")
ax.set_ylabel("speedup $S = T_{\\rm MOSEK} / T_{\\rm cuosqp}$")
ax.set_title("cuosqp speedup on the identical portfolio QP")
ax.grid(True, which="both", ls="--", alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig(str(out_dir / "fig_gpu_speedup_line.pdf"),
            bbox_inches="tight")
plt.close(fig)
print("  fig_gpu_speedup_line.pdf")

# Fig B: speedup vs MOSEK
fig, ax = plt.subplots(figsize=(8, 4.5))
x = np.arange(len(nn))
w = 0.26
for i, key in enumerate(["cuosqp", "PyADMM", "ReLU-QP"]):
    ax.bar(x + (i - 1) * w, sp[key], w, color=COLORS[i + 1],
           label=key, edgecolor="white")
ax.axhline(1, color="gray", ls="--", lw=0.8)
ax.set_xticks(x)
ax.set_xticklabels(["$n$=%d" % n for n in nn], rotation=30, ha="right")
ax.set_ylabel("speedup $S = T_{\\rm MOSEK} / T$")
ax.set_title("Speedup relative to MOSEK")
ax.legend()
ax.grid(True, axis="y", ls="--", alpha=0.3)
fig.tight_layout()
fig.savefig(str(out_dir / "fig_comparison_speedup.pdf"), bbox_inches="tight")
plt.close(fig)
print("  fig_comparison_speedup.pdf")

# Fig C: solution offset
fig, ax = plt.subplots(figsize=(8, 4.5))
for i, key in enumerate(["cuosqp", "PyADMM", "ReLU-QP"]):
    ax.bar(x + (i - 1) * w, off[key], w, color=COLORS[i + 1],
           label=key, edgecolor="white")
ax.set_xticks(x)
ax.set_xticklabels(["$n$=%d" % n for n in nn], rotation=30, ha="right")
ax.set_ylabel("relative offset (%)")
ax.set_title("Solution offset relative to MOSEK")
ax.legend()
ax.grid(True, axis="y", ls="--", alpha=0.3)
fig.tight_layout()
fig.savefig(str(out_dir / "fig_comparison_offset.pdf"), bbox_inches="tight")
plt.close(fig)
print("  fig_comparison_offset.pdf")
