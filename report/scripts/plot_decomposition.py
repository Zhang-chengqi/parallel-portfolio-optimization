#!/usr/bin/env python3
"""E4 decomposition figure: form (prox vs expanded), hardware (GPU vs CPU),
precision (single vs double) contributions at fixed instances."""

import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from _paths import figures_dir, portfolio_results
from portfolio.benchmarks.repeat import is_complete_run

plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "cm"

csv_path = portfolio_results() / "form_decomposition.csv"
out_dir = figures_dir()

if not csv_path.exists():
    print("[skip] %s not found" % csv_path)
    raise SystemExit(0)

with open(csv_path, encoding="utf-8-sig") as f:
    rows = [
        row for row in csv.DictReader(f)
        if is_complete_run(row, "valid_runs_min", "repeats")
    ]
if not rows:
    print("[skip] no complete form-decomposition rows")
    raise SystemExit(0)


def f(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return 0.0


labels = [
    ("mosek_s", "MOSEK\n(expanded)"),
    ("cu_exp_gpu32_s", "cuosqp\n(expanded, GPU fp32)"),
    ("cu_exp_gpu64_s", "cuosqp\n(expanded, GPU fp64)"),
    ("cu_prox_gpu32_s", "cuosqp\n(prox, GPU fp32)"),
    ("cu_prox_gpu64_s", "cuosqp\n(prox, GPU fp64)"),
    ("cu_prox_cpu64_s", "cuosqp\n(prox, CPU fp64)"),
]
colors = ["#2b3e50", "#377eb8", "#a6cee3", "#e31a1c", "#fb9a99", "#4daf4a"]

fig, ax = plt.subplots(figsize=(9, 5))
nn = [int(r["n"]) for r in rows]
width = 0.55 / len(nn)
for ri, row in enumerate(rows):
    vals = [f(row[k]) for k, _ in labels]
    xs = np.arange(len(labels)) + (ri - (len(nn) - 1) / 2) * width
    ax.bar(xs, vals, width, label="$n$=%d" % nn[ri],
           color=plt.cm.viridis(ri / max(len(nn) - 1, 1)))
ax.set_xticks(range(len(labels)))
ax.set_xticklabels([lbl for _, lbl in labels], fontsize=8)
ax.set_yscale("log")
ax.set_ylabel("time (s, log)")
ax.set_title("Form / hardware / precision decomposition (factor level)")
ax.legend()
ax.grid(True, axis="y", ls="--", alpha=0.3)
fig.tight_layout()
fig.savefig(str(out_dir / "fig_decomposition.pdf"), bbox_inches="tight")
plt.close(fig)
print("  fig_decomposition.pdf")
