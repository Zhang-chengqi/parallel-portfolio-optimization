#!/usr/bin/env python3
"""Phase map: which solver wins under which (structure x size), plus the key
scatter speedup vs ADMM iterations (read from structure_scan.csv)."""

import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np

from _paths import figures_dir, portfolio_results
from portfolio.benchmarks.repeat import is_complete_run

plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "cm"

out_dir = figures_dir()
csv_path = portfolio_results() / "structure_scan.csv"

recs = []
if csv_path.exists():
    with open(csv_path, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            try:
                if not is_complete_run(row, "cu_valid_runs", "repeats"):
                    continue
                recs.append({
                    "level": row["level"],
                    "n": int(row["n"]),
                    "iter": int(row["cu_iter"]),
                    "speedup": float(row["speedup"]),
                })
            except (KeyError, ValueError):
                continue
else:
    print("[skip] %s not found" % csv_path)
    raise SystemExit(0)

if not recs:
    raise SystemExit(0)

levels = ["sparse", "factor", "pair"]
ns = sorted({r["n"] for r in recs})
Z = np.full((len(levels), len(ns)), np.nan)
for r in recs:
    li = levels.index(r["level"])
    ni = ns.index(r["n"])
    Z[li, ni] = np.log2(max(r["speedup"], 1e-3))

# Heatmap: color = log2(MOSEK_time / cuosqp_time)
fig, ax = plt.subplots(figsize=(9, 4))
vm = np.nanmax(np.abs(Z))
norm = TwoSlopeNorm(vmin=-vm, vmax=vm, vcenter=0.0)
im = ax.imshow(Z, aspect="auto", cmap="RdBu_r", norm=norm)
ax.set_xticks(range(len(ns)))
ax.set_xticklabels(ns)
ax.set_yticks(range(len(levels)))
ax.set_yticklabels(levels)
ax.set_xlabel("assets $n$")
ax.set_title("$\\log_2(\\,T_{\\rm MOSEK}/T_{\\rm cuosqp}\\,)$ phase map")
for i in range(len(levels)):
    for j in range(len(ns)):
        if not np.isnan(Z[i, j]):
            ax.text(j, i, "%.1f" % Z[i, j], ha="center", va="center",
                    fontsize=8,
                    color="white" if abs(Z[i, j]) > vm * 0.5 else "black")
fig.colorbar(im, ax=ax, label="$\\log_2$ speedup")
fig.tight_layout()
fig.savefig(str(out_dir / "fig_phase.pdf"), bbox_inches="tight")
plt.close(fig)
print("  fig_phase.pdf")

# Scatter: speedup vs ADMM iterations is the single predictor
fig, ax = plt.subplots(figsize=(7.5, 5))
colors = {"sparse": "#2b3e50", "factor": "#377eb8", "pair": "#e31a1c"}
for r in recs:
    if r["speedup"] > 0 and r["iter"] > 0:
        ax.semilogx(r["iter"], max(r["speedup"], 1e-2), "o",
                    color=colors[r["level"]], markersize=7,
                    label=r["level"] if r["level"] == "sparse" and
                    r["n"] == min(ns) else "")
ax.axhline(1.0, color="gray", ls="--", lw=0.8, label="$S=1$")
ax.set_xlabel("cuosqp ADMM iterations")
ax.set_ylabel("speedup $S = T_{\\rm MOSEK} / T_{\\rm cuosqp}$")
ax.set_title("Advantage of GPU ADMM is governed by iteration count")
ax.grid(True, which="both", ls="--", alpha=0.3)
from matplotlib.lines import Line2D
handles = [Line2D([0], [0], marker="o", ls="", color=colors[l], label=l)
           for l in levels]
ax.legend(handles=handles)
fig.tight_layout()
fig.savefig(str(out_dir / "fig_iter_speedup.pdf"), bbox_inches="tight")
plt.close(fig)
print("  fig_iter_speedup.pdf")
