#!/usr/bin/env python3
"""E1 correctness figure: solution offset and constraint violation vs size,
one line per structure level (read from structure_scan.csv)."""

import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from _paths import figures_dir, portfolio_results

plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "cm"

out_dir = figures_dir()
csv_path = portfolio_results() / "structure_scan.csv"

data = {}
if csv_path.exists():
    with open(csv_path, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            try:
                off = float(row["cu_offset"])
                gap = float(row["cu_gap"])
            except (KeyError, ValueError):
                continue
            if off != off or gap != gap:
                continue
            data.setdefault(row["level"], []).append(
                (int(row["n"]), off, gap))
else:
    raise SystemExit("[error] %s not found" % csv_path)

if not data:
    raise SystemExit("[error] no valid structure_scan rows were found")

levels = ["sparse", "factor", "pair"]
colors = ["#2b3e50", "#377eb8", "#e31a1c"]
fig, axes = plt.subplots(1, 2, figsize=(10, 4))

for level, c in zip(levels, colors):
    if level not in data:
        continue
    pts = sorted(data[level])
    nn = [p[0] for p in pts]
    off = [p[1] for p in pts]
    gap = [p[2] for p in pts]
    axes[0].semilogy(nn, off, "o-", color=c, label=level, markersize=5)
    axes[1].semilogy(nn, gap, "o-", color=c, label=level, markersize=5)

axes[0].set_xlabel("$n$")
axes[0].set_ylabel("relative offset $\\|x - x_{\\rm MOSEK}\\|_2$")
axes[0].set_title("cuosqp vs MOSEK")
axes[1].set_xlabel("$n$")
axes[1].set_ylabel("relative objective gap")
axes[1].set_title("cuosqp objective accuracy")
for ax in axes:
    ax.grid(True, which="both", ls="--", alpha=0.3)
    ax.legend()
fig.tight_layout()
fig.savefig(str(out_dir / "fig_correctness.pdf"), bbox_inches="tight")
plt.close(fig)
print("  fig_correctness.pdf")
