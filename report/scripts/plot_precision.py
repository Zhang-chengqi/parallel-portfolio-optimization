#!/usr/bin/env python3
"""Precision scan figure: single vs double cuosqp at large scale."""

import csv, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from _paths import figures_dir, portfolio_results
from portfolio.benchmarks.repeat import is_complete_run

plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "cm"

out_dir = figures_dir()
csv_path = portfolio_results() / "precision_scan.csv"

if not csv_path.exists():
    print("[skip] %s not found" % csv_path)
    raise SystemExit(0)

rows = list(csv.DictReader(open(csv_path, encoding="utf-8-sig")))
rows = [
    row for row in rows
    if is_complete_run(row, "cu32_valid_runs", "repeats")
    and is_complete_run(row, "cu64_valid_runs", "repeats")
]
if not rows:
    print("[skip] no complete precision-scan rows")
    raise SystemExit(0)

def f(s):
    try: return float(s)
    except: return 0.0

nn = [int(r["n"]) for r in rows]
t32 = [f(r["cu32_s"]) for r in rows]
t64 = [f(r["cu64_s"]) for r in rows]
v32 = [f(r.get("cu32_viol_max") or r["cu32_viol"]) for r in rows]
v64 = [f(r.get("cu64_viol_max") or r["cu64_viol"]) for r in rows]
it32 = [int(r["cu32_iter"]) for r in rows]
it64 = [int(r["cu64_iter"]) for r in rows]

fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))

ax = axes[0]
ax.loglog(nn, t32, "o-", color="#377eb8", label="fp32", markersize=6)
ax.loglog(nn, t64, "s--", color="#e31a1c", label="fp64", markersize=6)
ax.set_xlabel("$n$"); ax.set_ylabel("time (s)"); ax.legend()
ax.set_title("Solve time"); ax.grid(True, which="both", ls="--", alpha=0.3)

ax = axes[1]
ax.semilogy(nn, v32, "o-", color="#377eb8", label="fp32", markersize=6)
ax.semilogy(nn, v64, "s--", color="#e31a1c", label="fp64", markersize=6)
ax.set_xlabel("$n$"); ax.set_ylabel("max constraint violation"); ax.legend()
ax.set_title("Feasibility (lower is better)"); ax.grid(True, which="both", ls="--", alpha=0.3)

ax = axes[2]
ax.semilogy(nn, it32, "o-", color="#377eb8", label="fp32", markersize=6)
ax.semilogy(nn, it64, "s--", color="#e31a1c", label="fp64", markersize=6)
ax.set_xlabel("$n$"); ax.set_ylabel("ADMM iterations"); ax.legend()
ax.set_title("Iteration count"); ax.grid(True, which="both", ls="--", alpha=0.3)

fig.tight_layout()
fig.savefig(str(out_dir / "fig_precision.pdf"), bbox_inches="tight")
plt.close(fig)
print("  fig_precision.pdf")
