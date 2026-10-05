#!/usr/bin/env python3
"""Generate proximal ADMM figures for report update."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import csv

from _paths import figures_dir, portfolio_results
from portfolio.benchmarks.repeat import is_complete_run

plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "cm"

out_dir = figures_dir()

# ---- Load large-scale data (kappa_pair=0) ----
csv_path = portfolio_results() / "cuosqp_large_scale.csv"
n_arr, mosek_t, cuosqp_t, iters, speedups = [], [], [], [], []
with open(csv_path, encoding="utf-8-sig") as f:
    reader = csv.DictReader(f, delimiter=',')
    for row in reader:
        if not is_complete_run(row, "cuOSQP_valid_runs", "requested_runs"):
            continue
        n_arr.append(int(row["n"]))
        try:
            mosek_t.append(float(row["MOSEK_s"]))
        except ValueError:
            mosek_t.append(float("nan"))
        cuosqp_t.append(float(row["cuOSQP_s"]))
        iters.append(int(row["cuOSQP_iter"]))
        try:
            speedups.append(float(row["speedup"]))
        except ValueError:
            speedups.append(float("nan"))

n_arr = np.array(n_arr)
mosek_t = np.array(mosek_t)
cuosqp_t = np.array(cuosqp_t)
iters = np.array(iters)
speedups = np.array(speedups)

c_gpu = "#1f77b4"
c_msk = "#d62728"
has_mosek = np.isfinite(mosek_t)
has_speedup = np.isfinite(mosek_t) & np.isfinite(speedups) & (speedups > 0)

# ==== Figure 1: Solving time vs scale (log-log) ====
fig, ax = plt.subplots(figsize=(6.5, 4.2))
ax.loglog(n_arr[has_mosek], mosek_t[has_mosek], "s--", color=c_msk,
          label="MOSEK (CPU)", markersize=6, linewidth=1.2)
ax.loglog(n_arr, cuosqp_t, "o-", color=c_gpu, label="cuosqp prox-ADMM (GPU)", markersize=6, linewidth=1.5)
ax.set_xlabel("$n$ (number of assets)", fontsize=11)
ax.set_ylabel("solving time (s)", fontsize=11)
ax.legend(fontsize=10, loc="upper left")
ax.grid(True, which="both", ls="--", alpha=0.3)
ax.set_title("Proximal ADMM vs MOSEK: solving time", fontsize=12)
fig.tight_layout()
fig.savefig(str(out_dir / "fig_prox_time.pdf"), bbox_inches="tight")
plt.close(fig)
print("  fig_prox_time.pdf")

# ==== Figure 2: Speedup vs scale ====
fig, ax = plt.subplots(figsize=(6.5, 4.2))
ax.semilogx(n_arr[has_speedup], speedups[has_speedup], "o-", color=c_gpu, markersize=6, linewidth=1.5)
ax.axhline(y=1, color="gray", linestyle="--", linewidth=0.8, label="$S=1$ (equal speed)")
# Annotate peak
peak_idx = np.nanargmax(speedups)
ax.annotate(f"{speedups[peak_idx]:.1f}$\\times$", 
            xy=(n_arr[peak_idx], speedups[peak_idx]),
            xytext=(n_arr[peak_idx]*1.5, speedups[peak_idx]+0.3),
            fontsize=11, fontweight="bold", color=c_gpu,
            arrowprops=dict(arrowstyle="->", color=c_gpu, lw=1.2))
ax.set_xlabel("$n$ (number of assets)", fontsize=11)
ax.set_ylabel("speedup  $S = T_{\\rm MOSEK} / T_{\\rm cuOSQP}$", fontsize=11)
ax.legend(fontsize=10)
ax.grid(True, which="both", ls="--", alpha=0.3)
ax.set_title("GPU speedup of proximal ADMM over MOSEK", fontsize=12)
fig.tight_layout()
fig.savefig(str(out_dir / "fig_prox_speedup.pdf"), bbox_inches="tight")
plt.close(fig)
print("  fig_prox_speedup.pdf")

# ==== Figure 3: ADMM iteration count vs scale ====
fig, ax = plt.subplots(figsize=(6.5, 4.2))
ax.semilogx(n_arr, iters, "D-", color="#2ca02c", markersize=6, linewidth=1.5)
ax.set_xlabel("$n$ (number of assets)", fontsize=11)
ax.set_ylabel("ADMM iterations", fontsize=11)
ax.grid(True, which="both", ls="--", alpha=0.3)
ax.set_title("ADMM iteration count (proximal, $\\kappa_{pair}=0$)", fontsize=12)
# Annotate the jump at n=10^6
ax.annotate(f"{iters[-1]}", xy=(n_arr[-1], iters[-1]),
            xytext=(n_arr[-1]*0.3, iters[-1]+200),
            fontsize=10, arrowprops=dict(arrowstyle="->", color="#2ca02c", lw=1.2))
fig.tight_layout()
fig.savefig(str(out_dir / "fig_prox_iter.pdf"), bbox_inches="tight")
plt.close(fig)
print("  fig_prox_iter.pdf")

# ==== Figure 4: Convergence comparison kappa_pair=0 vs kappa_pair>0 ====
# kappa_pair=0.15 data from cuosqp_prox_pair.csv (n=50~500, alpha=1.0, eps=1e-4)
pair_csv = portfolio_results() / "cuosqp_prox_pair.csv"
pair_n, pair_iter, pair_gap = [], [], []
pair_all_n = []
with open(pair_csv, encoding="utf-8-sig") as f:
    reader = csv.DictReader(f, delimiter=",")
    for row in reader:
        pair_all_n.append(int(row["n"]))
        try:
            valid = is_complete_run(
                row, "cuOSQP_valid_runs", "requested_runs"
            )
            gap = float(row["gap"])
            iteration = int(row["cuOSQP_iter"])
        except (TypeError, ValueError):
            valid = False
            gap = float("nan")
            iteration = 0
        if valid and np.isfinite(gap) and iteration > 0:
            pair_n.append(int(row["n"]))
            pair_iter.append(iteration)
            pair_gap.append(gap)

# kappa_pair=0 data from cuosqp_large_scale.csv (n=5000~50000, alpha=1.6, eps=1e-4)
kp0_n = list(n_arr[:3])          # 5000, 10000, 50000
kp0_iter = list(iters[:3])       # 1505, 1595, 1770
kp0_gap = []
with open(csv_path, encoding="utf-8-sig") as f:
    reader = csv.DictReader(f, delimiter=",")
    for row in reader:
        kp0_gap.append(float(row["gap"]))
        if len(kp0_gap) == 3:
            break

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7, 6))

# Left: iteration count comparison
ax1.semilogy(pair_n, pair_iter, "s-", color=c_msk, label="$\\kappa_{pair}=0.15$ (SLOPE prox)", markersize=6)
ax1.semilogy(kp0_n, kp0_iter, "o-", color=c_gpu, label="$\\kappa_{pair}=0$ (soft-threshold only)", markersize=6)
ax1.set_xlabel("$n$", fontsize=11)
ax1.set_ylabel("ADMM iterations (log)", fontsize=11)
ax1.legend(fontsize=9)
ax1.grid(True, which="both", ls="--", alpha=0.3)
ax1.set_title("Iteration count", fontsize=11)

# Right: gap comparison
ax2.semilogy(pair_n, pair_gap, "s-", color=c_msk, label="$\\kappa_{pair}=0.15$", markersize=6)
ax2.semilogy(kp0_n, kp0_gap, "o-", color=c_gpu, label="$\\kappa_{pair}=0$", markersize=6)
ax2.set_xlabel("$n$", fontsize=11)
ax2.set_ylabel("relative gap (log)", fontsize=11)
ax2.legend(fontsize=9)
ax2.grid(True, which="both", ls="--", alpha=0.3)
ax2.set_title("Solution accuracy", fontsize=11)

fig.suptitle("Effect of $\\kappa_{pair}$ on convergence (different $n$ ranges)", fontsize=11, y=1.02)
pair_note = "$\\kappa_{pair}=0$: $n=5000\\sim50000$;  $\\kappa_{pair}=0.15$ valid: "
pair_note += ", ".join(str(n) for n in pair_n)
pair_invalid_n = [n for n in pair_all_n if n not in pair_n]
if pair_invalid_n:
    pair_note += "; invalid: " + ", ".join(str(n) for n in pair_invalid_n)
fig.text(0.5, -0.02, pair_note, ha="center", fontsize=8, style="italic", color="gray")
fig.tight_layout()
fig.savefig(str(out_dir / "fig_prox_convergence.pdf"), bbox_inches="tight")
plt.close(fig)
print("  fig_prox_convergence.pdf")

print(f"\nAll figures saved to {out_dir}")
