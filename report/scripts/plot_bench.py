#!/usr/bin/env python3
"""Generate benchmark figures for cuosqp report. Reads data from result files."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import os
import csv

from _paths import cuosqp_results, figures_dir

plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "cm"

# ── read CSV result files ────────────────────────────────────────
def load_csv(path):
    times, stds, iters = {}, {}, {}
    try:
        with open(path, encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                if row.get("status") != "solved":
                    continue
                prob = row["problem"]
                t = float(row["time_ms"])
                s = float(row.get("time_std_ms") or 0.0)
                i = int(float(row["iter"]))
                if prob not in times:
                    times[prob] = []
                    stds[prob] = []
                    iters[prob] = []
                times[prob].append(t)
                stds[prob].append(s)
                iters[prob].append(i)
    except FileNotFoundError:
        print("  [WARN] %s not found" % path)
    return times, stds, iters

cuosqp = cuosqp_results()
gpu_times, gpu_stds, gpu_iters = load_csv(str(cuosqp / "gpu_result.csv"))
cpu_times, cpu_stds, cpu_iters = load_csv(str(cuosqp / "cpu_result.csv"))

problems = sorted(set(list(gpu_times.keys()) + list(cpu_times.keys())))
sizes = np.array([10000, 100000, 1000000, 10000000])
missing = [
    prob for prob in problems
    if prob not in gpu_iters or prob not in cpu_iters
]
if missing:
    raise SystemExit(
        "[ERROR] incomplete benchmark data; missing GPU/CPU classes: "
        + ", ".join(missing)
    )

out_dir = figures_dir()

colors = plt.cm.tab10(np.linspace(0, 1, 7))
markers = ["o", "s", "D", "^", "v", "p", "h"]


# ═══════════════════════════════════════════════════════════════
#  Figure 1a: GPU vs CPU runtime – part A (4 problems)
# ═══════════════════════════════════════════════════════════════
def fig1_runtime(problems_subset, suffix):
    nrows, ncols = 2, 2
    fig, axes = plt.subplots(nrows, ncols, figsize=(7, 5.5), sharex=True, sharey=True)
    for idx, prob in enumerate(problems_subset):
        ax = axes[idx // ncols][idx % ncols]
        if prob in gpu_times:
            ax.loglog(sizes[:len(gpu_times[prob])], np.array(gpu_times[prob]) / 1000,
                      "o-", color=colors[0], label="GPU (cuosqp)", markersize=5)
        if prob in cpu_times:
            ax.loglog(sizes[:len(cpu_times[prob])], np.array(cpu_times[prob]) / 1000,
                      "s--", color=colors[3], label="CPU (OSQP)", markersize=5)
        ax.set_title(prob, fontsize=10)
        ax.grid(True, which="both", ls="--", alpha=0.3)
        if idx == 0:
            ax.legend(fontsize=8, loc="upper left")
    for idx in range(len(problems_subset), nrows * ncols):
        axes[idx // ncols][idx % ncols].set_visible(False)
    for col in range(ncols):
        axes[nrows - 1][col].set_xlabel("$n$")
    for row in range(nrows):
        axes[row][0].set_ylabel("time (s)")
    fig.tight_layout()
    fig.savefig(str(out_dir / f"fig_runtime_{suffix}.pdf"), bbox_inches="tight")
    plt.close(fig)

fig1_runtime(["Control", "Equality", "Huber", "Lasso"], "a")
fig1_runtime(["Portfolio", "Random", "SVM"], "b")


# ═══════════════════════════════════════════════════════════════
#  Figure 2: Speedup ratio
# ═══════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(7, 4.2))
for i, prob in enumerate(problems):
    if prob not in gpu_times or prob not in cpu_times:
        continue
    n_pts = min(len(gpu_times[prob]), len(cpu_times[prob]))
    sp = np.array(cpu_times[prob][:n_pts]) / np.array(gpu_times[prob][:n_pts])
    ax.semilogx(sizes[:n_pts], sp, marker=markers[i], color=colors[i],
                label=prob, markersize=5)
ax.axhline(y=1, color="gray", linestyle="--", linewidth=0.8)
ax.set_xlabel("$n$")
ax.set_ylabel("speedup  $S = T_{\\rm CPU} / T_{\\rm GPU}$")
ax.legend(ncol=2, fontsize=8)
ax.grid(True, which="both", ls="--", alpha=0.3)
ax.set_title("GPU vs CPU speedup across problem classes")
fig.tight_layout()
fig.savefig(str(out_dir / "fig_speedup.pdf"), bbox_inches="tight")
plt.close(fig)


#  Figure 3: ADMM iteration count (grouped bar chart)
#  Iteration counts are constant across all 4 scales, so a bar chart
#  is clearer than line plots (which degenerate to flat lines).
# ═════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(8, 4.2))
x = np.arange(len(problems))
width = 0.35
gpu_vals = [gpu_iters[p][0] for p in problems]
cpu_vals = [cpu_iters[p][0] for p in problems]
bars_gpu = ax.bar(x - width / 2, gpu_vals, width, label="GPU (cuosqp)", color=colors[0])
bars_cpu = ax.bar(x + width / 2, cpu_vals, width, label="CPU (OSQP)", color=colors[3])
ax.set_xticks(x)
ax.set_xticklabels(problems, fontsize=9)
ax.set_ylabel("ADMM iterations")
ax.legend(fontsize=9)
ax.grid(True, axis="y", ls="--", alpha=0.3)
for bar in list(bars_gpu) + list(bars_cpu):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.3,
        str(int(bar.get_height())),
        ha="center",
        va="bottom",
        fontsize=8,
    )
fig.tight_layout()
fig.savefig(str(out_dir / "fig_iterations.pdf"), bbox_inches="tight")
plt.close(fig)


# ═══════════════════════════════════════════════════════════════
#  Figure 4: GPU scaling across problems
# ═══════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(8, 6))
for i, prob in enumerate(problems):
    if prob not in gpu_times:
        continue
    ax.loglog(sizes[:len(gpu_times[prob])], np.array(gpu_times[prob]) / 1000,
              marker=markers[i], color=colors[i], label=prob, markersize=5)
ax.set_xlabel("$n$")
ax.set_ylabel("GPU time (s)")
ax.legend(ncol=2, fontsize=8)
ax.grid(True, which="both", ls="--", alpha=0.3)
ax.set_title("GPU solving time across problem classes")
fig.tight_layout()
fig.savefig(str(out_dir / "fig_gpu_scaling.pdf"), bbox_inches="tight")
plt.close(fig)


print("Figures saved to", out_dir)
for f in sorted(os.listdir(out_dir)):
    print("  ", f)
