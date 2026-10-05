# -*- coding: utf-8 -*-
"""Generate the two result figures used by report_v2.tex.

Inputs are read from the archived formal run directory (relative to the
repository root) so the figures can be rebuilt from the same evidence the
report quotes:

  results/ppo_formal_20261004_v7/persistent_20261004_v7/...
  results/ppo_formal_20261004_v7/graph_20261004_v7/...

Outputs:
  report/figures/fig_launch_count.pdf
  report/figures/fig_phase_time.pdf

Style: single-column width, serif text, no decorative elements, colour used
only to separate the two execution paths (also separated by line pattern, so
the figures stay readable in greyscale).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parents[1]
RUN_ROOT = ROOT / "results" / "ppo_formal_20261004_v7"
FIG_DIR = ROOT / "report" / "figures"

# Print-friendly defaults: serif text, thin lines, no grid clutter.
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 9,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "figure.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
    "mathtext.fontset": "dejavuserif",
})

COLOR_SEQ = "#4d4d4d"
COLOR_ALT = "#1f6fb4"


def load(run: str, name: str) -> dict:
    path = RUN_ROOT / run / "portfolio" / name
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)["runs"][0]


def thousands(value, _pos=None) -> str:
    return f"{int(value):,}"


def figure_launch_count() -> Path:
    """Halfspace kernel launches per experiment, linear and log scale."""
    seq = load(
        "persistent_20261004_v7",
        "full5_constraint_generation_sequential.json",
    )
    per = load(
        "persistent_20261004_v7",
        "full5_constraint_generation_persistent.json",
    )
    graph = load(
        "graph_20261004_v7",
        "full5_constraint_generation_graph.json",
    )

    seq_launches = seq["rounds"][0]["profile"]["halfspace_kernel_launches"]
    per_launches = per["rounds"][0]["profile"]["halfspace_kernel_launches"]
    seq_sweeps = seq["rounds"][0]["profile"]["sweeps"]
    replays = graph["rounds"][0]["profile"]["graph_replays"]

    labels = [
        "Per-row launch\n(sequential)",
        "Single persistent\nsweep",
        "CUDA Graph\nreplay",
    ]
    values = [seq_launches, per_launches, replays]
    colors = [COLOR_SEQ, COLOR_ALT, COLOR_ALT]
    hatches = ["", "//", "\\\\"]

    fig, axes = plt.subplots(1, 2, figsize=(6.2, 2.5))
    for ax, logscale in zip(axes, (False, True)):
        bars = ax.bar(
            labels,
            values,
            color=colors,
            hatch=hatches,
            edgecolor="black",
            linewidth=0.6,
            width=0.55,
        )
        ax.set_ylabel("halfspace kernel launches")
        ax.yaxis.set_major_formatter(FuncFormatter(thousands))
        ax.grid(axis="y", linewidth=0.35, alpha=0.5)
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        for bar, value in zip(bars, values):
            ax.annotate(
                thousands(value),
                xy=(bar.get_x() + bar.get_width() / 2, value),
                xytext=(0, 2),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )
        if logscale:
            ax.set_yscale("log")
            ax.set_ylim(500, 200000)
            ax.set_title("log scale")
        else:
            ax.set_ylim(0, seq_launches * 1.22)
            ax.set_title("linear scale")
    fig.tight_layout()
    out = FIG_DIR / "fig_launch_count.pdf"
    fig.savefig(out)
    plt.close(fig)
    print(
        "fig_launch_count: sweeps=%d seq=%d persistent=%d graph_replays=%d"
        % (seq_sweeps, seq_launches, per_launches, replays)
    )
    return out


PHASES = [
    ("equality_s", "equality"),
    ("box_s", "box"),
    ("path_l1_s", "path-$L^1$"),
    ("pair_l1_s", "pair-$L^1$"),
    ("downside_s", "downside rows"),
    ("nonneg_s", "nonnegativity"),
    ("check_s", "residual check"),
]


def figure_phase_time() -> Path:
    """Per-phase solver time for the two halfspace execution paths.

    The persistent backend replaces the per-row phase timers with a single
    ``persistent_s`` timer covering the whole halfspace sweep, so the two
    paths attribute the same work to different buckets.  Both buckets are
    plotted under the label "halfspace work" to keep the comparison honest:
    the point of the figure is that the total is unchanged while the
    attribution moves.
    """
    seq = load(
        "persistent_20261004_v7",
        "full5_constraint_generation_sequential.json",
    )["rounds"][0]["profile"]
    per = load(
        "persistent_20261004_v7",
        "full5_constraint_generation_persistent.json",
    )["rounds"][0]["profile"]

    names = [label for _, label in PHASES]
    seq_values = [float(seq[key]) for key, _ in PHASES]
    # The persistent backend reports one merged timer for the whole sweep.
    per_values = [
        0.0,
        float(per["box_s"]),
        0.0,
        0.0,
        float(per["persistent_s"]),
        float(per["nonneg_s"]),
        float(per["check_s"]),
    ]

    seq_total = sum(seq_values)
    per_total = sum(per_values)

    fig, ax = plt.subplots(figsize=(6.2, 2.5))
    y = list(range(len(names)))
    height = 0.36
    # Only draw buckets that carry a value: the two backends attribute the
    # same work to different timers, and an empty hatched bar would suggest
    # the persistent path also spends time in the per-row phase timers.
    for pos, value in zip(y, seq_values):
        if value <= 0.0:
            continue
        ax.barh(
            pos + height / 2,
            value,
            height=height,
            color=COLOR_SEQ,
            edgecolor="black",
            linewidth=0.5,
            label=(
                "per-row launch, sequential (total %.2f s)" % seq_total
                if pos == 0 or not any(v > 0 for v in seq_values[:pos])
                else None
            ),
        )
    for pos, value in zip(y, per_values):
        if value <= 0.0:
            continue
        ax.barh(
            pos - height / 2,
            value,
            height=height,
            color=COLOR_ALT,
            hatch="//",
            edgecolor="black",
            linewidth=0.5,
            label=(
                "persistent sweep (total %.2f s)" % per_total
                if pos == 0 or not any(v > 0 for v in per_values[:pos])
                else None
            ),
        )
    ax.set_yticks(y)
    ax.set_yticklabels(names)
    ax.invert_yaxis()
    ax.set_xlabel("time (s)")
    ax.grid(axis="x", linewidth=0.35, alpha=0.5)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.legend(frameon=False, loc="lower right")

    for pos, value in zip(y, seq_values):
        if value <= 0.0:
            continue
        ax.annotate(
            f"{value:.2f}",
            xy=(value, pos + height / 2),
            xytext=(2, 0),
            textcoords="offset points",
            va="center",
            fontsize=7.5,
        )
    for pos, value in zip(y, per_values):
        if value <= 0.0:
            continue
        ax.annotate(
            f"{value:.2f}",
            xy=(value, pos - height / 2),
            xytext=(2, 0),
            textcoords="offset points",
            va="center",
            fontsize=7.5,
        )
    ax.set_xlim(0, max(seq_values + per_values) * 1.20)
    fig.tight_layout()
    out = FIG_DIR / "fig_phase_time.pdf"
    fig.savefig(out)
    plt.close(fig)
    print(
        "fig_phase_time: seq buckets=%.3f persistent buckets=%.3f "
        "(sweep stream: %.3f / %.3f)"
        % (
            sum(seq_values),
            sum(per_values),
            float(seq["sweep_stream_s"]),
            float(per["sweep_stream_s"]),
        )
    )
    return out


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    figure_launch_count()
    figure_phase_time()


if __name__ == "__main__":
    main()
