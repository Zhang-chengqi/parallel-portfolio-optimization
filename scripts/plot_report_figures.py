# -*- coding: utf-8 -*-
"""Generate the result figures used by report.tex.

Figure contract:
  Core conclusion: exact constraint generation and decomposition synchronization
  restore feasibility, while structural launch reductions do not by themselves
  establish a stable wall-clock speedup.
  Archetype: quantitative grid.
  Backend: Python/matplotlib only.
  Evidence: all rows come from the six strict-verified runs under
  results/formal/8923fc5; no run is sampled or excluded.

Inputs are read from the archived formal run directory relative to the
repository root. PDF/SVG are final vector outputs. PNG previews are written to
the ignored temp_file directory solely for visual QA.
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parents[1]
FORMAL_STAMP = os.environ.get("DYAN_FORMAL_STAMP", "8923fc5")
RUN_ROOT = ROOT / "results" / "formal" / FORMAL_STAMP
FIG_DIR = ROOT / "report" / "figures"
PREVIEW_DIR = ROOT / "temp_file" / "figure_previews"
RUN_IDS = {
    "main": f"main_{FORMAL_STAMP}",
    "persistent": f"persistent_{FORMAL_STAMP}",
    "binding": f"binding_{FORMAL_STAMP}",
    "graph": f"graph_{FORMAL_STAMP}",
}

# 字体：中文正文用宋体，西文与数字用 Times New Roman，与报告正文一致。
plt.rcParams.update({
    "font.family": ["Arial", "SimSun", "DejaVu Sans"],
    "font.sans-serif": ["Arial", "SimSun", "DejaVu Sans"],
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
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "mathtext.fontset": "dejavuserif",
    "axes.unicode_minus": False,
})

COLOR_SEQ = "#4d4d4d"
COLOR_ALT = "#1f6fb4"
COLOR_BAD = "#a4493d"


def load(run: str, name: str) -> dict:
    path = RUN_ROOT / RUN_IDS[run] / "portfolio" / name
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)["runs"][0]


def save_figure(fig, stem: str) -> Path:
    """Save editable vectors and a raster preview for visual QA."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = FIG_DIR / f"{stem}.pdf"
    fig.savefig(pdf_path)
    fig.savefig(FIG_DIR / f"{stem}.svg")
    fig.savefig(
        PREVIEW_DIR / f"{stem}.png",
        dpi=300,
        facecolor="white",
    )
    return pdf_path


def thousands(value, _pos=None) -> str:
    return f"{int(value):,}"


def figure_launch_count() -> Path:
    """Total host-side submission/replay events across both generated rounds.

    CUDA Graph replaces many submissions by a replay call, while the same
    halfspace nodes still execute inside the graph. The bars therefore count
    host-side calls only; the report states the unchanged in-graph work.
    """
    seq = load(
        "persistent",
        "full5_constraint_generation_sequential.json",
    )
    per = load(
        "persistent",
        "full5_constraint_generation_persistent.json",
    )
    graph = load(
        "graph",
        "full5_constraint_generation_graph.json",
    )

    seq_launches = sum(
        row["profile"]["halfspace_kernel_launches"] for row in seq["rounds"]
    )
    per_launches = sum(
        row["profile"]["halfspace_kernel_launches"] for row in per["rounds"]
    )
    seq_sweeps = sum(row["profile"]["sweeps"] for row in seq["rounds"])
    replays = sum(row["profile"]["graph_replays"] for row in graph["rounds"])

    labels = [
        "逐行 launch\n（sequential）",
        "单个 persistent\nsweep",
        "CUDA Graph\nreplay",
    ]
    values = [seq_launches, per_launches, replays]
    colors = [COLOR_SEQ, COLOR_ALT, COLOR_ALT]
    hatches = ["", "//", "\\\\"]

    fig, axes = plt.subplots(1, 2, figsize=(6.2, 2.6))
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
        ax.set_ylabel("host 侧启动 / 重放调用次数")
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
            ax.set_ylim(20, 1_000_000)
            ax.set_title("对数坐标")
        else:
            ax.set_ylim(0, seq_launches * 1.22)
            ax.set_title("线性坐标")
        ax.text(
            -0.14,
            1.03,
            "(b)" if logscale else "(a)",
            transform=ax.transAxes,
            fontsize=9,
            fontweight="bold",
            ha="left",
            va="bottom",
        )
    fig.tight_layout()
    out = save_figure(fig, "fig_launch_count")
    plt.close(fig)
    print(
        "fig_launch_count: sweeps=%d seq=%d persistent=%d graph_replays=%d"
        % (seq_sweeps, seq_launches, per_launches, replays)
    )
    return out


PHASES = [
    ("equality_s", "等式约束"),
    ("box_s", "盒投影"),
    ("path_l1_s", "路径 L1"),
    ("pair_l1_s", "pair L1"),
    ("downside_s", "downside 行"),
    ("persistent_s", "halfspace sweep"),
    ("nonneg_s", "非负投影"),
    ("check_s", "可行性检查"),
]


def figure_phase_time() -> Path:
    """Aggregate per-phase solver time across both constraint-generation rounds."""
    seq_run = load(
        "persistent",
        "full5_constraint_generation_sequential.json",
    )
    per_run = load(
        "persistent",
        "full5_constraint_generation_persistent.json",
    )

    def aggregate(run: dict) -> tuple[dict[str, float], float]:
        totals = {key: 0.0 for key, _ in PHASES}
        sweep_stream = 0.0
        for row in run["rounds"]:
            profile = row["profile"]
            for key, _ in PHASES:
                totals[key] += float(profile.get(key, 0.0))
            sweep_stream += float(profile.get("sweep_stream_s", 0.0))
        return totals, sweep_stream

    seq, seq_stream = aggregate(seq_run)
    per, per_stream = aggregate(per_run)

    names = [label for _, label in PHASES]
    # Read every bucket from its own profile.  Missing timers default to 0.0,
    # so the sequential path leaves ``persistent_s`` at zero and the persistent
    # path leaves the per-row phase timers at zero.
    seq_values = [float(seq.get(key, 0.0)) for key, _ in PHASES]
    per_values = [float(per.get(key, 0.0)) for key, _ in PHASES]

    seq_total = sum(seq_values)
    per_total = sum(per_values)

    # Keep adjacent value labels vertically separated in the compact report figure.
    fig, ax = plt.subplots(figsize=(6.2, 3.1))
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
                "逐行 launch（sequential），合计 %.2f s" % seq_total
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
                "persistent sweep，合计 %.2f s" % per_total
                if pos == 0 or not any(v > 0 for v in per_values[:pos])
                else None
            ),
        )
    ax.set_yticks(y)
    ax.set_yticklabels(names)
    ax.invert_yaxis()
    ax.set_xlabel("时间（s）")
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
    out = save_figure(fig, "fig_phase_time")
    plt.close(fig)
    print(
        "fig_phase_time: seq buckets=%.3f persistent buckets=%.3f "
        "(sweep stream: %.3f / %.3f)"
        % (
            sum(seq_values),
            sum(per_values),
            seq_stream,
            per_stream,
        )
    )
    return out


def figure_binding_rounds() -> Path:
    """Constraint-generation progress on the two cut-required instances.

    Each group is one instance.  The stacked bar is the exported projection set
    of a round, split into the base rows that are always exported and the
    cumulative downside rows admitted by the generator; the annotation gives
    the number of violated rows the full row check found after that round.
    """
    cases = []
    for name, label in (
        ("binding_n20_N1.json", "$n=20,\\ N=1$"),
        ("binding_n20_N3.json", "$n=20,\\ N=3$"),
    ):
        path = (
            RUN_ROOT
            / RUN_IDS["binding"]
            / "portfolio"
            / "binding"
            / name
        )
        with open(path, encoding="utf-8") as handle:
            run = json.load(handle)["runs"][0]
        rounds = []
        for row in run["rounds"]:
            rounds.append({
                "nh_used": int(row["nh_used"]),
                "included": int(row["included_downside"]),
                "violated": int(row["violated_1e-5"]),
            })
        cases.append({"label": label, "rounds": rounds})

    fig, ax = plt.subplots(figsize=(6.2, 2.4))
    width = 0.34
    positions = []
    tick_labels = []
    for case_index, case in enumerate(cases):
        for round_index, row in enumerate(case["rounds"]):
            pos = case_index * 2.6 + round_index
            base = row["nh_used"] - row["included"]
            ax.bar(
                pos,
                base,
                width=width,
                color=COLOR_SEQ,
                edgecolor="black",
                linewidth=0.5,
                label="基础行" if (case_index == 0 and round_index == 0) else None,
            )
            if row["included"] > 0:
                ax.bar(
                    pos,
                    row["included"],
                    width=width,
                    bottom=base,
                    color=COLOR_ALT,
                    hatch="//",
                    edgecolor="black",
                    linewidth=0.5,
                    label=(
                        "新增 downside 行"
                        if (case_index == 0 and round_index == 1)
                        else None
                    ),
                )
            ax.annotate(
                "违反 %d 行" % row["violated"],
                xy=(pos, row["nh_used"]),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )
            positions.append(pos)
            tick_labels.append("第 %d 轮" % round_index)
        ax.annotate(
            case["label"],
            xy=(case_index * 2.6 + 0.5, -0.22),
            xycoords=("data", "axes fraction"),
            ha="center",
            va="top",
            fontsize=8.5,
        )

    ax.set_xticks(positions)
    ax.set_xticklabels(tick_labels)
    ax.set_ylabel("导出的 halfspaces")
    ax.set_ylim(0, max(c["rounds"][-1]["nh_used"] for c in cases) * 1.25)
    ax.grid(axis="y", linewidth=0.35, alpha=0.5)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.legend(frameon=False, loc="upper left", ncol=2)
    fig.tight_layout()
    out = save_figure(fig, "fig_binding_rounds")
    plt.close(fig)
    print(
        "fig_binding_rounds: "
        + "; ".join(
            "%s rounds=%s violations=%s"
            % (
                case["label"].replace("\\", ""),
                [row["nh_used"] for row in case["rounds"]],
                [row["violated"] for row in case["rounds"]],
            )
            for case in cases
        )
    )
    return out


def figure_main_comparison() -> Path:
    """Compare solve time and feasibility for MOSEK and both cuOSQP paths."""
    path = (
        RUN_ROOT
        / RUN_IDS["main"]
        / "portfolio"
        / "full5_comparison.csv"
    )
    with path.open(encoding="utf-8", newline="") as handle:
        rows = {row["method"]: row for row in csv.DictReader(handle)}

    method_order = ("mosek", "original_cuosqp", "structured_cuosqp")
    labels = [
        "MOSEK\n10 次",
        "原始 cuOSQP\n1 次，无效",
        "改进 cuOSQP\n10 次",
    ]
    colors = [COLOR_SEQ, COLOR_BAD, COLOR_ALT]
    hatches = ["", "xx", "//"]
    selected = [rows[method] for method in method_order]
    times = [float(row["wall_s"]) for row in selected]
    violations = [float(row["max_violation"]) for row in selected]

    fig, axes = plt.subplots(1, 2, figsize=(6.2, 2.8))
    for ax, values, ylabel, panel in (
        (axes[0], times, "报告时间（s，对数；口径见正文）", "(a)"),
        (axes[1], violations, "最大约束违反量（对数）", "(b)"),
    ):
        bars = ax.bar(
            labels,
            values,
            color=colors,
            hatch=hatches,
            edgecolor="black",
            linewidth=0.6,
            width=0.58,
        )
        ax.set_yscale("log")
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", linewidth=0.35, alpha=0.5)
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        for bar, value in zip(bars, values):
            ax.annotate(
                f"{value:.2e}",
                xy=(bar.get_x() + bar.get_width() / 2, value),
                xytext=(0, 2),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )
        ax.text(
            -0.14,
            1.03,
            panel,
            transform=ax.transAxes,
            fontsize=9,
            fontweight="bold",
            ha="left",
            va="bottom",
        )

    axes[0].set_ylim(1.0, 300.0)
    axes[1].axhline(
        1e-5,
        color="#555555",
        linewidth=0.7,
        linestyle="--",
        label="验收门限 1e-5",
    )
    axes[1].set_ylim(1e-15, 1e6)
    axes[1].legend(frameon=False, loc="upper right")
    for label in axes[0].get_xticklabels() + axes[1].get_xticklabels():
        label.set_rotation(0)
        label.set_fontsize(7.5)
    fig.tight_layout()
    out = save_figure(fig, "fig_main_comparison")
    plt.close(fig)
    print(
        "fig_main_comparison: "
        + "; ".join(
            f"{method} time={wall:.3f}s violation={viol:.3e}"
            for method, wall, viol in zip(method_order, times, violations)
        )
    )
    return out


def main() -> None:
    figure_launch_count()
    figure_phase_time()
    figure_binding_rounds()
    figure_main_comparison()


if __name__ == "__main__":
    main()
