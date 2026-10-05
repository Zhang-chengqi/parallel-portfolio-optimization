# -*- coding: utf-8 -*-
"""Generate the three result figures used by report_v2.tex.

Inputs are read from the archived formal run directory (relative to the
repository root) so the figures can be rebuilt from the same evidence the
report quotes:

  results/ppo_formal_20261005_v8/persistent_20261005_v8/...
  results/ppo_formal_20261005_v8/graph_20261005_v8/...

Outputs:
  report/figures/fig_launch_count.pdf
  report/figures/fig_phase_time.pdf
  report/figures/fig_binding_rounds.pdf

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
RUN_ROOT = ROOT / "results" / "ppo_formal_20261005_v8"
FIG_DIR = ROOT / "report" / "figures"

# 字体：中文正文用宋体，西文与数字用 Times New Roman，与报告正文一致。
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["SimSun", "Times New Roman", "DejaVu Serif"],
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
    "axes.unicode_minus": False,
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
    """Host-side start/replay calls per experiment, linear and log scale.

    The first two bars count halfspace kernel launches.  The third bar counts
    CUDA Graph replays, and each replay still contains the same halfspace
    nodes, so the third bar is *not* a halfspace kernel count.  The axis label
    below therefore says "host-side start/replay calls" rather than
    "halfspace kernel launches".
    """
    seq = load(
        "persistent_20261005_v8",
        "full5_constraint_generation_sequential.json",
    )
    per = load(
        "persistent_20261005_v8",
        "full5_constraint_generation_persistent.json",
    )
    graph = load(
        "graph_20261005_v8",
        "full5_constraint_generation_graph.json",
    )

    seq_launches = seq["rounds"][0]["profile"]["halfspace_kernel_launches"]
    per_launches = per["rounds"][0]["profile"]["halfspace_kernel_launches"]
    seq_sweeps = seq["rounds"][0]["profile"]["sweeps"]
    replays = graph["rounds"][0]["profile"]["graph_replays"]

    labels = [
        "逐行 launch\n（sequential）",
        "单个 persistent\nsweep",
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
            ax.set_ylim(500, 200000)
            ax.set_title("对数坐标")
        else:
            ax.set_ylim(0, seq_launches * 1.22)
            ax.set_title("线性坐标")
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
    ("equality_s", "等式约束"),
    ("box_s", "盒投影"),
    ("path_l1_s", "路径 $L^1$"),
    ("pair_l1_s", "pair $L^1$"),
    ("downside_s", "downside 行"),
    ("persistent_s", "halfspace sweep"),
    ("nonneg_s", "非负投影"),
    ("check_s", "可行性检查"),
]


def figure_phase_time() -> Path:
    """Per-phase solver time for the two halfspace execution paths.

    The persistent backend replaces the per-row phase timers with a single
    ``persistent_s`` timer covering the whole halfspace sweep.  The two paths
    therefore attribute the same work to different buckets, and each bucket is
    plotted under its own label: the sequential path fills ``downside_s`` etc.,
    the persistent path fills ``persistent_s``, and neither one is relabelled
    as the other.  The point of the figure is that the column total is
    unchanged while the attribution moves.
    """
    seq = load(
        "persistent_20261005_v8",
        "full5_constraint_generation_sequential.json",
    )["rounds"][0]["profile"]
    per = load(
        "persistent_20261005_v8",
        "full5_constraint_generation_persistent.json",
    )["rounds"][0]["profile"]

    names = [label for _, label in PHASES]
    # Read every bucket from its own profile.  Missing timers default to 0.0,
    # so the sequential path leaves ``persistent_s`` at zero and the persistent
    # path leaves the per-row phase timers at zero.
    seq_values = [float(seq.get(key, 0.0)) for key, _ in PHASES]
    per_values = [float(per.get(key, 0.0)) for key, _ in PHASES]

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
            / "binding_20261005_v8"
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
    out = FIG_DIR / "fig_binding_rounds.pdf"
    fig.savefig(out)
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


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    figure_launch_count()
    figure_phase_time()
    figure_binding_rounds()


if __name__ == "__main__":
    main()
