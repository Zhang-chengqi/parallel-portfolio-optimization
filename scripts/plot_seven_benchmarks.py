"""Plot the seven measured benchmark families and generate report tables.

Figure claim: show CPU/GPU computation time as sparse QP size grows, alongside
the corresponding published curves. Every measured point uses ten fixed seeds.
"""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "temp_file" / "matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(ROOT))
from portfolio.benchmarks.benchmark_problems import FAMILIES
from portfolio.benchmarks.seven_bench import SIZES

STYLE = {"font.family": ["Arial", "SimSun"], "font.size": 9,
         "axes.spines.top": False, "axes.spines.right": False,
         "axes.unicode_minus": False, "svg.fonttype": "none", "pdf.fonttype": 42}


def save_figure(fig, base):
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(base.with_suffix(".svg"), bbox_inches="tight")
    previews = ROOT / "temp_file" / "figure_previews"
    previews.mkdir(parents=True, exist_ok=True)
    fig.savefig(previews / (base.name+".png"), dpi=300, bbox_inches="tight")


def summarize(data):
    expected = {(family, size, seed, method) for family in FAMILIES for size in SIZES[family]
                for seed in range(1, 11) for method in ("QDLDL", "GPU")}
    keys = list(zip(data.family, data["size"], data.seed, data.method))
    if len(set(keys)) != len(keys) or set(keys) != expected:
        raise ValueError(f"Expected 2100 unique records, got {len(keys)}; "
                         f"missing={len(expected-set(keys))}, extra={len(set(keys)-expected)}")
    if not data.record_complete.eq(1).all():
        raise ValueError("Incomplete record in source CSV")
    records = []
    for family in FAMILIES:
        for size in SIZES[family]:
            group = data[(data.family == family) & (data["size"] == size)]
            cpu = group[group.method == "QDLDL"].set_index("seed").sort_index()
            gpu = group[group.method == "GPU"].set_index("seed").sort_index()
            if not cpu.index.equals(gpu.index):
                raise ValueError(f"Unpaired instances: {family} {size}")
            hashes = cpu.problem_sha256.notna() & gpu.problem_sha256.notna()
            if not cpu.loc[hashes, "problem_sha256"].equals(gpu.loc[hashes, "problem_sha256"]):
                raise ValueError(f"Input fingerprints differ: {family} {size}")
            record = dict(family=family, size=size, nnz=cpu.nnz.mean(), total=10)
            for label, runs in (("cpu", cpu), ("gpu", gpu)):
                record[label+"_solved"] = int(runs.status.eq("solved").sum())
                times = runs.solver_total_s
                record[label+"_s"] = times.mean() if np.isfinite(times).all() else np.nan
                record[label+"_sd_s"] = times.std(ddof=1) if np.isfinite(times).all() else np.nan
                record[label+"_iter"] = runs["iter"].mean()
            record["complete_pairs"] = int((cpu.status.eq("solved") & gpu.status.eq("solved")).sum())
            record["speedup"] = (record["cpu_s"]/record["gpu_s"]
                                 if record["complete_pairs"] == 10 else np.nan)
            records.append(record)
    return pd.DataFrame(records)


def benchmark_figure(summary, reference, families, target, name):
    with plt.rc_context(STYLE):
        if len(families) == 4:
            fig, axes = plt.subplots(2, 2, figsize=(7., 5.2))
        else:
            fig, axes = plt.subplots(1, 3, figsize=(7., 2.8))
        for index, (family, ax) in enumerate(zip(families, np.asarray(axes).flat)):
            measured = summary[summary.family == family]
            paper = reference[reference.family == family]
            for key, refkey, color, marker in (
                    ("cpu", "qdldl_s_approx", "#235a83", "o"),
                    ("gpu", "gpu_s_approx", "#b34c28", "s")):
                ax.loglog(paper.nnz_approx, paper[refkey], "--", color=color, linewidth=1)
                valid = measured[key+"_solved"].eq(10)
                ax.loglog(measured.nnz, measured[key+"_s"].where(valid), marker+"-",
                          color=color, linewidth=1.4, markersize=3)
                stopped = (~valid) & np.isfinite(measured[key+"_s"])
                ax.loglog(measured.loc[stopped, "nnz"], measured.loc[stopped, key+"_s"],
                          marker, color=color, markerfacecolor="white", markersize=4)
            ax.set_title(f"{chr(97+index)}  {family}", loc="left", fontsize=10)
            ax.set_xlabel(r"Nonzeros $N_{\rm nz}$")
            ax.set_ylabel("Time (s)")
            ax.grid(which="major", linewidth=.4, color="#dedede")
            ax.tick_params(labelsize=8)
        from matplotlib.lines import Line2D
        handles = [Line2D([], [], color=color, marker=marker, linewidth=1.4, markersize=3,
                          label=label+" (project)") for color, marker, label in
                   (("#235a83", "o", "CPU QDLDL"), ("#b34c28", "s", "GPU PCG"))]
        handles += [Line2D([], [], color="#555555", linestyle="--", linewidth=1,
                           label="Published curves")]
        fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=8)
        fig.tight_layout(rect=(0, 0, 1, .92 if len(families) == 4 else .86))
        save_figure(fig, target / name)
        plt.close(fig)


def holdings_figure(target):
    """Figure claim: MOSEK and GPU64 allocate similar weights to the top assets."""
    case = json.loads((ROOT/"results/paper_benchmarks/factor_holdings.json").read_text(encoding="utf-8"))
    rows = case["largest_holdings"]
    positions = np.arange(len(rows))
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(6.2, 2.7))
        ax.bar(positions-.17, [100*row["MOSEK"] for row in rows], .32,
               label="MOSEK", color="#a9a9a9", edgecolor="#333333", linewidth=.5)
        ax.bar(positions+.17, [100*row["GPU64"] for row in rows], .32,
               label="cuOSQP GPU64", color="#235a83", edgecolor="#333333", linewidth=.5)
        ax.set_xticks(positions, [str(row["asset"]) for row in rows])
        ax.set_xlabel("资产编号")
        ax.set_ylabel("资金占比（%）")
        ax.set_ylim(0, 7)
        ax.grid(axis="y", color="#dedede", linewidth=.4)
        ax.set_axisbelow(True)
        ax.legend(frameon=False, ncol=2, fontsize=9, loc="upper right")
        fig.tight_layout()
        save_figure(fig, target / "fig_factor_holdings")
        plt.close(fig)


def tex_number(value):
    if not np.isfinite(value):
        return "---"
    if value != 0 and (abs(value) < .001 or abs(value) >= 10000):
        mantissa, exponent = f"{value:.2e}".split("e")
        return rf"${mantissa}\times10^{{{int(exponent)}}}$"
    rounded = f"{value:.3g}"
    return f"{float(rounded):.0f}" if "e" in rounded else rounded


def write_report(summary, data, reference, target):
    cpu_count = int(data[(data.method == "QDLDL") & data.status.eq("solved")].shape[0])
    gpu_count = int(data[(data.method == "GPU") & data.status.eq("solved")].shape[0])
    paired = int(summary.complete_pairs.sum())
    all_solved = data.status.eq("solved").all()
    total = int(summary.total.sum())
    lead = (rf"七类共 {total} 个实例，两种后端在全部实例上的求解器状态"
            r"均记录为 \texttt{solved}。"
            if all_solved else
            rf"七类共 {total} 个实例，CPU 和 GPU 分别有 {cpu_count} 次和 {gpu_count} 次"
            rf"的求解器状态记录为 \texttt{{solved}}，其中 {paired} 个实例的两端均记录为该状态。")
    status_note = ("" if all_solved else
                   r"星号表示含未达到默认容差的运行，时间记录到实际停止；"
                   r"用时比只在十对的两端均记录为 \texttt{solved} 时给出，缺失内部计时以横线标记。")
    marker_note = ("" if all_solved else
                   r"实心点表示该方法十次均达到默认容差，空心点表示含其他停止状态的运行。")
    text = [
        lead + r"表~\ref{tab:seven-bench} 列出各类最大规模的统计结果。",
        r"\begin{table}[H]\centering\footnotesize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{@{}lrrrrrrr@{}}\toprule",
        r"类别 & 规模 & $N_{\rm nz}$ & 达标 CPU/GPU & CPU (s) & GPU (s) & 用时比 & 文献~\cite{cuosqp}\\\midrule",
    ]
    for family in FAMILIES:
        row = summary[summary.family == family].iloc[-1]
        cpu = tex_number(row.cpu_s) + (r"$^*$" if row.cpu_solved < 10 else "")
        gpu = tex_number(row.gpu_s) + (r"$^*$" if row.gpu_solved < 10 else "")
        paper = reference[reference.family == family].iloc[-1]
        values = [family, str(int(row["size"])), tex_number(row.nnz),
                  f"{int(row.cpu_solved)}/10, {int(row.gpu_solved)}/10",
                  cpu, gpu, tex_number(row.speedup),
                  tex_number(paper.qdldl_s_approx/paper.gpu_s_approx)]
        text.append(" & ".join(values) + r" \\")
    text += [
        r"\bottomrule\end{tabular}",
        r"\caption{各类最大规模，每组十个实例。规模参数按第 4.2 节定义。"
        r"时间为十次初始化加迭代的均值。"
        r"用时比均取 CPU QDLDL/GPU PCG。末列为文献相近非零元规模的近似读数，供趋势对照。"
        + status_note + r"}\label{tab:seven-bench}\end{table}",
    ]
    text += [
        r"\begin{figure}[H]\centering",
        r"\includegraphics[width=.98\linewidth]{fig_seven_benchmarks_a}",
        r"\caption{Control、Equality、Huber 和 Lasso 的计算时间。"
        r"实线与点为本项目十个实例的均值。虚线为文献~\cite{cuosqp} 图 2 的近似读数，用于对照规模趋势。"
        + marker_note + r"}"
        r"\label{fig:seven-a}\end{figure}",
        r"\begin{figure}[H]\centering",
        r"\includegraphics[width=.98\linewidth]{fig_seven_benchmarks_b}",
        r"\caption{Portfolio、Random 和 SVM 的计算时间。"
        r"虚线对应文献~\cite{cuosqp} 图 3，统计方式同图~\ref{fig:seven-a}。}"
        r"\label{fig:seven-b}\end{figure}",
        r"完整曲线从约 $10^4$ 扩展到 $10^8$ 个非零元，反映了固定启动开销和规模增长的共同影响。"
        r"小规模下，GPU 初始化与核函数调度占比较高；规模增加后，稀疏乘法中的并行工作量增加。"
        r"不同问题的优势幅度还取决于稀疏结构、矩阵分解成本和 ADMM 迭代次数。"
        r"本项目同时保存每个实例的 CPU/GPU 步数，以区分单步计算与迭代数量的贡献。",
    ]
    control = summary[summary.family.eq("Control")].iloc[-1]
    runs = data[data.family.eq("Control") & data["size"].eq(control["size"])]
    if runs.status.eq("solved").all():
        cpu = runs[runs.method.eq("QDLDL")]
        gpu = runs[runs.method.eq("GPU")]
        text.append(
            r"\par "
            f"以状态维数为 {int(control['size'])} 的 Control 组为例，"
            f"每个实例有 {int(runs.iloc[0].n)} 个变量和 {int(runs.iloc[0].m)} 行约束。"
            f"CPU/GPU 的平均 ADMM 步数分别为 {control.cpu_iter:.1f} 和 {control.gpu_iter:.1f}，"
            f"初始化均值分别为 {cpu.setup_s.mean():.2f} 秒和 {gpu.setup_s.mean():.2f} 秒，"
            f"迭代阶段均值分别为 {cpu.solve_s.mean():.2f} 秒和 {gpu.solve_s.mean():.2f} 秒。"
            f"初始化加迭代的平均用时比为 {control.speedup:.2f}。")
    equality = summary[summary.family.eq("Equality")].iloc[-1]
    runs = data[data.family.eq("Equality") & data["size"].eq(equality["size"])]
    if runs.status.eq("solved").all():
        cpu = runs[runs.method.eq("QDLDL")]
        gpu = runs[runs.method.eq("GPU")]
        text.append(
            r"\par "
            f"Equality 最大规模的 CPU/GPU 平均用时比为 {equality.speedup:.2f}。"
            f"CPU 初始化均值为 {cpu.setup_s.mean():.2f} 秒，随后以 "
            f"{equality.cpu_iter:.0f} 步 ADMM 迭代、{cpu.solve_s.mean():.2f} 秒完成求解；"
            f"GPU 初始化均值为 {gpu.setup_s.mean():.2f} 秒，"
            f"{equality.gpu_iter:.0f} 步迭代用时为 {gpu.solve_s.mean():.2f} 秒。"
            r"两端用时差主要来自 CPU 初始化阶段的直接矩阵分解。")
    (target/"seven_results.tex").write_text("\n".join(text)+"\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT/"results/seven_benchmarks")
    parser.add_argument("--report", type=Path, default=ROOT/"report")
    args = parser.parse_args()
    data = pd.read_csv(args.results/"instances.csv")
    summary = summarize(data)
    reference = pd.read_csv(args.results/"paper_reference.csv")
    # The size grid must reconstruct the published nonzero range for every family.
    for family in FAMILIES:
        measured = summary[summary.family == family].nnz.to_numpy()
        published = reference[reference.family == family].nnz_approx.to_numpy()
        if len(published) != 15 or not np.allclose(measured, published, rtol=.03):
            raise ValueError(f"Size grid differs from the published curves: {family}")
    args.report.mkdir(parents=True, exist_ok=True)
    target = args.report/"figures"
    target.mkdir(exist_ok=True)
    summary.to_csv(args.results/"summary.csv", index=False)
    write_report(summary, data, reference, args.report)
    benchmark_figure(summary, reference, FAMILIES[:4], target, "fig_seven_benchmarks_a")
    benchmark_figure(summary, reference, FAMILIES[4:], target, "fig_seven_benchmarks_b")
    holdings_figure(target)
    print(f"Verified and plotted {len(data)} records across 105 scales")


if __name__ == "__main__":
    main()
