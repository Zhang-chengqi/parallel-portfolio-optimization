"""Build the benchmark figure and LaTeX tables from individual measurements."""
import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from portfolio.methods.portfolio_metrics import holdings_metrics
from portfolio.solvers.full5_problem import build_full5


FULL5_CUOSQP_LABEL = r"cuOSQP $(\rho,\sigma)=(1,1)$"


def summarize(data):
    records = []
    for (family, size), group in data.groupby(["family", "size"]):
        cpu = group[group.method == "QDLDL"].set_index("seed").sort_index()
        gpu = group[group.method == "GPU"].set_index("seed").sort_index()
        if not cpu.index.is_unique or not gpu.index.is_unique or not cpu.index.equals(gpu.index):
            raise ValueError(f"Unpaired seeds in {family} {size}")
        if not cpu[["n", "m", "nnz"]].equals(gpu[["n", "m", "nnz"]]):
            raise ValueError(f"Problem dimensions differ in {family} {size}")
        valid = (cpu.status == "solved") & (gpu.status == "solved")
        record = dict(family=family, size=size, nnz=cpu.nnz.mean(), total=len(cpu),
                      solved=int(valid.sum()))
        for name, runs in (("cpu", cpu), ("gpu", gpu)):
            record[name + "_s"] = runs.loc[valid, "solver_total_s"].mean()
            record[name + "_iter"] = runs.loc[valid, "iter"].mean()
        record["speedup"] = record["cpu_s"] / record["gpu_s"]
        records.append(record)
    return pd.DataFrame(records)


def figure(summary, ref, target):
    with plt.rc_context({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "svg.fonttype": "none", "pdf.fonttype": 42}):
        fig, axes = plt.subplots(2, 2, figsize=(8.0, 5.6), sharex=True)
        for (family, runs), (timing, ratio) in zip(summary.groupby("family"), axes):
            study = ref[ref.family == family]
            for col, refcol, label, color, marker in [
                    ("cpu_s", "qdldl_s_approx", "CPU QDLDL", "#204d6d", "o"),
                    ("gpu_s", "gpu_s_approx", "GPU PCG", "#a54725", "s")]:
                timing.loglog(study.nnz_approx, study[refcol], "--", color=color, linewidth=1,
                              label=label + ", paper")
                timing.loglog(runs.nnz, runs[col], marker=marker, color=color, linewidth=1.5,
                              markersize=4, label=label + ", project")
            ratio.semilogx(study.nnz_approx, study.qdldl_s_approx / study.gpu_s_approx,
                           "--", color="#656565", label="Paper")
            ratio.semilogx(runs.nnz, runs.speedup, "o-", color="#204d6d", markersize=4,
                           label="Project")
            ratio.axhline(1, linewidth=.8, color="#949494", linestyle=":")
            for ax in (timing, ratio):
                ax.grid(True, which="major", linewidth=.45, color="#dedede")
            timing.set_ylabel(f"{family}\nTime (s)")
            ratio.set_ylabel("CPU time / GPU time")
        axes[0, 0].legend(fontsize=7, frameon=False)
        axes[0, 1].legend(fontsize=8, frameon=False)
        for ax in axes[1]:
            ax.set_xlabel("Nonzeros in P and A")
        fig.tight_layout()
        for ext in ("pdf", "svg"):
            fig.savefig(target / ("fig_paper_benchmarks." + ext), bbox_inches="tight")
        plt.close(fig)


def tex_number(value):
    if pd.isna(value):
        return "---"
    if value == 0:
        return "0"
    if abs(value) < .001 or abs(value) >= 10000:
        return tex_scientific(value)
    return f"{value:.3g}"


def tables(summary, ref, application, target):
    lines = []
    for rec in summary.itertuples():
        paper = ref[ref.family == rec.family]
        ix = abs(np.log(paper.nnz_approx / rec.nnz)).idxmin()
        match = paper.loc[ix]
        if abs(match.nnz_approx / rec.nnz - 1) > .03:
            raise ValueError(f"No matching point in Fig. 3: {rec.family} {rec.size}")
        published = match.qdldl_s_approx / match.gpu_s_approx
        values = [rec.family, str(rec.size), f"{rec.solved}/{rec.total}", tex_number(rec.cpu_s),
                  tex_number(rec.gpu_s), f"{rec.cpu_iter:.0f}/{rec.gpu_iter:.0f}",
                  tex_number(rec.speedup), tex_number(published)]
        lines.append(" & ".join(values) + r" \\")
    (target / "benchmark_rows.tex").write_text(
        r"\newcommand{\BenchmarkRows}{%" + "\n" + "\n".join(lines) + "\n}\n", encoding="utf-8")
    lines = []
    for (family, size), group in application.groupby(["family", "size"], sort=False):
        opt = group.loc[(group.method == "MOSEK") & (group.status == "optimal"), "objective"].median()
        if not np.isfinite(opt):
            raise ValueError("MOSEK reference missing")
        for method, runs in group.groupby("method", sort=False):
            if len(runs) != 3 or runs.repeat.nunique() != 3:
                raise ValueError("Expected three measurements per method")
            name = {"GPU": "GPU32", "GPU64": "GPU64", "MOSEK": "MOSEK"}[method]
            expected = "optimal" if method == "MOSEK" else "solved"
            if not (runs.status == expected).all():
                name += r"$^{*}$"
            instance = f"因子，{100 * size} 项" if family == "Portfolio" else f"五类约束，{size} 项"
            objective_gap = tex_number(abs(runs.objective.median()-opt)/max(abs(opt), 1e-12))
            # For a failed five-constraint call, the table reports feasibility and resources.
            if family == "Full5" and not (runs.status == expected).all():
                objective_gap = "---"
            values = [instance, name, tex_number(runs.wall_s.median()), objective_gap,
                      tex_number(runs.violation.max()), f"{runs.host_pss_mib.max():.0f}",
                      f"{runs.device_mib.max():.0f}"]
            lines.append(" & ".join(values) + r" \\")
    (target / "application_rows.tex").write_text(
        r"\newcommand{\ApplicationRows}{%" + "\n" + "\n".join(lines) + "\n}\n", encoding="utf-8")


def portfolio_tables(results, target):
    case = json.loads((results / "five_asset.json").read_text(encoding="utf-8"))
    holdings = case["methods"]
    problem = build_full5(**case["inputs"])
    labels = {"MOSEK": "MOSEK", "GPU64": "cuOSQP（应用参数）",
              "GPU64_full5": FULL5_CUOSQP_LABEL, "structured": "结构化方法"}
    lines = [r"\newcommand{\HoldingQualityRows}{%"]
    for key, label in labels.items():
        record = holdings[key]
        quality = holdings_metrics(problem, record["primal"])
        status = "最优" if key == "MOSEK" else "迭代上限"
        values = [label, status, f"{quality['holdings_objective']:.9f}",
                  tex_scientific(quality["original_violation"]), tex_scientific(record["violation"])]
        lines.append(" & ".join(values) + r" \\")
    lines += ["}"]
    if (results / "full5_timing.csv").is_file():
        data = pd.read_csv(results / "full5_timing.csv")
        lines.append(r"\newcommand{\MainQualityRows}{%")
        methods = (("MOSEK", "MOSEK", "optimal", "返回最优"),
                   ("structured", "结构化 GPU", "converged", r"满足式~\eqref{eq:full5-stop}"))
        for method, label, expected, condition in methods:
            group = data[data.method == method]
            matched, total = (group.status == expected).sum(), len(group)
            status = f"{total} 次均{condition}" if matched == total else f"{matched}/{total} 次{condition}"
            values = [label, status,
                      f"{group.holdings_objective.median():.10f}", tex_scientific(group.original_violation.max())]
            lines.append(" & ".join(values) + r" \\")
        lines.append("}")
    (target / "portfolio_rows.tex").write_text("\n".join(lines + [""]), encoding="utf-8")


def tex_scientific(value):
    if value == 0:
        return "0"
    mantissa, exponent = f"{value:.2e}".split("e")
    return "$" + rf"{mantissa}\times10^{{{int(exponent)}}}" + "$"


def holdings_figure(results, target):
    case = json.loads((results / "five_asset.json").read_text(encoding="utf-8"))
    methods = case["methods"]
    ref = np.asarray(methods["MOSEK"]["weights"])
    assets = np.arange(1, len(ref)+1)
    with plt.rc_context({"font.family": ["Arial", "SimSun"], "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "svg.fonttype": "none", "axes.unicode_minus": False}):
        fig, axes = plt.subplots(2, 1, figsize=(6.2, 4.6), sharex=True)
        axes[0].bar(assets, 100*ref, color="#426a8d", width=.5, label="MOSEK 参考持仓")
        axes[0].axhline(20, color="#666666", linestyle="--", linewidth=.9, label="等权参考组合")
        for index, value in zip(assets, ref):
            axes[0].text(index, 100*value+.7, f"{100*value:.0f}%", ha="center", fontsize=8)
        axes[0].set_ylim(0, 35)
        axes[0].set_ylabel("资金占比（%）")
        axes[0].legend(frameon=False, fontsize=8, loc="upper left")
        for key, label, color, marker in (
                ("GPU64", "cuOSQP 应用参数", "#94643e", "o"),
                ("GPU64_full5", FULL5_CUOSQP_LABEL, "#a14d51", "s"),
                ("structured", "结构化方法", "#426a8d", "^")):
            delta = 100*(np.asarray(methods[key]["weights"])-ref)
            axes[1].plot(assets, delta, marker=marker, color=color, label=label, linewidth=1, markersize=4)
        axes[1].axhline(0, color="#888888", linewidth=.7)
        axes[1].set_ylabel("相对 MOSEK 的差（百分点）")
        axes[1].set_xticks(assets, [f"资产 {i}" for i in assets])
        axes[1].legend(frameon=False, fontsize=8, ncol=3, loc="lower center",
                       bbox_to_anchor=(.5, -0.48))
        for ax, letter in zip(axes, ("(a)", "(b)")):
            ax.text(-.12, 1.03, letter, transform=ax.transAxes)
            ax.grid(axis="y", color="#dddddd", linewidth=.5)
            ax.set_axisbelow(True)
        fig.tight_layout()
        for ext in ("pdf", "svg"):
            fig.savefig(target / f"fig_portfolio_holdings.{ext}", bbox_inches="tight")
        plt.close(fig)


def timing_figure(results, target):
    runs = pd.read_csv(results / "full5_timing.csv")
    groups = [runs[runs.method == name] for name in ("MOSEK", "structured")]
    if any(len(group) != 3 for group in groups):
        raise ValueError("Expected three timed calls for each method")
    preparation = [groups[0].setup_s.mean(), groups[1].export_s.mean()]
    compute = [group.process_s.mean() for group in groups]
    total = [group.total_s.mean() for group in groups]
    spread = [group.total_s.std(ddof=1) for group in groups]
    returned = np.asarray(total)-np.asarray(preparation)-np.asarray(compute)
    with plt.rc_context({"font.family": ["Arial", "SimSun"], "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "svg.fonttype": "none", "axes.unicode_minus": False}):
        fig, ax = plt.subplots(figsize=(6.2, 2.6))
        ax.barh([0, 1], preparation, height=.45, color="#aaaaaa", edgecolor="black",
                linewidth=.4, label="Task 建模 / GPU 输入导出")
        ax.barh([0, 1], compute, left=preparation, height=.45, color="#426a8d",
                edgecolor="black", linewidth=.4, label="MOSEK 优化 / GPU 求解进程")
        ax.barh([0, 1], returned, left=np.asarray(preparation)+compute, height=.45,
                color="#eeeeee", edgecolor="black", linewidth=.4, label="解读取与其他接口开销")
        ax.errorbar(total, [0, 1], xerr=spread, fmt="none", ecolor="black", capsize=3, linewidth=.8)
        for y, mean, sd in zip([0, 1], total, spread):
            ax.text(mean+sd+.4, y, f"{mean:.2f} ± {sd:.2f} s", va="center", fontsize=8)
        ax.set_yticks([0, 1], ["MOSEK", "结构化 GPU"])
        ax.invert_yaxis()
        ax.set_xlim(0, max(np.asarray(total)+spread)*1.35)
        ax.set_xlabel("从矩阵就绪到返回解向量的用时（s）")
        ax.grid(axis="x", color="#dddddd", linewidth=.5)
        ax.set_axisbelow(True)
        ax.legend(frameon=False, fontsize=7.5, loc="upper left", bbox_to_anchor=(0, -.32))
        fig.tight_layout()
        for ext in ("pdf", "svg"):
            fig.savefig(target / f"fig_full5_timing.{ext}", bbox_inches="tight")
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results/paper_benchmarks")
    parser.add_argument("--report", type=Path, default=ROOT / "report")
    args = parser.parse_args()
    data = pd.read_csv(args.results / "instances.csv")
    ref = pd.read_csv(args.results / "figure3_reference.csv")
    app = pd.read_csv(args.results / "application.csv")
    summary = summarize(data)
    figure_dir = args.report / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    figure(summary, ref, figure_dir)
    tables(summary, ref, app, args.report)
    if (args.results / "five_asset.json").is_file() and (args.results / "accuracy_repeat.csv").is_file():
        portfolio_tables(args.results, args.report)
        holdings_figure(args.results, figure_dir)
    if (args.results / "full5_timing.csv").is_file():
        timing_figure(args.results, figure_dir)


if __name__ == "__main__":
    main()
