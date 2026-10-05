# report — 论文正文与图表

本目录包含研究报告的 LaTeX 正文、绘图脚本和正文引用的图。

| 文件 | 说明 |
|---|---|
| `report_v2.tex` | 当前正式中文报告（UTF-8 with BOM，请保持该编码） |
| `report_v2.pdf` | 由 `report_v2.tex` 编译得到 |
| `figures/fig_launch_count.pdf` | 图 1：host 侧启动 / 重放调用次数对照 |
| `figures/fig_phase_time.pdf` | 图 2：阶段时间分解 |
| `figures/fig_binding_rounds.pdf` | 图 3：约束生成轮次 |
| `scripts/` | 早期实验绘图脚本，读取运行目录下的 CSV |
| `draft_v2.md` | 简版说明草稿 |
| `result_audit.md` | 历史结果效力审计（旧版本，仅作记录） |

## 编译

```bash
cd report
xelatex -interaction=nonstopmode -halt-on-error report_v2.tex
xelatex -interaction=nonstopmode -halt-on-error report_v2.tex   # 第二遍解决交叉引用
```

要求 TeX Live（含 `ctex`）与系统中的宋体、Times New Roman 字体。正文引用的
三幅图由 `scripts/plot_report_figures.py` 生成。

## 生成正文的图

```bash
python scripts/plot_report_figures.py
```

该脚本读取 `results/ppo_formal_20261005_v9/` 下归档的运行结果，不需要 GPU，
也不需要重新求解。图内标签使用中文（宋体 + Times New Roman），方法名保留
英文。

图 PDF 与正文 PDF 目前不纳入 Git：克隆仓库后需要先运行上面的脚本生成图，
再执行 `xelatex` 编译正文。归档运行结果目录同样不在仓库内，需要从正式
run root 复制到 `results/ppo_formal_20261005_v9/`。

## 论文数字的来源

正文表格与图的所有数值都来自同一次归档运行，其代码版本、提交号、指纹、
复现命令与逐字段核对方式记录在仓库根目录的 `REPRODUCIBILITY.md`。正文不
出现运行目录名或版本标签；需要复核时以该文件为准。
