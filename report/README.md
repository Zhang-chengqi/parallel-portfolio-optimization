# report — 论文正文与图表

本目录包含研究报告的 LaTeX 正文、绘图脚本和正文引用的图。

| 文件 | 说明 |
|---|---|
| `report.tex` | 当前正式中文报告，含学校封面、页眉与目录（UTF-8 with BOM，请保持该编码） |
| `formal_values.tex` | 从正式 `full5_comparison.csv` 生成的正文数值宏，纳入 Git |
| `report.pdf` | 本地编译产物，不纳入 Git |
| `figures/fig_main_comparison.pdf` | 主实例三方法对比，本地生成，不纳入 Git |
| `figures/fig_launch_count.pdf` | host 侧启动/replay 次数，本地生成，不纳入 Git |
| `figures/fig_phase_time.pdf` | 阶段时间分解，本地生成，不纳入 Git |
| `figures/fig_binding_rounds.pdf` | binding 逐轮进展，本地生成，不纳入 Git |
| `school.png` | 封面校徽 |
| `archive/report_legacy.tex` | 旧版正文，仅作本地历史记录，不纳入 Git |
| `scripts/` | 早期实验绘图脚本，读取运行目录下的 CSV |
| `draft_v2.md` | 早期方法摘要草稿，仅作本地历史记录，不纳入 Git |
| `result_audit.md` | 当前结果效力审计与历史批次边界，纳入 Git |

## 编译

```bash
cd report
xelatex -interaction=nonstopmode -halt-on-error report.tex
xelatex -interaction=nonstopmode -halt-on-error report.tex   # 第二遍解决交叉引用
xelatex -interaction=nonstopmode -halt-on-error report.tex   # 第三遍确保目录页码稳定
```

要求 TeX Live（含 `ctex`、`titlesec`、`fancyhdr`、`bookmark`）与系统中的
宋体、Times New Roman 字体。正文引用的三幅图由
仓库根目录的 `scripts/plot_report_figures.py` 生成。

## 生成正文的图

```bash
cd ..
python scripts/plot_report_figures.py
```

该脚本默认读取 `results/formal/c52b4c8/` 下六个已验证 run，不需要 GPU，也不
需要重新求解。图内标签使用中文字体和 Arial，方法名保留英文；PDF/SVG 是
正式矢量产物，PNG 只写到忽略目录做视觉检查。

图 PDF 与正文 PDF 不纳入 Git：克隆仓库后需要先把集群正式运行结果复制到
`results/formal/c52b4c8/`，再运行上面的脚本生成图，最后执行 `xelatex`
编译正文。归档运行结果目录同样不在仓库内。

## 论文数字的来源

正文表格与图的所有数值都来自同一正式结果归档，其代码版本、提交号、指纹、
复现命令与逐字段核对方式记录在仓库根目录的 `REPRODUCIBILITY.md`。正文不
出现运行目录名或版本标签；需要复核时以该文件为准。

主实验时间、区间、目标值、violation 和跨方法比值由
`formal_values.tex` 统一提供。正式结果更新后运行：

```bash
python scripts/formal_report_values.py \
  --comparison results/formal/<commit-prefix>/main_<commit-prefix>/portfolio/full5_comparison.csv
python scripts/formal_report_values.py \
  --comparison results/formal/<commit-prefix>/main_<commit-prefix>/portfolio/full5_comparison.csv \
  --check
```
