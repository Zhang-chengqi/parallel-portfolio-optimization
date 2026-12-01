# 报告

[report.pdf](report.pdf) 为中文结题报告；[report.tex](report.tex) 为
UTF-8 with BOM 源码，目录、公式、表格和引用图均随项目提供。

## 核对与重画

在项目根目录运行：

```bash
python scripts/formal_report_values.py \
  --comparison results/formal/8923fc5/main_8923fc5/portfolio/full5_comparison.csv --check
python scripts/plot_report_figures.py
python scripts/plot_paper_benchmarks.py
python scripts/plot_seven_benchmarks.py
python -m pytest tests/test_release_results.py tests/test_seven_benchmark_results.py -q
```

绘图读取历史运行摘要和逐次测量记录，输出 PDF/SVG 到 `report/figures/`，
并生成七类基准、资源、五资产求解质量和百万变量持仓核验表。因子组合持仓、
五资产配置图和完整调用阶段图均由保存的数据生成。
重画时将预览输出到 `temp_file/figure_previews/`，用于渲染检查。
测试由五资产完整解向量重算持仓目标、原始预算和展开 QP 的误差，
另以多期、非统一系数实例检查这些指标与最小正负部分解的一致性。
七类基准的 2100 条调用记录、生成器校验和重跑命令见
[完整基准说明](../results/seven_benchmarks/README.md)；投资组合应用及历史批次见
[应用实验说明](../results/paper_benchmarks/README.md)。
绘图使用 Arial、SimSun，缺少时由 matplotlib 后备字体处理；中文重画应先
准备中文字体，随附 PDF/SVG 可以直接使用。

## 编译

需要支持中文的 XeLaTeX/CTeX 和正文使用的 LaTeX 包。从 `report/` 目录执行：

```bash
xelatex -interaction=nonstopmode -halt-on-error report.tex
xelatex -interaction=nonstopmode -halt-on-error report.tex
```

字体随 CTeX 的平台配置选择。修改源码前后保持 UTF-8 BOM；改数字时先与
原始结果核对。历史批次数字由 `formal_values.tex` 提供，持仓及新补测表由
`portfolio_rows.tex` 提供，七类基准结果由 `seven_results.tex` 提供。
