# 投资组合优化问题的并行高效求解研究

本项目复现 cuOSQP 的 GPU 线性代数和 PCG 求解器，在文献的七类标准问题上
与 CPU OSQP 对照，并将求解器用于含五类约束的投资组合模型。
完整基准的逐实例记录与原图读数见[七类基准数据](results/seven_benchmarks/)，
投资组合应用和内存测量见[应用实验数据](results/paper_benchmarks/)。

方法结合 **slack 分解同步、完整行诊断驱动的约束生成，以及 persistent /
CUDA Graph 执行**，保留原模型的约束和参考解精度。

## 结果

七类基准各测试十五个规模，每个规模生成十个独立实例，共 1050 个 QP。
CPU 使用双精度、GPU 使用单精度；最大规模 Control 和 Equality 组的
CPU/GPU 平均内部用时比分别为 40.41 和 152.33。
项目另在一个 20,800
项资产的因子组合上对齐双精度和 `1e-6` 容差，两次独立运行的 CPU QDLDL / GPU PCG
用时比分别为 6.43 和 5.70，目标值相对 MOSEK 的偏差均低于 2e-6。
在另一个 4000 项资产的因子组合上，两种方法均完成求解，单项持仓与 MOSEK 解最多相差
0.00228 个百分点。[逐次求解与持仓记录](results/paper_benchmarks/README.md)

在 `n=1000, N=1`、1,002,000 个变量的主实例上：

| 指标 | 原始 cuOSQP | 结构化方法 |
|---|---:|---:|
| 有效运行 / 总运行 | 0/1 | 10/10 |
| 展开 QP 的最大违反量 | 3.122 × 10³ | 2.287 × 10⁻¹⁴ |
| 无正则辅助变量目标相对 MOSEK 的偏差 | 4.915 × 10³ | 2.820 × 10⁻⁶ |

同一主实例另以“矩阵就绪到返回完整解向量”为统一计时范围，各预热一次并测量三次。
MOSEK 完整调用为 54.19 ± 12.30 秒，结构化 GPU 为 19.57 ± 1.00 秒（均值 ± 样本标准差）。
直接从持仓重算的目标相差 1.85e-8，结构化方法的原始预算最大违反量为 2.29e-14。
[完整调用与持仓核验](results/paper_benchmarks/full5_timing.csv)

在保持相同更新顺序的消融中，persistent 将 halfspace launch 从
**242,400 降至 600**，即原来的 **1/404**。CUDA Graph 将对应的
launch/replay 提交调用降至 **60**，即原来的 **1/4040**；图内仍执行
242,400 次 halfspace 节点调用。在 `n=20, N=1/3` 的 binding 实例中，
分别加入 8/20 和 24/60 条 downside 行后，完整扫描的违反行数归零。

这些倍数描述调用数量。MOSEK、原始与改进方法的时间、重复次数、计时范围
及未来工作见 [结果说明](docs/results.md) 和 [完整报告](report/report.pdf)。

![执行调用数量对比](report/figures/fig_launch_count.svg)

## 开始使用

已验证的求解环境为 Linux、Python 3.10、CUDA 12.2、RTX 4090。
Python 模型和结果检查可在无 GPU 环境运行；GPU 求解需要 CUDA 工具链。
MOSEK 参考解需要有效许可证。
构建前按复现指南配置编译工具、Python 依赖和运行目录。

```bash
python -m pip install -e ".[data,mosek]"
python scripts/build.py --skip-um --jobs 2
```

在项目根目录设置独立的运行目录，再执行小规模验证：

```bash
export DYAN_RUN_ROOT="$(pwd)/../portfolio-runs"
python scripts/run_all.py --profile conformance --run-root "$DYAN_RUN_ROOT" \
  --run-id conformance --gpu 0 --skip-build
python scripts/verify_run.py "$DYAN_RUN_ROOT/conformance"
```

运行目录可改为任意空间充足的可写位置，`--gpu` 指定本机的 GPU 编号。
完整实验命令及依赖版本见 [复现指南](REPRODUCIBILITY.md)。

## 内容

| 位置 | 用途 |
|---|---|
| [cuosqp/](cuosqp/) | C/CUDA 求解器、CPU 参考后端及构建配置 |
| [portfolio/](portfolio/) | 五约束建模、结构化方法与实验入口 |
| [scripts/](scripts/) | 构建、实验编排、结果验证及报告绘图 |
| [report/](report/) | 结题报告、LaTeX 源码与引用图表 |
| [results/formal/8923fc5/](results/formal/8923fc5/) | 正式实验的 CSV 和公开 JSON 摘要 |
| [results/seven_benchmarks/](results/seven_benchmarks/) | 七类标准问题的完整基准、原图读数与来源校验 |
| [results/paper_benchmarks/](results/paper_benchmarks/) | 投资组合应用、精度、持仓和资源测量 |
| [tests/](tests/) | 模型、接口、精度及 CUDA 原语的核心回归 |

固定输入位于 `portfolio/data/`。数据来源和生成
方式见 [数据说明](portfolio/data/README.md)。[模型映射](docs/model_conformance.md)
解释各类约束，[架构说明](docs/architecture.md) 说明代码与方法的对应关系。

## 检查与报告

```bash
python -m pip install -e ".[dev,data]"
python -m pytest -q
python scripts/formal_report_values.py \
  --comparison results/formal/8923fc5/main_8923fc5/portfolio/full5_comparison.csv --check
```

报告 PDF 和图已随项目提供；重新生成的命令见 [report/README.md](report/README.md)。
五约束主实例的既有数值对应历史实验提交 `8923fc5`。论文基准与内存实测使用本次随附的实验入口，版本范围见
[复现指南](REPRODUCIBILITY.md)。

独立构建、核心回归和报告重建的验收范围见 [交付验证](docs/RELEASE.md)。

## 许可与引用

项目自有代码采用 [Apache-2.0](LICENSE)。OSQP、QDLDL 和 AMD 等第三方
组件保留各自许可与署名，见 [NOTICE](NOTICE)。金融数据另见数据来源说明。
引用本项目可使用 [CITATION.cff](CITATION.cff)；问题与复现反馈可提交至
[项目 Issues](https://github.com/Zhang-chengqi/parallel-portfolio-optimization/issues)。
