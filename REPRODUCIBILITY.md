# 复现指南

本目录包含独立源码、固定输入、公开结果摘要及绘图脚本。
源码构建、实验执行和结果绘图均使用目录内提供的输入。

## 环境

| 组件 | 正式实验版本 |
|---|---|
| 系统 | Ubuntu 20.04.6 LTS |
| Python | 3.10.21 |
| NumPy / SciPy | 1.26.4 / 1.15.3 |
| CUDA / 驱动 | 12.2.91 / 535.183.01 |
| CPU / 主存 | 双路 Xeon Gold 6326 / 251.5 GiB；QDLDL 单线程 |
| GPU | RTX 4090，24 GB；单 GPU 求解 |
| CMake | 3.29.0 |
| MOSEK | 11.2.4，有效许可证 |

首次使用在已有 Python 环境中运行 `python -m pip install -e ".[data,mosek,dev]"`。
PyTorch/ReLU-QP 辅助基线使用 `.[baselines]`。完整五约束 GPU 主线使用
上述依赖及 C/C++ 编译器、CUDA toolkit。

```bash
python scripts/build.py --skip-um --jobs 2
python -m pytest -q
```

构建入口自动识别 GPU 架构，生成 CPU、GPU single 和 GPU double 变体。
正式主线使用 double；完整第三方 C 源码和配置模板已随目录提供。

## 运行

在项目根目录设置独立的可写运行目录及临时目录：

```bash
export DYAN_RUN_ROOT="$(pwd)/../portfolio-runs"
export TMPDIR="$DYAN_RUN_ROOT/tmp"
export XDG_CACHE_HOME="$DYAN_RUN_ROOT/cache"
export MPLCONFIGDIR="$XDG_CACHE_HOME/matplotlib"
export CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
export PYTHONPYCACHEPREFIX="$XDG_CACHE_HOME/python"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$CUDA_CACHE_PATH" "$PYTHONPYCACHEPREFIX"
python scripts/cluster_preflight.py --project-root "$PWD" \
  --run-root "$DYAN_RUN_ROOT" --gpu 0
```

先执行小规模 conformance，再按需要运行主实验：

```bash
python scripts/run_all.py --profile conformance --run-root "$DYAN_RUN_ROOT" \
  --run-id conformance --gpu 0 --skip-build
python scripts/verify_run.py "$DYAN_RUN_ROOT/conformance"
python scripts/run_all.py --profile main --run-root "$DYAN_RUN_ROOT" \
  --run-id main --gpu 0 --skip-build --only plot_full5
python scripts/verify_run.py "$DYAN_RUN_ROOT/main"
```

`--only plot_full5` 自动展开参考解、原始基线、结构化方法、重复计时与汇总
依赖。更多 profile 可用 `python scripts/run_all.py --help` 查看。
命令行 `--run-root` 优先于 `DYAN_RUN_ROOT`；普通独立调用默认写入当前项目
的 `results/runs/`。正式实验通过 `--run-root` 指定源码目录之外的运行位置。

## 完整正式批次

以干净 Git 提交运行六类正式实验，记录新源码指纹及构建来源：

```bash
RUN_ROOT="$DYAN_RUN_ROOT" FORMAL=1 bash scripts/cluster_validate.sh "$PWD" 0
```

脚本包含小规模 conformance、主实例、persistent、Graph、多期和 binding
验证，并完成重新构建、MOSEK 对照和跨批次审计。
`FORMAL=0` 可用于无 Git 源码包的诊断运行；正式结果要求干净提交。

## 已有结果的版本范围

五约束模型的百万变量主实例、分轮投影及多期对照来自历史实验提交 `8923fc50bcb301873cb147c530ac687d1eb40ccc`。
当前源码源于其后续完整项目版本，并包含接口、CUDA 数值、归约、收敛判断
和运行追溯修复，以及独立交付的路径配置修复。已有结果绑定上述原实验提交。
重新运行会生成新 manifest，时间也会随环境变化。

随附 `results/formal/8923fc5/` 是供阅读和重画报告的公开摘要，CSV 逐字保留，
JSON 去掉执行命令、机器环境和本机路径，保留实验数值。其原始与公开文件
校验和见 `source_manifest.json`。完整运行状态和构建日志由新运行生成；
`verify_run.py` 对这些运行归档执行完整 provenance 检查。

## 离线结果核验

七类基准各含十五个规模、十个独立种子，使用单线程 CPU QDLDL 与 GPU PCG。
逐实例计时、输入指纹、生成器校验和文献图 2、图 3 的近似坐标保存在
[results/seven_benchmarks/](results/seven_benchmarks/README.md)，该目录给出完整命令。
早期 Portfolio/Random 两类批次、固定组合的精度与持仓，以及独立采集的进程内存
保存在 [results/paper_benchmarks/](results/paper_benchmarks/README.md)。

使用 Python 核对已有结果：

```bash
python -m pytest tests/test_release_results.py tests/test_seven_benchmark_results.py -q
```

在项目根目录重画已归档的结果，输出保存到 `temp_file/plots/`。

```bash
python scripts/plot_paper_benchmarks.py --report temp_file/plots
python scripts/plot_seven_benchmarks.py --report temp_file/plots
```

脚本输出 PDF/SVG 图和配套数值表，完整输入与来源见各实验数据目录的说明。
