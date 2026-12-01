# 论文基准与投资组合求解记录

作为输入，每个问题先生成一次稀疏 QP，再将其交给 CPU QDLDL（双精度）和 CUDA PCG（单精度）。每个规模使用种子 1 至 10，按种子奇偶交替安排运行次序。两个求解器均从新进程开始。横轴是完整对称 P 与 A 的非零元数之和。

| 文件 | 内容 |
|---|---|
| `instances.csv` | 逐实例的维度、状态、迭代次数、准备/求解/总时间、按原始矩阵重算的目标值和违反量 |
| `environment.json` | 数值库、处理器、求解器二进制与实验脚本 SHA-256、维度和迭代上限 |
| `application.csv` | MOSEK 和 GPU 在三个固定投资组合实例上的逐次时间、目标和资源测量 |
| `accuracy.csv` | 同一个 20,800 项资产实例上，CPU 和 GPU 双精度、相同容差的单次对照与 MOSEK 参考解 |
| `accuracy_repeat.csv` | 重新生成相同实例并独立运行三个后端的结果，对应报告的第二次计时 |
| `five_asset.json` | 五资产一期调仓的参数、各方法的完整原始向量、持仓、目标值、约束违反量和停止状态 |
| `factor_holdings.json` | 4000 项资产因子组合的两组持仓对照，包含参考解中持仓最大的五项，以及全部权重的差异 |
| `portfolio_environment.json` | 持仓对照与复跑使用的处理器、显卡、库版本、实际编译器以及求解器和仿真收益表的 SHA-256 |
| `main_repeat.csv` | 当前交付代码在百万变量五约束主实例上的十次结构化复跑。10/10 收敛，与历史批次的目标、偏差和违反量在记录精度下一致 |
| `full5_timing.csv` | 相同百万变量输入上 MOSEK 与结构化 GPU 各三次完整调用，记录阶段时间、持仓目标、原始预算误差和展开 QP 误差 |
| `full5_timing.json` | 完整调用补测的输入配置、预热与重复次数、软硬件、数据与二进制校验和、计时范围 |
| `figure3_reference.csv` | 原论文图 3 的 Portfolio 和 Random 两条 CPU/GPU 时间曲线的近似坐标 |
| `application_environment.json` | 资源采样的软硬件、精度设置及程序校验和 |

在项目根目录执行 `sha256sum -c results/paper_benchmarks/SHA256SUMS`，可核对本次
运行的输入记录、测量结果和对应的 Python 实现。

## 运行

在 Linux 上按项目复现指南构建 CPU、GPU single 和 double 版本，准备可写的输出目录，并设置 `TMPDIR` 供实例序列化使用。同一批次的 CSV 以独占创建方式写入，请为新运行指定新目录。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUOSQP_MAX_ITER=4000
GPU_UUID=$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)
export CUDA_VISIBLE_DEVICES="$GPU_UUID"
python -m portfolio.benchmarks.paper_bench --output "$DYAN_RUN_ROOT/paper"
python -m portfolio.benchmarks.paper_memory --gpu-uuid "$GPU_UUID" \
  --output "$DYAN_RUN_ROOT/paper/application.csv"
python -m portfolio.benchmarks.paper_accuracy --output "$DYAN_RUN_ROOT/paper/accuracy.csv"
python -m portfolio.benchmarks.paper_accuracy --output "$DYAN_RUN_ROOT/paper/accuracy_repeat.csv"
python -m portfolio.benchmarks.portfolio_case --output "$DYAN_RUN_ROOT/paper/five_asset.json"
python -m portfolio.benchmarks.portfolio_case --model factor --output "$DYAN_RUN_ROOT/paper/factor_holdings.json"
```

`--family Portfolio --sizes 15 --seeds 1` 可用于试运行。主实验的迭代容差为 1e-3，原论文 CPU/GPU 的停止检查间隔为 25/5，本实现的 CLI 采用 5/5。绘图以同一实例上两方均返回 solved 的记录计均值，分母和成功数同时列入报告。逐次文件保留全部状态。

应用测量使用种子 42 和三次独立进程重复。每个固定实例从已生成的 QP 开始计时；MOSEK 的准备阶段包括创建 Task，GPU 的准备阶段为原生求解器初始化。总调用时间包括 Python 接口和 GPU 输入输出。Linux 读取适配器及子进程的 PSS 之和，NVML 读取这些 PID 在指定设备上的显存。每轮采样结束后等待 5 ms。报告给出采到的峰值，单位 MiB。GPU64 使用 1e-6 容差和 20000 次上限。所有资源采样在时间曲线实验结束后单独进行。

这三组应用的 GPU 初始参数均为 `rho=0.1`、`sigma=1e-4`。三组均测量
GPU64，因子组合另测 GPU32；后者使用 `1e-3` 容差和 4000 次上限。
五约束 20 项和 100 项的 GPU64 都到达迭代上限，最大 QP 违反量分别为
0.523 和 87.5。对应未达标迭代点的相对目标读数为 1.36 和
4.92e4，可由 `application.csv` 复算。报告按停止状态和违反量评价这两组迭代点。
100 项资产的资源测量期间，设备上还有其他进程。`device_mib` 只统计本次
求解进程的显存，`wall_s` 为该测量条件下的实际用时。

在项目根目录运行 `python -m pytest tests/test_release_results.py -q`，可在 CPU 上读取五资产算例保存的四个完整向量，重新构造输入矩阵，核对各组持仓、目标和最大违反量。五资产算例的评分为预设参数，收益样本取自项目随附的五因子仿真数据。因子组合买入权重的编号从 1 开始，按 MOSEK 参考持仓排序。

`portfolio.methods.portfolio_metrics.holdings_metrics` 从权重直接计算原始目标与五类约束，使用模型中实际的各组系数。`qp_violation` 使用返回向量中的辅助变量计算展开矩阵的违反量。五资产应用参数的 `original_violation` 为 1.782799e-3，`qp_violation` 为 1.691149e-4，对应报告中的两个指标。

在与其他命令相同的可写输出环境中，可以重跑完整调用测量。

```bash
python -m portfolio.benchmarks.full5_timing \
  --assets 1000 --repeats 3 --output "$DYAN_RUN_ROOT/paper/full5_timing.csv"
```

输入采用一期、种子 42、总权重上界 0.8、下行预算 0.000201。两种方法各预热一次，三次测量交替安排次序，开始时共用已生成的 QP，结束时均取得完整解向量。MOSEK 包含 Task 构造、优化和读取；GPU 包含约束导出、子进程及读取。CSV 中的 MOSEK `process_s` 为优化器调用，GPU `process_s` 为原生子进程。`total_s` 是两者对齐的完整接口调用范围。新输出使用独占创建，已有结果可用新的输出文件名另存。

## 报告中的实验批次

第四章的项目曲线来自 100 个实例上的 200 条求解记录，原论文曲线由下述图 3 读数重绘。第五章的三次资源测量、持仓对照与两次大规模因子组合求解分别保存。第六章的主实例、多期算例、约束生成和执行方式对照可按运行名在历史实验目录中查找。主实例的十次计时使用同一份输入。历史版本保留了 18 份 CSV 和 10 份公开 JSON 摘要，原记录与公开文件各自的 SHA-256 可逐项核对。[历史记录与文件清单](../formal/8923fc5/source_manifest.json)

下面的命令在百万变量主实例上重新计算 MOSEK 参考解，预热一次，再运行十次双精度结构化求解。输出记录十次的有效次数、进程时间均值和标准差，以及解的目标偏差和违反量。使用新文件名保存独立复跑。

```bash
python -m portfolio.benchmarks.full5_gpu_structured \
  --ns 1000 --periods 1 --seed 42 --a5pair 0.05 --downside-budget 0.000201 \
  --global-budget-low 0 --global-budget-high 0.8 --runs 10 --large-n-threshold 100000 \
  --precision double --dykstra-iter 2000 --feas-tol 1e-5 --gap-tol 1e-4 --timeout 3600 \
  --out "$DYAN_RUN_ROOT/paper/main_repeat.csv"
```

## 参照数据

QP 构造采用作者 2019 年版本 `5c79e870` 的因子模型和随机矩阵分布。新环境中的实例由随附代码及记录的 NumPy、SciPy 版本决定。[作者生成器](https://github.com/osqp/osqp_benchmarks/tree/5c79e870c4bd697383f66f5dff26aea29dc1ebfa/problem_classes)

图 3 读数来自期刊版第 64 页的矢量折线。以横轴十倍刻度和时间轴对数刻度校准，将蓝色 QDLDL 和红色 cuOSQP 折线的各 15 个节点转换成数据坐标。CSV 数值保留四位有效数字；原图对照加速比由两条时间曲线相除。原论文使用 i9-9900K 与 RTX 2080 Ti。[Schubiger 等，2020](https://doi.org/10.1016/j.jpdc.2020.05.021)

在项目根目录运行 `python scripts/plot_paper_benchmarks.py`，即可由归档数据重画基准图、五资产持仓图和完整调用阶段图，并生成报告中的四张数值表。重画新结果时，将原论文参照 CSV 复制到新批次目录，使用 `--results` 指定该目录，可用 `--report` 指定输出位置。五资产核验读取同目录的 `five_asset.json`，百万变量补测读取 `full5_timing.csv`。
