# 七类二次规划基准

本批次按 Schubiger、Banjac 和 Lygeros 的 cuOSQP 论文设计，测试七类问题、
每类十五个规模、每个规模十个种子，共 1050 个 QP。每个输入分别交给 CPU
QDLDL 和 GPU PCG，逐次保存 2100 条调用记录。

## 文件与统计

| 文件 | 内容 |
|---|---|
| `instances.csv` | 实例维数、非零元数、输入指纹、状态、步数、内部计时、完整调用时间及独立重算的目标和约束误差 |
| `environment.json` | 硬件、数值库、容差、规模表、二进制及实验入口的 SHA-256 |
| `execution_layout.json` | 串行前缀记录、双路 CPU 的 NUMA 绑定和 GPU 串行调度 |
| `timing_audit.csv` | 调整放置后的逐次求解进程主存、换页峰值和 CPU 时间观测 |
| `timing_audit_attempts.csv` | 包含补测前各次尝试的完整进程采样记录 |
| `gpu_admission.csv` | GPU 调用前的空闲显存、利用率、等待时间和设备编号 |
| `shared_gpu_measurements.csv` | 受外部负载影响后整段补测的 63 条原始 Equality GPU 记录 |
| `initialization_failures.csv` | cuBLAS 创建句柄时失败的一次尝试，保留原输入指纹与诊断 |
| `infrastructure_events.json` | 内存换页和 GPU 初始化异常的输入核对与重跑记录 |
| `summary.csv` | 105 组规模统计，每组 CPU/GPU 各十次；标准差采用样本标准差 |
| `paper_reference.csv` | 文献图 2、图 3 中七类问题的 CPU/GPU 曲线近似读数 |
| `reference_calibration.json` | 出版 PDF 指纹、矢量路径编号与对数坐标校准 |
| `generator_validation.json` | 七类各两个小规模实例与固定版本作者代码逐项核对的结果 |
| `SHA256SUMS` | 数据与相关源码的校验和 |

`solver_total_s` 是求解器内部初始化加迭代时间，`wall_s` 是 Python 序列化、
进程调用到读取解的完整时间。图和加速比采用前者。每个规模的均值使用十个
固定种子，CPU/GPU 顺序按种子奇偶交替。`status=solved` 表示达到原始和对偶
残差容差。目标值和 `violation` 在输入的原始尺度上独立重算。

曲线中，实心点表示该方法十个实例均返回 `solved`，空心点表示含未达到容差的
运行；缺少内部计时的组不绘制均值。加速比只在十对实例都返回 `solved` 时给出。
达到上限、超时及其他状态全部保留在逐实例文件中。

CPU 为单线程 QDLDL、双精度，GPU 为 CUDA PCG、单精度。设备为 Xeon Gold
6326 与 RTX 4090（24 GB），主存为 251.5 GiB，CUDA 12.2；Python 3.10.21、NumPy 1.26.4、
SciPy 1.15.3。实例生成使用八线程 BLAS，生成时间安排在求解器计时范围外。
初始 `rho=0.1`、`sigma=1e-4`、松弛系数为 1.6，两端容差均为 `1e-3`，
每五步检查一次，上限 4000 步，单次进程超时 3600 秒。
CPU 等式行的惩罚为 `1000*rho`，其余约束为 `rho`；GPU 使用统一惩罚。
CPU 的自适应惩罚检查间隔为自动值，GPU 为十步，更新倍数阈值分别为 5 和 2。

初始 244 条调用串行测量，随后 42 条在两个 NUMA 节点运行。一次最大规模
Control 的 CPU 调用遇到本地内存换页，在返回结果前中断，其过程单独归档。
后续两个进程按奇、偶种子分配实例，共用内存充足的 NUMA 节点，各绑定八个
互不重叠的物理核心；每个进程依次生成并求解，QDLDL 仍为单线程。GPU 调用
通过文件互斥锁串行执行。已完成的 286 条记录全部续接，受影响的输入重新
运行；后续 1814 条调用按 100 ms 间隔采样原生求解器进程的 `VmRSS`、`VmSwap`
和 CPU 时间。`timing_audit.csv` 给出观测峰值，采样范围覆盖子进程调用期间。
Random 最大规模、种子 5 的 CPU 调用观测到 58,612 KiB（57.2 MiB）换页，
该调用返回 `solved`，原始用时纳入十实例均值；观测条目同时列入执行布局文件。

Equality 测量期间，原设备出现持续外部负载，并记录了一次 cuBLAS 初始化
失败。后续在同型号 RTX 4090 中选择满足条件、空闲显存最多的设备，调用前
要求空闲显存至少 8192 MiB、当前 GPU 利用率不超过 20%；各次设备编号和
等待时间单独写入 `gpu_admission.csv`，求解计时从
资源条件满足后开始。整段先前的 63 次 Equality GPU 测量统一补测，主曲线
采用补测结果，原始数值完整保存在 `shared_gpu_measurements.csv`。
启动失败的尝试另存于 `initialization_failures.csv`，其输入同样补跑。
每次重跑均与已有输入指纹核对，数值参数、迭代上限和统计规则保持一致。

主文件提供每个输入的一次 CPU 和一次 GPU 结果，共 2100 条；附加文件保留
上述 64 次早期 GPU 尝试，进程采样的全部尝试另见 `timing_audit_attempts.csv`。
达到数值迭代上限等停止状态直接保留在主文件中。公开诊断中的源码位置改为
项目相对路径，数值字段按原记录保留。

执行布局、续接前缀的 SHA-256 和各段来源记录在 `execution_layout.json`。
上述重新运行命令按串行顺序执行相同的 1050 个问题，采用同一算法和统计规则。

## 重新运行

先按[构建与运行指南](../../REPRODUCIBILITY.md)准备 Linux、CPU/GPU 二进制和
Python 依赖，再在项目根目录选择空间充足的运行位置：

```bash
export DYAN_RUN_ROOT="$(pwd)/../portfolio-runs"
export TMPDIR="$DYAN_RUN_ROOT/tmp"
export XDG_CACHE_HOME="$DYAN_RUN_ROOT/cache"
export CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
export PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES=0
export CUOSQP_MAX_ITER=4000
export OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8 MKL_NUM_THREADS=1
mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH"
python -m portfolio.benchmarks.seven_bench --output "$DYAN_RUN_ROOT/seven"
```

中断后用同一环境、同一参数和输出目录加 `--resume` 继续。源码、二进制或设置
发生变化时使用新的输出目录。只运行某一类可加 `--family Equality`，快速验证
可加 `--family Huber --sizes 20 --seeds 1 2`。完整规模计算包含约一亿非零元的
实例，需要为稀疏矩阵、分解和进程临时输入留出内存与磁盘空间。

在项目根目录由随附数据重新绘图：

```bash
python scripts/plot_seven_benchmarks.py
```

图输出为 `report/figures/` 中的 PDF/SVG，同时生成 `report/seven_results.tex`。
PNG 用于临时渲染检查，报告嵌入矢量 PDF。

## 文献与生成器

[Schubiger et al., 2020](https://doi.org/10.1016/j.jpdc.2020.05.021) 的图 2 包含
Control、Equality、Huber、Lasso，图 3 包含 Portfolio、Random、SVM。原测试
使用 i9-9900K 和 RTX 2080 Ti，CPU/GPU 的终止检查间隔分别为 25/5。
参考曲线由出版 PDF 的矢量折线读取，数值保留五位有效数字，作为近似对照。
获得该版本 PDF 后可重建读数：

```bash
python scripts/digitize_benchmark_reference.py --paper paper.pdf
```

此步骤另需 PyMuPDF。该依赖只用于 PDF 提取，完整基准和随附数据绘图不依赖它。
生成器固定为 [OSQP benchmark examples 的 2019 年版本](https://github.com/osqp/osqp_benchmarks/tree/5c79e870c4bd697383f66f5dff26aea29dc1ebfa/problem_classes)。
本项目直接构造同一 QP，省去 CVXPY 对象创建。十四个小规模实例的矩阵与向量
逐项通过 `1e-10` 容差核对；Huber、Lasso、SVM 的附加测试从原始损失函数
独立核对提升后的目标与约束。

早期 Portfolio/Random 各五规模的批次，以及投资组合应用、内存和完整调用
测量保存在[独立数据目录](../paper_benchmarks/README.md)。
