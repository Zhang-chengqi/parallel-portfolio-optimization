# cuosqp — 从零实现的 GPU 加速 ADMM QP 求解器

基于论文 *GPU-accelerated ADMM for Large-scale Quadratic Programming*
(Schubiger, Banjac & Lygeros, JPDC 2020) 从零实现的 GPU 加速 QP 求解器。

## 架构

```
cuosqp/
├── gpu/                    # GPU 加速核心（全部从零编写）
│   ├── solver/             #   PCG 求解器 + OSQP 接口
│   │   ├── pcg_solver.cu   #     PCG 主循环（Jacobi 预条件 + 残差重计算）
│   │   ├── pcg_interface.cu#     OSQP lin_sys 接口层
│   │   └── pcg_constants.h #     PCG 参数
│   ├── cuda_algebra/       # CUDA 代数后端（替代 OSQP CPU algebra）
│   │   ├── algebra_types.h #   OSQPVectorf/OSQPMatrix (device 指针)
│   │   ├── vector.cu       #   OSQPVectorf_* 全部 CUDA 实现
│   │   ├── matrix.cu       #   OSQPMatrix_* 全部 CUDA 实现
│   │   ├── csr.h/csr.cu    #   CSR 稀疏矩阵（device 内存）
│   │   └── cuda_vec.cu     #   底层向量原语（融合 kernel）
│   ├── memory.cu           # GPU 内存分配（含统一内存）
│   ├── cuda_utils.cu       # CUDA 上下文 + 错误检查
│   └── cuda_config.h       # 精度配置（float/double）
├── benchmarks/             # 基准测试
│   ├── problems.h          #   7 类标准问题生成器
│   ├── gpu_bench.c         #   基准测试（GPU/CPU/UM/大模式，宏切换）
│   └── solver_cli.c        #   CLI：读二进制 QP → 求解 → 输出
├── osqp/                   # OSQP 框架（继承，修改 lin_sys.c）
│   ├── src/                #   ADMM 主循环
│   ├── include/            #   公共 API
│   ├── algebra/            #   CPU 代数后端（CPU 构建使用）
│   └── solver/             #   QDLDL 直接求解器
├── results/                # 基准测试结果（CSV）
├── CMakeLists.txt          # 构建系统
└── NOTICE                  # 项目归属说明
```

## 构建

从仓库根目录运行统一构建入口：

```bash
python scripts/build.py
```

该命令同时构建 GPU 单精度、CPU、GPU 双精度和统一内存四个版本，并自动
检测当前 GPU 的 CUDA compute capability。需要单独控制目标时，也可以直接
使用 CMake；Windows 和 Linux 的参数由 `scripts/build.py` 在内部处理。

该目标使用 cuosqp 的 PCG 求解结构化 ADMM 的 `x`-更新；分解等式
（`s+ - s- = w - v` 与 pair 差分）合并为
`H = 3I + D^T D = (n+3)I - 11^T` 的精确闭式投影，其余仿射不等式和非负约束在 CUDA 中
执行 Dykstra 投影。求解器同时检查 primal/dual 残差、可行性残差和
PCG 收敛状态。Python 入口见
`portfolio/benchmarks/full5_gpu_structured.py`。

该路径已经恢复完整五约束问题的可解性，并使解精度对齐 MOSEK。当前 full5
主模型已按原题使用逐资产 `alpha_i` 和 `A_i`；旧版共享协方差结果不再用于正式
速度结论。新的速度实验使用统一时钟范围、构建 provenance 和严格 manifest；
v5 诊断与正式重跑入口见 `docs/cluster_validation_plan.md`。

## 基准测试

### 运行

推荐从仓库根目录通过统一运行入口执行：

```bash
python scripts/run_all.py --profile main
```

如只需单独运行某个 C 基准，可设置 `CUOSQP_RESULTS_DIR` 指定输出目录后
直接执行对应二进制。程序不再依赖当前工作目录下的 `results/`。

`solver_cli` 默认最多迭代 20000 次；需要测试更难收敛的 proximal
实例时，可用 `CUOSQP_MAX_ITER=<正整数>` 临时覆盖，例如
`CUOSQP_MAX_ITER=100000 python ...`。

基准程序现在同时记录 `setup_ms`、`solve_ms` 和 `time_ms`（总墙钟时间）。
GPU 版本在计时结束前执行 `cudaDeviceSynchronize()`。不要在只有 8 GB
显存的机器上运行 `bench_gpu_large.exe`；显存不足时会等待重试（见下节），
物理上装不下的规模会被预估检查跳过并记录 `estimated_oom`。

### 测试规模

| 测试 | 规模 | 问题数 | 说明 |
|------|------|--------|------|
| 基础 | 10⁴, 10⁵, 10⁶, 10⁷ | 7 类 | GPU 模式打印 VRAM 占用 |
| 扩展 | 2×10⁷, 3×10⁷ | 仅 Control | GPU 模式打印 VRAM 占用 |

### 结果文件

| 文件 | 模式 |
|------|------|
| `$CUOSQP_RESULTS_DIR/gpu_result.csv` | GPU 基础 |
| `$CUOSQP_RESULTS_DIR/cpu_result.csv` | CPU 基础 |
| `$CUOSQP_RESULTS_DIR/um_normal_result.csv` | UM 基础 |
| `$CUOSQP_RESULTS_DIR/gpu_large_result.csv` | GPU 扩展 |
| `$CUOSQP_RESULTS_DIR/um_large_result.csv` | UM 扩展 |

### VRAM 占用打印与 OOM 等待

GPU 非 UM 模式在 `osqp_setup` 后打印整张卡的显存占用百分比（共享 GPU
上包含其他用户的占用）。原先的 80% 自动跳过已移除。

所有 GPU 显存分配（`gpu_alloc`，含求解过程中的临时缓冲）在 OOM 时
不再退出，而是每 10 秒重试并打印 `[OOM WAIT]` 日志（需要的显存量、
当前剩余量、已等待秒数），直到别的任务释放显存后抢到为止。默认无限
等待；如需上限，可设环境变量 `CUOSQP_ALLOC_TIMEOUT_SEC`（秒），超时
后分配失败，基准程序会记录 `setup_failed` 并继续下一个规模。

唯一的例外是 LARGE_SCALE 的预估检查：当某规模自身需要的显存估计值
（约 500n 字节）超过整张卡总量的 90% 时，该规模在物理上无法运行，
记录 `estimated_oom` 后跳过（24 GB 卡上 3×10⁷ 约 15 GB，不会触发）。
