# portfolio — 组合优化基准

基于真实/仿真市场数据的组合优化 QP 基准：将多期组合优化问题 (P) 建模为光滑 QP (P′)，在多种求解器之间做性能对比。

## 目录结构

```
solvers/                  求解器封装
  portfolio_problem.py    多期组合优化问题 (P) → 光滑 QP (P′) 的完整建模
  full5_problem.py        完整五约束 QP 生成器（显式保留 a5pair 两两下行耦合）
  scan_problems.py        统一问题生成：结构阶梯（sparse/factor/pair）的展开与紧凑形式
  prox_admm_solver.py     Proximal ADMM 求解器（策略 A）
  prox_admm_strategyB.py  策略 B：含全部约束的 Proximal ADMM
  cuosqp_solver.py        通过子进程 CLI 调用 cuosqp（二进制 I/O）
pytorch_admm/             PyADMM：纯 PyTorch 的 ADMM+PCG（与 cuosqp 同算法）
relu_qp/                  ReLU-QP Jacobi 变体：PyTorch ADMM + Jacobi PCG 基线
ext/                      PAV 保序回归 C 扩展（ctypes 加速）
benchmarks/               对比实验脚本
  run_large_scale.py        大规模基准：cuosqp prox ADMM vs MOSEK
  compare.py                MOSEK vs cuosqp（GPU）两方对比
  compare_all.py            四求解器对比：MOSEK / cuosqp / PyADMM / ReLU-QP
  structure_scan.py         结构阶梯 x 规模扫描（相位图数据，同形式对比）
  form_decomposition.py     展开 vs 近端、GPU vs CPU、单/双精度贡献分解
  full5_reference.py        完整五约束 MOSEK 真值
  full5_cuosqp_baseline.py  原始 cuosqp 在显式完整五约束上的失败边界
  full5_gpu_structured.py   [mainline] 全 GPU 结构化 cuosqp 实验入口
  full5_speed_repeat.py     配对重复计时与 speedup 置信区间
  full5_multigpu.py         按 seed 分片并跨多张 GPU 并行配对计时
  full5_summary.py          生成完整五约束最终汇总表
  legacy/                   方法演进原型和旧对比 runner，不作为主线入口
data/                     Fama-French 公开数据（出处见顶层 README）
results/                  历史对比结果（CSV）；正式快照写入仓库外 run root
utils/                    数据工具
  ff_download.py            从 Kenneth French 数据库下载原始数据
  gen_ff1000.py             用 FF5 因子模型仿真实盘收益（千股规模）
```

## 完整五约束主线

当前最终 GPU 路径由以下文件组成：

- `solvers/full5_problem.py`：严格保留 `sol_constraints.pdf` 的五类约束和 pair 下行耦合；
- `benchmarks/full5_reference.py`：用 MOSEK 生成参考真值；
- `benchmarks/full5_cuosqp_baseline.py`：记录原始 cuosqp 直接处理显式完整问题时的失败边界；
- `benchmarks/full5_gpu_structured.py`：调用 CUDA 结构化求解器；
- `benchmarks/full5_speed_repeat.py`：生成 10 个独立 seed 的 MOSEK/cuosqp 配对时间和置信区间；
- `benchmarks/full5_multigpu.py`：把独立 seed 分到不同 GPU，合并 raw CSV 和置信区间；
- `benchmarks/full5_summary.py`：合并 MOSEK、原始 cuosqp 和结构化 GPU 结果。

full5 实现忠实保留原课题的逐资产累积预算
`a_i^(2) <= sum_m w_i(m) <= b_i^(2)`，不额外引入全局 `sum(w)=1`。
其中 `alpha_i` 是原文的线性奖励系数；约束 (3) 中的收益率 `r_i` 是
另一个参数。当前正式实验的全局权重上界由每个 profile 显式指定：
结构化行执行对照使用 `sum(w) <= 0.80`，多期一致性实验按
`B_N = N * 0.90` 缩放（`N=1` 用 `0.90`，`N=3` 用 `2.70`），binding
扫描用 `16.0 / 48.0`。早期简化基准中的 `0.95 <= sum(w) <= 1.05`
不是当前正式设置。

方法演进中的原型和旧 runner 已集中到 `benchmarks/legacy/`，具体用途见
该目录下的 `README.md`。`run_prox_pair.py` 及其 CSV 是正文近端 ADMM 部分的
支撑实验，不属于 legacy。

## 运行

从仓库根目录运行统一入口：

```bash
python scripts/build.py
python scripts/run_all.py --profile smoke
python scripts/run_all.py --profile main
```

所有 CSV、图和日志写入 `~/runs/dyan/<RUN_ID>/`。单独运行某个模块时使用
`--out` 指定 CSV，或通过 `DYAN_RUN_DIR` 指向已有运行目录。
含 MOSEK 的对比需要有效许可证；缺失时脚本会记录 `no_mosek`，CUDA
求解路径仍可继续运行。

完整五约束主线已经恢复可解性并使精度对齐 MOSEK。2026-09-25 修正了约束 (5)
中 pair 正负部分的方向；2026-09-26 已验证修正后的 clean run，正式结论使用
float64、10 个独立 seed 和 2000 次 Dykstra 上限。`n=100..500` 全部配对精度
合格，但 speedup 均值为 `0.218..0.714`，且没有规模支持统计稳定的加速，
因此原始实现不构成速度优势。FUL8 合并 `N=1` 的单变量上下界后，
halfspace 数由 `7n+2` 降为 `n+2`。早期带 box 合并的 `n=750` 结果只保留为
历史诊断，不再作为当前正式结论。当前正式运行中，persistent 把 halfspace
kernel launch 从 `50,400` 降到 `12,600`，CUDA Graph 把 host 侧启动调用
降到 `1,260` 次 replay（图内 halfspace 节点数不变），但四次独立批次的
solver process 比值符号不一致，没有稳定转化为 wall-clock 加速。

`compare_all.py`、`structure_scan.py` 和 `precision_scan.py` 均提供
`--max-n` 上限。普通的大规模和基准测试可以运行；统一内存及普通 GPU 的
`2\times10^7` 以上测试不要在本机直接运行。
