# Deep Reading Notes

日期：2026-09-27

本文档记录第一轮精读候选的核心方法、限制和对当前课题的直接含义。

## 1. Schubiger, Banjac & Lygeros 2020: cuOSQP

### 解决的问题

大规模稀疏 QP 在 ADMM 下仍可能非常慢。主要瓶颈是 CPU 上 KKT
系统直接分解的可扩展性，以及矩阵-向量运算无法充分利用 GPU。

### 方法

- 保留 OSQP 的 ADMM/operator splitting 框架；
- 将 KKT 求解替换为 GPU 上的 PCG；
- 使用 Jacobi preconditioner；
- 使用 Ruiz equilibration 和 adaptive penalty；
- 将 P、A、q、l、u、ADMM iterates 保存在 GPU global memory；
- 对 CSR/CSC、SpMV、segmented reduction 等操作进行 CUDA 实现；
- 近似求解 PCG 子问题，并随 ADMM 残差调整精度。

### 实验结论

- 在足够大的稀疏问题上，GPU 版本可比 CPU OSQP 快最多约两个数量级；
- GPU 不适合小规模问题；
- 双精度相对单精度的开销在 Portfolio 类上不超过约 2 倍；
- 内存容量成为问题规模上限。

### 作者明确留下的方向

- unified memory；
- multi-GPU；
- custom linear algebra implementation。

### 对本课题的约束

- 不能把“GPU ADMM”“GPU PCG”“多 GPU 数据并行”写成新贡献；
- cuOSQP 的原设计假设问题数据高度稀疏；
- 当前 portfolio QP 的 pairwise L1/downside rows 会造成结构化稠密，
  这不在原论文的直接结论内；
- 扩展必须保持与原 cuOSQP 的稀疏/内存优势兼容，不能简单换成 dense QP solver。

## 2. Bishop et al. 2024: ReLU-QP

### 解决的问题

面向 MPC 的高维 dense QP 实时求解。

### 方法

- 将 ADMM 的迭代精确重写为 weight-tied ReLU network；
- 采用 condensed MPC 形式，主要进行 dense matrix-vector product 和 clamp；
- 为 multiple penalty parameters 离线预计算 weight matrices；
- 使用 PyTorch/JAX/Julia 的 dense GPU 工具链。

### 实验结论

- 在随机 dense QP 上，n 增大时可显著快于 OSQP/ProxQP；
- 在 Atlas/四足 MPC 任务中达到实时乃至 kHz 级；
- 在高约束数问题上，相对稀疏 OSQP 的优势会下降。

### 明确限制

- 离线预计算限制了在线参数更新和非线性 SQP；
- 大量 penalty weights 会占用大量显存；
- 当前实现无法利用矩阵稀疏性。

### 作者未来工作

- 更好地利用 problem sparsity；
- 使用 CG 等 indirect linear-system solver；
- 将 ReLU-QP 用作 RL control policy 初始化。

### 对本课题的约束

- ReLU-QP 是 dense GPU QP 的强基线，但不应成为 cuOSQP 的替代物；
- 本课题需要的是“稀疏变量块 + 结构化稠密约束块”的混合求解方式；
- 如果只把问题 densify 后调用 dense GPU 工具链，会违背原始 cuOSQP 研究边界。

## 3. BPQP

### 解决的问题

可微凸优化的 backward pass 中 KKT/Jacobian 计算成本高。

### 方法

- 将 KKT backward pass 重写为简化、解耦的 QP；
- 利用已知 active set，将不等式转换为等式；
- 使用 OSQP 等 first-order solver 求解 backward QP；
- 保留稀疏、active-set、solution polishing 等结构；
- 实现了 end-to-end mean-variance portfolio 实验。

### 对本课题的约束

- active-set 本身不是新贡献；
- BPQP 的 active-set 只用于 backward QP，不解决 forward full portfolio QP 的 GPU 求解；
- differentiable QP layer 可作为后续扩展方向，但不能混入当前主贡献。

## 4. qpBAMM 2025（摘要级）

### 解决的问题

direct optimal control 中的 block-structured QP。

### 方法

- 现有 ADMM QP 常拆成 equality-constrained QP + box projection；
- qpBAMM 改为 box-constrained QP + linearized dynamics projection；
- box QP 可用 embarrassingly parallel gradient projection；
- dynamics projection 可部分并行，并利用约束集不变性；
- Julia 实现，在 state variables 很多的 optimal control 问题上比四个
  augmented Lagrangian 类 solver 更有优势。

### 与本课题的关系

- 它证明了“改变 ADMM splitting 以适配结构”是一条有效路线；
- 但目标结构是 optimal control 的 block/dynamics，不是 portfolio 的
  complete pair graph 和 downside rows；
- 必须取得全文并核对它是否覆盖 block-sparse/block-dense 混合约束。

## 5. 当前最近工作矩阵

| 工作 | 稀疏 | dense | 结构块 | active-set | portfolio | 剩余差异 |
|---|---:|---:|---:|---:|---:|---|
| cuOSQP | 强 | 弱 | 弱 | 无 | 通用 Portfolio 类 | pair/downside 稠密扩展 |
| ReLU-QP | 弱 | 强 | MPC block | 隐式通过 ADMM | 无 | 无法利用 sparsity |
| qpBAMM | 中 | 中 | optimal control | 无 | 无 | 非 portfolio pair graph |
| BPQP | 中 | 中 | KKT | backward only | MVO | 不是 forward GPU solver |
| 当前 full5 | 中 | 中/强 | pair graph | 初步 rule-based | 完整五约束 | 仍缺方法级贡献 |

## 6. 下一批精读问题

1. qpBAMM 是否已经提出适用于 general block-structured QP 的 splitting？
2. ReLU-QP 能否在 constraint count 很多时通过 sparsity 改进？
3. BPQP 的 active-set 处理能否被搬到 forward solve，而不引入不可控误差？
4. Dykstra-type 收敛结果能给出什么可证明停止条件？
5. Generalized Fused Lasso 是否给出 pair graph 的精确结构化投影？
6. multi-period portfolio 文献中哪些实验协议可以复用到本项目？

## 7. 2026-09-27 补充精读结论

本节只记录本轮已经取得摘要或正文证据的工作。没有全文核验的内容继续
标为 B/C，不作为最终创新性判断。

### 7.1 OSQP 2020

OSQP 的核心不只是“用 ADMM 求 QP”，而是完整的稀疏求解协议：

- quasi-definite KKT 系统和缓存分解；
- Ruiz equilibration、自适应 penalty 和高精度 polishing；
- primal/dual residual 终止条件以及不可行性检测；
- warm start、稀疏缓存和工程化失败状态。

对本项目的直接影响：

- MOSEK 之外必须保留 OSQP 作为 CPU 直接分解基线；
- cuOSQP 扩展的公平对比不能只报告时间，还要使用同一 gap、violation、
  primal residual 和 dual residual 协议；
- “没有显式 residual 证书”的近似投影不能直接进入主结果。

### 7.2 ProxQP、PIQP、QPALM

当前证据足以把它们定位为 **求解器生态基线**，而不是逐一复现：

- ProxQP：proximal primal-dual，dense/sparse 和 warm-start 语境；
- PIQP：proximal IPM，可处理病态 QP 且不需要 LICQ；
- QPALM：proximal augmented Lagrangian，使用稀疏因子更新。

本项目至少要选择其中两个做对照。选择标准不是“谁最慢”，而是：

1. 是否支持当前 QP 表示；
2. 是否能报告同一精度指标；
3. 是否能在相同 CPU/GPU 环境和相同问题数据上运行；
4. 是否能明确区分内存、setup、迭代和总时间。

### 7.3 Graph fused lasso 与 pairwise 结构

Graph-fused lasso 的研究表明，pairwise difference penalty 的算法效果
取决于图结构：树、路径和一般图不能用同一套复杂度叙述。

当前问题的特殊之处是：

- pair graph 是完整图；
- 目标中每个 pair 变量只与一个 pair 差有关；
- downside 行把所有入射边耦合同一资产；
- 显式模型会产生 `O(n^2)` 个 q 变量、等式行和 downside 非零元。

因此值得继续研究的不是“调用一个 graph fused lasso solver”，而是：

- 能否用排序顺序和前缀和隐式评估 complete graph 的 row；
- 能否在约束生成时只处理 violated rows；
- 能否把 pair row 和 downside row 的投影保持为精确顺序更新；
- 若必须分组，是否能用逐轮投影误差而不是最终 gap 证明近似可控。

### 7.4 Safe screening / active-set

Safe screening 的可用价值是减少有效变量或约束，但前提是筛选规则
必须“安全”：不能只根据当前迭代的 slack 大小剔除 row。

对本项目的约束：

- `violated`、`active`、`near_active`、`inactive` 必须分别记录；
- inactive-row 筛除只能作为“已知不 binding”的条件性优化；
- 真正一般性的机制应写成 constraint generation：第 0 轮求解松弛问题，
  仅把违反原始行加入下一轮；
- 当前已有精确 row-generation CPU 参考和 host-driven CUDA 版本，
  下一步要核验它是否在 binding 实例上真的减少有效行数。

### 7.5 多期组合与评价协议

Multi-period convex trading 工作给出了更合适的应用评价框架：单期问题
trade-off 预期收益、风险、交易成本和持有成本；多期问题只执行第一步，
再用滚动窗口更新估计。

因此本项目不能把“solver time 降低”直接写成“投资组合更好”。报告需要
分开报告：

- solver 层：时间、迭代、gap、violation、显存、失败率；
- portfolio 层：年化收益、波动、Sharpe、最大回撤、换手率和有效持仓数。

### 7.6 qpBAMM 全文状态更新

2026-09-27 通过官方 Optimization Online 页面和 KIT 页面核验了 qpBAMM
的正式摘要：

- 官方页面：
  https://optimization-online.org/2025/04/qpbamm-a-parallelizable-admm-approach-for-block-structured-quadratic-programs/
- KIT 出版页：
  https://www.mvm.kit.edu/english/7039_7935.php

- 它面向 direct optimal control 产生的 block-structured QP；
- 现有 ADMM 路线通常拆成 equality-constrained QP 加 box projection；
- qpBAMM 反过来拆成 box-constrained QP 加 linearized-dynamics
  projection；
- box-QP 子问题可用 embarrassingly parallel gradient projection；
- dynamics projection 只能部分并行，但利用约束集不变性；
- 作者报告在 state 变量很多的 optimal-control 问题上，相对四个
  augmented-Lagrangian 类 solver 有明显优势。

证据边界：

- 已获得官方摘要和 2026 期刊版元数据；
- IEEE 全文页面当前不能直接下载，因此仍未完成逐页算法、实验和
  convergence 细节精读；
- 目前不能把 qpBAMM 写成“已经覆盖 portfolio complete graph”的工作；
  它最相关的启示是：**选择哪一个子问题做 projection，会决定结构
  是否能被利用**。

对我们方法的直接启发：

1. 不要只问“怎样把 halfspace kernel 合并”；
2. 要先问 downside/pair block 应该进入哪个 ADMM 子问题；
3. 如果保持当前 lifted q 表示，box/equality 的作用与 qpBAMM 不同；
4. 若要改变 splitting，必须重新给出收敛、精度和失败边界。

### 7.7 当前精读清单

真正需要全文精读的优先顺序：

1. Schubiger et al. 2020；
2. Stellato et al. 2020；
3. Bishop et al. 2024；
4. qpBAMM 全文；
5. ProxQP 或 PIQP；
6. graph-fused / generalized fused lasso；
7. safe screening 的严格规则；
8. Dykstra-type convergence；
9. BPQP 或其他 differentiable QP 仅用于边界对比；
10. multi-period convex portfolio 的应用评价。

### 7.8 方法选择时的硬门槛

任何候选改进必须满足以下至少一项，才能进入主实现：

- 保持标准 Dykstra 的顺序更新语义，并有逐轮投影一致性测试；
- 提供精确 constraint generation 的有限终止或可验证停止条件；
- 用结构化 row 评估证明显式 `O(n^2)` 矩阵可以被避免或显著减少；
- 在 binding 实例上给出独立于 inactive screening 的速度收益；
- 对近似方法同时报告投影误差、最终 gap、violation 和有效运行数。
