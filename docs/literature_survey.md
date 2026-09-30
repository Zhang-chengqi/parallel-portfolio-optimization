# Literature Survey and Positioning

日期：2026-09-27

## 1. 调查范围与证据等级

本轮调查使用了：

- 本地全文：Schubiger et al. 2020、ReLU-QP、BPQP、原始课题材料；
- AnySearch academic preprint/search：GPU/dense/active-set/screening 方向；
- 仓库已有 `temp/_file/literature_review.md` 和 `innovation_roadmap.md`；
- 直接 arXiv/Jina 在本机网络超时，未把失败检索当作证据。

证据等级：

- A：本地 PDF 全文核验；
- B：论文摘要、DOI、元数据和公开项目描述；
- C：搜索命中但未取得全文，只用于发现相关工作，不作为否定首创性的依据。

## 2. 最近工作

### 2.1 Schubiger et al. 2020: cuOSQP

来源：
- DOI: https://doi.org/10.1016/j.jpdc.2020.05.021
- arXiv: https://arxiv.org/abs/1912.04263

已确认：

- 基于 OSQP 的 ADMM 框架；
- 以 GPU PCG 替代 CPU 直接 KKT 分解；
- 使用 Jacobi preconditioner、Ruiz equilibration、自适应 penalty；
- 将问题矩阵与 ADMM iterates 放在 GPU global memory；
- 主要优化对象是稀疏矩阵和向量操作。

原论文明确留下的拓展：

- unified memory；
- multi-GPU；
- custom linear algebra 提高效率。

仍未解决：

- 约束矩阵不是传统意义稠密、但 row-wise 约束数巨大且结构规则的 QP；
- pairwise L1/downside 约束的有效 active set 或 constraint generation；
- 稀疏变量块与稠密约束块混合时的 GPU 执行策略；
- 面向 portfolio QP 的多期和经济有效性验证。

### 2.2 ReLU-QP 2024

来源：
- DOI: https://doi.org/10.1109/ICRA57147.2024.10611249
- arXiv: https://arxiv.org/abs/2311.18056

已确认：

- 将 ADMM 精确重写为 weight-tied ReLU network；
- 面向 dense condensed MPC QP；
- 使用 PyTorch/JAX/Julia 等标准 dense GPU 工具链；
- 对中等以上 dense QP 有明显速度优势。

作者明确限制：

- 需要离线预计算 weight matrices，限制在线参数更新和非线性 SQP；
- 大量 penalty parameter 的权重会占用显存；
- 当前方法无法利用矩阵稀疏性；
- 在约束数非常多的问题上，相对 OSQP 的优势明显下降。

作者未来工作第一条：

- 让 ReLU-QP 更好地利用 sparsity。

对当前课题的含义：

- ReLU-QP 是 dense GPU QP 的强基线，但它不是 cuOSQP 的直接替代；
- 它证明了 dense QP 的 GPU 价值，同时明确暴露了“无法同时利用稀疏结构”的空隙。

### 2.3 OSQP 2020

来源：
- DOI: https://doi.org/10.1007/s12532-020-00179-2
- arXiv: https://arxiv.org/abs/1711.08013

已确认：

- 稀疏 KKT + QDLDL 直接分解；
- adaptive rho、Ruiz scaling、polishing、infeasibility detection；
- 对大规模稀疏 QP 非常成熟。

对当前课题的含义：

- cuOSQP 的稀疏优势来自 OSQP/PCG 路线；
- 当约束结构变得结构化稠密时，继续只做 CSR/CSC SpMV 优化不够；
- 需要改变约束的表示或求解机制，而不是只替换一个 GPU kernel。

### 2.4 ProxQP / PIQP / QPALM / qpSWIFT

来源：
- ProxQP: https://doi.org/10.15607/RSS.2022.XVIII.040
- PIQP: https://arxiv.org/abs/2304.00290
- QPALM: https://arxiv.org/abs/2010.02653
- qpSWIFT: https://doi.org/10.1109/LRA.2019.2926664

定位：

- ProxQP：强 proximal primal-dual CPU/GPU 基线；
- PIQP：高精度 proximal IPM，适合病态约束；
- QPALM：proximal augmented Lagrangian，接近非凸和 ill-conditioned 场景；
- qpSWIFT：实时稀疏 QP。

它们的重要性：

- 仅与 MOSEK 比较不足以证明方法有效；
- 至少需要 OSQP 和 ProxQP/PIQP 中的两个，才能判断扩展是否是 cuOSQP 特有的改进。

### 2.5 BPQP

来源：
- 本地全文，IEEE/arXiv 相关可微优化工作。

已确认：

- 将 KKT backward pass 重写为带 active-set 的 QP；
- 使用 first-order solver/OSQP 求解 backward problem；
- 强调稀疏、active-set、solution polishing 和非光滑优化结构；
- 应用示例包含 mean-variance portfolio optimization。

与当前课题的区别：

- BPQP 目标是 differentiable optimization layer 的 backward efficiency；
- 当前课题目标是完整 portfolio QP 的 GPU forward solve；
- BPQP 可作为 active-set 机制和可微扩展参考，但不是直接竞品。

### 2.6 Dykstra / SLOPE / screening

相邻工具：

- Dykstra：多凸集投影，但逐约束顺序执行会产生大量小 kernel；
- SLOPE/sorted L1：适合有序 L1 结构和部分稀疏惩罚；
- safe screening / active-set：可减少有效约束数，但需要严格有效性条件。

对当前课题的含义：

- 不能把“跳过 inactive row”直接当作新算法；
- 必须证明 cut 的有效性，或者明确声明是 heuristic approximation；
- 对 pair graph 和 downside rows，需要区分精确投影、约束生成和近似投影。

## 3. 真实缺口判断

本轮调查支持以下缺口，而不是“首次 GPU ADMM”：

> 对完整 portfolio QP 中由 pairwise L1 和 downside coupling 产生的
> 结构化稠密约束，设计一种既能保留 cuOSQP 稀疏/内存优势，又能在
> 真正 binding 的困难实例上有效利用 GPU 并行的求解扩展。

可能的差异维度：

1. 约束表示：不显式物化所有 pair rows；
2. active-set/constraint generation：只处理相关行，且有可验证停止条件；
3. 结构投影：利用 pair graph、排序 L1 或低秩结构；
4. GPU 执行：dense block、batched projection、kernel fusion 或 CUDA Graph；
5. 应用验证：多期 portfolio 和经济有效性。

## 4. 可证伪假设

H1. 对结构化稠密 pair/downside 约束，active-set/constraint generation
能在保持相同 gap/violation 的前提下，显著减少有效 halfspace 数。

H2. 将 pair graph 分解为低秩或可闭式投影块，可以减少 Dykstra sweep
和 kernel launch 数，而不牺牲精确性。

H3. cuOSQP 的主要瓶颈会从“稀疏 SpMV”转化为“约束投影调度”，因此
针对约束块的 GPU 布局比继续优化全局 SpMV 更重要。

H4. 在真正 binding 的实例上，结构扩展可以在 `n=500..2000` 范围内
取得稳定加速；若不能，则必须报告交叉点消失的原因。

H5. 求解器加速只有在经济指标上不造成明显退化时，才构成应用价值。

## 5. 下一步文献工作

在开始算法实现前，必须补齐：

1. 系统查找 cuOSQP 的后续论文、官方仓库和 issue；
2. 查找 dense GPU active-set QP 和 GPU IPM 的直接竞品；
3. 查找 QP screening / safe screening 的严格条件和复杂度；
4. 查找 pairwise L1、graph total variation、SLOPE 的精确投影算法；
5. 查找多期 portfolio downside risk 的 GPU/ADMM 实现；
6. 为每个候选方法写“最接近已有工作 + 剩余差异 + 可证伪实验”。

在完成这些工作前，不把任何技术路线写成确定创新点。

## 6. 第一轮广度清单

下列条目来自本地全文、已有项目综述和 AnySearch 摘要级检索。除标 A 外，
本轮只用于建立研究地图，不作为最终创新性判断。

| 方向 | 论文/工作 | 证据 | 与本课题关系 | 当前处理 |
|---|---|---:|---|---|
| GPU ADMM QP | Schubiger et al. 2020 | A | cuOSQP 原始路线 | 已精读 |
| sparse QP | Stellato et al. 2020, OSQP | A/B | cuOSQP 的算法和稀疏 KKT 基础 | 已精读 |
| dense GPU ADMM | Bishop et al. 2024, ReLU-QP | A | dense GPU QP 的强基线 | 已精读 |
| block QP ADMM | qpBAMM 2025 | B | block-structured parallel ADMM，最接近新增方向 | 摘要精读，待全文 |
| proximal QP | ProxQP 2022 | B | proximal primal-dual 基线 | 待全文 |
| proximal IPM | PIQP 2023 | B | 高精度/病态 QP 基线 | 待全文 |
| AL QP | QPALM 2022 | B | nonconvex/ill-conditioned QP 参考 | 待全文 |
| real-time sparse QP | qpSWIFT 2019 | B | 实时稀疏 QP 参考 | 待全文 |
| differentiable QP | BPQP | A | active-set backward、portfolio application | 已精读 |
| differentiable QP | OptNet 2017 | B | batched GPU QP layer | 待全文 |
| differentiable QP | cvxpylayers 2019 | B | canonicalization + implicit differentiation | 待全文 |
| ADMM layer | ADMM-based QP layer 2021 | B | fixed-point implicit differentiation | 待全文 |
| ADMM acceleration | Anderson-accelerated ADMM 2019 | B/C | 固定点加速，可能改善慢尾收敛 | 待全文 |
| hardware QP | RSQP 2023 | C | 用结构编码定制 QP datapath | 待全文 |
| batch QP | lqp_py | C | batch box-constrained ADMM | 待全文 |
| projection | Dykstra 1983/1994 | B | 本项目的 z-update 基础 | 待全文 |
| projection rate | Dykstra-type convergence 2024 | C | 收敛率和误差界 | 待全文 |
| pairwise L1 | Generalized Fused Lasso 2014 | B | graph pairwise difference penalty | 待全文 |
| sorted L1 | SLOPE / sparse portfolio | B | pair penalty 的结构化近端 | 待全文 |
| portfolio economics | Sparse and Stable Markowitz 2009 | B | 经济指标和滚动回测模板 | 待全文 |
| risk parity | generalized risk parity ADMM | B | portfolio + ADMM 应用 | 待全文 |
| multi-period | nonconvex multi-period mean-variance | B | `N>1` 建模和实验协议 | 待全文 |
| screening | safe screening for SVM/QP works | C | 相关工作显示 screening 可用于大规模结构化优化 | 待全文 |
| GPU framework | ExaTron / Newton-ADMM / parallel ADMM | C | GPU/分布式优化参考 | 待全文 |
| hardware/specialized | neuromorphic QP 2024 | C | 非传统结构求解器，低相关 | 暂缓 |

## 7. 精读候选名单

第一轮筛选出以下 10 篇作为优先精读对象：

1. **Schubiger et al. 2020, cuOSQP**
   - 目的：精确识别 cuOSQP 的数据布局、PCG、Jacobi、rho 更新和未来工作。
   - 产出：可直接扩展的代码位置和不能声称的创新。

2. **Stellato et al. 2020, OSQP**
   - 目的：理解稀疏 KKT、scaling、polishing、终止条件和 infeasibility detection。
   - 产出：统一精度与公平基线协议。

3. **Bishop et al. 2024, ReLU-QP**
   - 目的：理解 dense GPU ADMM 的优势、预计算限制、sparsity 限制和 MPC 场景。
   - 产出：dense GPU 基线和应该避免重复的贡献。

4. **qpBAMM 2025**
   - 目的：核对 block-structured QP、parallelizable ADMM 是否已经覆盖当前设想。
   - 产出：最接近的直接竞品和剩余差异。

5. **ProxQP 2022**
   - 目的：确定 proximal QP 在 dense/sparse 和 warm-start 场景的强基线。
   - 产出：至少一组 CPU/GPU proximal baseline。

6. **PIQP 2023**
   - 目的：理解高精度、ill-conditioned QP 的现代基线。
   - 产出：精度门槛和失败状态的正确写法。

7. **BPQP**
   - 目的：提取 active-set、KKT 重构和 end-to-end portfolio 实验协议。
   - 产出：判断 forward solve 与 backward solve 的边界。

8. **Dykstra-type convergence 2024 / Dykstra 原始工作**
   - 目的：获得收敛速率、误差界和多凸集投影的可证明性质。
   - 产出：约束分组/自适应停止的理论基础。

9. **Generalized Fused Lasso 2014**
   - 目的：研究 pairwise difference penalty 是否可以转为图割/参数化投影。
   - 产出：pairwise L1 的精确或结构化近端候选。

10. **Multi-period portfolio optimization with ADMM / risk budgeting**
    - 目的：确认多期状态、交易/风险和回测协议。
    - 产出：从 solver-level 扩展到经济有效性验证的合理边界。

下一阶段先精读 1--4，并同步获取 5--10 的全文；只有完成最近工作核对后
才开始实现算法。

## 8. 2026-09-27 广度补充检索

本轮补充检索使用 OpenAlex 的 title/abstract 检索和本地已缓存全文，
目标是扩大研究版图而不是立即宣称创新。证据标记：

- **A**：本地有全文或完整 HTML，并核对了算法、实验或限制；
- **B**：有摘要、元数据和公开页面，足以判断方向关系；
- **C**：只用于发现可能相关的方向，不能作为否定或肯定新贡献的唯一依据。

### 8.1 新增检索族

1. GPU ADMM、dense GPU QP、GPU MPC；
2. GPU/硬件主动集、interior-point、sequential quadratic programming；
3. active-set、constraint generation、warm start、safe screening；
4. graph fused lasso、pairwise difference penalty、total-variation projection；
5. downside-risk、risk parity、cardinality、transaction-cost 和 multi-period portfolio；
6. ADMM 多块收敛、operator splitting 和结构化解分裂。

检索结果中，真正可能改变项目路线的不是“再换一个 GPU kernel”，
而是以下三个问题：

- 能否只对 violated rows 做精确约束生成，而不把 `n^2` 个 pair/downside
  row 都交给每次 Dykstra sweep；
- 能否利用完整图的排序结构和前缀和，避免显式扫描所有 pair 项；
- 如果 binding rows 太多，是否能证明 grouped/blocked 更新仍保持精确，
  或者明确把它降级为带误差审计的近似算法。

### 8.2 直接竞品与定位

| 工作 | 证据 | 已确认内容 | 对本课题的结论 |
|---|---:|---|---|
| Schubiger et al. 2020, cuOSQP | A/B | 稀疏 ADMM + GPU PCG；future work 提到统一内存、多 GPU、更高效线性代数 | 不能宣称首次 GPU ADMM；必须把差异落在 portfolio 的 pair/downside 结构 |
| Stellato et al. 2020, OSQP | A | operator splitting、稀疏 KKT、scaling、polishing、终止条件 | 作为精度、不可行性和公平基线协议的主参考 |
| Bishop et al. 2024, ReLU-QP | A | dense GPU ADMM、MPC、预计算权重、明确不能利用 sparsity | 是 dense 对照，不是原课题的直接替代；可借鉴其批量实验和计时口径 |
| qpBAMM 2025 | B | block-structured optimal-control QP，改为 box-QP + linearized-dynamics projection；官方摘要已核验，IEEE 全文仍待核验 | 是最接近“结构决定 splitting”的路线，但目标结构不是 portfolio complete graph |
| ProxQP 2022/2025 | B | proximal primal-dual、dense/sparse、warm start | 至少作为 CPU/GPU proximal 基线之一 |
| PIQP 2023 | B | proximal IPM、ill-conditioned、无 LICQ 要求 | 高精度/病态基线和失败边界参考 |
| QPALM 2020 | B | proximal augmented Lagrangian、Newton、稀疏因子更新 | 第二阶基线与病态问题对照 |
| WarpMPC 2026 | C/B | large-batch GPU ADMM、unrolled LDLT、MPC | 说明 GPU ADMM 仍在快速演化；需要确认是否覆盖 sparse-memory advantage |

### 8.3 方法参考而非直接竞品

| 方向 | 代表工作 | 证据 | 可借鉴内容 | 当前边界 |
|---|---|---:|---|---|
| 图 fused lasso | graph-fused lasso、generalized fused lasso | B | pairwise difference 的图结构、分割/路径算法、PVM/ADMM 对照 | complete graph 与 general graph 的复杂度不同，不能直接照搬 |
| safe screening | sparse-group lasso gap-safe screening | B | 用对偶 gap 做安全的约束/特征剔除 | 必须证明对当前 QP 的可行性和停止条件，不能把“当前 slack 很小”当安全筛选 |
| ADMM 多块 | multi-block ADMM survey/convergence | B | block splitting、收敛条件和并行边界 | 标准 Dykstra 的顺序语义不能被无证明的 block update 替换 |
| Dykstra-type convergence | 2024 Dykstra-type rate | B | 投影误差、收敛率和停止条件 | 当前实现仍缺少投影级误差证书 |
| differentiable QP | BPQP、ADMM layers | A/B | active-set、KKT 隐式微分、portfolio 应用 | 目标不同，暂不进入主线 |
| portfolio ADMM | risk parity、cardinality ADMM | B | 约束建模、交替求解和真实数据评价 | 多数工作优化不同的 portfolio 目标，不可直接宣称同一问题 |
| multi-period trading | convex multi-period framework | B | rolling-window、交易成本、风险和评价协议 | 经济指标是验证层，不是 solver 性能结论 |

### 8.4 精读优先级修订

精读集从“10 篇并列”改为三层：

**P0：决定能不能做、做了是否已有覆盖**

1. Schubiger et al. 2020, cuOSQP；
2. Stellato et al. 2020, OSQP；
3. Bishop et al. 2024, ReLU-QP；
4. qpBAMM 2025（必须先取得全文）；
5. ProxQP 和 PIQP 中至少一篇全文。

**P1：决定具体算法路线**

6. graph-fused lasso / generalized fused lasso；
7. safe screening 或 constraint generation 的严格版本；
8. Dykstra-type convergence 与 projection error；
9. BPQP 的 active-set/KKT 处理边界；
10. multi-period convex portfolio framework。

**P2：只作背景，不进入主线**

- 通用 differentiable QP layer；
- 与 portfolio 无关的 FPGA/神经形态/hardware QP；
- 只比较求解时间、不报告 gap/violation 的加速结果；
- 无法取得全文且只依赖博客或二手摘要的工作。

### 8.5 本轮结论

当前最可行的差异仍然是：

> 在保留 cuOSQP 稀疏/内存优势的同时，对完整 portfolio QP 的
> pairwise L1 与 downside coupling 做可审计的结构化处理。

但这个差异必须具体落实到至少一个可测机制：

- 精确 constraint generation；
- pairwise/downside row 的排序-前缀和评估；
- 保持顺序 Dykstra 语义的 row-batch/persistent kernel；
- 在 binding rows 很多时才启用的、单独审计的近似分组策略。

仅实现 CUDA Graph、仅把 kernel 合并、或仅报告 inactive-row 加速，
都不足以作为最终方法贡献。
