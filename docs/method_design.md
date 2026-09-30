# Method Design: Dense-Structured Portfolio QP

日期：2026-09-27

## 1. 代码证据

当前 `full5_gpu_solver.cu` 的 z-update 对每一个 halfspace 行启动一个 CUDA
block。对 `n` 个资产，halfspace 数为 `n+2`，因此每个 Dykstra sweep
需要 `n+2` 次 kernel launch。

当前 profiling 已显示：

- `n=1000`：downside 投影约占 74%；
- halfspace 行包含约 `n^2` 个非零；
- downsides 的逐行 kernel 数量随 `n` 线性增长；
- pair graph 和 downside coupling 使约束在语义上仍然是结构化稠密的。

因此主要问题不是显存，也不是单纯的 SpMV 吞吐，而是：

> 约束表示和逐行串行投影的成本随资产数快速增长。

## 2. 候选方法

### M1. Sorted-order pairwise representation

对单期权重 `w`，当前 downside 行包含：

```text
sum_{j != i} neg(w_j - w_i)
    = sum_{j != i} max(0, w_i - w_j)
```

如果先对权重排序，并构建前缀和，则全部资产上的负部 pair sum 可以在
`O(n log n)` 预处理和 `O(n)` 查询内得到，而不是每次重新扫描 `O(n^2)`
pair rows。

可进一步用于：

- 快速计算 downside row 的 dot product 和 slack；
- 生成 active-set 诊断；
- 作为不显式存储完整 q-row 矩阵的结构化评估器；
- 为后续自定义 projection operator 提供排序/前缀和原语。

风险：

- 排序变化意味着 row 的梯度方向也会变化；
- 还需要证明或验证如何把它转化为精确 projection，而不能只加速检查。

### M2. Active-set / constraint generation

保留完整模型，但求解时只维护被违反或有证据需要的 downside rows。

- Round 0 解不含 downside 的 relaxation；
- 对完整行计算 slack；
- 只把违反行加入 active set；
- 重解直到无违反或达到最大轮数。

风险：

- 如果困难实例所有行都 active，则退化为 full solve；
- 必须区分“near-active”和真正 negative slack；
- 需要有限终止条件和数值容差。

### M3. Blocked Dykstra / grouped projection

按 pair graph、period 或独立 block 对行分组，减少串行 kernel 数。

风险：

- 标准 Dykstra 对约束集顺序更新，简单 grouping 会改变数学语义；
- 如果采用 Jacobi/POCS 平均投影，必须作为近似算法单独验证；
- 需要逐轮投影误差和最终 gap/violation 的联合门禁。

### M4. Hybrid sparse/dense execution

- 稀疏/box/equality 块继续走 cuOSQP 的 PCG 和结构化 projection；
- 结构化 dense blocks 使用排序、batched rows 或专门的 dense kernel；
- 根据 `n`、有效约束数、density 自动选择路径。

这是与 ReLU-QP 的 dense-only 路线和 cuOSQP sparse-only 路线最明显的差异。

### M5. GPU implementation improvements

- 对相同行结构进行 batched projection；
- 用 segmented reduction 处理多行；
- 用 CUDA Graph 减少固定 launch 开销；
- 在 profiling 证明有收益后再做 persistent kernel。

Kernel 改动是工程贡献，不能单独替代算法贡献。

## 3. 方法选择

第一阶段主方法：

> **M1 + M2**：用 sorted-order/prefix-sum 表示 pair/downside 结构，
> 结合可验证的 active-set/constraint generation，减少有效行数和每行评估成本。

第二阶段候选：

> **M3 + M4**：在 hard instance 中若 active rows 无法显著减少，则研究
> blocked Dykstra、结构 splitting 或 hybrid sparse/dense execution。

GPU kernel 优化（M5）由 profiling 决定，不提前承诺。

## 4. 可验证假设

- H1：sorted-order 评估与当前显式 q 变量模型在浮点容差内一致；
- H2：在 truly binding 的实例上，active-set 可以减少有效 row 数和投影时间；
- H3：如果所有行都 active，M1 仍能降低 row evaluation 和内存访问成本；
- H4：任何分组/近似投影都必须报告每轮投影误差，而不能只看最终 objective；
- H5：方法只有在统一 gap/violation 门槛下才允许与 MOSEK 比较。

## 5. 第一步实现

先实现不含求解器副作用的纯 Python 结构原语：

1. `pairwise_negative_sums(w)`；
2. `pairwise_absolute_sum(w)`；
3. `downside_expression_from_weights(w, v, ...)`；
4. 与现有 `downside_slacks` 的随机一致性测试；
5. 暴力 `O(n^2)` 参考实现测试。

这一步不改变现有求解路径，只建立未来结构化 projection 的正确性基础。

当前实现状态：

- `structured_pairwise.py` 已完成并被测试；
- `downside_slacks` 已改为稀疏矩阵-向量乘；
- `row_selection.py` 已统一 active/near-active/violated 的定义；
- `halfspace_projection.py` 已提供 CPU reference row-generation projection，
  并验证了真实 full5 downside rows 上的可行性；
- `full5_constraint_generation.py` 已改用该统一诊断模块；
- CG round CSV/JSON 现在同时记录 active、near-active、inactive 和
  violated，便于判断 screening 是否真正减少有效 rows；
- `row_groups.py` 已建立唯一 row-range 元数据，避免 Python、测试和
  未来 CUDA 接口重复维护行布局；
- constraint-generation JSON 已写入版本化 row-group schema，并通过
  JSON round-trip 测试；
- `export_problem` 已支持 sidecar metadata，记录 A-row 与 G-row 的
  original/exported 编号以及 active filtering 后的 row-group 映射；
- constraint-generation 每轮把 export metadata 写入 summary，确保
  active row 的来源可追溯；
- `profiling.py` 已定义 CUDA profile 的稳定解析 schema，并接入
  constraint-generation 每轮 JSON；
- `problem_binary.py` 已实现 FUL8 binary 的 Python reader，并覆盖
  float32/float64 round-trip；
- export metadata 现在包含每行 nnz；
- `row_kernel_plan.py` 已生成 CUDA row-kernel 所需的 group、
  original/exported row id 和 batch 划分；
- `halfspace_projection.py` 已提供 batch simulator，验证 batch
  划分不改变 Dykstra 的顺序投影结果；
- constraint-generation 每轮已把 row-kernel batch plan 和
  `--row-batch-size` 写入 JSON；
- row-kernel plan 已增加 schema validator、JSON round-trip 和缺字段拒绝；
- round CSV writer 已显式忽略 JSON-only metadata，避免 runtime
  `DictWriter` extra-field 崩溃；
- cross-module contract test 发现并修复 N>1 时约束 (2)/(3) 的
  G-row 组缺失，row plan 现在覆盖这些跨 period 行；
- constraint-generation 支持 `--row-plan-dir`，每轮可选写出
  CUDA 可直接读取的 binary row plan；
- active-set 状态机已覆盖新增行、去重、收敛、无新增和轮数上限；
- constraint-generation 已改用 `ActiveSetState`，每轮记录
  `stop_reason`，移除了手写 active-set 分支；
- final JSON 已记录完整 `active_set_history`，可逐步审计 active set
  变化；
- 仍待实现：将 row-generation projection 转成 CUDA row-kernel 版本、
  对照 blocked/approximate projection，并做 profiling-driven kernel 优化。

## 6. 文献驱动后的实现决策（2026-09-27）

### 6.1 保留的主线

1. **完整模型不可替换**：优化对象仍是 `sol_constraints.pdf` 的五类约束。
2. **精确约束生成保留**：只在原始 row 被违反时加入 active set，重解完整
   模型，直到无违反或触发明确停止条件。
3. **顺序 Dykstra 的数学语义保留**：row-batch 和 persistent kernel 只改变
   执行方式，不把 row 更新变成 Jacobi/POCS。
4. **排序结构作为结构原语保留**：`pairwise_negative_sums` 继续用于
   row 评估、诊断和后续隐式表示研究。

### 6.2 新增的执行路径

`FULL5_PERSISTENT=1` 时，CUDA 使用一个持久 block，在同一 kernel 中按
原 `j=0..nh-1` 顺序完成全部 halfspace Dykstra row 更新：

- correction `p[k]` 仍按 CSR nonzero 保存；
- 每个 row 内仍使用 block reduction 计算 `g'y - h`；
- 每个 row 完成后才进入下一 row；
- 数学结果应与逐 launch 版本一致；
- 是否更快必须由集群上的同实例 profiling 决定。

该路径的定位是减少 host launch 和 schedule 开销，不是新的投影算法。

### 6.3 暂不进入主线的路线

- 直接把 complete graph 改成 dense GPU QP：会丢失 cuOSQP 的稀疏/内存
  优势，且与 ReLU-QP 直接重叠；
- 把全部 downside rows 同时投影：这是 Jacobi/POCS，不是标准 Dykstra；
- 仅根据当前 slack 跳过 row：inactive row 的 correction 可能非零，
  不能作为一般精确算法；
- 可微 QP layer、多 GPU 数据并行和 differentiable simulation：
  与当前 solver 主线可控性不足，暂放后续。

### 6.4 下一个待验证的结构化机制

最有继续价值的候选是：

> 用排序和前缀和隐式计算 complete graph 上的
> `sum_{j != i} neg(w_j - w_i)`，并研究它能否进入
> violation screening 或 exact row projection，而不显式扫描 `O(n^2)`
> pair 项。

进入主实现前必须给出：

1. 与显式 q-row 的逐行、逐容差一致性测试；
2. correction 的存储和更新规则；
3. row 顺序改变时的重排代价；
4. 由于 downside row 是 piecewise-linear 而不是简单线性 row，
   逐次投影的 active-set 更新是否有限终止；
5. 若只能用于 screening，就诚实限定为 screening，不冒充 projection。

当前已落地的纯结构原语：

- `pairwise_negative_sums`：全部 downside pair 项的排序-前缀和评估；
- `downside_row_linearization`：单条 downside row 的值、亚梯度和
  `||g||^2`，并已用数值差分和 tie 子梯度测试；
- `project_downside_row`：单条 downside row 在权重空间的精确参考投影。
  它枚举 strict-active 前缀和 tied plateau，解 2x2 KKT 方程并选择最小
  距离候选；已通过随机 KKT 条件和回归样例测试。
- `project_downside_row_with_reference`：把原约束 (5) 的
  `a_i neg(v_i-w_i)` 与 pair coupling 合并后的完整单-row 权重空间
  投影参考；覆盖 reference active/inactive/boundary 和 pair
  strict/tie/remaining 状态，已通过随机 KKT 测试。
- `project_downside_rows_dykstra`：按原 row 顺序对全部 downside sets
  执行标准 Dykstra，保存每行 correction；它是权重空间非线性投影的
  CPU reference，不是 Jacobi/POCS 近似。
- `full5_constraint_generation` 不再硬编码 `N=1`；base G rows 和
  downside row 映射从 export metadata 自动生成，已支持多期问题。

单-row 投影的当前复杂度是 `O(n^2)`，多-row Dykstra 是 CPU reference。
它们目前定位是数学参考和
tie/边界验证，不是最终 GPU kernel。尚未接入 CUDA projection；连接前
必须先解决：

1. 如何把参考投影降到适合 GPU 的 `O(n log n)` 或 segmented-scan；
2. correction vector 在权重空间如何存储和更新；
3. 当前 lifted q 表示与权重空间非线性投影之间如何保持一致；
4. 若无法保持 lifted 语义，就需要形成一套明确标注的新 splitting，
   而不是偷偷替换原 Dykstra row；
5. 完整投影的 reference-loss/boundary/tie 状态仍有数值容差边界，
   必须先补齐大规模随机与病态实例测试。

### 6.5 与相邻工作的边界

- 相对 cuOSQP：新增的是完整 portfolio 的 pair/downside 结构适配；
- 相对 ReLU-QP：保留 sparse/structured 表示，不走 dense condensed 路线；
- 相对 graph fused lasso：目标是约束投影/约束生成，不是直接做统计去噪；
- 相对 ProxQP/PIQP：保留 cuOSQP 的 ADMM/GPU 路线，并接受它们作为基线；
- 相对 BPQP：优化对象是 forward QP，而不是可微 backward problem。
