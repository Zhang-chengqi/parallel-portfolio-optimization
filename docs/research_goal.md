# Research Goal: cuOSQP for Dense-Structured Portfolio QP

> 历史文档：本文件是 2026-09-27 的研究计划与阶段记录，其中的测试数、
> 页数和批次引用均已过期。当前状态请以 `REPRODUCIBILITY.md` 与
> `report/result_audit.md` 为准。

日期：2026-09-27

## 0. 课题边界

本项目的固定核心来自导师要求：

1. 学习和掌握 `cuosqp`；
2. 求解 `../论文相关/sol_constraints.pdf` 中的投资组合优化问题；
3. 在相同精度和统计协议下与 MOSEK 对比。

允许的扩展是：

> 针对完整 portfolio QP 中 pair/downside 约束导致的“结构化稠密”问题，
> 改进 `cuosqp` 的数值算法、投影、数据布局和 GPU 执行方式。

不允许把课题改写成与原始 portfolio QP 无关的通用 GPU QP 求解器，
也不允许用其他模型替代 `sol_constraints.pdf` 的主模型。

## 0.1 执行协议

本项目必须按以下顺序持续执行：

1. 先完成文献调查和研究定位，明确已有工作、真实缺口和可检验假设；
2. 再完成本地代码重构、算法实现、单元测试、数据 schema 和运行门禁；
3. 本地全部通过后，才一次性给用户集群同步和测试命令；
4. 集群结果返回后，统一审计、更新报告，而不是边写代码边手工拼接结果；
5. 除非遇到无法自行解决的外部依赖，不要求用户重复执行中间步骤。

在本地代码闭环前，不要求用户同步集群，不启动正式集群实验。

## 0.2 当前阶段

- [x] 第一轮广度文献调查和候选清单；
- [x] 形成最近工作矩阵和真实缺口；
- [x] 完成第一轮广度筛选与 P0/P1 方法定位；
- [~] qpBAMM 全文逐页精读（当前为摘要与官方页面核验，不影响本地主路径）；
- [x] 建立模型 conformance tests 和方法设计；
- [x] 本地实现结构化 pair 评估、active-set 诊断和 CPU row-generation projection 参考；
- [x] 完成报告重写大纲和历史材料分流；
- [x] 建立 canonical row-group 元数据和 active row 诊断输出；
- [x] 建立 row-group JSON schema 并写入正式 run summary；
- [x] 建立 export sidecar metadata 和 A-row→G-row 映射；
- [x] 建立 profiling JSON schema 并接入 constraint-generation；
- [x] 建立 FUL8 binary round-trip reader 和 dtype 校验；
- [x] 建立 row-kernel batch plan 与 nnz metadata；
- [x] 固化 CUDA binary / sidecar / row-plan / profiling 接口规范；
- [x] 建立 row-batch 顺序投影 CPU simulator；
- [x] 将 row-kernel batch plan 接入 constraint-generation 输出；
- [x] 完成 row-kernel plan JSON validator 与错误路径测试；
- [x] 修复 CSV 与 JSON 双输出 schema 分离问题；
- [x] 修复 N>1 约束 (2)/(3) 的 G-row metadata 与 row plan 覆盖；
- [x] 建立 C++ 可直接读取的 binary row-plan v1 和 round-trip 测试；
- [x] 将 per-round binary row-plan 输出接入 constraint-generation；
- [x] CUDA Phase A：可选读取 row-plan、校验并打印摘要；
- [x] CUDA Phase B：只读 row-screening 诊断 kernel；
- [x] CUDA/Python screening stop_reason 语义对齐；
- [x] 建立 full exported G 的 Python reconstruction 与 screen count 对比；
- [x] 将 screen-count mismatch 设为硬失败门禁；
- [x] 补齐约束 (1)/(2)/(3) 的逐行 conformance tests；
- [x] 建立 exact active-set 状态机和边界测试；
- [x] 将 constraint-generation 切换到统一 active-set 状态机；
- [x] 将 active-set 每轮状态历史写入正式 JSON；
- [x] 建立 CUDA 构建 recipe、架构和二进制哈希 provenance；
- [x] 建立 cut-required downside 扫描与自动 binding suite；
- [x] 将 sequential、persistent、CUDA Graph 三种后端接入正式 runner；
- [x] 本地实现、重构、测试和审计；
- [x] 一次性集群同步与验证方案已准备，等待本地冻结后执行。

### 0.3 第一轮广度检索记录（2026-09-27）

本轮已经完成：

- 用 OpenAlex title/abstract 检索扩展了 GPU ADMM、GPU/硬件主动集、
  screening、多块 ADMM、graph fused lasso、risk parity/cardinality、
  multi-period portfolio 和 2024--2026 GPU MPC；
- 结合本地已缓存的 cuOSQP、OSQP、ReLU-QP、BPQP、PIQP、OptNet 等
  全文/HTML，区分 A/B/C 证据；
- 将精读对象压缩为 P0/P1/P2 三层，P0 不是“读得多”，而是决定课题
  是否仍有真实缺口：
  1. Schubiger 2020；
  2. OSQP 2020；
  3. ReLU-QP 2024；
  4. qpBAMM 2025 全文；
  5. ProxQP 或 PIQP。

本轮得到的硬结论：

- 通用 GPU ADMM、dense GPU QP、proximal QP、可微 QP 都已经有成熟工作；
- 当前可辩护的差异仍限定在完整 portfolio QP 的
  pairwise L1 与 downside coupling；
- 文献没有直接给出“完整图 + 逐资产 downside 行”在 cuOSQP
  ADMM/Dykstra 框架中的现成结构化投影；
- 但这也意味着必须自己证明机制，而不是把“结构化”三个字当贡献。

下一批 P0 文献动作：

1. 取得 qpBAMM 全文并核对它的 splitting、block 定义和实验；
2. 精读 ProxQP/PIQP 的精度与失败状态协议；
3. 对 graph fused lasso、safe screening、Dykstra convergence
   各写一页“可迁移公式 + 不可迁移条件”；
4. 把上述结论回写到 `docs/method_design.md`，再决定是否新增
   排序前缀和隐式 row 机制。

### 0.4 结构化投影原型记录（2026-09-27）

本轮把“隐式 row”推进到可验证的数学原型：

- `downside_row_linearization`：单 row 的值、亚梯度、平方范数；
- `project_downside_row`：pair-only downside row 的权重空间精确投影
  参考，显式枚举 strict-active prefix 和 tied plateau；
- 该参考实现是 `O(n^2)`，用于验证 tie/KKT 和后续 GPU 算法的正确性，
  不是最终性能实现；
- `project_downside_row_with_reference` 已把原约束 (5) 的
  `a_i neg(v_i-w_i)` 与 pair coupling 合并到完整单-row 投影参考，
  覆盖 reference 和 pair 的 active/inactive/tied/boundary 状态；
- `project_downside_rows_dykstra` 已实现完整的顺序 Dykstra
  correction 参考，验证多个 downside sets 的权重空间组合投影；
- 该完整投影仍只是 `O(n^2)` CPU 参考，尚不能直接接入正式 CUDA solver。

另外，`build_full5` 现在支持逐资产、逐 pair 和逐 period 的
`kappa_dev`、`kappa_pair`、`a4`、`a4pair`、`a5`、`a5pair` 系数，
并保留旧标量调用；`original_objective`、`downside_slacks_structured`
和非均匀 pair conformance tests 已同步更新。

constraint generation 也已去掉 `N=1` 硬编码：base G rows 和 downside
row 映射现在从 per-round export metadata 自动生成，多期 `N>1` 的
metadata/row-mapping 测试已通过。

当前 local evidence：

- 结构化 pair 投影测试和原 convex row 的 KKT 条件通过；
- 全量 Python 回归 `136 passed`；
- `compileall` 通过；
- CUDA persistent kernel 已在集群运行中编译和运行；隐式投影仍未
  接入主性能路径。

### 0.5 Persistent 正式 profile（2026-09-27）

已完成本地 runner 闭环：

- `full5_gpu_structured` 和 `full5_constraint_generation` 新增
  `--persistent`、`--profile`；
- Python 只为 CUDA 子进程注入
  `FULL5_PERSISTENT=1`、`FULL5_PROFILE=1`；
- persistent 模式缺少 profile 字段或
  `halfspace_kernel_launches != sweeps` 时直接判失败；
- `experiments/registry.py` 和 `scripts/run_all.py` 新增 `persistent`
  profile，成对运行 sequential 与 persistent 两个正式步骤；
- 该 profile 的 Python/registry 测试已经通过，但 CUDA 编译和真实运行
  仍必须在集群完成。

## 1. 最终目标

形成一个以 `cuosqp` 为方法主体、以完整 portfolio QP 为应用对象的研究成果：

> 识别 `cuosqp` 的稀疏结构假设在 pairwise/downside 密集约束上的失效机制，
> 提出可验证的结构化扩展，使其能够在部分原来不适合的 dense-structured
> QP 上保持精度，并在明确的结构区间内获得可重复的性能改善；最终给出
> 与 MOSEK 的公平比较、失败边界和可复现实验。

结果是以下三种层级之一：

1. 本科大研合格成果：模型忠实、代码可复现、对比公平、结论有边界；
2. 应用型论文：结构投影/约束生成/GPU 实现形成可描述的方法贡献；
3. 优化或科学计算论文：具备收敛性、复杂度或误差界，并扩展到大尺度。

当前优先级是 1，目标是 2；只有新增理论结果后再考虑 3。

## 2. 核心研究问题

1. `cuosqp` 在完整 portfolio QP 上具体卡在哪一部分：稀疏 PCG、KKT
   条件数、halfspace 数量、Dykstra 串行投影、内存访问还是 kernel launch？
2. pairwise L1 和 downside coupling 是否可以在不显式展开所有 pair rows
   的前提下精确或近似求解？
3. 对结构化稠密约束，应该选择 active-set/constraint generation、
   低秩/因子分解、批处理投影、结构化预条件器，还是混合策略？
4. 哪些实例能在保持完整模型可行的同时真正激活 pair/downside 约束？
5. 哪些性能改进可以与 MOSEK 在同一集群、同一源码指纹和统一精度门槛
   下稳定复现？
6. 求解器优势是否会转化为多期组合的经济有效性，还是只体现在计算层？

## 3. 贡献候选

### C1. 失效机制与问题结构分析

- 量化 pair graph 和 downside rows 对 `cuosqp` 各阶段的影响；
- 给出 halfspace 数、nnz、KKT 条件数、PCG 迭代和 Dykstra 迭代的关系；
- 明确“稀疏问题”与“结构化稠密问题”的分界，而不是只报总体 speedup。

### C2. 面向 dense-structured constraints 的 cuosqp 扩展

候选机制：

- 精确 active-set / constraint generation；
- 低秩、因子图、pair graph 或排序 L1/SLOPE 型投影；
- dense block projection 与 batched GPU kernels；
- 结构化预条件器、CUDA Graph、persistent kernel 或 kernel fusion；
- CPU/GPU 混合后端。

每一项都必须有消融实验，不能只作为实现细节列出。

### C3. 完整五约束 portfolio 的可复现基准

- 忠实实现 `sol_constraints.pdf`；
- 构造非退化的 binding pair/downside 实例；
- 统一 MOSEK、原始 `cuosqp` 和扩展 `cuosqp` 的精度与计时；
- 记录失败、不可行、最大迭代和数值不稳定情况。

### C4. 经济有效性与多期扩展

- rolling-window 回测；
- 年化收益、波动率、Sharpe、最大回撤、换手率和有效持仓数；
- `N=1,3,6,12` 多期设置；
- 将“求解器更快”和“组合更优”分开报告。

## 4. 必须实现的工程改造

### 4.1 单一结果链

- 所有正式结果写入仓库外 run root，默认 `~/runs/dyan/<run_id>/`；
- 每次运行生成 `manifest.json`、`state/*.json`、日志和原始 CSV；
- 报告中的每个数字都必须指向对应 run id 和原始文件；
- 禁止再用 `portfolio/results/`、`cuosqp/results/` 和人工拼接目录作为正式证据。

### 4.2 运行门禁

- 不允许 incomplete、accuracy failed 或缺失配对的结果静默返回成功；
- 默认 verify 应校验 manifest 中的全部正式步骤，而不是固定 main steps；
- 多 GPU 数据并行只能作为实验扩展，不能冒充单实例多 GPU；
- 性能结论必须同时带有效运行数、95% CI、gap 和 violation。

### 4.3 代码结构

目标结构：

```text
portfolio/
  core/                 问题、数据、常量和 schema
  solvers/              MOSEK、cuosqp 和基线封装
  methods/              结构投影、constraint generation、预条件器
  benchmarks/           可运行实验入口
experiments/
  registry.py           实验注册表
  runners/              正式 runner
scripts/
  run_all.py            总入口
  verify_run.py         结果审计
~/runs/dyan/<run_id>/
  portfolio/
  cuosqp/
  figures/
  logs/
  state/
  manifest.json
archive/legacy/         历史原型，不作为主线
docs/                   研究目标、审计和协议
```

重命名必须分阶段执行，不能破坏现有可运行路径。

## 5. 报告重写

当前 `report.tex` 约 43 页，包含历史实验、探索性基线和已经失效的结论，
不适合直接作为最终论文。目标不是机械删页，而是重新建立叙事：

1. 问题与原始约束；
2. 为什么稀疏 `cuosqp` 会遇到 dense-structured 困难；
3. 具体扩展方法；
4. 理论/复杂度/收敛性或明确的工程依据；
5. 公平基线与消融；
6. 经济有效性；
7. 失败边界与限制。

建议目标长度：

- 课程/大研报告：20--30 页；
- 应用型会议论文：8--12 页正文；
- 期刊论文：12--18 页正文加附录。

所有历史内容和失败实验移入 Appendix 或归档，不进入主线。

## 6. 文献与定位

现有文献已经覆盖：

- Schubiger et al. 2020：GPU ADMM QP；
- OSQP 2020：operator-splitting QP 和稀疏 KKT；
- ReLU-QP 2024：dense GPU ADMM/MPC；
- ProxQP、PIQP、QPALM、qpSWIFT：proximal、IPM 和实时 QP；
- Dykstra、SLOPE、screening 和 differentiable QP layers：相邻方法。

本地 PDF 核验补充：

- Schubiger et al. 2020 的结论明确把统一内存、多 GPU 和更高效的
  linear algebra implementation 列为 future work；原论文没有解决
  “结构化稠密约束如何保留稀疏 GPU 优势”。
- ReLU-QP 2024 明确承认自身不能利用矩阵稀疏性，且需要离线预计算
  权重矩阵；其 future work 第一条就是更好地利用问题稀疏性。
- BPQP 能通过 active-set 和 first-order solver 处理大规模约束，但目标
  是可微优化的 backward pass，不是完整 portfolio QP 的 GPU 前向求解。

因此候选研究缺口是：

> 如何在保留 cuOSQP 稀疏/内存受限优势的同时，对 portfolio QP 中
> 由 pairwise L1、downside coupling 产生的结构化稠密约束做精确或
> 可控近似的 GPU 求解。

本轮定位要求：

> 不宣称“首次在 GPU 上实现 QP/ADMM”，只宣称针对完整
> portfolio QP 中结构化稠密 pairwise/downside 约束扩展 `cuosqp`。

正式论文前需要完成：

- 对 Schubiger 2020 的未来工作逐条核对；
- 对 dense GPU QP、active-set/screening、pairwise L1 和 portfolio
  downside literature 做系统全文核验；
- 对每项贡献写出最接近的已有工作和剩余差异。

## 7. 当前完成与下一批任务

已完成：

- 修复多 GPU 结果合并门禁，缺失配对或 accuracy failure 会使外层失败；
- 增加正式单 GPU 10-seed box profile；
- 增加相应单元测试。

下一批 P0：

1. 按 `sol_constraints.pdf` 建立模型 conformance tests；
2. 冻结当前源码，生成正式的 MOSEK/cuosqp 对比快照；
3. 统一正式结果目录和 manifest/state；
4. 消除报告中无法追溯的 `42.759 -> 10.146` 和 `91.7 vs 102.793` 数字；
5. 把 box、constraint generation 和 dense-structured 扩展注册为独立实验。

下一批 P1：

1. 建立 dense-structured hard instance；
2. 做结构化约束机制的选择实验，而不是直接写实现；
3. 加入 OSQP、ProxQP/PIQP 中至少两个公平基线；
4. 设计多期和经济指标实验。

## 8. 完成标准

当以下条件全部满足时，目标才完成：

- 原始模型、代码和报告语义一致；
- 所有正式数字均可追溯到 manifest 和原始 CSV；
- 同一环境下的 MOSEK/cuosqp 对比可复现；
- 至少有一个真实 binding 的 dense-structured 实例；
- 至少有一种扩展方法有严格消融和边界结论；
- 经济指标与求解器指标分开报告；
- 报告压缩并重写为单一叙事；
- 已知失败、不可行和不适用的范围被明确写出。
