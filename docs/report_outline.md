# Report Rewrite Outline

日期：2026-09-27

## 1. 目标叙事

报告主线必须围绕一个问题展开：

> 稀疏 cuOSQP 在完整 portfolio QP 的 pairwise L1 和 downside 约束上
> 会遇到什么结构性问题，如何针对该问题扩展 cuOSQP，以及扩展在
> 精度、规模、运行时间和经济有效性上的真实边界是什么。

不再按时间顺序罗列每次实验，也不把通用 GPU QP 生态写成主线。

## 2. 目标结构

### 1. Introduction

- 资源分配中的多期 portfolio QP；
- 原始 `sol_constraints.pdf` 的五类约束；
- cuOSQP 的稀疏优势与 pairwise/downside 稠密约束的冲突；
- 本文贡献；
- 明确边界：不是通用 GPU QP 首次实现。

### 2. Related Work

只保留四组：

1. OSQP/cuOSQP：稀疏 ADMM、GPU PCG；
2. ReLU-QP/dense GPU QP：dense 路线的优势与限制；
3. ProxQP/PIQP/QPALM/qpSWIFT：proximal/IPM/实时基线；
4. active-set、Dykstra、screening、pairwise L1/graph penalty。

每组结尾必须写“与本文的差别”，不能只做文献摘要。

### 3. Problem and Model Conformance

- 原始最大化目标；
- 约束 (1)--(5)；
- 辅助变量与 QP 等价形式；
- `A_i`、alpha、r、budget 的语义；
- 映射到 `full5_problem.py`；
- 模型 conformance tests。

### 4. Structured-Dense Bottleneck

- 当前导出后的 halfspace 与 nnz；
- 每个 halfspace 一个 block 的 kernel launch；
- downside/pair-L1/Dykstra 的 profiling；
- near-active、active、violated 的定义；
- 解释为什么这不是单纯显存问题。

### 5. Method

候选内容按实验证据逐层展开：

1. sorted-order pair representation；
2. active-set / constraint generation；
3. blocked 或 approximate projection（只有在有对照和收敛证据时写入）；
4. GPU row-kernel / CUDA Graph / batched reduction；
5. 复杂度、有限终止条件、误差和风险。

每一项都写：

- 精确定义；
- 与已有工作的差别；
- 是否保持精确性；
- 需要的消融实验。

### 6. Experiments

分为四组，不要混在一起：

1. **Correctness / conformance**
   - 原模型、QP 导出、目标值、五类约束；
   - MOSEK vs cuOSQP 目标 gap、violation。

2. **Bottleneck and ablation**
   - full rows；
   - inactive-row screening；
   - active-set generation；
   - sequential halfspace launches vs exact persistent-block sweep；
   - CUDA Graph replay；
   - `N=1/3` 且在 relaxed MOSEK 解上确有 violated downside rows 的
     cut-required suite；
   - blocked/sorted representations；
   - fp32/fp64、box merge、CUDA Graph。

3. **Performance and scaling**
   - 相同源码、相同集群负载、配对运行；
   - `n=500,750,1000,1500,2000`；
   - MOSEK、OSQP、ProxQP/PIQP 中至少两个基线；
   - 中位数、均值、95% CI、失败率、峰值显存。

4. **Economic validation**
   - `N=1,3,6,12`；
   - rolling window；
   - 年化收益、波动、Sharpe、最大回撤、换手率和有效持仓数；
   - 明确 Fama-French 数据不是真实交易结论。

### 7. Results and Discussion

- 哪些结论有统计支持；
- 哪些只有单次探索；
- 方法在哪些结构上有效；
- 交叉点在哪里；
- 失败和数值不稳定如何发生；
- binding 实例与 inactive 实例的结论必须分开；
- 报告只引用干净 commit、CUDA build provenance 和通过严格
  `verify_run.py` 的 manifest-backed run；
- 与最近工作的差异。

### 8. Limitations

- portfolio model 是原始课题模型，不是标准 Markowitz；
- 现有数据规模和区间有限；
- active-set 可能退化为 full solve；
- approximate projection 不等价于原 Dykstra；
- GPU 型号、集群负载和编译器版本影响；
- 多 GPU 目前可能是数据并行，不等于单实例并行。

### 9. Conclusion

只回答三个问题：

1. cuOSQP 为什么在结构化稠密约束上失效；
2. 本文扩展做了什么；
3. 在什么条件下它值得使用。

## 3. 现有材料的去向

进入主线：

- `full5_problem.py` 和 conformance tests；
- `full5_gpu_structured.py` 的结构化导出；
- `full5_constraint_generation.py`；
- `row_selection.py`、`structured_pairwise.py`、`halfspace_projection.py`；
- 同环境配对性能实验；
- 经济回测。

进入 appendix 或 archive：

- 早期通用 7 类问题大表；
- 不相关的 PyADMM/ReLU-QP/FPGA 或旧结论；
- 未绑定 manifest 的历史结果；
- 无法追溯时间数字；
- 已被当前模型纠正的前版公式。

## 4. 长度建议

- 课程/大研报告：20--30 页；
- 应用型会议论文：8--12 页正文；
- 期刊版本：12--18 页正文加附录。

任何超出目标的篇幅优先移到 appendix，而不是继续膨胀正文。

## 5. 报告验收条件

- 每个正式数字对应 run id、CSV、manifest；
- 每项贡献对应消融和最近工作；
- 结论不超出统计和模型证据；
- LaTeX 编码、引用和图表全部可复现；
- 旧报告归档，不覆盖历史证据。
