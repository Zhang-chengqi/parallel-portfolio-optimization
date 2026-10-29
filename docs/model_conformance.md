# Model Conformance: sol_constraints.pdf

日期：2026-10-29

本文件把原始材料中的完整 portfolio QP 与当前代码逐项对应。它不是最终
论文正文，而是实现和测试的验收依据。

## 1. 原始目标与优化方向

原始问题最大化：

```text
max_{w_i in R^N}  sum_i alpha_i . w_i - sum_i w_i^T A_i w_i
                  - sum_i a_i |w_i - v_i|
                  - sum_{i<j} b_ij |w_i - w_j|
```

当前实现以最小化形式等价表示：

```text
min  -sum_i alpha_i . w_i + sum_i w_i^T A_i w_i
     + sum_i kappa_dev_i |w_i - v_i|
     + sum_{i<j} kappa_pair_ij |w_i - w_j|.
```

设标准 QP 为 `min 0.5 x^T P x + q^T x`。代码因此使用：

- `P_i = 2 risk_gamma A_i`，并加入 `1e-8` 数值 ridge；
- `q_i = -alpha_i`；
- L1 分解变量在线性项中的系数为非负 `kappa_dev` 或 `kappa_pair`。

`kappa_dev` 和 `kappa_pair` 现在接受逐资产或逐 pair 系数，并在内部
规范化为：

- `kappa_dev_values`，形状 `(n_assets, periods)`；
- `kappa_pair_values`，形状 `(Pairs, periods)`。

旧标量调用保持兼容。

对应代码：

- `portfolio/solvers/full5_problem.py::build_full5`
- `portfolio/solvers/full5_problem.py::original_objective`

验收：

- 线性项使用 `alpha_values`；
- 二次项使用每个资产/时期的 `risk_matrices`；
- 两个 L1 项在精确分解下与目标值一致。

### 1.1 参考点与 `A_i` 的实例选择

题面在目标中使用 `v_i`，在约束 (4)--(5) 中使用 `u_i`，但没有规定两者的
数值关系。当前 lifted 布局只有一组共享的 `s_plus/s_minus` 偏差分解，因此
测试实例明确采用：

```text
v_i = u_i = w0 = (1/n, ..., 1/n),   i = 1, ..., n.
```

代码在问题字典中写入 `reference_policy="common_v_u"`，并分别返回 `w0`、
`v` 和 `u_ref`。报告不能把当前实现描述成已支持任意不同的 `v_i != u_i`；
若未来需要该扩展，应新增独立的 `z_plus/z_minus` 分解并同步修改 GPU
equality projection、binary schema 和全部 conformance tests。

题面也没有规定 `A_i` 的构造。主实验采用：

```text
A_i = max(var(r_i), 1e-12) I_N.
```

这是正半定对角选择，不是从原题推导出的唯一风险模型。敏感性实验另加
非对角正定矩阵；报告必须同时说明该选择。

## 2. 约束 (1)

```text
a_i^(1)(m) <= w_i(m) <= b_i^(1)(m),
i in {1,...,n}, m in {1,...,N}.
```

实例取 `w0_i=1/n`、`delta=max(0.10, 10/n)`，并使用
`a_i^(1)(m)=max(0,w0_i-delta)`、`b_i^(1)(m)=w0_i+delta`。

当前实现每条单变量边界都写入 `prob["A"]`，导出 CUDA 问题时会合并为
elementwise box bounds。

对应代码：

- `full5_problem.py` 的 per-period weight bounds；
- `full5_gpu_structured.py::export_problem` 的单变量 box 合并。

风险：

- 导出器合并边界后，Python `A` 与 CUDA box bounds 必须保持语义一致；
- 合并优化不能改变违反检查。

## 3. 约束 (2)

```text
a_i^(2) <= sum_{m=1}^N w_i(m) <= b_i^(2),  i in {1,...,n}.
```

当前实现为每个资产建立 cumulative weight bound，而不是全局
`sum_i sum_m w_i(m)=1`。

验收：

- 每个行的非零列为该资产在所有 period 的权重；
- 不把标准 Markowitz 全局预算混入原始模型。

## 4. 约束 (3)

```text
a_i^(3) <= sum_{m=1}^N r_i(m) w_i(m) <= b_i^(3),
i in {1,...,n}.
```

当前实现使用逐资产、逐时期的 `r[i,m]` 系数。

验收：

- 不把 `alpha_i` 定义成 `alpha*r_i`；
- 约束 (3) 的 `r_i` 只用于 return-contribution bounds。

## 5. 约束 (4)

### 4a. path deviation L1 ball

```text
sum_i a_i |w_i(m)-u_i(m)| <= T_1(m)
```

当前实现使用 `s_plus/s_minus` 分解：

```text
s_plus - s_minus = w - v
s_plus, s_minus >= 0
```

约束行限制 `sum(a4_i * (s_plus+s_minus)) <= path_budget`。

### 4b. pairwise deviation L1 ball

```text
sum_{i<j} a_ij |w_i(m)-w_j(m)| <= T_2(m)
```

两条预算对每个 `m in {1,...,N}` 分别成立。

当前实现使用 `q_plus/q_minus`，并在导出的 pair row 上限制
`sum(a4_pair*(q_plus+q_minus)) <= pair_budget`。

验收：

- 目标值、可行性检查都必须在原始 w 上恢复；
- 辅助变量不能只满足自身分解而违反原始 L1 约束。

## 6. 约束 (5)

```text
a_i neg(w_i(m)-u_i(m))
+ sum_{j != i} a_ij neg(w_j(m)-w_i(m))
<= S_i(m),  i in {1,...,n}, m in {1,...,N}.
```

其中：

```text
neg(z) = max(-z, 0)
```

因此 pair 项的方向是：

```text
neg(w_j-w_i) = max(w_i-w_j, 0)
```

对应代码：

- `full5_problem.py` 的 downside rows；
- `full5_problem.py::downside_slacks`；
- `full5_problem.py::downside_matrix`（稀疏矩阵行视图）；
- `portfolio/methods/structured_pairwise.py::pairwise_negative_sums`。

验收：

- `j>i` 使用 `q_plus(i,j)`；
- `j<i` 使用 `q_minus(j,i)`；
- structured evaluator 必须与逐 q 变量版本一致；
- active/near-active/violated 必须采用不同定义。

## 7. Lifted QP 布局

变量按以下顺序拼接：

```text
x = [w, s_plus, s_minus, q_plus, q_minus]

w       : n * N
s_plus  : n * N
s_minus : n * N
q_plus  : Pairs * N
q_minus : Pairs * N
Pairs   = n(n-1)/2
```

块内使用 period-major 顺序，例如 `w` 的第 `m` 期第 `i` 个资产位于
`m*n+i`。分解等式为：

```text
s_plus - s_minus = w - v
q_plus - q_minus = w_i - w_j,  i < j
s_plus, s_minus, q_plus, q_minus >= 0.
```

由于目标中两类 L1 系数均非负，固定 `w` 时最小化 `s_plus+s_minus` 或
`q_plus+q_minus` 会恢复精确绝对值。由于当前实例取 `v=u=w0`，同一组
`s_plus/s_minus` 同时用于目标 L1、约束 (4a) 和约束 (5)；这不是任取
`v_i != u_i` 时的通用布局。

返回字典中的行组顺序固定为：

```text
(1), (2), (3), s-equalities, q-equalities,
(4a), (4b), (5), [optional global budget], nonnegative bounds.
```

## 8. 当前测试覆盖

- pair 方向：`tests/test_full5_problem.py::test_downside_pair_direction_is_per_row`
- downside slack：`test_downside_slacks_at_reference_and_global_budget`
- active G row filter：`test_active_g_row_filter`
- structured pair sums：`tests/test_structured_pairwise.py`
- structured downside evaluator：`test_structured_slacks_match_q_variable_slacks_multi_period`
- 目标值显式公式：`test_original_objective_matches_explicit_formula`
- path/pair 预算行：`test_path_and_pair_budget_rows_match_explicit_decomposition`
- downside 行数/顺序：`test_downside_matrix_has_declared_rows`
- (1)--(3) 显式行矩阵：`tests/test_model_conformance.py`
- (4a)/(4b) 非均匀系数行矩阵：`tests/test_model_conformance.py`
- (5) 非均匀系数和 pair 方向：`tests/test_model_conformance.py`
- 公共参考点策略：`test_instance_protocol_records_common_reference_for_v_and_u`

## 9. 模型验收结论

当前代码已经覆盖原题五类约束，并新增强了：

- 约束 (1)/(2)/(3) 的逐行系数和边界 conformance test；
- `downside_slacks` 已改为稀疏矩阵-向量乘，避免 Python 双重循环；
- `structured_pairwise` 提供 `O(n log n)` pair 评估原语；
- 多期目标、path/pair 预算和 downside 行数均已有 conformance tests。
- 非均匀 `kappa_dev` / `kappa_pair` 已覆盖 QP 目标项和
  `original_objective` 的一致性；
- 非均匀 `a5_i` / `a5_ij` 已覆盖结构化 downside slack 的一致性。

仍需在后续阶段处理：

1. 对非标量 `alpha_i` 增加 MOSEK reference end-to-end 测试；
2. 非均匀 pair 系数的 GPU implicit row 目前仍不支持；
3. 非均匀 `a4pair` 的 row plan/profile 需要专门 conformance case；
4. 若研究扩展到 `v_i != u_i`，必须新增独立约束偏差变量及 GPU projection。
