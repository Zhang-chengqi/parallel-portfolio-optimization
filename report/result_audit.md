# 实验结果与报告一致性审计

更新时间：2026-10-30

当前唯一有效的正式批次来自实验代码提交
`8923fc50bcb301873cb147c530ac687d1eb40ccc`。六个 run 均使用 240 个月
full5 solver 窗口，并通过严格 verifier 和跨批次 audit。完整环境、命令和
字段映射见 [`../REPRODUCIBILITY.md`](../REPRODUCIBILITY.md)。

## 1. 正式 run

| run id | 报告用途 | 验证状态 |
|---|---|---|
| `conformance_8923fc5` | 五约束小规模一致性 | strict verifier 通过 |
| `main_8923fc5` | MOSEK、原始 cuOSQP、改进 cuOSQP | strict verifier 通过 |
| `persistent_8923fc5` | sequential/persistent 消融 | verifier 与 audit 通过 |
| `multiperiod_8923fc5` | `N=1/3` 多期一致性 | verifier 与 audit 通过 |
| `binding_8923fc5` | cut-required constraint generation | verifier 与 audit 通过 |
| `graph_8923fc5` | CUDA Graph replay | verifier 与 audit 通过 |

本地快照：`results/formal/8923fc5/`，不进入 Git。

## 2. 主实例结果

`n=1000,N=1,months=240`：

| 方法 | 有效运行 | 时间 | violation | 相对 gap |
|---|---:|---:|---:|---:|
| MOSEK | 10/10 | `98.949124 s` | `2.455e-08` | 0 |
| 原始 cuOSQP | 0/1 | `437.358700 s` | `3.122e+03` | `4.915e+03` |
| 改进 cuOSQP | 10/10 | `3.292288 s` | `2.287e-14` | `2.820e-06` |

95% 区间使用 Student t：

- MOSEK：`[71.820711, 126.077537]`；
- 改进 cuOSQP：`[3.226679, 3.357897]`；
- 观测均值比：`30.05`，端点比值范围 `[21.39, 39.07]`；
- 该范围不是配对 A/B CI，且两种计时范围不同，不能写成同口径稳定加速。

原始 cuOSQP 仍是 `max_iter` 无效解，必须保留在表和图中。
改进 cuOSQP 的 `valid_runs=10` 已由每次运行独立重算原始 violation 与 relative
gap，而不是只统计 solver 返回的 `converged`。

## 3. 执行布局

两轮 constraint generation 累计：

- sequential halfspace launch `242,400`；
- persistent block launch `600`；
- CUDA Graph replay `60`；
- Graph 图内 halfspace 节点累计执行数仍为 `242,400`。

该批次 solver-process 时间：

- sequential `6.438600 s`；
- persistent `5.971964 s`；
- Graph `6.178404 s`。

这些是单批次观测，不作为稳定 wall-clock 加速。

## 4. Binding 与多期

两个 binding 实例的 cut fraction 均为 `0.4`：

- `N=1`：第 0 轮违反 8 行，加入 8 行后第 1 轮违反 0；
- `N=3`：第 0 轮违反 24 行，加入 24 行后第 1 轮违反 0；
- 两档最大 violation 均为 `3.015e-08`。

多期 `N=1/3` 都通过精度门禁，新增 downside 行均为 0，只支持模型与运行
链路一致性。

## 5. 证据规则

- 报告数字只来自 `8923fc5` 的六个正式 run；
- `months=240` 在 raw CSV 和 canonical comparison 中记录并校验；
- CI 使用样本标准差和 `t.ppf(0.975, runs-1)`；
- verifier 对六类正式 profile 使用静态 required-step 映射；
- 原始 cuOSQP 的失败样本不能删除；
- `c52b4c8` 因总体标准差和旧报告数字问题退为历史批次；
- 旧 `16b9de2` 批次因 120 个月窗口和旧 CI 方法退为历史；
- PDF、实验图和 results 快照不进入 Git。
