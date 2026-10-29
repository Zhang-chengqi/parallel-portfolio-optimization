# 实验结果与报告一致性审计

更新时间：2026-10-30

唯一有效正式批次为实验代码提交
`16b9de2625848c5f550f0b275d76078b6d39683e` 产生的六个 run。完整环境、
命令和字段映射见 [`../REPRODUCIBILITY.md`](../REPRODUCIBILITY.md)。

## 1. 可进入报告的结果

| run id | 报告用途 | 验证状态 |
|---|---|---|
| `conformance_16b9de2` | 五约束模型小规模一致性 | 严格 verifier 通过 |
| `main_16b9de2` | MOSEK、原始 cuOSQP、改进 cuOSQP 主对比 | 严格 verifier 通过 |
| `persistent_16b9de2` | sequential/persistent launch 消融 | 严格 verifier 与 audit 通过 |
| `multiperiod_16b9de2` | `N=1/3` 多期一致性 | 严格 verifier 与 audit 通过 |
| `binding_16b9de2` | cut-required 实例的 exact constraint generation | 严格 verifier 与 audit 通过 |
| `graph_16b9de2` | CUDA Graph replay 消融 | 严格 verifier 与 audit 通过 |

本地快照位于 `results/formal/16b9de2/`，不进入 Git。跨批次审计为
`cluster_audit_16b9de2.md`。

## 2. 报告必须保留的负结果

- 主实例原始 cuOSQP 在 20,000 次迭代后状态为
  `maximum iterations reached`；
- 原始 cuOSQP 的有效运行数为 `0/1`，最大 violation
  `1.158e+04`，相对 gap `5.849e+03`；
- 因此 `131.6163 s` 只表示失败前的运行时长，不能用于声明速度或质量；
- 时间结论必须保留有效运行数、失败数和 95% CI；
- shared-node 单批次时间差不能写成稳定 wall-clock 加速。

## 3. 当前正式数值

主实例 `n=1000, N=1`：

| 方法 | 有效运行 | 时间 | violation | 相对 gap |
|---|---:|---:|---:|---:|
| MOSEK | 10/10 | `43.238615 s` | `6.301e-15` | 0 |
| 原始 cuOSQP | 0/1 | `131.6163 s` | `1.158e+04` | `5.849e+03` |
| 改进 cuOSQP | 10/10 | `2.145654 s` | `2.287e-14` | `7.511e-09` |

两轮 constraint generation 累计：

- sequential launch `302,640`；
- persistent block launch `660`；
- CUDA Graph replay `66`，图内仍执行 `302,640` 个 halfspace 节点。

## 4. Binding 判定

`cut_required` 只表示在移除完整 downside group (5) 后得到的 relaxed MOSEK
解上，至少一条原始 downside 行满足 `slack < -active_tol`。

- `active` 和 `near_active` 不能代替 `violated`；
- `cut_required` 不等于 wall-clock speedup；
- 两个正式 binding 实例的 cut fraction 均为 `0.4`；
- `N=1` 第 0 轮违反 8 行，加入 8 行后第 1 轮违反 0 行；
- `N=3` 第 0 轮违反 24 行，加入 24 行后第 1 轮违反 0 行。

## 5. 历史材料效力

- 旧 `d94d6d4` 批次不能作为当前证据；
- `283b1c6` 的 main 批次因 slack 分解 residual 固定为 `2e-4` 而无效；
- `6efde7c` 的 Graph profile 缺少 `sweeps`，不能进入最终报告；
- 历史批次只用于解释问题演进，不替换正式结果。

## 6. 复现图表

```bash
python scripts/plot_report_figures.py
```

脚本只读取 `results/formal/16b9de2/`。PDF/SVG 与正文 PDF 不纳入 Git。
