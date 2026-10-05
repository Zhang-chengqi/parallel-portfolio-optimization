# Local Acceptance Report

> 历史文档：本文件记录 2026-09-30 的本地验收状态，其中的测试数、页数与
> 批次引用均已过期。当前状态请以 `REPRODUCIBILITY.md` 与
> `report/result_audit.md` 为准。

日期：2026-09-30

## 1. 目标映射

| 用户目标 | 本地状态 | 证据 |
|---|---|---|
| 完成 GPU QP/ADMM 与相邻方法广度调查 | 已完成第一轮 | `docs/literature_survey.md`、`docs/deep_reading_notes.md` |
| 筛选精读论文 | 已完成 P0/P1/P2 分层 | cuOSQP、OSQP、ReLU-QP、qpBAMM 摘要、ProxQP/PIQP 定位 |
| 设计并本地实现 cuOSQP 扩展 | 已实现主路径 | exact constraint generation、row metadata、persistent sweep |
| 模型 conformance | 已通过本地测试 | 五约束、非均匀系数、多期 row mapping、objective/slack |
| 工程重构与运行门禁 | 已完成主要入口 | `scripts/run_all.py`、`verify_run.py`、`experiments/registry.py` |
| 测试 | 已通过 | 全量 Python 回归与 `compileall` |
| 审计 | 已有本地审计和集群审计器 | `report/result_audit.md`、`scripts/audit_cluster_results.py` |
| 报告重写 | 已建立中文完整正文并编译 | `report/report_v2.tex`、`report/report_v2.pdf` |
| 集群同步与验证方案 | 当时等待干净提交后执行 | strict manifest、CUDA provenance、binding suite |

## 2. 本地已证明

- `build_full5` 忠实保留原始五约束模型，并支持逐资产、逐 pair、
  逐 period 系数；
- 非均匀 `kappa_dev`、`kappa_pair`、`a4pair`、`a5pair` 已接入目标
  和约束；
- constraint generation 支持多期 G-row 映射；
- active/near-active/violated/inactive 的定义分离；
- exact persistent halfspace sweep 保持原行顺序和 correction 语义；
- persistent profile 要求 `halfspace_kernel_launches == sweeps`；
- Python/CUDA binary、sidecar、row-plan 和 profiling schema 有测试；
- 全量 Python 回归 `136 passed`，`compileall` 和 `pyflakes` 通过；
- persistent 与 multiperiod profile 的 runner dry-run 通过；
- graph 与 binding profile 的 runner dry-run 通过；
- 中文报告已编译为 20 页，日志无 Overfull 和 Underfull；
- 源码指纹和 Git 状态必须在最终干净提交上重新记录；
- v4 persistent run 通过 `verify_run.py`，launch 从 50,400 降到 12,600，
  但 solver process wall time 为 `21.828367 -> 21.769230 s`，比值仅
  `1.002717`；v3 的单次 `1.64x` 结果未被复现；
- v4 multiperiod `N=1/N=3` run 均通过完整模型与统一精度门禁。

## 3. 历史集群验证

- v4 CUDA 源码实际编译；
- persistent 与 sequential 的真实时间和 launch 对比；
- `N=1` 与 `N=3` 的目标、gap、violation 和失败状态；
- MOSEK 与 cuOSQP 的正式目标值、gap 和 violation 对照；
- 当前仍不支持一般 dense-active 加速、wall-clock speedup 或经济收益结论。

## 4. 明确未纳入主实验

- 权重空间 downside projection 目前只是 `O(n^2)` CPU reference；
- 不把 inactive-row screening 写成一般 dense downside 加速；
- 不把单 GPU persistent sweep 写成多 GPU；
- 不把旧 full5 快照和人工拼接数据写成当前结果；
- 不把 Fama-French 校准实验写成真实交易表现。

## 5. 本地验收命令

```bash
python -m pytest -q
python -m compileall -q portfolio scripts experiments tests
python -m pyflakes portfolio scripts experiments tests
python scripts/run_all.py --profile persistent --dry-run
python scripts/run_all.py --profile multiperiod --dry-run
python scripts/run_all.py --profile graph --dry-run
python scripts/run_all.py --profile binding --dry-run
pdflatex -output-directory=report -interaction=nonstopmode \
  -halt-on-error report/report_v2.tex
```

## 6. 集群验收

```bash
bash scripts/cluster_validate.sh "$PWD" 0
```

验收必须同时满足：

- persistent、multiperiod、graph、binding 四个 run 的严格
  `verify_run.py` 通过；
- manifest 记录 `git_dirty=false`、CUDA 构建 recipe 和二进制哈希；
- 审计文件生成；
- persistent profile consistency 通过；
- multiperiod 步骤无 timeout、missing pair 或 accuracy failure；
- binding suite 每个 `(n,N)` 至少有一个 `included_downside >= 1` 的成功结果。
