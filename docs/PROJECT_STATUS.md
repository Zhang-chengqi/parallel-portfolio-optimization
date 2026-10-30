# 项目状态

**状态：** `in_progress`

**当前阶段：** Post-audit remediation，重新冻结正式结果

**最后更新：** 2026-10-30 Asia/Shanghai

**计划文件：** [2026-10-29-full5-portfolio-qp-completion.md](superpowers/plans/2026-10-29-full5-portfolio-qp-completion.md)

**代码基线：** 远程 `main` 的 `ab053f86457563c420e0b37747c1ed63590feeec`

**当前分支：** `codex/full5-completion`

**实现工作树：** `E:\Desktop\大研\worktrees\full5-completion`

**正式实验代码提交：** `16b9de2625848c5f550f0b275d76078b6d39683e`

**最终文档内容提交：** `541973c`（`docs: finalize verified full5 report and reproducibility`）

**远端分支 HEAD：** 以 `git rev-parse origin/codex/full5-completion` 为准

**当前活动任务：** 以 240 个月窗口和新 CI/verifier 门禁重跑六个正式 run

**当前阻塞：** 无。集群 `manage` 和无交互 GPU 节点跳转已验证；正式批次已经完成。

## 阶段检查表

- [x] **Phase 0：基线与工作区保护**
- [x] **Phase 1：可复现性门禁与 Windows 兼容**
- [x] **Phase 2：模型 conformance 与实例协议**
- [x] **Phase 3：MOSEK、原始 cuOSQP 和改进 cuOSQP**
- [x] **Phase 4：正式实验矩阵**
- [x] **Phase 5：集群环境与免交互执行**
- [x] **Phase 6：报告重写与数据绑定**
- [x] **Phase 7：最终验收与清理**
  - [x] 六份运行 manifest 和严格 verifier
  - [x] 跨批次 audit
  - [x] 结果快照与四张图
  - [x] 去 AI 味后三遍 XeLaTeX，28 页
  - [x] 最终 pytest、compileall、pyflakes、diff 检查
  - [x] 创建文档/报告内容提交 `541973c`
  - [x] 状态回填提交
  - [x] 推送 `codex/full5-completion`
  - [x] 推送 `codex/full5-completion`
  - [x] 删除临时文件

## 正式实验环境

| 项目 | 值 |
|---|---|
| 操作系统 | Ubuntu 20.04.6 LTS |
| 内核 | Linux 5.15.0-139-generic |
| CUDA | 12.2.91 |
| 驱动 | 535.183.01 |
| GPU | 8 x RTX 4090，24564 MiB/卡，计算能力 8.9 |
| Python | 3.10.21，Conda `dyan` |
| NumPy / SciPy | 1.26.4 / 1.15.3 |
| PyTorch | 2.2.2 |
| MOSEK | 11.2.4 |
| CMake | 3.29.0 |

## 正式 run

| run id | 结果 | 验证 |
|---|---|---|
| `conformance_16b9de2` | n=5/10/20、N=1/3 全部完成 | 严格 verifier 通过 |
| `main_16b9de2` | MOSEK、原始 cuOSQP、改进 cuOSQP | 严格 verifier 通过 |
| `persistent_16b9de2` | sequential/persistent 两轮约束生成 | verifier 与 audit 通过 |
| `multiperiod_16b9de2` | N=1/3 多期链路 | verifier 与 audit 通过 |
| `binding_16b9de2` | N=1/3 cut-required 闭环 | verifier 与 audit 通过 |
| `graph_16b9de2` | 66 次 Graph replay | verifier 与 audit 通过 |

外部 run root：`/home/zcq/runs/dyan`

本地快照：`results/formal/16b9de2/`，被 `.gitignore` 排除。

## 最近验证

- 正式代码提交 `16b9de2` 在集群 clone 中工作区干净。
- 远端 `pytest`：`190 passed`。
- CUDA 12.2 single/double 构建：通过。
- 项目指纹：`2bd8017f91bc17779228cb8556fde384eb3edb23765297c441a8a6268cbd22c9`。
- 六个 run 均通过：

```bash
python scripts/verify_run.py "$RUN_ROOT/<run_id>" \
  --require-clean-git \
  --require-build-provenance \
  --require-external-run-root
```

- 跨批次 audit：`cluster_audit_16b9de2.md`，无 profile invariant 错误。
- `A_i=max(var(r_i),1e-12)I` 与 `v=u=w0` 实例协议有 conformance test。
- 非对角正定风险矩阵敏感性覆盖 n=20/100、N=3。
- `sync_decomposition_kernel` 修复了 round 0 的 `2e-4` equality 固定残差。
- Graph profile 在 `16b9de2` 中记录 `sweeps`、`graph_replays` 和
  `graph_chunk_sweeps`。
- 本地最终 `pytest`：`190 passed`，12 条既有 NumPy 标量化弃用警告。
- 本地 `compileall`：通过。
- 绘图脚本在集群 `dyan` 环境执行 `pyflakes`：通过。
- 图源预检：11 pass、3 个可接受 warning、0 fail。
- `git diff --check`：通过。
- 正文 UTF-8 with BOM，A4 28 页；日志无 Overfull、undefined reference
  或缺图，仅两处轻微 Underfull。
- `temp_file/` 中提取脚本、PNG 预览和页面渲染已删除。

## 正式结果摘要

主实例 `n=1000,N=1`：

- MOSEK：10/10 有效，`43.238615 s`，
  CI `[42.857233, 43.619997]`，violation `6.301e-15`。
- 原始 cuOSQP：0/1 有效，`max_iter`，`131.6163 s`，
  violation `1.158e+04`，gap `5.849e+03`。
- 改进 cuOSQP：10/10 有效，`2.145654 s`，
  CI `[2.139969, 2.151339]`，violation `2.287e-14`，
  gap `7.511e-09`。
- 同批次观测时间比中心值：`20.15`。

约束生成两轮累计：

- sequential halfspace launch：`302,640`；
- persistent block launch：`660`；
- CUDA Graph replay：`66`，图内节点仍为 `302,640`。

Binding：

- N=1：第 0 轮违反 8 行，加入后第 1 轮违反 0 行；
- N=3：第 0 轮违反 24 行，加入后第 1 轮违反 0 行；
- 两档最终最大 violation 均为 `3.015e-08`。

## 最近产物

- 详细计划：`docs/superpowers/plans/2026-10-29-full5-portfolio-qp-completion.md`
- 复现附录：`REPRODUCIBILITY.md`
- 结果审计：`report/result_audit.md`
- 正文：`report/report.tex`，UTF-8 with BOM
- 正文 PDF：`report/report.pdf`，28 页，最终三遍 XeLaTeX 已完成
- 图源：`scripts/plot_report_figures.py`
- 正式图：`report/figures/*.pdf`、`*.svg`，不进入 Git
- 本地结果：`results/formal/16b9de2/`，不进入 Git

## 复审后整改

- [x] 默认 full5 收益窗口从 120 个月统一为 240 个月
- [x] `full5_comparison.csv` 增加 `months` 字段并校验三种方法一致
- [x] 95% CI 改用 Student t 区间
- [x] 六类正式 profile 使用静态 required-step 契约
- [x] 清理测试中的 NumPy 标量化告警
- [ ] 提交整改代码并冻结新的实验 commit
- [ ] 在集群重跑 conformance、main、persistent、multiperiod、binding、graph
- [ ] 更新报告数值、复现附录和最终状态

## 证据规则

- 报告数字只来自 `16b9de2` 的六个正式 run。
- 原始 cuOSQP 的失败样本必须保留，不能从表格、图或统计中删除。
- 时间必须带有效运行数和 CI；单批次 A/B 不写成稳定 wall-clock 加速。
- 不写入密码、SSH 私钥、二次验证码、MOSEK license 或个人信息。
- 正文 PDF、图 PDF/SVG 和结果快照不推送到 GitHub。
