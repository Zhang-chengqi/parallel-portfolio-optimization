# 项目状态

**状态：** `completed`

**当前阶段：** 第三轮交付审计整改完成

**最后更新：** 2026-10-30 Asia/Shanghai

**计划文件：** [2026-10-29-full5-portfolio-qp-completion.md](superpowers/plans/2026-10-29-full5-portfolio-qp-completion.md)

**代码基线：** 远程 `main` 的 `ab053f86457563c420e0b37747c1ed63590feeec`

**当前分支：** `codex/full5-completion`

**最终实验代码提交：** `8923fc50bcb301873cb147c530ac687d1eb40ccc`

**正式结果绑定提交：** `dd53c09`（`docs: bind final results to 8923fc5 formal runs`）；后续交付审计提交以远端 HEAD 为准

**远端分支 HEAD：** 状态回填提交之后以 `git rev-parse origin/codex/full5-completion` 为准

**当前活动任务：** 无

**当前阻塞：** 无

## 阶段检查表

- [x] Phase 0：基线与工作区保护
- [x] Phase 1：可复现性门禁与 Windows 兼容
- [x] Phase 2：模型 conformance 与实例协议
- [x] Phase 3：MOSEK、原始 cuOSQP 和改进 cuOSQP
- [x] Phase 4：正式实验矩阵
- [x] Phase 5：集群环境与免交互执行
- [x] Phase 6：报告重写与数据绑定
- [x] Phase 7：最终验收与清理

## 第二轮复审后整改

- [x] 时间标准差改为样本标准差 `ddof=1`
- [x] 每次 GPU 运行独立检查原始 violation 和相对 gap
- [x] 报告主结果改为 `formal_values.tex` 数值宏
- [x] 删除旧 MOSEK `43.24 s`
- [x] 明确 MOSEK 与 cuOSQP 的计时范围不同
- [x] 记录 Windows/Python/CUDA 兼容环境
- [x] 重跑六个正式 run
- [x] 回填新 CI、run id、报告和审计

## 第三轮交付审计

- [x] 计划文档清除本机绝对路径、个人目录和账号信息，改用占位符或 `$HOME`
- [x] 阶段时间图增加纵向间距，修复相邻数值标签拥挤
- [x] 重新生成图表并重编译 29 页报告
- [x] 重跑本地 `201` 个测试、编译检查、正式数值一致性检查
- [x] 重跑六个正式快照 strict verifier 与跨批次 audit
- [x] 复核远程 Git 树不含报告 PDF、生成图和 results 快照

## 第一轮复审后整改

- [x] full5 默认 solver 窗口统一为 240 个月
- [x] raw CSV 和 canonical comparison 记录并校验 `months`
- [x] 95% CI 使用 Student t
- [x] 六类 profile 使用静态 required-step 契约
- [x] 清理测试 NumPy 标量化告警
- [x] 清理报告中的 inactive-only 误述
- [x] 不再把无效批次 `2e-4` 残差写成正式结果
- [x] 更新集群验证说明为六个 run
- [x] 重新生成六个正式 run
- [x] 更新报告、图、复现附录和结果审计

## 正式实验环境

| 项目 | 值 |
|---|---|
| 操作系统 | Ubuntu 20.04.6 LTS |
| 内核 | Linux 5.15.0-139-generic |
| CUDA | 12.2.91 |
| 驱动 | 535.183.01 |
| GPU | 8 x RTX 4090，24564 MiB/卡 |
| Python | 3.10.21，Conda `dyan` |
| NumPy / SciPy | 1.26.4 / 1.15.3 |
| MOSEK | 11.2.4 |

## 正式 run

| run id | 结果 |
|---|---|
| `conformance_8923fc5` | n=5/10/20、N=1/3 全部完成 |
| `main_8923fc5` | MOSEK、原始 cuOSQP、改进 cuOSQP |
| `persistent_8923fc5` | sequential/persistent |
| `multiperiod_8923fc5` | N=1/3 |
| `binding_8923fc5` | N=1/3 cut-required |
| `graph_8923fc5` | CUDA Graph |

六个 run 均通过严格 verifier；跨批次 audit 为
`cluster_audit_8923fc5.md`。

外部 run root：`/home/zcq/runs/dyan`

本地快照：`results/formal/8923fc5/`，被 `.gitignore` 排除。

## 正式结果

主实例 `n=1000,N=1,months=240`：

- MOSEK：10/10 有效，`98.949124 s`，t-CI
  `[71.820711, 126.077537]`，violation `2.455e-08`。
- 原始 cuOSQP：0/1 有效，`max_iter`，`437.358700 s`，
  violation `3.122e+03`，gap `4.915e+03`。
- 改进 cuOSQP：10/10 有效，`3.292288 s`，t-CI
  `[3.226679, 3.357897]`，violation `2.287e-14`，
  gap `2.820e-06`。
- 观测时间比中心值 `30.05`，端点范围 `[21.39, 39.07]`；两者计时范围不同，
  不声明同口径稳定加速。

两轮约束生成：

- sequential halfspace launch：`242,400`；
- persistent block launch：`600`；
- CUDA Graph replay：`60`；
- Graph 图内节点：`242,400`。

Binding：

- N=1：8 行加入后违反归零；
- N=3：24 行加入后违反归零；
- 最大 violation 均为 `3.015e-08`。

## 最近验证

- 本地 pytest：`201 passed`
- 本地 `compileall`：通过
- 本地正式数值宏一致性：通过
- 本地六快照 strict verifier：6/6 通过
- 本地跨批次 audit：通过
- 本地 `git diff --check`：通过
- 集群 preflight：通过
- 集群正式批次：完成
- 集群 pytest：`201 passed`
- CUDA 12.2 single/double 构建：通过
- 六个 run 的 strict verifier：通过
- 集群 audit：通过
- 本地六快照 strict verifier：通过
- 绘图脚本 pyflakes：集群通过
- 图源预检：0 fail
- PDF：29 页，无 Overfull、undefined reference 或缺图
- `report.tex`：UTF-8 with BOM
- `git diff --check`：通过

## 产物

- 详细计划：`docs/superpowers/plans/2026-10-29-full5-portfolio-qp-completion.md`
- 复现附录：`REPRODUCIBILITY.md`
- 结果审计：`report/result_audit.md`
- 正文源：`report/report.tex`
- 正文 PDF：`report/report.pdf`
- 图源：`scripts/plot_report_figures.py`
- 本地结果：`results/formal/8923fc5/`

## 证据规则

- 报告数字只来自 `8923fc5` 的六个正式 run。
- 原始 cuOSQP 的失败样本必须保留。
- 时间必须带有效运行数和 t-CI；单批次 A/B 不写成稳定加速。
- 不写入密码、SSH 私钥、二次验证码、MOSEK license 或个人信息。
- PDF、图和结果快照不推送到 GitHub。
