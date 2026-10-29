# 项目状态

**状态：** `in_progress`

**当前阶段：** `Phase 4 / 8`

**最后更新：** 2026-10-29 16:00 Asia/Shanghai

**计划文件：** [2026-10-29-full5-portfolio-qp-completion.md](superpowers/plans/2026-10-29-full5-portfolio-qp-completion.md)

**代码基线：** 远程 `main` 的 `ab053f86457563c420e0b37747c1ed63590feeec`

**当前工作分支：** `codex/full5-completion`

**实现工作树：** `E:\Desktop\大研\worktrees\full5-completion`

**最终代码提交：** 尚未冻结

**当前活动任务：** Phase 4.2，执行集群 preflight 和正式实验矩阵

**当前阻塞：**

- 无 SSH 认证阻塞。`manage` 已可用 `BatchMode=yes` 免交互登录，GPU 节点可通过 `ssh -J manage zcq@node11` 免交互登录。
- 本地 `01` 别名指向的节点当前不可达；执行实验时使用 `-J manage` 跳转到一个在线 GPU 工作节点，不依赖该别名。

## 阶段检查表

- [x] **文档准备**
  - [x] 创建详细实施计划
  - [x] 创建项目状态文件
  - [x] 创建文档索引

- [ ] **Phase 0：基线与工作区保护**
  - [x] 创建独立工作树
  - [x] 复制计划与状态文件
  - [x] 记录基线 commit
  - [x] 完成基线测试

- [x] **Phase 1：可复现性门禁与 Windows 兼容**
  - [x] 修复 `nanosleep`
  - [x] 拒绝空步骤和未知筛选
  - [x] 拒绝 partial/invalid 结果
  - [x] 校验 launch/replay 不变量
  - [x] 扩展二进制 provenance

- [x] **Phase 2：模型 conformance 与实例协议**
  - [x] 固化原始五约束定义
  - [x] 固定 FF5 主实例
  - [x] 固定 multiperiod 和 binding 实例
  - [x] 记录 `A_i` 建模选择和敏感性实验

- [x] **Phase 3：求解器实现**
  - [x] MOSEK 参考求解器
  - [x] 原始 cuOSQP 基线
  - [x] exact constraint generation 改进
  - [x] persistent/Graph 执行消融

- [ ] **Phase 4：正式实验矩阵**
  - [x] 固定 comparison CSV/JSON schema
  - [ ] 运行 conformance
  - [ ] 运行 baseline
  - [ ] 运行 binding
  - [ ] 运行 ablation
  - [ ] 运行 repeat timing

- [ ] **Phase 5：集群环境**
  - [ ] 采集 Ubuntu/CUDA/Python/MOSEK/GPU 版本
  - [ ] 更新 README 和 preflight
  - [ ] 配置免交互 SSH
  - [ ] 验证外部 `RUN_ROOT`

- [ ] **Phase 6：报告**
  - [ ] 重排报告章节
  - [ ] 生成新表格和图表
  - [ ] 把失败结果如实写入
  - [ ] 完成 XeLaTeX 编译

- [ ] **Phase 7：最终验收与清理**
  - [ ] 冻结最终 commit
  - [ ] 通过全部本地测试
  - [ ] 通过正式集群验证
  - [ ] 清理临时文件
  - [ ] 更新最终状态

## 最近验证

Phase 0 已建立干净工作树，基线测试正在进行。已完成的基础审查证据：

- 远程 `origin/main` 已重新获取，并确认基线为 `ab053f86457563c420e0b37747c1ed63590feeec`。
- 已从 `origin/main` 创建 `codex/full5-completion`，工作树为 `E:\Desktop\大研\worktrees\full5-completion`；未修改原脏 `main` 或远程 review worktree。
- 详细计划和状态文件已复制到实现工作树；远程研究文档索引已保留并追加两个入口。
- 实现工作树 HEAD 为 `ab053f86457563c420e0b37747c1ed63590feeec`，分支为 `codex/full5-completion`。
- Phase 0 基线 `python -m pytest -q`：`146 passed`，12 条 NumPy 标量化弃用警告。
- Phase 0 基线 `python -m compileall -q portfolio scripts experiments tests`：通过。
- Phase 0 文档检查：三份文档均可按 UTF-8 读取，`git diff --check` 通过。
- Phase 1.1 TDD 红灯：`tests/test_platform_build.py::test_gpu_memory_wait_is_cross_platform` 因源码仍含 `nanosleep` 失败。
- Phase 1.1 绿灯：同一测试通过；`cuosqp/gpu/memory.cu` 改用 C++ 标准库 `std::this_thread::sleep_for`。
- Phase 1.1 Windows CUDA 13 smoke build：single 与 double 均成功，生成 `solver_cli` 和 `full5_gpu_solver`；只有 MSVC C4819 代码页警告。
- Phase 1.2 TDD 红灯：未知 `--only`、未知 `--group`、合法筛选空交集三种情况均返回空列表而不报错。
- Phase 1.2 绿灯：`tests/test_registry.py` 为 `18 passed`；合法 `smoke` dry-run 执行 4 个预期步骤，未知 `--only typo` 非零退出。
- Phase 1.3 TDD 红灯：GPU 行完成判定缺失，summary 不接受 argv/不返回失败码，verifier 缺失 CSV 与空正式步骤门禁。
- Phase 1.3 绿灯：`tests/test_registry.py` 为 `20 passed`，GPU/summary 测试为 `6 passed`，`compileall` 通过。
- Phase 1.4 TDD 红灯：profile 缺少统一的 sequential/graph launch-replay 判定，cluster audit 不因不变量不一致而失败。
- Phase 1.4 绿灯：`tests/test_profiling.py` 为 `12 passed`，`tests/test_cluster_audit.py` 为 `3 passed`。
- Phase 1.5 TDD 红灯：formal verifier 在 build metadata 缺少 `solver_cli_gpu` 时返回空错误列表。
- Phase 1.5 绿灯：`tests/test_provenance.py` 为 `4 passed`，`tests/test_registry.py` 为 `20 passed`。
- Phase 1.5 build metadata：`cuosqp/build/build_metadata.json` 已记录 `solver_cli_gpu`、`solver_cli_double`、`full5_gpu_solver_single`、`full5_gpu_solver_double` 的 variant、路径、大小与 SHA256。
- Phase 1 完整回归：`python -m pytest -q` 为 `159 passed`，12 条既有 NumPy 弃用警告；`compileall` 通过。
- Phase 2.1：已从 6 页 `sol_constraints.pdf` 核对目标、约束 (1)--(5)、P' 辅助变量和等价性证明。
- Phase 2.1：新增 `tests/test_model_conformance.py`，逐项断言 (1)--(3)、目标符号、(4a)/(4b)、(5) 的显式行矩阵。
- Phase 2.1 conformance 测试发现并修复 `u_ref` 被约束上界 `u` 覆盖的问题；当前实例明确记录 `reference_policy=common_v_u`、`v=u_ref=w0`。
- Phase 2.1 验证：`tests/test_model_conformance.py tests/test_full5_problem.py tests/test_full5_export.py` 共 `33 passed`；`compileall` 通过。
- Phase 2.2：`gen_ff1000.py` 改用局部 `numpy.random.RandomState(42)`，不再修改全局 RNG；重复生成内容一致。
- Phase 2.2 数据哈希（CRLF 规范化后的 SHA256）：`FF5_Monthly.csv=53585f1413618587a26066ffcf3ee73dc1478b0a6ce70c81ba41e767bd6db4be`；`ff1000_returns.csv=e9c7e07215b652795b49bdc5076b9b10b80ecdf75c2dadcb96ed7d87278f1630`。
- Phase 2.2：新增 `portfolio/data/instance_manifest.json` 与 `portfolio/instances.py`，固定 conformance、main n=1000、multiperiod n=100、binding n=20 的参数。
- Phase 2.2：新增 `conformance` profile，覆盖 n=5/10/20 与 N=1/3；`main` profile 的 MOSEK、原始 cuOSQP、GPU 和 timing 均读取同一 n=1000 参数。
- Phase 2.2 完整回归：`python -m pytest -q` 为 `172 passed`，12 条既有 NumPy 弃用警告。
- Phase 2.3：`binding_class_from_slack` 统一判定 `cut_required`；relaxed slack `-2e-4` 判为需要 cut，`+1e-6` 判为 none。
- Phase 2.3：非对角风险敏感性覆盖 n=20/100、N=3；每块 `A_i` 正定，目标块与 `P` 一致，参考点 zero violation。
- Phase 2.3：`report/result_audit.md` 已删除旧 `d94d6d4` 当前结论，只保留历史材料边界和新正式结果门禁。
- Phase 2 完整回归：`python -m pytest -q` 为 `174 passed`，12 条既有 NumPy 弃用警告；`compileall` 通过。
- Phase 3.1：`tests/test_mosek_reference.py` 验证 P 仅下三角、A 单次稀疏提交、变量自由界、辅助非负约束及 optimal/nonoptimal 返回契约；`4 passed`。
- Phase 3.2：原始 cuOSQP 基线统一 `timeout/oom/max_iter/max_outer/nonfinite_solution/accuracy_failed/solver_error` 分类，main 固定 double precision。
- Phase 3.2：`cuosqp_solver.solve` 改用唯一临时问题文件，避免同进程并发覆盖；基线/临时文件测试 `4 passed`。
- Phase 3.3：round 0 不含 downside；仅 `slack < -active_tol` 的行进入 active set，已加入行不会重复。
- Phase 3.3：`no_new_rows` 在剩余轮次预算内触发一次 `fallback_full`；screen/solver failure 保留真实最终停机原因，不再误写 `max_rounds`。
- Phase 3.3 验证：constraint-generation schema、active-set、row-selection 共 `22 passed`；`compileall` 通过。
- Phase 3.4：sequential 要求 `launches=sweeps*nh_used`，persistent 要求 `launches=sweeps`，graph 要求 `replays*chunk_sweeps=sweeps`；`nh_used` 和 chunk sweeps 必须为正。
- Phase 3.4 验证：profiling/cluster-audit 共 `16 passed`；persistent/graph dry-run 命令通过。
- Phase 4.1：新增 `full5_comparison.csv` canonical long schema，覆盖三种方法、运行数、CI、目标值、violation、分解残差、CUDA arch、二进制 SHA256 和 run id。
- Phase 4.1：verifier 校验 schema 完整、方法名合法并有数据行；`full5_summary` 与 registry 测试共 `27 passed`。
- Phase 4.2 本地回归：完整 pytest 为 `190 passed`，12 条既有 NumPy 弃用警告；`compileall` 通过。
- Phase 4.2 preflight 扩展：新增 Ubuntu、CUDA 12.2、GPU 可见性、RUN_ROOT 写权限与剩余空间检查；preflight 单测 `3 passed`。
- 集群环境：Ubuntu 20.04.6 LTS、CUDA 12.2.91、Python 3.10.21（`dyan`）、MOSEK 11.2.4、RTX 4090 24 GiB、RUN_ROOT 可用 768 GiB。
- 集群 clone：`/home/zcq/src/parallel-portfolio-optimization-8efe453`，干净 HEAD `283b1c63167513559ec67f8055c7773cbfad808a`；远端 pytest `190 passed`、compileall 和 pyflakes 通过。
- 正式 conformance run：`conformance_283b1c6`；n=5/10/20、N=1/3 的 MOSEK 与 GPU 全部 completed；严格 `verify_run.py` 已通过。
- 正式 main run：`main_283b1c6` 进行中。MOSEK n=1000 完成 10 次，`58.621301 +- 6.476860 s`；原始 cuOSQP 记录 `maximum iterations reached`，20,000 iter，`278.570 s`，violation 和 gap 均失败；GPU 10 次重复仍在运行。
- `main_283b1c6` 最终无效：GPU step 为 `max_outer`，10 次均值 `189.788 +- 27.095 s`、valid=0、violation=`2e-4`、obj gap=`1.429e-1`；summary 正确拒绝该输入。该批次仅作为诊断，不作为正式证据。
- 根因：n=1000 round 0 的 `s_plus-s_minus=w-v` residual 从第 100 次 sweep 起固定为 `2e-4`；global 预算把 w 降低后，Dykstra 将共享 slack 裁剪为零，形成不满足等式分解的固定点。
- 修复：CUDA sweep 末尾新增 exact nonnegative decomposition synchronization，并同步 equality correction；Windows CUDA single/double 编译通过。
- 修复后 n=1000 exact CG 诊断：round 0 加 1000 条不满足 downside 行，round 1 收敛为 `max_violation=2.287e-14`、`obj=-6.9999594129e-1`、`obj_gap` 通过；round 1 solver process 约 `2.38 s`。
- Graph audit 诊断：原 Graph profile 未初始化 `sweeps`；已改为始终初始化 profile，并在每个 graph replay 时累计 `graph_chunk` 个 sweep。
- 修复后 n=1000 full-body GPU 诊断：`converged`，单次约 `2.38 s`，violation `2.29e-14`，obj gap `7.5e-9`。
- SSH 配置已确认：`manage -> 222.195.77.222`，用户 `zcq`；本机 `id_rsa` 的指纹为 `SHA256:6Mt04cNSrBir2ukpgIzsf1nTO3zXh7DjcAM9+gdHKmk`。
- 服务器接受 `publickey,password,keyboard-interactive`；本机公钥已被提供但被服务器拒绝，说明不是客户端算法或密钥文件读取问题。
- 共享 `user` 账号可进入密码/验证码流程，但 `QRcode.png` 解码后的 TOTP 标签是 `otpauth://totp/zcq@manage`，不能用于 `user` 账号；个人账号 `zcq` 仍缺少已授权的密钥或一次性认证。
- 已通过个人账号 `zcq` 完成公钥授权；`ssh -o BatchMode=yes manage 'hostname'` 返回 `manage`。
- 已通过 `ssh -o BatchMode=yes -J manage zcq@node11 ...` 验证 GPU 节点；节点为 Ubuntu 20.04.6 LTS，8 张 RTX 4090，24 GiB/卡，`/home` 可写。
- 已激活 `dyan` Conda 环境：Python 3.10.21、NumPy 1.26.4、SciPy 1.15.3、MOSEK 11.2.4；`rsync`、`tmux`、`git`、`cmake` 可用。
- 默认 `nvcc` 为 CUDA 12.1，正式实验前按集群教程加载 CUDA 12.2 模块。
- 计划、状态和文档索引文件存在，均为 UTF-8 编码。
- `git diff --check -- docs`：通过。
- `git status --short -- docs`：仅显示新增 `docs/`。
- `python -m pytest -q`：`146 passed`，有 12 条 NumPy 标量化弃用警告。
- `python -m compileall -q portfolio scripts experiments tests`：通过。
- Windows CPU CMake 构建：通过。
- Windows CUDA 13 smoke build：失败于 `cuosqp/gpu/memory.cu` 的 `nanosleep` 未定义；这是 Phase 1 的首个修复项。
- `pyflakes`：当前环境未安装，尚未执行。

## 最近产物

- 详细实施计划：`docs/superpowers/plans/2026-10-29-full5-portfolio-qp-completion.md`
- 状态文件：`docs/PROJECT_STATUS.md`
- 当前源代码：尚未修改。

## 证据规则

- 只有通过测试、门禁或正式 `verify_run.py` 的结果才能记为完成。
- 正式结果必须记录 run id、manifest、外部 `RUN_ROOT` 和原始 CSV/JSON。
- 时间结论必须同时记录有效运行数、失败数和 95% CI。
- 如果时间 CI 跨越 1，不写成稳定 wall-clock speedup。
- 不写入密码、SSH 私钥、二次验证码、MOSEK license 内容或个人信息。

## 下一步

1. 提交并重新同步 slack 修复，重建集群 CUDA binary。
2. 重新运行 conformance、main、persistent、multiperiod、binding 和 graph 正式批次。
3. 对每个正式 run 执行严格 verifier 和 cluster audit。

## 最终记录字段

在项目完成时补充以下字段：

- 最终代码 commit：
- 最终代码指纹：
- Ubuntu 版本：
- 内核版本：
- CUDA toolkit：
- GPU 驱动：
- Python：
- MOSEK：
- 正式 run ids：
- 结果归档路径：
- 报告编译状态：
- 遗留限制：

