# 完整五约束投资组合 QP 实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [x]`) syntax for tracking.

**Goal:** 在完整保留 `sol_constraints.pdf` 五类约束的前提下，构造可复现的投资组合实例，完成 MOSEK、原始 cuOSQP、改进 cuOSQP 的实现与对比，并生成一版可追溯到干净提交和原始运行结果的 20--30 页中文报告。

**Architecture:** 以最新远程快照 `ab053f8` 为代码基线，在独立分支完成运行门禁、Windows 兼容和 provenance 加固；用 FF5 数据构造主实例，用 MOSEK 生成参考解，用原始 cuOSQP 记录失败边界，用 exact constraint generation 和有序 row evaluation 作为结构化改进，用 manifest、CSV、JSON、profile 和 LaTeX 形成单一证据链。

**Tech Stack:** Python 3.10、NumPy、SciPy、MOSEK、PyTorch（已有基线）、CMake、CUDA C/CUDA 12.2、pytest、pyflakes、LaTeX/XeLaTeX。

## Global Constraints

- 唯一主模型是 `E:\Desktop\大研\论文相关\sol_constraints.pdf` 中的五类约束，不把标准 Markowitz 全局预算模型或其他 QP 模型替换成主模型。
- 代码和报告中的正式数字必须来自干净 Git 提交、仓库外 run root、manifest、state、原始 CSV/JSON 和可验证的二进制哈希。
- 旧的 `d94d6d4` 结果只能作为历史参考，不能自动作为新代码的最终证据。
- 正式性能实验以实验室 Ubuntu 计算节点、CUDA 12.2、Python 3.10、MOSEK 11.2.4 和 RTX 4090 环境为主；Windows 只作为兼容性目标。
- README 和报告不写具体内部节点编号，只写 `Ubuntu`、CUDA 版本、GPU 型号和必要的硬件类别。
- 不把密码、SSH 私钥、二次验证码、MOSEK license 或个人信息写入仓库。
- 不把本地当前未提交工作树自动合并到远程基线；本地改动只有在逐项审查后才并入。
- 时间结论必须带有效运行数、失败数和 95% CI；CI 跨越 1 时不宣称稳定 wall-clock 加速。
- 原始 cuOSQP 的失败、超时、精度不足和 OOM 必须进入报告，不能删除失败样本或替换实例。

## 文件与目录职责

- `cuosqp/gpu/memory.cu`：跨平台显存分配重试等待。
- `cuosqp/benchmarks/full5_gpu_solver.cu`：结构化 full5 GPU 求解器和 profiling 输出。
- `portfolio/solvers/full5_problem.py`：五约束模型、目标函数、slack 诊断。
- `portfolio/benchmarks/full5_reference.py`：MOSEK 参考解。
- `portfolio/benchmarks/full5_cuosqp_baseline.py`：原始 cuOSQP 稠密展开基线。
- `portfolio/benchmarks/full5_constraint_generation.py`：exact active-set 和逐轮重解。
- `portfolio/benchmarks/full5_gpu_structured.py`：结构化导出、GPU 运行和精度门禁。
- `portfolio/benchmarks/full5_summary.py`：三类求解器汇总。
- `portfolio/methods/structured_pairwise.py`：排序-前缀和 pair 评估，仅作为精确筛选/诊断原语。
- `portfolio/methods/row_selection.py`、`active_set.py`、`halfspace_projection.py`：行诊断、active-set 和 CPU reference projection。
- `scripts/build.py`：CUDA 构建和二进制 provenance。
- `scripts/run_all.py`：profile 编排和步骤选择门禁。
- `scripts/cluster_preflight.py`：Ubuntu、CUDA、MOSEK、SSH/运行目录等前置检查。
- `scripts/verify_run.py`：manifest、源码指纹、构建 provenance 和结果门禁。
- `scripts/audit_cluster_results.py`：正式 run 的跨批次审计。
- `scripts/plot_report_figures.py`、`report/scripts/`：从已验证结果生成图表。
- `report/report.tex`：最终中文报告，UTF-8 with BOM。
- `REPRODUCIBILITY.md`：最终提交、环境、run id、manifest 和复现命令。
- `docs/superpowers/plans/2026-10-29-full5-portfolio-qp-completion.md`：本文件。
- `docs/PROJECT_STATUS.md`：执行状态、证据、阻塞和下一步。

## Architecture

完整问题先转换为等价的 lifted QP：

```text
minimize    0.5 x' P x + q' x
subject to  l <= A x <= u
```

其中 `w`、`s_plus/s_minus`、`q_plus/q_minus` 的布局和等式分解必须与原始五约束一一对应。MOSEK 负责同一 lifted QP 的参考解；原始 cuOSQP 通过 dense/sparse CSC 和 CLI 处理同一 `P,q,A,l,u`；改进 cuOSQP 先保留完整原始行，只对违反的 downside 行做 exact constraint generation，并记录 fallback。所有运行使用同一个数据哈希、同一实例参数和统一 gap/violation 门禁。

## Phase 0: 基线与工作区保护

### Task 0.1: 建立独立实现工作树

**Files:**
- Create: `/tmp` 之外的独立工作树，建议 `E:\Desktop\大研\worktrees\full5-completion`
- Modify: 无源码文件
- Test: `git worktree list --porcelain`

**Interfaces:**
- Consumes: 远程 `origin/main` 的 `ab053f8` 快照。
- Produces: 干净的 `codex/full5-completion` 分支。

- [x] **Step 1: 更新远程引用**

Run:

```powershell
git fetch origin --prune
git rev-parse origin/main
```

Expected: 输出以 `ab053f86457563c420e0b37747c1ed63590feeec` 开头的提交。

- [x] **Step 2: 创建独立工作树**

Run:

```powershell
git worktree add -b codex/full5-completion 'E:\Desktop\大研\worktrees\full5-completion' origin/main
```

Expected: 新工作树 HEAD 为 `ab053f8`，当前工作树不被修改。

- [x] **Step 3: 复制本计划和状态文件到实现工作树**

Run:

```powershell
Copy-Item 'E:\Desktop\大研\复现\docs\superpowers\plans\2026-10-29-full5-portfolio-qp-completion.md' 'E:\Desktop\大研\worktrees\full5-completion\docs\superpowers\plans\' -Force
Copy-Item 'E:\Desktop\大研\复现\docs\PROJECT_STATUS.md' 'E:\Desktop\大研\worktrees\full5-completion\docs\' -Force
```

Expected: 两份文档出现在干净工作树中，`git status` 只显示文档新增。

- [x] **Step 4: 记录基线**

Run:

```powershell
git status --short --branch
git rev-parse HEAD
```

Expected: 分支名为 `codex/full5-completion`，工作树干净；在状态文件中写入实际 commit hash。

## Phase 1: 可复现性门禁与 Windows 兼容

### Task 1.1: 修复 Windows CUDA 的 `nanosleep`

**Files:**
- Modify: `cuosqp/gpu/memory.cu`
- Create: `tests/test_platform_build.py`
- Modify: `README.md`

**Interfaces:**
- Consumes: `gpu_malloc_retry(size, managed, zero_init_tag)`.
- Produces: `sleep_for_allocation_retry()`，Windows/Linux 均可编译。

- [x] **Step 1: 写失败构建测试**

Create a test that reads `memory.cu` and asserts it does not contain the raw token `nanosleep`:

```python
from pathlib import Path


def test_gpu_memory_wait_is_cross_platform():
    source = Path("cuosqp/gpu/memory.cu").read_text(encoding="utf-8")
    assert "nanosleep" not in source
    assert "sleep_for" in source
```

- [x] **Step 2: 运行测试，确认失败**

Run:

```powershell
python -m pytest tests/test_platform_build.py::test_gpu_memory_wait_is_cross_platform -q
```

Expected: FAIL，因为当前源码仍有 `nanosleep`。

- [x] **Step 3: 实现跨平台等待**

Include `<chrono>` and `<thread>`, replace the `timespec` block with:

```cpp
static void sleep_for_allocation_retry() {
    std::this_thread::sleep_for(std::chrono::seconds(10));
}
```

Call it where `nanosleep(&req, NULL);` is currently called.

- [x] **Step 4: 运行单元测试和编译 smoke test**

Run:

```powershell
python -m pytest tests/test_platform_build.py -q
python scripts/build.py --skip-cpu --skip-um --skip-native-helpers --jobs 4
```

Expected: 测试通过；Windows CUDA 13 smoke build 不再因 `nanosleep` 失败。若出现其他 Windows-only 错误，记录到状态文件，并在 README 明确 Ubuntu 是正式支持平台。

- [x] **Step 5: 提交**

```powershell
git add cuosqp/gpu/memory.cu tests/test_platform_build.py README.md
git commit -m "fix: make CUDA allocation retry cross-platform"
```

### Task 1.2: 禁止空步骤和未知筛选

**Files:**
- Modify: `scripts/run_all.py`
- Modify: `tests/test_registry.py`

**Interfaces:**
- Consumes: `selected_steps(steps, only, groups, include_dependencies)`.
- Produces: 对未知 `--only`/`--group` 和空选择抛出 `ValueError`。

- [x] **Step 1: 写失败测试**

Add tests that call `selected_steps` with `{"typo"}` and assert `ValueError`; add a group test with `{"not-a-group"}` and assert `ValueError`.

- [x] **Step 2: 验证失败**

Run:

```powershell
python -m pytest tests/test_registry.py -q
```

Expected: 新测试失败，因为当前实现返回空列表。

- [x] **Step 3: 实现严格选择**

In `selected_steps`, validate every requested name against `available` and every requested group against `Experiment.group`; if `only` or `groups` was provided and no step was selected, raise:

```python
raise ValueError("experiment selection matched no steps")
```

- [x] **Step 4: 验证通过**

Run:

```powershell
python -m pytest tests/test_registry.py -q
```

Expected: PASS，且正常 profile 选择不受影响。

### Task 1.3: 将 partial/invalid 结果变成硬失败

**Files:**
- Modify: `portfolio/benchmarks/full5_gpu_structured.py`
- Modify: `portfolio/benchmarks/full5_summary.py`
- Modify: `scripts/verify_run.py`
- Modify: `tests/test_registry.py`
- Modify: `tests/test_full5_gpu_structured.py`

**Interfaces:**
- Consumes: `full5_gpu_structured.csv`、`full5_summary.csv`、manifest steps。
- Produces: 非零退出和 verifier 错误列表。

- [x] **Step 1: 写失败测试**

Add tests that build a summary row with:

```python
{"run_status": "partial_accuracy", "valid_runs": 1, "runs": 10}
```

and assert the summary gate rejects it. Add a manifest test with `steps=[]` and assert `verify_run()` returns an error for a formal profile.

- [x] **Step 2: 验证失败**

```powershell
python -m pytest tests/test_registry.py tests/test_full5_gpu_structured.py -q
```

Expected: 新测试失败，因为当前 verifier 和 summary runner 允许空步骤或 partial 结果。

- [x] **Step 3: 实现门禁**

- `full5_gpu_structured.main()` returns `1` when any requested row has `valid_runs < runs` or a non-completed status.
- `full5_summary.main()` returns `1` when required instance pairs are missing or filtered out.
- `verify_run()` rejects empty required steps when `profile` is a formal profile and parses `full5_gpu_structured.csv` plus `full5_summary.csv`.

- [x] **Step 4: 验证通过**

```powershell
python -m pytest tests/test_registry.py tests/test_full5_gpu_structured.py -q
python scripts/run_all.py --profile smoke --dry-run
```

Expected: PASS；错误输入返回非零。

### Task 1.4: 校验 launch/replay 不变量

**Files:**
- Modify: `portfolio/methods/profiling.py`
- Modify: `scripts/audit_cluster_results.py`
- Modify: `tests/test_profiling.py`
- Modify: `tests/test_cluster_audit.py`

**Interfaces:**
- Consumes: `profile` JSON 中的 `sweeps`、`halfspace_kernel_launches`、`graph_replays`、`graph_chunk_sweeps`、`nh_used`。
- Produces: `ProfileInvariantError` 或等价的错误字符串。

- [x] **Step 1: 写失败测试**

Add tests for:

```python
{"sweeps": 10, "halfspace_kernel_launches": 99, "nh_used": 4}
```

asserting sequential mismatch is rejected, and:

```python
{"graph_replays": 3, "graph_chunk_sweeps": 10, "sweeps": 31}
```

asserting graph coverage mismatch is rejected.

- [x] **Step 2: 验证失败**

```powershell
python -m pytest tests/test_profiling.py tests/test_cluster_audit.py -q
```

- [x] **Step 3: 实现不变量**

Sequential:

```python
launches == sweeps * nh_used
```

Persistent:

```python
launches == sweeps
```

Graph:

```python
replays * graph_chunk_sweeps == sweeps
```

Any mismatch must add an error to the audit result and make `main()` return `1`.

- [x] **Step 4: 验证通过**

```powershell
python -m pytest tests/test_profiling.py tests/test_cluster_audit.py -q
```

### Task 1.5: 扩展二进制 provenance

**Files:**
- Modify: `portfolio/provenance.py`
- Modify: `scripts/build.py`
- Modify: `scripts/verify_run.py`
- Modify: `tests/test_provenance.py`

**Interfaces:**
- Consumes: `find_cuosqp_binary(name, variant)`.
- Produces: 所有正式运行实际使用的 `solver_cli`、full5、benchmark 二进制哈希。

- [x] **Step 1: 写失败测试**

Create a fake build metadata file with `solver_cli` omitted and assert the formal verifier rejects it.

- [x] **Step 2: 验证失败**

```powershell
python -m pytest tests/test_provenance.py -q
```

- [x] **Step 3: 实现记录**

Extend `PROVENANCE_BINARIES` to include at least:

- `solver_cli_gpu`
- `solver_cli_double`
- `full5_gpu_solver_single`
- `full5_gpu_solver_double`

Record names, variants, paths, sizes and SHA256 values. If a binary is optional for a profile, the profile must declare it consumed or unavailable explicitly.

- [x] **Step 4: 验证通过**

```powershell
python -m pytest tests/test_provenance.py -q
python -m compileall -q portfolio scripts experiments tests
```

## Phase 2: 模型 conformance 与实例协议

### Task 2.1: 固化原始问题的数学定义

**Files:**
- Modify: `docs/model_conformance.md`
- Modify: `portfolio/solvers/full5_problem.py`
- Modify: `tests/test_full5_problem.py`

**Interfaces:**
- Consumes: `sol_constraints.pdf` 中的原始目标 \(P\) 和约束 (1)--(5)。
- Produces: 可供报告直接引用的变量、系数、约束和辅助变量定义。

- [x] **Step 1: 写 conformance 断言**

为每个约束添加至少一个显式小矩阵测试，验证：

- 约束 (1) 的逐时期单变量边界；
- 约束 (2) 的资产跨时期累计边界；
- 约束 (3) 的 `r[i,m]` 系数行；
- 约束 (4a)/(4b) 的 path 和 pair L1 预算；
- 约束 (5) 的 `j>i`/`j<i` pair 方向。

- [x] **Step 2: 运行基线测试**

```powershell
python -m pytest tests/test_full5_problem.py -q
```

Expected: 现有测试通过；新增测试应暴露未文档化的系数或符号差异。

- [x] **Step 3: 更新模型文档和代码注释**

在 `docs/model_conformance.md` 明确：

- `w_i`、`v_i`、`u_i`、`r_i`、`alpha_i` 的维度；
- `A_i` 的默认数值选择；
- `kappa_dev`、`kappa_pair`、`a4`、`a4pair`、`a5`、`a5pair` 的语义；
- lifted QP 的 `P,q,A,l,u` 布局；
- 目标最大化与 QP 最小化的符号变换。

- [x] **Step 4: 验证**

```powershell
python -m pytest tests/test_full5_problem.py tests/test_model_conformance.py -q
python -m compileall -q portfolio tests
```

### Task 2.2: 固定主实例和 binding 实例

**Files:**
- Modify: `portfolio/solvers/full5_problem.py`
- Modify: `portfolio/utils/gen_ff1000.py`
- Modify: `portfolio/benchmarks/full5_reference.py`
- Modify: `portfolio/benchmarks/full5_gpu_structured.py`
- Modify: `portfolio/benchmarks/binding_instance_scan.py`
- Modify: `tests/test_full5_problem.py`
- Modify: `tests/test_interface_contract.py`

**Interfaces:**
- Consumes: `portfolio/data/FF5_Monthly.csv`、固定 seed、预算参数。
- Produces: 版本化实例 ID、参数表、数据哈希和可行性检查。

- [x] **Step 1: 定义实例清单**

在计划对应的实现中固定以下实例族：

```text
conformance_small: n=5,10,20; N=1,3
main_ff5_n1000:   n=1000; N=1; global_high=0.80; downside_budget=0.000201; a5pair=0.05
multiperiod_n100: n=100; N=1,3; global_high=0.90/2.70; downside_budget=0.01; a5pair=0.05
binding_n20:      n=20; N=1,3; cut-required after removing group (5)
```

- [x] **Step 2: 写实例检查测试**

Test that `build_full5` returns finite `P/q/A/l/u`, the reference `x0` has finite constraint violation, and different seeds produce different synthetic parts when `seed` differs.

- [x] **Step 3: 固定数据生成**

`portfolio/utils/gen_ff1000.py` must use a local `numpy.random.RandomState(42)` rather than changing global `numpy.random` state. Record the generated file SHA256 in the instance metadata.

- [x] **Step 4: 记录模型歧义**

在文档和报告中写明 `A_i` 未由原始题面给出，主实验采用：

```text
A_i = var(r_i) * I_N
```

并在 `n=20/100` 上补充一个非对角正定风险矩阵的敏感性测试；报告不得把主实验的风险矩阵写成唯一“标准”选择。

- [x] **Step 5: 验证**

```powershell
python -m pytest tests/test_full5_problem.py tests/test_interface_contract.py -q
python -m portfolio.utils.gen_ff1000
```

Expected: 生成数据文件；实例参数和哈希写入状态文件。

### Task 2.3: 定义 binding 判定

**Files:**
- Modify: `portfolio/benchmarks/binding_instance_scan.py`
- Modify: `portfolio/benchmarks/full5_binding_suite.py`
- Modify: `report/result_audit.md`
- Modify: `tests/test_binding_suite.py`

**Interfaces:**
- Consumes: 完整 MOSEK 解、移除 group (5) 的 relaxed MOSEK 解、原始 downside rows。
- Produces: `cut_required` 标记、至少一个在 relaxed 解上 `slack < -active_tol` 的行。

- [x] **Step 1: 写判定测试**

Add a case where the relaxed solution has `slack = -2e-4` and assert `binding_class="cut_required"`, and a case with `slack = +1e-6` and assert it is not cut-required.

- [x] **Step 2: 验证失败**

```powershell
python -m pytest tests/test_binding_suite.py -q
```

- [x] **Step 3: 实现并记录边界**

使用 `row_selection.classify_downside_slack` 的 `violated` 集合，不使用 `active` 或 `near_active` 代替；报告写明 cut-required 只表示去掉约束组 (5) 会改变 relaxation，不等于时间加速。

- [x] **Step 4: 验证**

```powershell
python -m pytest tests/test_binding_suite.py tests/test_constraint_generation_schema.py -q
```

## Phase 3: MOSEK、原始 cuOSQP 和改进 cuOSQP

### Task 3.1: MOSEK 参考求解器

**Files:**
- Modify: `portfolio/benchmarks/full5_reference.py`
- Modify: `portfolio/solvers/prox_admm_solver.py`
- Modify: `tests/test_full5_export.py`
- Modify: `tests/test_binding_suite.py`

**Interfaces:**
- Consumes: `build_full5()` 生成的 `P,q,A,l,u,x0`。
- Produces: `mosek_solve(prob) -> {status,time_s,x,obj}`，其中 `x` 为 lifted QP 解。

- [x] **Step 1: 写接口测试**

Mock a MOSEK task and assert:

- `P` 的下三角只提交一次；
- `A` 的每个非零只提交一次；
- `-1e10/+1e10` 被转换成 MOSEK 的 free bound；
- 非负辅助变量仍由约束保证。

- [x] **Step 2: 实现统一的 reference 结果**

所有 MOSEK 入口必须返回：

```text
status: optimal | not_optimal | error
time_s
x
```

并在调用方计算 `original_objective`、`max_violation`、`decomposition_residuals`。

- [x] **Step 3: 验证**

```powershell
python -m pytest tests/test_full5_export.py tests/test_binding_suite.py -q
python -m compileall -q portfolio
```

### Task 3.2: 原始 cuOSQP 基线

**Files:**
- Modify: `portfolio/benchmarks/full5_cuosqp_baseline.py`
- Modify: `portfolio/solvers/cuosqp_solver.py`
- Modify: `tests/test_full5_export.py`
- Modify: `tests/test_provenance.py`

**Interfaces:**
- Consumes: 同一实例的 `P,q,A,l,u`。
- Produces: `full5_cuosqp_baseline.csv`，包含状态、时间、gap、violation、失败原因和有效运行数。

- [x] **Step 1: 写基线测试**

Assert that the baseline sends the same dimensions and data as `build_full5`, and that a subprocess nonzero return is written as a failed row rather than silently reused.

- [x] **Step 2: 固定比较协议**

主实验使用 double precision；single precision 只作为附录精度对比。原始 cuOSQP 的每次运行必须使用独立临时问题文件，避免同一进程并发共享 `/tmp/cuqp_<pid>.bin`。

- [x] **Step 3: 记录失败**

失败分类固定为：

```text
timeout
oom
max_iter
max_outer
nonfinite_solution
accuracy_failed
solver_error
```

- [x] **Step 4: 验证**

```powershell
python -m pytest tests/test_full5_export.py tests/test_provenance.py -q
python -m pytest tests/test_full5_speed_repeat.py -q
```

### Task 3.3: 改进 cuOSQP 的 exact constraint generation

**Files:**
- Modify: `portfolio/benchmarks/full5_constraint_generation.py`
- Modify: `portfolio/methods/active_set.py`
- Modify: `portfolio/methods/row_selection.py`
- Modify: `portfolio/methods/row_kernel_plan.py`
- Modify: `portfolio/methods/row_plan_binary.py`
- Modify: `tests/test_constraint_generation_schema.py`
- Modify: `tests/test_active_set.py`
- Modify: `tests/test_row_plan_binary.py`

**Interfaces:**
- Consumes: 完整 `P,q,A,l,u` 和原始 downside row 索引。
- Produces: `rounds[]`、`active_set_history[]`、`included_downside_final[]` 和每轮 `success`。

- [x] **Step 1: 写数学与门禁测试**

Tests must prove:

- round 0 不包含 downside 行；
- 只有 `slack < -active_tol` 的行进入 active set；
- active rows 在多轮中不重复加入；
- 无新增违反行时停止；
- full rows 的 fallback 会记录 `stop_reason="fallback_full"`；
- 精度、violation、screen consistency 任一失败时最终 `success=False`。

- [x] **Step 2: 实现 row evaluation**

使用 `downside_slacks_in_row_order` 作为原始行真值，使用 `structured_pairwise.pairwise_negative_sums` 作为一致的排序-前缀和诊断；任何两套值超过 `1e-12` 时直接失败。

- [x] **Step 3: 实现有限终止**

停止条件固定为：

```text
no new violated rows
max_rounds
accuracy_gate_failed
screen_mismatch
fallback_full
```

- [x] **Step 4: 验证**

```powershell
python -m pytest tests/test_constraint_generation_schema.py tests/test_active_set.py tests/test_row_plan_binary.py -q
python -m pytest tests/test_structured_pairwise.py tests/test_row_selection.py -q
```

### Task 3.4: 结构化执行布局消融

**Files:**
- Modify: `cuosqp/benchmarks/full5_gpu_solver.cu`
- Modify: `portfolio/methods/profiling.py`
- Modify: `scripts/run_all.py`
- Modify: `tests/test_profiling.py`
- Modify: `tests/test_registry.py`

**Interfaces:**
- Consumes: `FULL5_PERSISTENT`、`FULL5_GRAPH`、`FULL5_PROFILE`。
- Produces: sequential、persistent、graph 三组可审计 profile。

- [x] **Step 1: 写不变量测试**

Reuse the Phase 1 launch/replay tests and add a profile test that `sweeps > 0`, `nh_used > 0`, and graph chunk count is positive.

- [x] **Step 2: 固定消融解释**

报告只把以下量作为确定性执行指标：

```text
halfspace_kernel_launches
graph_replays
graph_chunk_sweeps
sweeps
```

时间只作为实测值，不把 launch 数下降自动解释为 wall-clock speedup。

- [x] **Step 3: 验证**

```powershell
python -m pytest tests/test_profiling.py tests/test_registry.py -q
python scripts/run_all.py --profile persistent --dry-run
python scripts/run_all.py --profile graph --dry-run
```

## Phase 4: 正式实验矩阵与结果文件

### Task 4.1: 固定 CSV/JSON schema

**Files:**
- Modify: `experiments/registry.py`
- Modify: `portfolio/benchmarks/full5_summary.py`
- Modify: `scripts/verify_run.py`
- Modify: `tests/test_registry.py`

**Interfaces:**
- Consumes: MOSEK、original cuOSQP、improved cuOSQP 的原始结果。
- Produces: 一份 canonical comparison CSV。

- [x] **Step 1: 定义 comparison schema**

至少包含：

```text
instance_id,n,N,seed,method,status,requested_runs,valid_runs,
wall_s,ci95_low,ci95_high,obj,obj_gap,max_violation,
decomp_s_res,decomp_q_res,cuda_arch,build_sha256,run_id
```

- [x] **Step 2: 禁止手工填写**

`full5_summary.py` 只能从已存在的三个原始结果文件合并，不允许从 stdout 或人工表格填入数字。

- [x] **Step 3: 验证**

```powershell
python -m pytest tests/test_registry.py tests/test_full5_export.py -q
```

### Task 4.2: 运行实验矩阵

**Files:**
- Modify: `scripts/cluster_validate.sh`
- Modify: `portfolio/benchmarks/full5_constraint_generation.py`
- Modify: `portfolio/benchmarks/full5_speed_repeat.py`
- Modify: `portfolio/benchmarks/full5_multigpu.py`
- Modify: `docs/cluster_validation_plan.md`

**Interfaces:**
- Consumes: 已通过本地测试的干净 commit 和外部 `RUN_ROOT`。
- Produces: `conformance`、`baseline`、`binding`、`ablation`、`repeat_timing` 五组结果。

- [x] **Step 1: 先跑本地 smoke**

```powershell
python -m pytest -q
python -m compileall -q portfolio scripts experiments tests
python scripts/run_all.py --profile smoke --dry-run --skip-build
```

- [x] **Step 2: 运行集群 preflight**

```bash
source /etc/profile.d/lmod.sh
ml CUDA/12.2.0
python scripts/cluster_preflight.py --project-root "$PWD" --run-root "$HOME/runs/dyan" --gpu 0
```

- [x] **Step 3: 运行正式验证**

```bash
FORMAL=1 RUN_ROOT="$HOME/runs/dyan" bash scripts/cluster_validate.sh "$PWD" 0
```

Expected: 每个 profile 生成 manifest、state、CSV/JSON、日志和 audit；任一 hard gate 失败则停止并在状态文件记录。

- [x] **Step 4: 回传和导入**

在 `cluster_validate.sh` 完成后，用最近生成的 persistent run 目录作为本次验证目录：

```bash
RUN_DIR="$(find "$HOME/runs/dyan" -maxdepth 1 -type d -name 'persistent_*' -printf '%T@ %p\n' | sort -nr | head -n 1 | cut -d' ' -f2-)"
python scripts/verify_run.py "$RUN_DIR" --require-clean-git --require-build-provenance --require-external-run-root
python scripts/import_formal_run.py "$RUN_DIR"
```

如果 `find` 找到的不是唯一的本次批次，改用 `cluster_validate.sh` 日志中打印的实际绝对路径设置 `RUN_DIR`；不得把未验证目录导入报告。

- [x] **Step 5: 验证结果文件**

```powershell
python -m pytest tests/test_cluster_audit.py tests/test_import_formal_run.py -q
```

## Phase 5: 集群环境与免交互执行

### Task 5.1: 明确正式运行环境

**Files:**
- Modify: `README.md`
- Modify: `REPRODUCIBILITY.md`
- Modify: `scripts/cluster_preflight.py`
- Modify: `docs/cluster_validation_plan.md`

**Interfaces:**
- Consumes: `lsb_release`/`/etc/os-release`、`uname -r`、`nvidia-smi`、`nvcc --version`、`module list`、Python 和 MOSEK 版本。
- Produces: README 中可复制的环境清单和正式运行前置条件。

- [x] **Step 1: 采集真实环境**

在实验室 Ubuntu 计算节点执行：

```bash
cat /etc/os-release
uname -r
nvidia-smi
nvcc --version
python --version
python -c "import mosek; print(mosek.Env.getversion())"
source /etc/profile.d/lmod.sh
module list
```

将实际输出精简成环境表，写清 Ubuntu 版本、CUDA、驱动、Python、MOSEK、CMake、GPU 型号和内存；不要在 README 中写内部节点编号。

- [x] **Step 2: 更新 preflight**

`cluster_preflight.py` 新增检查：

```text
Ubuntu/Linux 发行版
CUDA toolkit 与 nvcc
GPU 可见性
MOSEK license
Python >= 3.10
pyflakes
外部 RUN_ROOT
SSH 运行目录写权限
```

- [x] **Step 3: 记录 Windows 边界**

README 明确：

```text
Windows: CPU 构建和 Python 测试支持；CUDA 构建尽力支持。
正式性能结果: Ubuntu + CUDA 12.2 + Python 3.10 + MOSEK + RTX 4090。
```

- [x] **Step 4: 验证**

```powershell
python -m pytest tests/test_cluster_preflight.py tests/test_registry.py -q
```

### Task 5.2: 配置免交互 SSH

**Files:**
- Modify: 无仓库文件
- Read: 本机 `C:\Users\ZHANGCHENGQI\.ssh\config`
- Test: `ssh -o BatchMode=yes manage 'true'`

**Interfaces:**
- Consumes: 现有 SSH 配置中的 `manage` 跳板别名和用户 `zcq`。
- Produces: 可被 `rsync`、`ssh` 和 `tmux` 复用的免交互认证。

- [x] **Step 1: 备份并核对公钥**

只检查公钥，不读取或输出私钥：

```powershell
Get-Content 'C:\Users\ZHANGCHENGQI\.ssh\id_rsa.pub'
```

- [x] **Step 2: 将公钥加入集群账号**

在用户现场确认的前提下，通过实验室允许的方式把公钥加入 `zcq` 账号的 `authorized_keys`；不能把私钥、密码或二次验证码复制到仓库。

- [x] **Step 3: 测试免交互登录**

```powershell
ssh -o BatchMode=yes -o ConnectTimeout=10 manage 'hostname'
```

Expected: 返回主机名且不要求密码/OTP。若账号强制交互式二次验证，记录为阻塞，不启动正式批次，直到获得实验室认可的自动化方案。

- [x] **Step 4: 测试工作节点和文件传输**

```powershell
ssh -o BatchMode=yes manage 'true'
ssh -o BatchMode=yes 01 'nvidia-smi --query-gpu=name,memory.total --format=csv,noheader'
rsync --version
```

Expected: GPU 节点可访问且 `rsync` 可用。

## Phase 6: 报告重写与数据绑定

### Task 6.1: 按用户指定流程重排报告

**Files:**
- Modify: `report/report.tex`
- Modify: `report/README.md`
- Modify: `REPRODUCIBILITY.md`
- Modify: `scripts/plot_report_figures.py`
- Modify: `report/scripts/*.py`

**Interfaces:**
- Consumes: 已验证的 `conformance`、`baseline`、`binding`、`ablation`、`repeat_timing` 结果。
- Produces: 中文 LaTeX 报告和可重建图表。

- [x] **Step 1: 固定章节顺序**

报告正文采用以下章节顺序：

1. 引言：问题、动机、目标和贡献。
2. 相关工作：OSQP/cuOSQP、GPU dense QP、ProxQP/PIQP、active-set、Dykstra、pair L1。
3. 问题定义：`sol_constraints.pdf` 的原始 \(P\)、变量、目标和约束 (1)--(5)。
4. 实例构造：FF5 数据、240 个月窗口、收益率生成、\(A_i\)、预算、参考点和实例族。
5. MOSEK 求解：lifted QP 建模、参数、参考解和精度检查；最终数值放到对比章节。
6. cuOSQP 方法：ADMM splitting、OSQP reduced KKT、PCG、Jacobi 预条件、Ruiz scaling、CSR/GPU 执行，不逐行解释代码。
7. 原始 cuOSQP 求解完整模型：状态、超时、OOM、max_outer、精度、violation 和真实失败边界。
8. 原始 cuOSQP 与 MOSEK 对比：所有运行结果如实入表，不只放成功样本。
9. 失效原因分析：pair/downside 行数、nnz、串行 halfspace、PCG、Dykstra、内存、launch 和 profiling。
10. 改进方法：exact constraint generation、sorted/prefix pair evaluator、active-set 状态机、persistent/Graph 执行布局。
11. 改进结果：与原始 cuOSQP、MOSEK 的正确性、时间、gap、violation、CI、失败率和消融对比。
12. 结论与未来工作：哪些结论有证据，哪些只是条件性结果；经济回测、GPU 权重空间 projection 和单实例多 GPU 作为未来工作。

- [x] **Step 2: 生成报告表格**

至少生成：

```text
表 1  实例参数与数据生成协议
表 2  MOSEK 参考解与模型一致性
表 3  原始 cuOSQP 在完整五约束上的失败边界
表 4  MOSEK / 原始 cuOSQP 对比
表 5  改进 cuOSQP 正确性与时间
表 6  active-set / persistent / Graph 消融
表 7  binding 实例逐轮结果
```

每张表至少包含 `run_id`、`instance_id`、有效运行数、gap、violation 和状态；图表脚本只能读取 verified run。

- [x] **Step 3: 替换旧数字**

不得继续引用 `d94d6d4` 的旧目标值、旧时间、旧 speedup 或旧 binding 数字。新报告的每个数字必须来自新 run；如果新结果与旧报告冲突，以新 run 和重新计算的 `original_objective` 为准。

- [x] **Step 4: 处理负结果**

如果 original cuOSQP 或改进方法出现超时、OOM、max_outer、gap/violation 失败，报告必须显示具体状态和失败数量；不能把失败样本从均值或图中静默删除。若时间 CI 跨越 1，结论写“无稳定 wall-clock 加速”。

- [x] **Step 5: 编译和编码检查**

报告文件保持 UTF-8 with BOM。Run:

```powershell
cd report
xelatex -interaction=nonstopmode -halt-on-error report.tex
xelatex -interaction=nonstopmode -halt-on-error report.tex
xelatex -interaction=nonstopmode -halt-on-error report.tex
```

Expected: 无未定义引用、无缺失图、无 Overfull；检查日志中的 Underfull 是否仅为可接受的排版提示。

## Phase 7: 最终验收与清理

### Task 7.1: 代码和结果门禁

**Files:**
- Modify: `docs/PROJECT_STATUS.md`
- Modify: `REPRODUCIBILITY.md`
- Modify: `report/result_audit.md`

**Interfaces:**
- Consumes: 所有新提交、manifest、profile、报告和测试输出。
- Produces: 可交付项目快照。

- [x] **Step 1: 冻结最终代码**

Run:

```powershell
git status --short --branch
git rev-parse HEAD
```

把实际 commit hash写入 `REPRODUCIBILITY.md`、`docs/PROJECT_STATUS.md` 和报告的复现附录；不得保留符号占位符。

- [x] **Step 2: 最终本地测试**

```powershell
python -m pytest -q
python -m compileall -q portfolio scripts experiments tests
git diff --check
```

- [x] **Step 3: 最终集群验收**

```bash
FORMAL=1 RUN_ROOT="$HOME/runs/dyan" bash scripts/cluster_validate.sh "$PWD" 0
RUN_DIR="$(find "$HOME/runs/dyan" -maxdepth 1 -type d -name 'persistent_*' -printf '%T@ %p\n' | sort -nr | head -n 1 | cut -d' ' -f2-)"
python scripts/verify_run.py "$RUN_DIR" --require-clean-git --require-build-provenance --require-external-run-root
```

把每个 profile 的 run id、有效运行数、失败数、gap、violation 和 manifest 路径写入状态文件。

- [x] **Step 4: 清理**

删除本任务产生的临时提取文本、缓存和临时构建目录；已交付的计划、状态、源码、报告、图表和结果索引保留。删除前核对绝对路径均位于 `E:\Desktop\大研\复现` 或明确的临时工作树内；递归删除、移动或重命名按高风险规则先说明影响范围、备份和回退后再执行。

### Task 7.2: 状态文件更新协议

**Files:**
- Modify: `docs/PROJECT_STATUS.md`

- [x] **Step 1: 每个可验收任务完成后更新**

状态文件必须更新以下字段：

```text
last_updated
current_phase
completed_tasks
active_task
last_verified_command
test_result
artifacts
blockers
next_action
final_commit
cluster_environment
formal_run_ids
```

- [x] **Step 2: 保持证据链**

不得只写“完成”而不写证据。至少记录：

- 修改的文件；
- 运行命令；
- 测试结果；
- 报告/CSV/JSON/manifest 路径；
- 当前未解决问题；
- 下一步具体动作。

- [x] **Step 3: 失败不标记完成**

测试失败、门禁失败、集群批次未回传、报告数字未绑定 manifest 时，任务保持未完成并把阻塞写入 `blockers`。

## 验收标准

- 原始五约束模型、lifted QP 和 `full5_problem.py` 的语义一致。
- FF5 主实例、multiperiod 实例和 binding 实例有固定数据、seed、预算和哈希。
- MOSEK、原始 cuOSQP、改进 cuOSQP 使用同一实例和统一精度门禁。
- 原始 cuOSQP 的失败、超时、OOM 和精度不足被记录在结果和报告中。
- active-set, row evaluation, persistent sweep 和 CUDA Graph 的消融有独立结果。
- 最终报告包含问题定义、实例构造、MOSEK、cuOSQP 原理、原始结果、与 MOSEK 对比、失效分析、改进方法、改进结果、结论和未来工作。
- `pytest`、`compileall`、本地 CPU 构建、Ubuntu CUDA 构建、正式 `verify_run.py` 和 XeLaTeX 编译全部通过。
- `docs/PROJECT_STATUS.md` 能独立回答：当前做到哪一步、证据在哪里、下一步做什么、还有什么阻塞。

## Assumptions

- 最新远程 `ab053f8` 是代码基线；本地当前未提交工作树先保护，不自动合并。
- 现有 SSH 配置提供 `manage` 和实验室 Ubuntu 计算节点别名；免交互认证未完成前不启动正式批次。
- 报告目标为中文、20--30 页；经济回测不是本版完成门槛，只列入未来工作。
- 当前 ChatGPT 分享链接网络不可达，不作为唯一登录依据；集群执行以本地教程 PDF、现有 SSH 配置和用户确认的认证方式为准。
- 正式性能环境以 Ubuntu、CUDA 12.2、Python 3.10、MOSEK 11.2.4 和 RTX 4090 为主，Windows 仅做兼容性验证。

## Post-Audit Remediation (2026-10-30)

### Task R1: 固定 240 个月窗口

- [x] `DEFAULT_FULL5_MONTHS=240`
- [x] `full5_reference`、`full5_gpu_structured`、`full5_cuosqp_baseline`、
  `full5_constraint_generation`、`binding_instance_scan` 和
  `full5_speed_repeat` 显式使用该窗口
- [x] `full5_comparison.csv` 记录并校验 `months`
- [x] `portfolio/data/instance_manifest.json` 记录 solver window

### Task R2: 修正统计区间

- [x] `full5_summary.py` 使用 `t.ppf(0.975, runs-1)` 计算 95% CI
- [x] 添加 10 次运行的 Student t 回归测试

### Task R3: 加固 verifier

- [x] 对 conformance、main、persistent、multiperiod、binding、graph
  建立静态 required-step 映射
- [x] 添加 manifest 省略步骤的回归测试

### Task R4: 重新生成正式证据

- [x] 提交整改代码
- [x] 在集群运行完整 `cluster_validate.sh`
- [x] 对六个 run 执行严格 verifier 和 audit
- [x] 更新报告、复现附录、结果审计和状态

### Task R5: 修复交付审计中发现的问题

- [x] 将时间汇总改为样本标准差 `ddof=1`
- [x] 对每次 GPU 运行独立检查 feas/gap 并计入 `valid_runs`
- [x] 主结果数值由 `report/formal_values.tex` 统一生成并校验
- [x] 删除报告中的旧 MOSEK `43.24 s`
- [x] 明确 MOSEK 与 cuOSQP 的计时范围不同，不再表述为同口径加速
- [x] 记录 Windows Python/CUDA 工具链环境
- [x] 在新干净提交上重跑六个正式 run
- [x] 更新报告区间、结果审计、复现附录和状态
- [x] 完成最终 PDF、GitHub 产物边界和严格 verifier 复核
