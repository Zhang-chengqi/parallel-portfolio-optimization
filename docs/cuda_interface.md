# CUDA Interface Specification

日期：2026-09-27

## 1. 当前 ABI

Python 与 CUDA 当前通过 FUL8 binary 通信：

```text
header: <11i4f3i
payload: P_ptr, P_idx, P_val, q, x0, v,
         G_ptr, G_idx, G_val, H, GN, EQ,
         box_lower, box_upper
```

Python reader 已由 `portfolio/methods/problem_binary.py` 实现并测试。

## 2. Sidecar Metadata v1

导出问题时可额外写 JSON：

```text
{
  schema_version: 1,
  n_variables: int,
  n_halfspaces: int,
  n_assets: int,
  periods: int,
  precision: "float32" | "float64",
  active_g_rows: null | [int],
  groups: {
    path_l1: {a_row_start, a_row_stop, a_row_count,
              g_rows_original, g_rows_exported, count},
    pair_l1: ...,
    downside: ...,
    global_budget: ... | null
  },
  row_nnz: [int],
  a_to_g_rows: [{a_row, g_row_original, g_row_exported}]
}
```

约束：

- `row_nnz` 长度必须等于 `n_halfspaces`；
- `g_rows_exported` 必须是 `[0, n_halfspaces)` 的连续覆盖；
- `g_rows_original` 用于回到未过滤 G-row 编号；
- sidecar 不改变 FUL8 binary 的现有语义。

## 3. Row-kernel Plan v1

Python 侧按约束组生成固定 batch：

```text
{
  schema_version: 1,
  max_rows_per_batch: int,
  row_count: int,
  segments: [
    {group, rows_exported, rows_original, total_nnz, batch_count}
  ]
}
```

该计划用于：

1. CUDA 端按组读取 row range；
2. segmented reduction / batched row evaluation；
3. profiling 时报告每组的 row 数、nnz 和 batch 数；
4. 保证 active row 的 original/exported 编号可互换。

C++ 侧不应依赖 JSON parser。等价的紧凑 binary row-plan 已由
`portfolio/methods/row_plan_binary.py` 定义：

- magic `RPLN`；
- version 1；
- 每段记录 group code、row count、total nnz、batch count；
- 随后写入 exported/original row ids。

Python reader/writer round-trip 已测试；CUDA 端只需按 little-endian
fixed-width struct 读取。

当前 CUDA Phase A 已实现：

- `full5_gpu_solver` 支持可选第三个参数 `row_plan.rpbin`；
- 读取并验证 magic、version、segment count、row count、batch count；
- 启动时打印 row-plan 摘要；
- constraint generation 每轮都会传入临时 row plan，CUDA active diagnostic
  按 exported-row group mapping 分类，不再只依赖 `row 0/1/2+` 的位置约定；
- 尚未使用 row plan 改变 Dykstra 数学；
- 本机没有 CUDA compiler；每次修改 CUDA 文件后仍必须由集群重新编译验证。

当前 CUDA Phase B 诊断路径已实现：

- `FULL5_SCREEN=1` 时，在最终 z 上启动只读 row-screening kernel；
- 统计 violated、active、inactive rows；
- `FULL5_SCREEN_TOL` 可覆盖默认容差；
- 输出 `[screen]` 行，Python parser 可读取；
- `[screen]` 同时输出 `stop_reason=converged|violated`；
- Python side reconstructs full exported G from FUL8 binary and checks
  rows/violated/active/inactive against CUDA `[screen]` counts;
- Screen-count mismatch is now a hard stop:
  `stop_reason=screen_mismatch`, and the run cannot report success.

重要语义区别：

- CUDA `[screen]` 统计**所有导出的 G rows**；
- Python `ActiveSetState` 只管理 **downside rows**；
- 因此 CUDA `[screen].stop_reason` 不能直接替代
  `ActiveSetState.stop_reason`；
- 两者只能在完成 full-G reconstruction 后比较聚合行数，或者
  将 CUDA screen 限定到 downside row group 后再比较。
- 仍然没有改变 Dykstra 更新和最终解。

当前 CUDA Phase C（可选顺序 persistent 路径）已写入源码：

- `FULL5_PERSISTENT=1` 时，一个 block 在一个 kernel 内按原 row 顺序
  完成整段 halfspace Dykstra sweep；
- 行顺序与 `project_halfspace_kernel` 的 host 循环完全一致；
- 不采用 Jacobi/POCS，不合并 correction，不改变数学定义；
- 该路径只减少 host launch 次数，预期收益必须由集群 profiling 验证；
- 该路径已在集群（CUDA 12.2.91，RTX 4090）编译并运行验证，结果见报告。

正式 runner 现在支持：

- `--persistent --profile` 必须成对使用；
- Python 侧只对 CUDA 子进程设置 `FULL5_PERSISTENT=1` 和
  `FULL5_PROFILE=1`，不污染其他求解器；
- `persistent_consistency_errors` 要求 profile 中存在 `sweeps`、
  `persistent_s` 和 `halfspace_kernel_launches`；
- persistent 模式下必须满足
  `halfspace_kernel_launches == sweeps`，否则该轮硬失败；
- `persistent` profile 同时运行 sequential 和 persistent 两个正式步骤，
  以便使用同一源码、同一问题实例做 launch 对照。

## 4. 数学不变量

第一阶段 CUDA 扩展必须保持：

- Dykstra 对 active rows 的顺序更新语义；
- projection 仍然逐 row 作用于 correction vector；
- 未进入 active set 的 rows 不改变 x 或 correction；
- `max_violation`、gap 和原始 objective 使用完整 A/QP 定义。

不能因为 batch plan 或 kernel 合并改变 Dykstra 的数学定义。若未来采用
block/Jacobi/POCS 近似，必须新增算法标识和单独误差审计。

## 5. 计划的 CUDA 改动

### Phase A: metadata plumbing

- 读取 sidecar JSON 或等价的最小 row-plan binary；
- 将 group offsets、row nnz 和 batch 边界复制到 device；
- 不改变求解结果。

### Phase B: exact row evaluation

- 用 segmented reduction 一次计算一个 batch 内的 row slacks；
- 仍由 host/CUDA 顺序执行 Dykstra projection；
- 目标是减少重复全局扫描和 profiler 观测难度。

### Phase C: exact active-row generation

- 在 relaxation 上计算全部 row slacks；
- 仅把 violated rows 加入下一轮 active set；
- 不能把 near-active 或 inactive rows 加入精确求解；
- 保持 `active_tol` 与 `feas_tol` 分离。

### Phase D: grouped or approximate projection

只有在 Phase A--C 完成且 profiling 证明收益不足时才进入。

- 必须明确 algorithm id；
- 必须逐轮记录投影误差；
- 必须与完整 Dykstra reference 对照；
- 不能把近似结果写成 exact constraint generation。

## 6. Profiling ABI

稳定字段由 `portfolio/methods/profiling.py` 定义，包括：

- `sweeps`、`sweep_stream_s`、`solver_wall_s`；
- `equality_s`、`box_s`、`path_l1_s`、`pair_l1_s`、`downside_s`、
  `nonneg_s`、`check_s`；
- `halfspace_kernel_launches`；
- `row0_nnz`、`row1_nnz`、`expected_path`、`expected_pair`；
- `graph_replays`、`graph_chunk_sweeps`、`persistent_s`。

新增字段必须保持向后兼容：旧 JSON 缺字段时读取为缺失，不把缺失值
默认为 0，除非字段明确标注为计数。

## 7. 版本规则

- FUL8 binary 改动必须提升 magic 或显式增加 format version；
- sidecar JSON `schema_version` 改变时不能让旧 reader 静默继续；
- row-kernel plan `schema_version` 改变时必须拒绝未知版本；
- Python 和 CUDA 的 profile schema 必须能单独解析；
- 任一 schema 变化都必须新增 round-trip 测试。

## 8. 本地验收

目前已完成：

- FUL8 binary float32/float64 round-trip；
- export metadata sidecar；
- A-row→G-row 映射；
- row-kernel batch plan；
- profiler JSON schema；
- model conformance tests。

当前状态：

1. exported-row group mapping 修正后的 CUDA 编译与运行已在集群完成；
2. binding suite 的多候选回退已在正式批次中跑通，两个 `(n, N)` 组合都
   找到 cut-required 实例；
3. CUDA build provenance 与严格 manifest 已在正式批次中启用。
