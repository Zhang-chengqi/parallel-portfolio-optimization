# Cluster Validation Plan

日期：2026-10-05

本文件是本地代码冻结后的单次集群验证入口。当前不要拆分执行或人工拼接
中间结果。

## 1. 同步后执行

在集群项目根目录执行：

```bash
bash scripts/cluster_validate.sh "$PWD" 0
```

第二个参数是 `CUDA_VISIBLE_DEVICES`。该脚本依次完成：

1. 运行集群 preflight，检查 cmake、nvcc、nvidia-smi、pytest、pyflakes、
   MOSEK license、Git 和仓库外 run root；
2. 记录 git commit 和 project fingerprint；
3. 运行 Python 全量测试和 `compileall`；
4. 构建 GPU 与 double CUDA solver；
5. 运行 `conformance` profile；
6. 运行 `main` profile；
7. 运行 `persistent` profile；
8. 运行 `multiperiod` profile；
9. 扫描并自动选择 `N=1/3` cut-required downside 实例，运行 `binding`
   profile；
10. 运行 `graph` profile；
11. 对六个 run 分别调用严格 provenance 门禁的 `scripts/verify_run.py`；
12. 生成 audit 文件，汇总 sequential/persistent、CUDA Graph、多期指标和
    binding suite。

六个 run id 由 `scripts/cluster_validate.sh` 顶部的 `CONFORMANCE_RUN`、
`MAIN_RUN`、`PERSISTENT_RUN` 等
变量给出，默认值以脚本为准；正式运行的 run id 另见 `REPRODUCIBILITY.md`。
结果目录位于 `RUN_ROOT`（默认 `$HOME/runs/dyan`）：

```text
$RUN_ROOT/$PERSISTENT_RUN
$RUN_ROOT/$MULTIPERIOD_RUN
$RUN_ROOT/$GRAPH_RUN
$RUN_ROOT/$BINDING_RUN
$RUN_ROOT/$CONFORMANCE_RUN
$RUN_ROOT/$MAIN_RUN
```

可通过环境变量覆盖：

```bash
RUN_ROOT=/path/to/results \
CONFORMANCE_RUN=conformance_name \
MAIN_RUN=main_name \
PERSISTENT_RUN=persistent_name \
MULTIPERIOD_RUN=multiperiod_name \
BINDING_RUN=binding_name \
GRAPH_RUN=graph_name \
AUDIT_RUN=cluster_audit_name.md \
bash scripts/cluster_validate.sh /path/to/project 5
```

## 2. 必须回传

- 六个 run 的 `manifest.json`；
- 六个 run 的 `state/*.json`；
- `portfolio/*.csv` 和 `*.json`；
- 编译器与 CUDA 版本；
- `persistent` 的 `halfspace_kernel_launches == sweeps` 证据；
- multiperiod 的 `N=1/3` 目标、gap、violation 和失败状态。
- `binding_instance_scan.json`、`full5_binding_suite.json`；
- 生成的 `cluster_audit_*.md`；
- binding suite 每个 `(n,N)` 至少有一个 `included_downside >= 1` 的成功实例。

如果只是同步当前 dirty worktree 做诊断，可显式使用：

```bash
FORMAL=0 bash scripts/cluster_validate.sh "$PWD" 0
```

`FORMAL=0` 的结果不会通过 `--require-clean-git`，只能用于调试，不能进入
报告或最终证据。

## 3. 验收门槛

- `verify_run.py` 全部通过；
- manifest 必须记录 `git_dirty=false`、CUDA arch、构建命令和二进制哈希；
- accuracy/gap/violation 达到统一门槛；
- persistent 无 launch-count mismatch；
- multiperiod 没有 missing pair、timeout 或静默失败；
- 所有报告数字能追溯到上述 run。
