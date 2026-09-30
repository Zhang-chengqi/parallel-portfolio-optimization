# Cluster Validation Plan

日期：2026-09-30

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
5. 运行 `persistent` profile，默认写入 `persistent_20260928_v5`；
6. 运行 `multiperiod` profile，默认写入 `multiperiod_20260928_v5`；
7. 运行 `graph` profile，默认写入 `graph_20260928_v5`；
8. 扫描并自动选择 `N=1/3` cut-required downside 实例，运行
   `binding_20260928_v5`；
9. 对四个 run 分别调用严格 provenance 门禁的 `scripts/verify_run.py`；
10. 生成 `cluster_audit_20260928_v5.md`，汇总 sequential/persistent、
   CUDA Graph、多期指标和 binding suite。

默认结果目录：

```text
~/runs/dyan/persistent_20260928_v5
~/runs/dyan/multiperiod_20260928_v5
~/runs/dyan/graph_20260928_v5
~/runs/dyan/binding_20260928_v5
```

可通过环境变量覆盖：

```bash
RUN_ROOT=/path/to/results \
PERSISTENT_RUN=persistent_name \
MULTIPERIOD_RUN=multiperiod_name \
BINDING_RUN=binding_name \
GRAPH_RUN=graph_name \
AUDIT_RUN=cluster_audit_name.md \
bash scripts/cluster_validate.sh /path/to/project 5
```

## 2. 必须回传

- 三个 run 的 `manifest.json`；
- 三个 run 的 `state/*.json`；
- `portfolio/*.csv` 和 `*.json`；
- 编译器与 CUDA 版本；
- `persistent` 的 `halfspace_kernel_launches == sweeps` 证据；
- multiperiod 的 `N=1/3` 目标、gap、violation 和失败状态。
- `binding_instance_scan.json`、`full5_binding_suite.json`；
- `cluster_audit_20260928_v5.md`；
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
