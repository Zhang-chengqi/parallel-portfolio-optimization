# 实验结果与报告一致性审计

更新时间：2026-10-29

完整复现协议以 [`../REPRODUCIBILITY.md`](../REPRODUCIBILITY.md) 为准。本文只记录
当前可进入报告的正式结果和不能进入报告的历史材料。

## 1. 当前正式结果

当前实现分支尚未生成最终正式实验批次，因此本版报告不得引用任何旧的
目标值、求解时间、speedup、launch 收益或 binding 数字。

正式结果必须同时满足：

1. 来自冻结后的新 Git commit；
2. 写入仓库外 `RUN_ROOT`；
3. 有 `manifest.json`、`state/*.json`、原始 CSV/JSON 和日志；
4. 通过 `scripts/verify_run.py` 的干净提交、外部运行目录和二进制
   provenance 门禁；
5. 通过 `scripts/audit_cluster_results.py` 的 launch/replay 不变量检查。

## 2. 历史材料效力

旧 `d94d6d4` 批次及更早 pilot 结果只保留为历史参考，不能作为当前源码的
正式证据。旧结果使用的源码、实例参数、CUDA 构建、数据文件或运行环境与
当前冻结流程不一致时，必须重新运行，不能修补或复制旧数字。

## 3. Binding 判定

`cut_required` 只表示：在移除完整 downside group (5) 后得到的 relaxed
MOSEK 解上，至少一条原始 downside 行满足 `slack < -active_tol`。

- `active` 和 `near_active` 不能代替 `violated`；
- `cut_required` 不等于 wall-clock speedup；
- 允许一个实例被 exact constraint generation 选中，也不代表所有实例都会
  获得时间收益；
- relaxed 解没有负 slack 时必须判定为 `none`。

## 4. 正式结果验收链

冻结新 commit 后运行：

```bash
FORMAL=1 RUN_ROOT="$HOME/runs/dyan" bash scripts/cluster_validate.sh "$PWD" 0
python scripts/verify_run.py "$RUN_DIR" \
  --require-clean-git \
  --require-build-provenance \
  --require-external-run-root
python scripts/audit_cluster_results.py \
  --persistent-run "$PERSISTENT_RUN" \
  --multiperiod-run "$MULTIPERIOD_RUN" \
  --binding-run "$BINDING_RUN" \
  --graph-run "$GRAPH_RUN" \
  --require-build-provenance \
  --require-external-run-root \
  --require-clean-git \
  --out "$AUDIT_OUT"
```

实际 run id、commit、fingerprint 和 manifest 路径在正式批次完成后再写入
`REPRODUCIBILITY.md` 与 `docs/PROJECT_STATUS.md`。

## 5. 当前边界

- inactive-row screening、persistent sweep 和 CUDA Graph 是待验证的执行布局，
  当前没有新的正式时间结论；
- persistent/Graph 的 launch 次数下降不能自动解释为 wall-clock 加速；
- 多 GPU 实验并行的是不同 seed，不是单个实例的跨 GPU 分解；
- Fama-French 数据生成的是研究基准，不代表真实可交易收益；
- 当前实例固定 `v=u=w0`，不支持任意 `v_i != u_i`。
