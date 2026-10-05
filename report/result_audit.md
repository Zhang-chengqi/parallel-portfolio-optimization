# 实验结果与报告一致性审计

更新时间：2026-10-05

本文件记录当前正式结果的效力边界。完整的可复现性记录以
[`../REPRODUCIBILITY.md`](../REPRODUCIBILITY.md) 为准；本文只保留审计
结论与历史批次状态。

## 1. 当前正式结果

- 产生数值的提交：`d94d6d4`，项目指纹
  `174834097c301cc17a9c854f495a7ed5e988b12b70ca54775303d8c28683c4c8`。
- 结果归档：`results/formal/`，包含 persistent、
  multiperiod、binding、graph 四个批次，均通过严格 `verify_run.py`。
- 本地验收：`146 passed`，`compileall` 与 `pyflakes` 通过。
- 中文正文 `report.tex` 编译为 24 页 PDF，日志无 Overfull、无未定义引用；
  存在一条 Underfull 提示（纯排版提示，不影响内容）。

## 2. 历史快照的效力

早期中间批次与 pilot 结果已从 `results/` 移除，归档在工作区之外的备份
包中，不能进入当前报告的性能结论。这些批次此前记录的指纹
（如 `89b8da...`、`21aed...`）在当前源码下严格校验失败，因此只保留为
历史证据。

旧 full5 结果中的 MOSEK 时间、cuOSQP 时间、speedup、box 合并收益和
`n=750` 加速均不能作为当前源码的正式数字。它们还受到旧源码、旧模型或
并发 worker 负载差异的影响。

## 3. 当前可以支持的结论

1. 当前源码保留 `sol_constraints.pdf` 的五约束模型，并有模型一致性测试；
2. 当前源码实现精确 downside 行约束生成、Python/CUDA 行元数据和
   row-plan 二进制接口；
3. 当前源码实现保持行顺序与 correction 语义的 persistent halfspace
   sweep，以及 CUDA Graph 重放路径；
4. 当前正式运行中，persistent 把 halfspace kernel launch 从 `50,400` 降到
   `12,600`；CUDA Graph 把 host 侧启动调用降到 `1,260` 次 replay
   （图内 halfspace 节点数不变）。两种执行方式都没有在重复测量中稳定
   转化为 wall-clock 加速；
5. binding 实验在 `n=20` 的 cut-required 实例上完成“发现违反 → 加入行
   → 重解 → 违反归零”闭环，第 0 轮违反 `8/24` 行，第 1 轮为 `0`；
6. 多期 `N=3` 通过统一精度门禁，但 included downside rows 为 0，
   只支持模型与运行链路一致性。

## 4. 正式结果验收链

```bash
bash scripts/cluster_validate.sh "$PWD" 0
```

脚本按 `scripts/cluster_validate.sh` 顶部的默认 run id 生成四个批次，
并运行 pytest、compileall、pyflakes、CUDA 构建、四个 profile 和审计。
正式运行的 run id、提交号和指纹见 `REPRODUCIBILITY.md`；每个批次包含
`manifest.json`、`state/*.json`、CSV 与日志。

## 5. 当前边界

- inactive-row screening 的收益是条件性的，不构成一般 dense-active
  downside 问题的加速结论；
- persistent sweep 与 CUDA Graph 是单 GPU 执行布局改变，不是单实例
  多 GPU 并行；
- 权重空间 downside projection 仍是 `O(n^2)` CPU 数学参考；
- 多 GPU 实验只并行不同 seed，不是单实例多 GPU；
- Fama--French 校准实验不是真实交易表现；
- launch 次数下降不等于运行时间加速。
