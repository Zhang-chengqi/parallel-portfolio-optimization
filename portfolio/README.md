# Python 模型与实验

完整五约束主线依次为：

1. `solvers/full5_problem.py`：模型生成、原始目标和完整可行性检查。
2. `benchmarks/full5_reference.py`：MOSEK 参考解。
3. `benchmarks/full5_gpu_structured.py`：结构化 CUDA 导出与求解。
4. `benchmarks/full5_constraint_generation.py`：完整扫描与 downside 行增补。
5. `benchmarks/full5_speed_repeat.py`、`full5_summary.py`：重复运行与汇总。

`methods/` 提供排序式 pair 范数、halfspace 投影、行分组与二进制 row plan。
`full5_binding_suite.py` 验证确实需要增补行的实例，`full5_multigpu.py`
将独立任务分配到不同 GPU。全宽 1000 列输入下，不同 seed 标签对应同一
数值实例的重复计时。

`pytorch_admm/`、`relu_qp/` 及其他 benchmark 是辅助对照；相应目标形式和
约束以各入口为准。当前完整模型共享 `v=u` 参考组合。

在仓库根目录运行模块，使用 `DYAN_RUN_ROOT` 或 runner 的 `--run-root`
选择输出位置。构建与实验命令见 [复现指南](../REPRODUCIBILITY.md)，
输入出处见 [数据说明](data/README.md)。
