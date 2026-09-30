# Decision Log

日期：2026-09-27

## 1. 当前主实验路径

保留并优先完成：

1. 完整五约束 `build_full5` 模型；
2. exact downside constraint generation；
3. 只把 violated downside rows 加入下一轮；
4. CUDA row screening、row-plan 和 persistent sequential sweep；
5. 所有正式数字绑定 manifest、CSV 和源码 fingerprint。

这条路径保持现有 lifted-q ADMM 语义，改动可以由测试和运行状态直接
证明。

## 2. 权重空间 downside projection 的定位

`project_downside_row_with_reference` 和
`project_downside_rows_dykstra` 已经证明：

- 原约束 (5) 可以在权重空间精确投影；
- reference loss、pair strict active、tie 和 boundary 可以统一处理；
- 多行顺序 Dykstra correction 可以保持。

当前不作为主 CUDA replace：

- 单-row reference projection 仍是 `O(n^2)`；
- 多行 Dykstra 的 correction 和投影顺序尚未 GPU 化；
- 在 binding rows 很多时，不能先假设它会比显式 sparse q-row 更快。

因此它当前的角色是：

1. 数学正确性参考；
2. tie/boundary 回归测试；
3. 未来设计新 splitting 的候选；
4. 不是当前报告中的已实现性能贡献。

## 3. 明确拒绝的捷径

- 不用 Jacobi/POCS 冒充标准 Dykstra；
- 不用“当前 slack 小”跳过带 correction 的 row，除非有安全
  screening 证明；
- 不把 inactive-row 加速写成一般 dense downside 加速；
- 不把 pair-only 投影写成完整约束 (5) 投影；
- 不把本机未编译的 CUDA 源码写成已通过集群验证。

## 4. 进入集群前的本地验收

- Python 全量测试通过；
- C++/CUDA 源码和 ABI 静态检查完成；
- 所有新增 runner step 已有 dry-run 或命令级测试；
- 报告中的历史数字已标注为历史或待 manifest 绑定；
- 一次同步后才运行集群 build、persistent、multi-period 和正式对比。
