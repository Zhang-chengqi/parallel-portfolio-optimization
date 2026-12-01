# 正式结果摘要

`formal/8923fc5/` 对应六类正式实验：conformance、主实例、persistent、
CUDA Graph、多期与 binding。各目录的 `portfolio/` 保存结果 CSV 和 JSON。

- CSV 与已验证历史快照逐字一致。
- JSON 是公开摘要：去掉命令、机器环境和输出日志等运行细节，本机绝对路径
  标记为省略；结果数值、逐轮状态和 profiling 计数保留。
- `formal/8923fc5/source_manifest.json` 同时记录历史原始文件与公开文件的
  SHA-256，以及原实验提交。

该摘要用于重画报告图和核对表格。新运行生成完整的原始构建日志及运行状态
目录，供 provenance 验证使用。
后续运行写入 `results/runs/` 或显式外部目录，均与此固定摘要分开。

结果解释见 [docs/results.md](../docs/results.md)，复现新运行见
[REPRODUCIBILITY.md](../REPRODUCIBILITY.md)。
