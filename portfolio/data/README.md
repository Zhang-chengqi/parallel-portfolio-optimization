# 输入数据

| 文件 | 用途 |
|---|---|
| `FF5_Monthly.csv` | Kenneth French 数据库的月度五因子输入快照 |
| `ff1000_returns.csv` | 基于上述 FF5 快照生成的 1000 资产、240 个月仿真收益 |
| `100_Portfolios.csv` | 辅助组合对照所用的 100 portfolios 数据 |
| `instance_manifest.json` | 输入校验和、风险矩阵规则、预算、seed 和实例族 |

原始数据来源为 [Kenneth French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html)。
原始数据及署名信息保留在 CSV 中，版权与使用条件以数据源为准；项目代码的
Apache-2.0 许可适用于项目自有代码，原始金融数据遵循数据源的使用条件。

`ff1000_returns.csv` 包含因子模型生成的 1000 个仿真资产收益序列。
生成器为 `portfolio.utils.gen_ff1000`，固定 seed 为 42。因子暴露、特异波动
和噪声的生成规则均在该脚本中，输入文件校验和固定在 manifest。

## 复现固定输入

已有快照支持离线运行。重新生成仿真收益的命令为：

```bash
python -m portfolio.utils.gen_ff1000
python -m pytest tests/test_instance_manifest.py -q
```

下载工具 `portfolio.utils.ff_download` 会取得数据源当时的最新版本。
重新下载可能改变样本及校验和；复现本报告使用随附快照。
