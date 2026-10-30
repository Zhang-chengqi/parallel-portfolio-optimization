# 可复现性记录

本文件记录 `report/report.tex` 所引用数值的代码版本、实例协议、运行环境、
验证门禁和结果字段。正式结果只来自干净提交和仓库外 run root。

## 1. 代码版本与结果边界

| 项目 | 值 |
|---|---|
| 仓库 | `https://github.com/Zhang-chengqi/parallel-portfolio-optimization` |
| 实现分支 | `codex/full5-completion` |
| 项目基线 | `ab053f86457563c420e0b37747c1ed63590feeec` |
| 正式实验代码提交 | `8923fc50bcb301873cb147c530ac687d1eb40ccc` |
| 正式工作区状态 | clean，`git_dirty=false` |
| 项目指纹 | `7c666092fb35664d1d543157aa08b9bf2df03d0a651c95bbde945674f97137c0` |
| 集群外部 run root | `/home/zcq/runs/dyan` |
| 本地验证快照 | `results/formal/8923fc5/`（被 `.gitignore` 排除） |

`8923fc5` 是当前正式数值对应的求解代码提交。此后的报告和文档提交不改变
模型、CUDA 二进制或实验结果。复核时以 manifest 中的
`git_commit=8923fc5...` 为准。

## 2. 正式实验批次

| 用途 | run id | manifest |
|---|---|---|
| 小规模模型一致性 | `conformance_8923fc5` | `conformance_8923fc5/manifest.json` |
| 主实例三方法对比 | `main_8923fc5` | `main_8923fc5/manifest.json` |
| sequential/persistent 消融 | `persistent_8923fc5` | `persistent_8923fc5/manifest.json` |
| 多期一致性 | `multiperiod_8923fc5` | `multiperiod_8923fc5/manifest.json` |
| cut-required binding 实例 | `binding_8923fc5` | `binding_8923fc5/manifest.json` |
| CUDA Graph 消融 | `graph_8923fc5` | `graph_8923fc5/manifest.json` |

跨批次审计为 `cluster_audit_8923fc5.md`。六个 run 都包含
`manifest.json`、`state/*.json`、`portfolio/*.csv`、`portfolio/*.json`
和 `logs/`。

## 3. 硬件与软件环境

| 项目 | 值 |
|---|---|
| 操作系统 | Ubuntu 20.04.6 LTS |
| 内核 | Linux 5.15.0-139-generic |
| CUDA toolkit | 12.2.91（`ml CUDA/12.2.0`） |
| NVIDIA 驱动 | 535.183.01 |
| GPU | 8 x NVIDIA GeForce RTX 4090，24564 MiB/卡，计算能力 8.9 |
| Python | 3.10.21（Conda `dyan`） |
| NumPy / SciPy | 1.26.4 / 1.15.3 |
| PyTorch | 2.2.2 |
| MOSEK | 11.2.4，许可证可用 |
| CMake | 3.29.0 |
| 构建架构 | `CMAKE_CUDA_ARCHITECTURES=89` |

本地 Windows 兼容检查环境为 Windows 11 家庭版（`10.0.26200`）、
Python 3.13.7、CMake 4.2.3、CUDA toolkit 13.0.3 和 RTX 4060 Laptop GPU。
该环境用于 Python 回归、路径及二进制布局检查；CUDA 构建和运行按本机
toolkit 尽力兼容。正式性能结果只从上述 Ubuntu/CUDA 12.2 环境产生。

## 4. 构建与正式运行

```bash
git clone https://github.com/Zhang-chengqi/parallel-portfolio-optimization.git
cd parallel-portfolio-optimization
git checkout 8923fc50bcb301873cb147c530ac687d1eb40ccc

source /etc/profile.d/lmod.sh
ml CUDA/12.2.0
conda activate dyan

python -m pytest -q
python -m compileall -q portfolio scripts experiments tests
python -m pyflakes portfolio scripts experiments tests

FORMAL=1 \
RUN_ROOT="$HOME/runs/dyan" \
STAMP=8923fc5 \
bash scripts/cluster_validate.sh "$PWD" 0
```

`cluster_validate.sh` 依次检查 Ubuntu、CUDA、GPU、MOSEK、依赖和 run root，
运行全量测试、CUDA 构建、六个 profile、严格 verifier 和 audit。本次批次
远端测试为 `201 passed`。

## 5. 验证命令

每个 run：

```bash
python scripts/verify_run.py "$RUN_ROOT/<run_id>" \
  --require-clean-git \
  --require-build-provenance \
  --require-external-run-root
```

跨批次审计：

```bash
python scripts/audit_cluster_results.py \
  --persistent-run "$RUN_ROOT/persistent_8923fc5" \
  --multiperiod-run "$RUN_ROOT/multiperiod_8923fc5" \
  --binding-run "$RUN_ROOT/binding_8923fc5" \
  --graph-run "$RUN_ROOT/graph_8923fc5" \
  --require-build-provenance \
  --require-external-run-root \
  --require-clean-git \
  --out "$RUN_ROOT/cluster_audit_8923fc5.md"
```

`verify_run.py` 对 conformance、main、persistent、multiperiod、binding 和
graph 使用静态 required-step 映射，不从 manifest 自行推断必须包含哪些步骤。

报告数值宏和图形：

```bash
python scripts/formal_report_values.py \
  --comparison results/formal/8923fc5/main_8923fc5/portfolio/full5_comparison.csv
python scripts/formal_report_values.py \
  --comparison results/formal/8923fc5/main_8923fc5/portfolio/full5_comparison.csv \
  --check
python scripts/plot_report_figures.py
```

## 6. 数据与实例协议

固定协议见 `portfolio/data/instance_manifest.json`。

| 文件 | 规范化 SHA256 |
|---|---|
| `portfolio/data/FF5_Monthly.csv` | `53585f1413618587a26066ffcf3ee73dc1478b0a6ce70c81ba41e767bd6db4be` |
| `portfolio/data/ff1000_returns.csv` | `e9c7e07215b652795b49bdc5076b9b10b80ecdf75c2dadcb96ed7d87278f1630` |

主实例：

```text
n=1000, N=1, seed=42
solver_return_months=240
global_budget=[0.0, 0.80]
downside_budget=0.000201
a5pair=0.05
A_i=max(var(r_i), 1e-12) I_N
v=u=w0=(1/n, ..., 1/n)
```

`FF5_Monthly.csv` 使用最后 240 个月生成收益；full5 solver 的
`DEFAULT_FULL5_MONTHS=240`，正式输出在 reference、GPU、original、summary
和 constraint-generation 路径中记录或校验 `months=240`。

## 7. 报告数字字段映射

| 报告内容 | 原始字段 |
|---|---|
| 主实例规模与窗口 | `main_8923fc5/portfolio/full5_comparison.csv` 的 `n,N,months` |
| MOSEK 时间与 CI | `method=mosek` 的 `wall_s,ci95_low,ci95_high` |
| 原始 cuOSQP 失败 | `method=original_cuosqp` 的 `status,wall_s,obj_gap,max_violation` |
| 改进 cuOSQP | `method=structured_cuosqp` 的 `wall_s,obj_gap,max_violation` |
| launch/replay | constraint-generation JSON 的 `rounds[*].profile.*` |
| 阶段时间 | `rounds[*].profile` 的对应计时桶 |
| binding 轮次 | `binding_8923fc5/portfolio/binding/binding_n20_N{1,3}.json` |
| multiperiod | `multiperiod_8923fc5/portfolio/full5_constraint_generation_N{1,3}.json` |
| 审计表 | `cluster_audit_8923fc5.md` |

## 8. 主要正式数值

主实例 `n=1000,N=1,months=240`：

| 方法 | 有效运行 | solver-process 时间 | 最大违反量 | 相对 gap | 状态 |
|---|---:|---:|---:|---:|---|
| MOSEK | 10/10 | `98.949124 s`，95% t-CI `[71.820711, 126.077537]` | `2.455e-08` | 参考值 | optimal |
| 原始 cuOSQP | 0/1 | `437.358700 s` | `3.122e+03` | `4.915e+03` | max_iter |
| 改进 cuOSQP | 10/10 | `3.292288 s`，95% t-CI `[3.226679, 3.357897]` | `2.287e-14` | `2.820e-06` | converged |

观测时间比中心值为 `98.949124 / 3.292288 = 30.05`，由端点 CI 得到的区间为
`[21.39, 39.07]`。MOSEK 计时包含 Python 模型构建，而改进 cuOSQP 计时只覆盖
solver 进程、不包含问题导出；因此该比值不是同口径加速比，也不是配对 A/B
时间差。

两轮约束生成累计：

- sequential halfspace launch：`242,400`；
- persistent block launch：`600`；
- CUDA Graph replay：`60`，图内仍执行 `242,400` 个节点。

## 9. 结果快照与图表

```bash
python scripts/plot_report_figures.py
```

默认读取 `results/formal/8923fc5/`，生成 `report/figures/*.pdf` 和 `*.svg`。
PNG 预览只写到忽略目录用于视觉检查。正文 PDF、图和结果快照均不进入 Git。

## 10. 历史批次处理

- `d94d6d4` 和更早 pilot 只保留为历史参考；
- `c52b4c8` 的六个 run 因总体标准差和旧报告数字问题退为历史批次；
- `16b9de2` 使用 120 个月 solver 窗口和正态近似 CI，不再是最终正式证据；
- `283b1c6` 的 main 因共享 slack 分解 residual 停止下降而无效；
- `6efde7c` 的 Graph profile 缺少 `sweeps`，已由后续修复覆盖；
- 正式报告保留原始 cuOSQP 的 max_iter 失败样本，不删除、不替换。
