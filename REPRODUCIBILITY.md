# 可复现性记录

本文件记录 `report/report.tex` 所引用数值的代码版本、运行环境、实例协议、
验证门禁和结果字段。报告正文只引用本文件列出的正式批次；历史
`d94d6d4` 结果和中间诊断批次不作为当前结论。

## 1. 代码版本与结果边界

| 项目 | 值 |
|---|---|
| 仓库 | `https://github.com/Zhang-chengqi/parallel-portfolio-optimization` |
| 实现分支 | `codex/full5-completion` |
| 项目基线 | `ab053f86457563c420e0b37747c1ed63590feeec` |
| 正式实验代码提交 | `16b9de2625848c5f550f0b275d76078b6d39683e` |
| 正式工作区状态 | clean，`git_dirty=false` |
| 项目指纹 | `2bd8017f91bc17779228cb8556fde384eb3edb23765297c441a8a6268cbd22c9` |
| 集群外部 run root | `/home/zcq/runs/dyan` |
| 本地验证快照 | `results/formal/16b9de2/`（被 `.gitignore` 排除） |

`16b9de2` 是产生数值的求解代码提交。此后的文档、表格和报告排版修改不改变
模型、CUDA 二进制或实验结果；复核数值时应以 manifest 记录的
`git_commit=16b9de2` 为准，而不是用后续文档提交覆盖该字段。

## 2. 正式实验批次

| 用途 | run id | manifest |
|---|---|---|
| 小规模模型一致性 | `conformance_16b9de2` | `conformance_16b9de2/manifest.json` |
| 主实例三方法对比 | `main_16b9de2` | `main_16b9de2/manifest.json` |
| sequential/persistent 消融 | `persistent_16b9de2` | `persistent_16b9de2/manifest.json` |
| 多期一致性 | `multiperiod_16b9de2` | `multiperiod_16b9de2/manifest.json` |
| cut-required binding 实例 | `binding_16b9de2` | `binding_16b9de2/manifest.json` |
| CUDA Graph 消融 | `graph_16b9de2` | `graph_16b9de2/manifest.json` |

六个目录都包含 `manifest.json`、`state/*.json`、`portfolio/*.csv`、
`portfolio/*.json` 和 `logs/`。跨批次审计位于
`cluster_audit_16b9de2.md`。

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

Windows 支持 Python 测试、CPU 构建和 CUDA 13 smoke build；正式性能结果只来自
上述 Ubuntu/CUDA 12.2 环境。README 列出了完整的 Windows 支持边界。

## 4. 构建与正式运行

```bash
git clone https://github.com/Zhang-chengqi/parallel-portfolio-optimization.git
cd parallel-portfolio-optimization
git checkout 16b9de2625848c5f550f0b275d76078b6d39683e

source /etc/profile.d/lmod.sh
ml CUDA/12.2.0
conda activate dyan

python -m pytest -q
python -m compileall -q portfolio scripts experiments tests
python -m pyflakes portfolio scripts experiments tests

FORMAL=1 \
RUN_ROOT="$HOME/runs/dyan" \
bash scripts/cluster_validate.sh "$PWD" 0
```

`cluster_validate.sh` 依次完成：

1. preflight 检查 Ubuntu、CUDA 12.2、GPU 可见性、MOSEK、Python 依赖、
   pyflakes、Git、外部 run root 的写权限和剩余空间；
2. 全量 pytest、compileall 和 pyflakes；
3. 构建 GPU 与 double CUDA 二进制并写入 provenance；
4. 运行 conformance、main、persistent、multiperiod、binding 和 graph；
5. 对每个 run 调用严格 `verify_run.py`；
6. 生成跨批次审计。

正式批次中远端 pytest 为 `190 passed`，CUDA 12.2 构建通过，六个 run 均通过
严格验证。

## 5. 验证命令

对每个 run 执行：

```bash
python scripts/verify_run.py "$RUN_ROOT/<run_id>" \
  --require-clean-git \
  --require-build-provenance \
  --require-external-run-root
```

跨批次审计：

```bash
python scripts/audit_cluster_results.py \
  --persistent-run "$RUN_ROOT/persistent_16b9de2" \
  --multiperiod-run "$RUN_ROOT/multiperiod_16b9de2" \
  --binding-run "$RUN_ROOT/binding_16b9de2" \
  --graph-run "$RUN_ROOT/graph_16b9de2" \
  --require-build-provenance \
  --require-external-run-root \
  --require-clean-git \
  --out "$RUN_ROOT/cluster_audit_16b9de2.md"
```

审计要求：

- sequential：`halfspace_kernel_launches == sweeps * nh_used`；
- persistent：`halfspace_kernel_launches == sweeps`；
- graph：`graph_replays * graph_chunk_sweeps == sweeps`；
- multiperiod 的 `N=1/3` 均存在、无 timeout、无缺失 pair；
- binding suite 每个时期档至少加入一条 downside 行。

## 6. 数据与实例协议

固定协议见 `portfolio/data/instance_manifest.json`。

| 文件 | 规范化 SHA256 |
|---|---|
| `portfolio/data/FF5_Monthly.csv` | `53585f1413618587a26066ffcf3ee73dc1478b0a6ce70c81ba41e767bd6db4be` |
| `portfolio/data/ff1000_returns.csv` | `e9c7e07215b652795b49bdc5076b9b10b80ecdf75c2dadcb96ed7d87278f1630` |

主实例参数：

```text
n=1000, N=1, seed=42
global_budget=[0.0, 0.80]
downside_budget=0.000201
a5pair=0.05
A_i=max(var(r_i), 1e-12) I_N
v=u=w0=(1/n, ..., 1/n)
```

`FF5_Monthly.csv` 使用最后 240 个月窗口。`ff1000_returns.csv` 由局部
`RandomState(42)` 生成，不修改 NumPy 全局随机状态。`A_i` 与 `v=u` 是实例
选择，不是原题唯一推导结果；报告明确记录了这一边界。

## 7. 报告数字字段映射

| 报告内容 | 原始字段 |
|---|---|
| 主实例规模 | `main_16b9de2/portfolio/full5_comparison.csv` 的 `n,N` |
| MOSEK 时间与 CI | `method=mosek` 的 `wall_s,ci95_low,ci95_high` |
| 原始 cuOSQP 失败 | `method=original_cuosqp` 的 `status,wall_s,obj_gap,max_violation` |
| 改进 cuOSQP | `method=structured_cuosqp` 的 `wall_s,obj_gap,max_violation` |
| launch/replay | constraint-generation JSON 的 `rounds[*].profile.*` |
| 阶段时间 | `rounds[*].profile.{equality_s,path_l1_s,pair_l1_s,downside_s,persistent_s,check_s}` |
| binding 轮次 | `binding_16b9de2/portfolio/binding/binding_n20_N{1,3}.json` |
| multiperiod | `multiperiod_16b9de2/portfolio/full5_constraint_generation_N{1,3}.json` |
| 审计表 | `cluster_audit_16b9de2.md` |

## 8. 主要正式数值

主实例 `n=1000, N=1`：

| 方法 | 有效运行 | solver-process 时间 | 最大违反量 | 相对目标 gap | 状态 |
|---|---:|---:|---:|---:|---|
| MOSEK | 10/10 | `43.238615 s`，95% CI `[42.857233, 43.619997]` | `6.301e-15` | 参考值 | optimal |
| 原始 cuOSQP | 0/1 | `131.6163 s` | `1.158e+04` | `5.849e+03` | max_iter |
| 改进 cuOSQP | 10/10 | `2.145654 s`，95% CI `[2.139969, 2.151339]` | `2.287e-14` | `7.511e-09` | converged |

原始 cuOSQP 没有求出有效解，表中时间只记录失败前的运行时长，不能解释为
“比 MOSEK 慢”或“比 MOSEK 快”。改进方法的单批次时间比为
`43.238615 / 2.145654 = 20.15`；该比值仍受共享节点条件约束，报告把它写成
本批次的观测值，不写成跨环境保证。

## 9. 结果快照与图表

本地快照位于忽略跟踪的 `results/formal/16b9de2/`。从快照生成图：

```bash
python scripts/plot_report_figures.py
```

脚本只读取上述六个 run，不重新求解，也不使用 stdout 或手工表。输出为
`report/figures/*.pdf` 与 `*.svg`；PNG 预览写到忽略目录仅供视觉检查。
正文 PDF、图和结果快照均不推送到 GitHub。

## 10. 历史批次处理

- `d94d6d4` 以及更早 pilot 只保留为历史参考，不能作为当前源码证据。
- `283b1c6` 批次的 `main` 因共享 slack 分解 residual 固定为 `2e-4` 而失败，
  已由 `sync_decomposition_kernel` 修复。
- `6efde7c` 批次的 Graph profile 缺少 `sweeps` 字段，已由 `16b9de2` 修复。
- 正式报告不替换、不删除原始 cuOSQP 的失败样本，也不把 max_iter 行当作
  成功运行。
