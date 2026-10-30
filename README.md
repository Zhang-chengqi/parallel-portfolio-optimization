# 投资组合优化问题的并行高效求解研究

本仓库是大学生研究计划项目的代码与实验数据，围绕**大规模投资组合优化二次规划（QP）的并行高效求解**展开：

- **cuosqp**：GPU 加速的 ADMM QP 求解器。基于论文 *GPU-accelerated ADMM for Large-scale Quadratic Programming*（Schubiger, Banjac & Lygeros, JPDC 2020）复现并改进，CUDA 代数后端与 PCG 线性系统求解器全部从零编写。
- **portfolio**：基于 Fama-French 数据的组合优化基准，对比 GPU 求解器与 MOSEK 等求解器的性能。
- **report**：LaTeX 正文与结果绘图脚本。`report/report.tex` 是当前正式中文正文，旧版正文保存在本地 `report/archive/report_legacy.tex`；正文源文件已纳入 Git，正文 PDF 与图 PDF 暂不跟踪。克隆后需要先把集群正式运行结果复制到 `results/formal/`，再运行 `scripts/plot_report_figures.py` 生成图，最后用 `xelatex` 编译。

长期实施计划与当前状态见
[`docs/superpowers/plans/2026-10-29-full5-portfolio-qp-completion.md`](docs/superpowers/plans/2026-10-29-full5-portfolio-qp-completion.md)
和 [`docs/PROJECT_STATUS.md`](docs/PROJECT_STATUS.md)。

## 仓库结构

```
cuosqp/                 GPU 加速 ADMM QP 求解器（C / CUDA / CMake）
  gpu/                  GPU 加速核心：PCG 求解器、CUDA 代数后端、内存管理
  osqp/                 OSQP 框架（派生自 OSQP，Apache-2.0，修改见 cuosqp/NOTICE）
  benchmarks/           标准 QP 问题生成器与基准测试
  results/              历史基准结果；新结果写入 ~/runs/dyan
portfolio/              组合优化基准（Python）
  solvers/              求解器实现与封装（prox ADMM、cuosqp 接口、统一问题生成 scan_problems.py 等）
  pytorch_admm/         PyTorch ADMM 基线
  relu_qp/              ReLU-QP 基线
  benchmarks/           对比实验脚本；完整五约束主线见 full5_reference.py、full5_gpu_structured.py、full5_speed_repeat.py、full5_summary.py
  benchmarks/legacy/    方法演进原型和旧对比 runner（不作为主线入口）
  data/                 Fama-French 公开数据
  results/              历史对比结果（不作为正式结论）
results/                本地已验证结果快照；默认不纳入 Git
report/
  scripts/              结果绘图脚本（correctness / comparison / phase / decomposition / full5 / precision / bench / prox）
  figures/              生成的图表
```

`cuosqp/results/` 和 `portfolio/results/` 只保留历史或诊断输出。正式数字
产生于仓库外 run root，带 `manifest.json`、`state/`、原始 CSV/JSON 和日志，
并通过严格 provenance 验证。通过验证的快照可以复制到本地
`results/formal/<commit-prefix>/` 供绘图使用；`results/` 默认被 `.gitignore`
排除，不进入 GitHub。

## 构建与运行

统一入口不依赖操作系统后缀。`build.py` 自动处理 CMake 的单配置/多配置布局、
Windows `.exe`、Linux 可执行文件以及 `.dll`/`.so`。

本地 Windows 兼容环境为 Windows 11 家庭版（内核版本 `10.0.26200`）、
Python 3.13.7、CMake 4.2.3、CUDA toolkit 13.0.3 和 RTX 4060 Laptop GPU。
该环境用于 Python 回归、路径和二进制布局检查；CUDA 构建与运行按本机
toolkit 尽力兼容，不进入正式性能结论。正式实验只以 Ubuntu 20.04.6、
CUDA 12.2、Python 3.10、MOSEK 11.2.4 和 RTX 4090 结果为准。

当前正式结果对应实验代码提交
`8923fc50bcb301873cb147c530ac687d1eb40ccc`。实际运行环境如下：

| 项目 | 版本/配置 |
|---|---|
| 操作系统 | Ubuntu 20.04.6 LTS |
| 内核 | Linux 5.15.0-139-generic |
| CUDA toolkit | 12.2.91 |
| NVIDIA 驱动 | 535.183.01 |
| GPU | 8 x NVIDIA GeForce RTX 4090，24564 MiB/卡，计算能力 8.9 |
| Python | 3.10.21（Conda `dyan`） |
| NumPy / SciPy | 1.26.4 / 1.15.3 |
| PyTorch | 2.2.2 |
| MOSEK | 11.2.4 |
| CMake | 3.29.0 |
| 编译变体 | 主实验与计时实验使用 double；single 只用于兼容性和精度对照 |

正式批次由以下命令产生，六个 run 均通过
`verify_run.py --require-clean-git --require-build-provenance --require-external-run-root`：

```bash
source /etc/profile.d/lmod.sh
ml CUDA/12.2.0
conda activate dyan
FORMAL=1 RUN_ROOT="$HOME/runs/dyan" bash scripts/cluster_validate.sh "$PWD" 0
```

run id 为 `conformance_8923fc5`、`main_8923fc5`、`persistent_8923fc5`、
`multiperiod_8923fc5`、`binding_8923fc5` 和 `graph_8923fc5`。

首次使用需要创建一个独立的 Conda 环境：

```bash
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
conda config --remove-key proxy_servers
conda clean -i -y

conda create -n dyan python=3.10 -y \
  --override-channels \
  -c https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main
conda activate dyan
python -m pip install -r requirements.txt -r requirements-dev.txt \
  -i https://pypi.tuna.tsinghua.edu.cn/simple
python -m pip install torch==2.2.2 -i https://pypi.tuna.tsinghua.edu.cn/simple
```

也可以通过 `pyproject.toml` 的可选依赖一次安装数据、MOSEK、PyTorch 基线和
开发工具：

```bash
python -m pip install -e ".[all]"
```

安装后检查 CUDA 支持：

```bash
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

如果最后一项不是 `True`，再尝试官方 CUDA 12.1 wheel 源：

```bash
python -m pip install torch==2.2.2 \
  --index-url https://download.pytorch.org/whl/cu121
```

`mosek` 还需要集群上的有效许可证。

运行前先通过 `nvidia-smi` 选择当前空闲的物理 GPU，例如物理卡 2：

```bash
python scripts/build.py
python scripts/run_all.py --profile smoke --skip-build --gpu 2 \
  --run-id smoke --overwrite
python scripts/run_all.py --profile main --skip-build --gpu 2 \
  --run-id main --overwrite
python scripts/run_all.py --profile stress --skip-build --gpu 2 \
  --run-id stress --overwrite
```

正式结果建议写入仓库外目录，避免 runner 产物改变工作树状态：

```bash
python scripts/run_all.py \
  --profile main \
  --only plot_full5 \
  --run-root "$HOME/runs/dyan" \
  --run-id full5_quick_check \
  --gpu 0 \
  --overwrite
python scripts/verify_run.py "$HOME/runs/dyan/full5_quick_check"
```

`--only plot_full5` 会默认展开其依赖闭包，依次运行
`full5_reference`、`full5_baseline`、`full5_gpu`、
`full5_speed_repeat`、`full5_summary` 和绘图步骤。只重算单个汇总文件时，
可以显式添加 `--no-deps`。

- `smoke`：小规模安装与二进制连通性检查。
- `main`：正式实验，使用 10 次均值和扩大后的问题规模。
- `stress`：显存和时间边界测试，失败或 OOM 会记录后继续。
- `persistent`：比较 sequential 与 persistent-block halfspace sweep。
- `graph`：比较 sequential 与 CUDA Graph replay。
- `binding`：先寻找 `N=1/3` 中真正需要 downside cuts 的实例，再运行
  active-set constraint generation 并强制至少包含一行 downside。

正式 7 类 GPU 压力测试默认使用双精度构建。单精度在部分 CUDA
环境下于 Portfolio `n=10^7` 会触发 PCG 假收敛和最大迭代，不能作为
该规模的有效性能结果；单精度与双精度的差异由精度扫描单独报告。

所有结果写入：

```text
~/runs/dyan/<RUN_ID>/
  cuosqp/
  portfolio/
  figures/
  logs/
  manifest.json
```

`.codex/` 不是运行依赖，可以移出仓库。`report/` 只用于绘图与论文正文；
如果不随代码上传，运行实验时加 `--skip-plots`，或让运行脚本自动跳过绘图。

### 单独运行实验

`run_all.py` 只是批量编排器，不是唯一入口。查看已注册的独立实验：

```bash
python scripts/run_step.py --list
```

单独运行一个实验：

```bash
python scripts/run_step.py compare_all --run-id main --gpu 7
python scripts/run_step.py prox_large --run-id main --gpu 7 --resume
python scripts/run_step.py full5_gpu --run-id main --gpu 7 --resume
python scripts/run_step.py full5_speed_repeat --run-id main --gpu 7 --resume
```

每个任务独立写入状态：

```text
~/runs/dyan/main/state/<experiment>.json
```

`--resume` 会跳过已经成功且代码未变化的任务；长扫描实验还会按
`level/n` 或 `n` 跳过已有 CSV 行。`--force` 可强制重跑指定任务。
`run_all.py` 只是按组或按名称批量调用同一批任务。

full5 的多 GPU 配对实验按独立 seed 分片，每个 GPU 运行一个 worker，最后统一
合并 raw CSV 和统计结果。该入口只并行不同问题实例，不声称单实例多 GPU：

```bash
python -m portfolio.benchmarks.full5_multigpu \
  --ns 750,1000,1500,2000 \
  --seeds 42,43,44,45,46,47,48,49,50,51 \
  --gpus 0,1,2,3 \
  --out "$HOME/runs/dyan/full5_multigpu/raw.csv" \
  --summary-out "$HOME/runs/dyan/full5_multigpu/summary.csv" \
  --overwrite
```

单独运行某个实验时，可直接执行对应 Python 模块并使用 `--out` 指定 CSV；
未指定时通过 `DYAN_RUN_DIR` 或默认的 `~/runs/dyan/manual` 归档。
更多构建选项见 [cuosqp/README.md](cuosqp/README.md)。

完整五约束问题的结构化实现修复了共享 slack 的非负分解同步，使
`s_plus-s_minus=w-v` 在 halfspace 投影后仍严格成立。主实例
`n=1000, N=1`、240 个月窗口的改进 cuOSQP 10 次均值为 `3.292288 s`，
最大约束违反量 `2.287e-14`，相对 MOSEK 目标 gap `2.820e-06`。原始
cuOSQP 在同一实例上达到 20,000 次迭代上限，耗时 `437.358700 s`，但
violation 为 `3.122e+03`、gap 为 `4.915e+03`，因此它不是有效解，不能
用来支持速度结论。

两轮 exact constraint generation 的累计结果中，sequential 路径有
`242,400` 次 halfspace kernel launch，persistent block 路径有 `600` 次
launch，CUDA Graph 路径有 `60` 次 replay；Graph 图内仍然执行相同的
`242,400` 个 halfspace 节点。该批次 solver-process 时间为 sequential
`6.438600 s`、persistent `5.971964 s`、Graph `6.178404 s`。这些测量来自
共享节点上的单批次，不构成稳定的 wall-clock 加速结论。

普通基准可以覆盖 `compare_all.py` 的 `n<=1000`、`structure_scan.py` 的
`n<=100000` 和 `precision_scan.py` 的 `n<=100000`。统一内存和普通 GPU
的超大规模测试仍需在确认显存和散热条件后单独运行。

注：含 MOSEK 的对比需要本机装有 MOSEK 及有效许可证；cuosqp 求解路径不依赖 MOSEK。

### 复现图表

```bash
python scripts/plot_report_figures.py
```

脚本读取 `results/formal/8923fc5/` 下六个已验证 run 的 CSV/JSON，把
PDF/SVG 写入 `report/figures/`，并把仅供视觉检查的 PNG 预览写入
`temp_file/figure_previews/`。图、PDF 和结果快照均不进入 Git。

## 数据来源

`portfolio/data/` 中的组合收益率数据来自 [Kenneth R. French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html)，仅用于学术基准测试；使用这些数据请遵循其原始说明。

## 研究文档

当前研究目标、文献定位、方法设计、模型一致性和 CUDA 接口规范见
[docs/README.md](docs/README.md)。

## 参考文献

- M. Schubiger, G. Banjac, J. Lygeros. *GPU acceleration of ADMM for Large-scale Quadratic Programming*. Journal of Parallel and Distributed Computing, 2020.
- B. Stellato, G. Banjac, P. Goulart, A. Bemporad, S. Boyd. *OSQP: an operator splitting solver for quadratic programs*. Mathematical Programming Computation, 2020.

相关实现：[osqp/cuosqp](https://github.com/osqp/cuosqp)（官方参考实现，Apache-2.0）。本项目是其论文思路的**独立复现**，并非 fork；相对参考实现的改进（cuSPARSE generic API、统一内存支持、自写归约 kernel、自适应 PCG 容差策略等）见 [cuosqp/NOTICE](cuosqp/NOTICE)。

## 许可证

[Apache License 2.0](LICENSE)。其中 `cuosqp/osqp/` 派生自 OSQP（Apache-2.0），派生与修改的归属说明见根目录 [NOTICE](NOTICE) 及 [cuosqp/NOTICE](cuosqp/NOTICE)。
