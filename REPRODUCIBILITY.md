# 可复现性记录

本文件是报告 `report/report.tex` 的追溯附录，记录论文正文所引用结果的
代码版本、运行命令、结果归档位置与审计结论。报告正文不出现运行目录名、
提交号或指纹；这些信息集中在本文档中，供复核使用。

---

## 1. 论文结果对应的代码版本

| 项 | 值 |
|---|---|
| 仓库 | `https://github.com/Zhang-chengqi/parallel-portfolio-optimization` |
| 分支 | `main` |
| 用于产生论文数值的提交 | `d94d6d4`（`Remove release numbers from public docs and narrow the fingerprint`） |
| 工作区状态 | 干净（`git status` 为空） |
| 项目指纹 | `174834097c301cc17a9c854f495a7ed5e988b12b70ca54775303d8c28683c4c8` |
| 结果归档（本地） | `results/formal/` |

正文表格中的数值全部取自上述提交的四个实验批次，四者共享同一提交号与
同一指纹，`git_dirty=false`。

注意：`results/` 与 `report/*.pdf` 按 `.gitignore` 的策略不入库，因此从
远端 clone 得到的是**代码与正文**，不是结果文件。结果可以按第 4 节在集群
上重新生成；第 2 节的路径描述的是归档目录的内部结构，只在保存了归档的
机器上可见。第 7 节说明后续提交与用于产生数值的提交之间的关系。

---

## 2. 实验批次与结果文件

| 报告章节 | 实验批次 | 结果文件（相对批次目录） |
|---|---|---|
| 表 2、图 1、图 2 | `results/formal/persistent/` | `portfolio/full5_constraint_generation_sequential.json`、`..._persistent.json` |
| 表 3、图 3 | `results/formal/binding/` | `portfolio/binding/binding_n20_N1.json`、`binding_n20_N3.json` |
| 表 4 | `results/formal/multiperiod/` | `portfolio/full5_constraint_generation_N1.json`、`..._N3.json` |
| 表 5 | `results/formal/graph/` | `portfolio/full5_constraint_generation_graph.json`、`..._sequential.json` |
| 审计结论 | — | `results/formal/cluster_audit.md`、`cluster_validate.log` |

每个批次目录同时包含 `manifest.json`（命令、环境、GPU、二进制哈希、
逐步耗时）与 `state/*.json`（每个步骤的退出码、日志路径、代码版本）。

---

## 3. 硬件与软件环境

| 项 | 值 |
|---|---|
| 集群节点 | `node11`，多用户共享节点 |
| GPU | NVIDIA GeForce RTX 4090，24564 MiB，计算能力 8.9 |
| CUDA | 12.2.91（`ml CUDA/12.2.0`） |
| MOSEK | 11.2.4 |
| Python | 3.10.21（conda 环境 `dyan`） |
| 编译变体 | `gpu`（单精度）与 `double`（双精度），论文结果取自 `double` |

---

## 4. 复现步骤

```bash
git clone https://github.com/Zhang-chengqi/parallel-portfolio-optimization.git
cd parallel-portfolio-optimization
git checkout d94d6d4

source /etc/profile.d/lmod.sh
ml CUDA/12.2.0
conda activate dyan

python -m pytest -q
python scripts/build.py --skip-cpu --skip-um \
  --metadata-out "$PWD/cuosqp/build/build_metadata.json"

FORMAL=1 \
RUN_ROOT="$HOME/runs/dyan" \
PERSISTENT_RUN=persistent_20261005 \
MULTIPERIOD_RUN=multiperiod_20261005 \
BINDING_RUN=binding_20261005 \
GRAPH_RUN=graph_20261005 \
AUDIT_RUN=cluster_audit_20261005.md \
bash scripts/cluster_validate.sh "$PWD" 5
```

`cluster_validate.sh` 依次执行环境预检、测试、CUDA 构建、四个实验批次与
审计，并在 `FORMAL=1` 下强制要求干净工作区、构建 provenance 与仓库外的
结果目录。

论文中的三幅图由归档结果直接生成。`scripts/plot_report_figures.py` 自
`b455f57` 起已纳入 Git；数值运行在 `d94d6d4` 上完成后，切换到当前 `main`
并从归档 JSON 生成图：

```bash
git switch main
# 将集群 RUN_ROOT 下的四个批次复制到 results/formal/
python scripts/plot_report_figures.py
```

绘图脚本只读取归档 JSON，不重新求解，因此切换到 `main` 不会改变论文
数值。图 PDF 与正文 PDF 当前不纳入 Git，需要本地生成。

---

## 5. 数值一致性核对

复核正文表格时，可直接比较以下字段（全部位于各批次的
`portfolio/full5_constraint_generation_*.json` 与 `binding/*.json`）：

| 正文位置 | JSON 字段 |
|---|---|
| launch 次数、sweep 数、replay 数 | `runs[0].rounds[0].profile.halfspace_kernel_launches`、`.sweeps`、`.graph_replays` |
| 求解时间 | `runs[0].timings.solver_process_wall_s`；阶段时间在 `rounds[0].profile.*_s` |
| 目标值、gap、违反量 | `runs[0].objective`、`.obj_gap`、`.max_violation`、`.violated_1e-5` |
| 约束生成轮次 | `runs[0].rounds[*].included_downside`、`.new_rows`、`.stop_reason` |
| 行分类交叉检查 | `runs[0].rounds[*].screen_consistency` 与 `profile.screen_*` |

行分类交叉检查的语义：solver 进程在每轮结束前对导出投影集重新计算每行
slack，并打印 `[screen]` 记录；Python 侧用同一容差复算同一份数据，逐项
比较导出行数、违反行数、active 行数、near-active 行数与 inactive 行数。
两侧的 `active` 均定义为 $|\mathrm{slack}|\le\tau$。任一计数不一致、或
记录缺失，该轮直接判失败。本提交对应的四个批次共 16 个轮次全部通过。

---

## 6. 计时可分辨精度

本批实验所在节点为多用户共享节点。同一实例在不同批次之间的 solver
进程时间波动可达 10% 以上；同一批次内与本次改动无关的量（MOSEK 参考解
时间、问题导出时间）也会同向变化。因此：

- 报告中的 launch 次数、sweep 数、目标值、gap 与违反量是确定性量，可用于
  结论；
- 求解时间只作为单次实测值报告，不用于比较两种执行方式的效率；
- 若需要给出时间结论，必须改为在同一时段内交替重复的受控 A/B 计时，
  并同时记录节点负载与 GPU 时钟。

---

## 7. 与历史批次的差异

论文正文只报告上述单一代码版本的结果。此前批次的差异记录在此，避免与
正式结论混淆：

| 批次 | 差异 | 处理 |
|---|---|---|
| 首个启用行分类交叉检查之前的批次 | 未启用该检查，且一致性字段存在误报 | 不作为论文证据；其数值与当前批次在浮点精度内一致 |
| 更早的中间批次 | 源码、模型或运行协议与当前版本不同 | 仅保留为历史诊断，见 `report/result_audit.md` |

以上历史目录已从 `results/` 移出并归档到工作区之外的备份包，不再随
工作区保留。

四次独立批次给出的对照比值（逐行 launch 的 solver 进程时间 ÷ persistent
sweep 的 solver 进程时间）分别为 $0.9896$、$0.9724$、$1.0826$ 与
$1.1487$：符号在不同批次之间不一致，且批次间波动远大于两种执行方式的
差异。这本身就是正文不声明时间加速的依据。

---

## 8. 后续提交与产生数值的提交的关系

产生论文数值的提交是 `d94d6d4`，也是四个正式 manifest 记录的提交。当前
`main` 在该提交之后还包含报告排版、封面资源与文档修订，这些变化不重新定义
论文数值。提交历史中与数值相关的变化如下：

| 提交 | 内容 | 对数值的影响 |
|---|---|---|
| `a2ce5917` | 行分类交叉检查修复 | 数值一致性不变 |
| `b455f57` | 报告改写为论文式实验章 | 无 |
| `721ad10` | 图表标签中文化 | 无 |
| `ab89946`、`0eb59a9` | 报告说明与第三幅图 | 无 |
| `f534c66` | 复现记录与仓库边界说明 | 无 |
| `f0f4104` | 图语义与验证门禁修订 | 无 |
| `e13706b` | 指纹行尾规范化与默认 run id | 指纹定义改变；数值不变 |
| `ddf4abf` | 历史结果归档说明 | 无 |
| `d94d6d4` | 公开文档去版本号、指纹收紧到数值输入（产生当前正式数值） | — |

复核时若发现后续提交上的重跑结果与论文数值不一致，应视为代码或环境发生
了未记录的变化，而不是数值本身的性质。
