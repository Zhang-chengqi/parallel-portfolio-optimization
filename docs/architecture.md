# 方法与实现

1. `portfolio/solvers/full5_problem.py` 构造完整五约束 lifted QP，并从权重
   计算收益与风险、由分解变量计算偏离成本，并用完整约束求最大违反量。
2. `portfolio/benchmarks/full5_gpu_structured.py` 将 QP、行分组和 row plan
   导出为 CUDA 求解器输入；`full5_reference.py` 提供 MOSEK 对照。
3. `cuosqp/benchmarks/full5_gpu_solver.cu` 执行结构化 ADMM；
   `cuosqp/gpu/solver/` 提供 PCG，`cuosqp/gpu/cuda_algebra/` 提供稀疏与向量运算。
4. `portfolio/benchmarks/full5_constraint_generation.py` 完整检查 downside
   原始行，将违反行加入下一轮；persistent 与 Graph 保持相同 row/correction
   更新序列，改变 GPU 提交方式。
5. `scripts/run_all.py` 编排实验并记录源码指纹、构建来源和运行状态；
   `scripts/verify_run.py` 检查新运行是否完整并达到精度要求。

## 数学范围

当前实例共享目标参考与约束参考 `v=u`。风险矩阵、预算及输入 seed 固定在
`portfolio/data/instance_manifest.json`，具体模型见
[五约束映射](model_conformance.md)。

slack 同步将已可行的非负分解规范化为正负部，保持当前模型的非负系数
上界约束并弱减相应罚项。实际同步也作用于中间状态，因此整个内层称为
“带 slack 规范化的 Dykstra 内迭代”，采用有限可行性容差停止；其求解质量
由完整模型扫描和 MOSEK 目标 gap 验证。

约束生成的条件最优性依赖同目标松弛问题的全局最优解通过完整可行性检查。
persistent 的等价性针对同一更新序列，浮点实现以数值回归验证。

## 辅助模块

`portfolio/pytorch_admm/`、`portfolio/relu_qp/` 和其他 benchmark profile
保留可运行的对照工具。完整五约束主结论由上述主线及正式结果支持；辅助
模型与目标设置应按各自入口解释。
