# C/CUDA 求解器

`gpu/` 包含 CUDA 稀疏代数、向量原语、PCG 与近端计算；`osqp/` 保留 OSQP
核心及 CPU/QDLDL 参考后端。`benchmarks/full5_gpu_solver.cu` 是完整五约束
主线，`solver_cli.c` 提供普通 QP 二进制接口，`gpu_bench.c` 提供基础对照。

从项目根目录构建：

```bash
python scripts/build.py --skip-um --jobs 2
```

结果在 `cuosqp/build/<platform>/<variant>/`，single 和 double 使用 32 位
CUDA 索引并配置 `DLONG=OFF`；CPU 使用 double/64 位索引。

Full5 的 x 更新使用 PCG；内层结合分解等式、box、半空间、非负约束和
slack 规范化，persistent / Graph 保持相同的 row/correction 更新顺序。
数学范围与实现映射见 [架构说明](../docs/architecture.md)。

当前完整实验按实例重新 setup；动态矩阵更新属于后续工程扩展。原生
CUDA 回归命令见 [tests/README.md](../tests/README.md)。OSQP、QDLDL 和
AMD 的源码及许可随目录保留，修改归属见 [NOTICE](NOTICE)。
