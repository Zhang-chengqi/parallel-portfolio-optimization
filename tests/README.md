# 核心验证

保留的回归覆盖五约束模型、GPU 导出、行计划、halfspace/pair 原语、输入
校验和、精度判断、运行路径和报告数值。

```bash
python -m pip install -e ".[dev,data]"
python -m pytest -q
```

Python 核心检查不要求运行大型 GPU 实验。`native/` 中两个程序检查实际
CUDA 缩放、范数、近端工作区、PCG 状态和归约分配；在 Linux/CUDA 构建后运行：

```bash
variant=gpu
nvcc -std=c++17 -DDFLOAT \
  -Icuosqp/osqp/include -Icuosqp/gpu -Icuosqp/gpu/solver \
  -Icuosqp/gpu/cuda_algebra -Icuosqp/build/linux/$variant \
  tests/native/cuda_algebra_regression.cu \
  -Xlinker --start-group \
  cuosqp/build/linux/$variant/libosqp_core.a \
  cuosqp/build/linux/$variant/libcuosqp_gpu.a \
  -Xlinker --end-group -lcusparse -lcublas \
  -o "$DYAN_RUN_ROOT/cuda_algebra_regression_$variant"
for mode in scale norm prox pcg; do
  "$DYAN_RUN_ROOT/cuda_algebra_regression_$variant" "$mode"
done
```

`DYAN_RUN_ROOT` 预先指向外部可写运行盘。double 变体用 `variant=double`
并去掉 `-DDFLOAT`。归约检查将源码换为 `cuda_reduce_regression.cu`，
加上链接参数 `-Xlinker --wrap=gpu_malloc`，运行时不传 mode。
