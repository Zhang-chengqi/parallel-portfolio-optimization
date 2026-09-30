# Legacy prototypes

This directory keeps the intermediate implementations that led to the final
structured full-five-constraint GPU solver. They are not the recommended
reproduction path and are not used by the main report pipeline.

Files:

- `full5_projected_admm.py`: CPU projected-ADMM prototype.
- `full5_struct_admm.py`: sparse-equality plus inequality-projection bridge.
- `full5_cuosqp_structured.py`: Python/cuosqp hybrid prototype.
- `pytorch_admm_compare_full.py`: old standalone PyADMM comparison runner.
- `relu_qp_test.py`: old standalone ReLU-QP comparison runner.

The current mainline entry points remain:

```bash
python portfolio/benchmarks/full5_reference.py
python portfolio/benchmarks/full5_gpu_structured.py --ns 10,20,30,50,100 --runs 10 --warmup 1
python portfolio/benchmarks/full5_summary.py
```

Legacy runners write to `portfolio/results/legacy_pyadmm.csv` and
`portfolio/results/legacy_reluqp.csv` when executed.
