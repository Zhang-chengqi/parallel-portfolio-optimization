import csv

from portfolio.benchmarks.full5_summary import main as summary_main


REFERENCE_FIELDS = [
    "n",
    "N",
    "run_status",
    "mosek_s",
    "mosek_obj",
]
GPU_FIELDS = [
    "n",
    "N",
    "run_status",
    "solver_status",
    "runs",
    "valid_runs",
    "time_mean_s",
    "time_std_s",
    "max_violation",
    "obj_gap",
]
BASELINE_FIELDS = [
    "n",
    "N",
    "run_status",
    "cu_s",
    "obj_gap",
]


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def summary_args(tmp_path, out):
    ref = tmp_path / "reference.csv"
    gpu = tmp_path / "gpu.csv"
    baseline = tmp_path / "baseline.csv"
    return [
        "--ref",
        str(ref),
        "--gpu",
        str(gpu),
        "--baseline",
        str(baseline),
        "--out",
        str(out),
    ], ref, gpu, baseline


def test_summary_rejects_partial_gpu_row(tmp_path):
    out = tmp_path / "summary.csv"
    args, ref, gpu, baseline = summary_args(tmp_path, out)
    write_csv(
        ref,
        REFERENCE_FIELDS,
        [
            {
                "n": "5",
                "N": "1",
                "run_status": "completed",
                "mosek_s": "1.0",
                "mosek_obj": "2.0",
            }
        ],
    )
    write_csv(
        gpu,
        GPU_FIELDS,
        [
            {
                "n": "5",
                "N": "1",
                "run_status": "partial_accuracy",
                "solver_status": "converged_accuracy_failed",
                "runs": "10",
                "valid_runs": "1",
                "time_mean_s": "2.0",
                "time_std_s": "0.1",
                "max_violation": "1e-3",
                "obj_gap": "1e-2",
            }
        ],
    )
    write_csv(
        baseline,
        BASELINE_FIELDS,
        [
            {
                "n": "5",
                "N": "1",
                "run_status": "max_outer",
                "cu_s": "3.0",
                "obj_gap": "1e-1",
            }
        ],
    )

    assert summary_main(args) == 1
    assert not out.exists()


def test_summary_accepts_complete_inputs(tmp_path):
    out = tmp_path / "summary.csv"
    args, ref, gpu, baseline = summary_args(tmp_path, out)
    write_csv(
        ref,
        REFERENCE_FIELDS,
        [
            {
                "n": "5",
                "N": "1",
                "run_status": "completed",
                "mosek_s": "1.0",
                "mosek_obj": "2.0",
            }
        ],
    )
    write_csv(
        gpu,
        GPU_FIELDS,
        [
            {
                "n": "5",
                "N": "1",
                "run_status": "completed",
                "solver_status": "converged",
                "runs": "10",
                "valid_runs": "10",
                "time_mean_s": "2.0",
                "time_std_s": "0.1",
                "max_violation": "1e-6",
                "obj_gap": "1e-6",
            }
        ],
    )
    write_csv(
        baseline,
        BASELINE_FIELDS,
        [
            {
                "n": "5",
                "N": "1",
                "run_status": "max_outer",
                "cu_s": "3.0",
                "obj_gap": "1e-1",
            }
        ],
    )

    assert summary_main(args) == 0
    assert out.is_file()
