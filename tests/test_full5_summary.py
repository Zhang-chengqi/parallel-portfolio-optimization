import csv

from portfolio.benchmarks.full5_summary import (
    COMPARISON_HEADER,
    _time_ci95,
    build_comparison_rows,
    main as summary_main,
    summary_input_errors,
)


REFERENCE_FIELDS = [
    "n",
    "N",
    "months",
    "run_status",
    "mosek_s",
    "mosek_obj",
]


def test_time_ci95_uses_student_t_for_ten_runs():
    low, high = _time_ci95(10.0, 2.0, 10)

    assert low == "8.569286"
    assert high == "11.430714"
GPU_FIELDS = [
    "n",
    "N",
    "months",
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
    "months",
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
                "months": "240",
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
                "months": "240",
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
                "months": "240",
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
                "months": "240",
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
                "months": "240",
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
                "months": "240",
                "run_status": "max_outer",
                "cu_s": "3.0",
                "obj_gap": "1e-1",
            }
        ],
    )

    assert summary_main(args) == 0
    assert out.is_file()


def test_comparison_schema_is_canonical_and_long_form():
    expected = {
        "instance_id",
        "n",
        "N",
        "months",
        "seed",
        "method",
        "status",
        "requested_runs",
        "valid_runs",
        "wall_s",
        "ci95_low",
        "ci95_high",
        "obj",
        "obj_gap",
        "max_violation",
        "decomp_s_res",
        "decomp_q_res",
        "cuda_arch",
        "build_sha256",
        "run_id",
    }
    assert set(COMPARISON_HEADER) == expected


def test_comparison_rows_merge_three_methods_without_stdout_values():
    reference = {
        (1, 5): {
            "n": "5",
            "N": "1",
            "months": "240",
            "run_status": "completed",
            "mosek_s": "1.0",
            "mosek_s_std": "0.1",
            "mosek_runs": "10",
            "mosek_obj": "-3.0",
            "original_obj": "-2.9",
            "max_violation": "1e-8",
            "s_decomp_res": "1e-9",
            "q_decomp_res": "2e-9",
        }
    }
    gpu = {
        (1, 5): {
            "n": "5",
            "N": "1",
            "months": "240",
            "run_status": "completed",
            "solver_status": "converged",
            "runs": "10",
            "valid_runs": "10",
            "time_mean_s": "2.0",
            "time_std_s": "0.2",
            "obj": "-2.8",
            "obj_gap": "3.4e-2",
            "max_violation": "1e-6",
        }
    }
    original = {
        (1, 5): {
            "n": "5",
            "N": "1",
            "months": "240",
            "run_status": "max_iter",
            "cu_s": "3.0",
            "cu_obj": "-2.0",
            "obj_gap": "3.1e-1",
            "max_violation": "1e-2",
        }
    }

    rows = build_comparison_rows(
        reference,
        gpu,
        original,
        run_id="run-1",
        seed=42,
        cuda_arch="89",
        binary_hashes={
            "mosek": "",
            "original_cuosqp": "a" * 64,
            "structured_cuosqp": "b" * 64,
        },
    )

    assert [row["method"] for row in rows] == [
        "mosek",
        "original_cuosqp",
        "structured_cuosqp",
    ]
    assert rows[0]["wall_s"] == "1.000000"
    assert float(rows[0]["ci95_low"]) < 1.0 < float(rows[0]["ci95_high"])
    assert rows[1]["status"] == "max_iter"
    assert rows[1]["valid_runs"] == 0
    assert rows[2]["valid_runs"] == 10
    assert rows[2]["build_sha256"] == "b" * 64
    assert all(row["months"] == "240" for row in rows)
    assert all(row["run_id"] == "run-1" for row in rows)


def test_summary_rejects_mismatched_history_windows():
    reference = [{
        "n": "5",
        "N": "1",
        "months": "240",
        "run_status": "completed",
        "mosek_s": "1.0",
        "mosek_obj": "2.0",
    }]
    gpu = [{
        "n": "5",
        "N": "1",
        "months": "120",
        "run_status": "completed",
        "solver_status": "converged",
        "runs": "10",
        "valid_runs": "10",
        "time_mean_s": "2.0",
        "time_std_s": "0.1",
        "max_violation": "1e-6",
        "obj_gap": "1e-6",
    }]
    baseline = [{
        "n": "5",
        "N": "1",
        "months": "240",
        "run_status": "max_outer",
    }]

    errors, _, _, _ = summary_input_errors(reference, gpu, baseline)

    assert any("months" in error for error in errors)
