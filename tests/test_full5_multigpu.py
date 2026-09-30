import csv
import tempfile
import unittest
from pathlib import Path

from portfolio.benchmarks.full5_multigpu import (
    merge_worker_outputs,
    shard_seeds,
    summary_gate_errors,
)
from portfolio.benchmarks.full5_speed_repeat import RAW_HEADER


def _row(seed, mosek_time, cuosqp_time):
    return {
        "n": 10,
        "N": 1,
        "run": 1,
        "seed": seed,
        "order": "MOSEK->cuOSQP",
        "MOSEK_s": mosek_time,
        "MOSEK_status": "optimal",
        "MOSEK_obj": -1.0,
        "MOSEK_gap": 0.0,
        "MOSEK_viol_max": 0.0,
        "MOSEK_viol": 0.0,
        "cuOSQP_s": cuosqp_time,
        "cuOSQP_status": "converged",
        "cuOSQP_obj": -1.0,
        "cuOSQP_gap": 1e-6,
        "cuOSQP_viol_max": 1e-6,
        "cuOSQP_viol": 1e-6,
        "outer": 4,
        "primal_res": 1e-7,
        "dual_res": 1e-7,
        "feas_res": 1e-6,
        "dykstra_iters": 100,
        "speedup": float(mosek_time) / float(cuosqp_time),
        "error": "",
    }


class Full5MultiGpuTests(unittest.TestCase):
    def test_seed_shards_are_disjoint_and_balanced(self):
        shards = shard_seeds([42, 43, 44, 45, 46], ["0", "1"])
        self.assertEqual([shard[0] for shard in shards], ["0", "1"])
        self.assertEqual(shards[0][1], [42, 44, 46])
        self.assertEqual(shards[1][1], [43, 45])

    def test_merge_worker_outputs_recomputes_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = root / "first.csv"
            second = root / "second.csv"
            for path, row in (
                (first, _row(42, 10.0, 5.0)),
                (second, _row(43, 12.0, 6.0)),
            ):
                with path.open("w", newline="", encoding="utf-8") as handle:
                    writer = csv.DictWriter(handle, fieldnames=RAW_HEADER)
                    writer.writeheader()
                    writer.writerow(row)

            out = root / "merged.csv"
            summary_out = root / "summary.csv"
            returned_summaries = merge_worker_outputs(
                [first, second],
                [10],
                [42, 43],
                1,
                out,
                summary_out,
                feas_tol=1e-5,
                gap_tol=1e-4,
            )

            with out.open(newline="", encoding="utf-8-sig") as handle:
                rows = list(csv.DictReader(handle))
            with summary_out.open(newline="", encoding="utf-8-sig") as handle:
                summaries = list(csv.DictReader(handle))

            self.assertEqual([int(row["seed"]) for row in rows], [42, 43])
            self.assertTrue(returned_summaries[0]["all_pairs_accuracy_ok"])
            self.assertEqual(int(summaries[0]["requested_runs"]), 2)
            self.assertEqual(int(summaries[0]["paired_runs"]), 2)
            self.assertEqual(summaries[0]["all_pairs_accuracy_ok"], "1")

    def test_merge_worker_outputs_rejects_missing_pair(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = root / "first.csv"
            with first.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=RAW_HEADER)
                writer.writeheader()
                writer.writerow(_row(42, 10.0, 5.0))

            with self.assertRaisesRegex(
                RuntimeError, r"worker coverage mismatch: missing=\[\(10, 43\)\]"
            ):
                merge_worker_outputs(
                    [first],
                    [10],
                    [42, 43],
                    1,
                    root / "merged.csv",
                    root / "summary.csv",
                    feas_tol=1e-5,
                    gap_tol=1e-4,
                )

    def test_summary_gate_rejects_accuracy_failure(self):
        summaries = [
            {
                "n": 10,
                "requested_runs": 2,
                "paired_runs": 2,
                "all_pairs_accuracy_ok": False,
                "cuOSQP_failure_summary": "cuOSQP:accuracy:1",
            }
        ]
        self.assertEqual(
            summary_gate_errors(summaries),
            ["n=10: all_pairs_accuracy_ok=false (cuOSQP:accuracy:1)"],
        )


if __name__ == "__main__":
    unittest.main()
