import csv
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from portfolio.benchmarks.full5_constraint_generation import (
    ROUND_HEADER,
    accuracy_gate_ok,
    _generation_rows,
    _profile_group_attribution,
    _run_round,
    _solver_command,
    _write_round_csv,
    downside_slacks_in_row_order,
    final_stop_reason,
    finalize_generation_success,
    should_fallback_full,
)
from portfolio.benchmarks.full5_gpu_structured import export_problem
from portfolio.solvers.full5_problem import build_full5


class ConstraintGenerationSchemaTests(unittest.TestCase):
    def test_final_stop_reason_preserves_screen_mismatch(self):
        state = SimpleNamespace(
            stopped=False,
            history=[],
        )
        self.assertEqual(
            final_stop_reason(
                [{"stop_reason": "screen_mismatch"}],
                state,
            ),
            "screen_mismatch",
        )

    def test_fallback_full_runs_only_with_round_budget(self):
        step = SimpleNamespace(stop_reason="no_new_rows")
        self.assertTrue(
            should_fallback_full(step, round_index=0, max_rounds=2)
        )
        self.assertFalse(
            should_fallback_full(step, round_index=0, max_rounds=1)
        )
        step.stop_reason = "converged"
        self.assertFalse(
            should_fallback_full(step, round_index=0, max_rounds=2)
        )

    def test_final_success_flag_is_written_back_after_gate_failure(self):
        summary = {"success": True, "accuracy_gate_ok": False}
        success = finalize_generation_success(summary, False)
        self.assertFalse(success)
        self.assertFalse(summary["success"])

    def test_accuracy_gate_rejects_gap_feasibility_and_violation_failures(self):
        self.assertTrue(
            accuracy_gate_ok(
                obj_gap=1e-5,
                max_violation=1e-8,
                violated_1e5=0,
                gap_tol=1e-4,
                feas_tol=1e-7,
            )
        )
        self.assertFalse(
            accuracy_gate_ok(
                obj_gap=1e-3,
                max_violation=1e-8,
                violated_1e5=0,
                gap_tol=1e-4,
                feas_tol=1e-7,
            )
        )
        self.assertFalse(
            accuracy_gate_ok(
                obj_gap=1e-5,
                max_violation=1e-6,
                violated_1e5=0,
                gap_tol=1e-4,
                feas_tol=1e-7,
            )
        )
        self.assertFalse(
            accuracy_gate_ok(
                obj_gap=1e-5,
                max_violation=1e-8,
                violated_1e5=1,
                gap_tol=1e-4,
                feas_tol=1e-7,
            )
        )

    def test_row_order_slacks_helper_is_imported_for_summary_path(self):
        self.assertTrue(callable(downside_slacks_in_row_order))

    def test_profile_attribution_uses_row_metadata(self):
        attribution = _profile_group_attribution(
            {
                "path_l1_s": 0.1,
                "pair_l1_s": 2.0,
                "tail_halfspace_s": 0.3,
            },
            {
                "segments": [
                    {"group": "path_l1", "rows_exported": [0]},
                    {"group": "pair_l1", "rows_exported": [1]},
                    {"group": "global_budget", "rows_exported": [2, 3]},
                ]
            },
        )
        self.assertEqual(
            [bucket["groups"] for bucket in attribution["buckets"]],
            [["path_l1"], ["pair_l1"], ["global_budget"]],
        )
        self.assertAlmostEqual(
            attribution["buckets"][2]["time_s"],
            0.3,
        )
        self.assertEqual(
            attribution["buckets"][2]["profile_key"],
            "tail_halfspace_s",
        )

    def test_round_schema_contains_row_and_profile_fields(self):
        expected = {
            "n_assets",
            "n_periods",
            "active_1e-5",
            "near_active_1e-5",
            "inactive_1e-5",
            "violated_1e-5",
            "included_downside",
            "solver_process_wall_s",
        }
        self.assertTrue(expected.issubset(set(ROUND_HEADER)))
        self.assertNotIn("export_metadata", ROUND_HEADER)
        self.assertNotIn("row_kernel_plan", ROUND_HEADER)
        self.assertNotIn("profile", ROUND_HEADER)

    def test_persistent_profile_uses_one_metadata_bucket(self):
        attribution = _profile_group_attribution(
            {"persistent_s": 1.25},
            {
                "segments": [
                    {"group": "path_l1", "rows_exported": [0]},
                    {"group": "pair_l1", "rows_exported": [1]},
                    {"group": "global_budget", "rows_exported": [2]},
                ]
            },
        )
        self.assertEqual(len(attribution["buckets"]), 1)
        self.assertEqual(
            attribution["buckets"][0]["profile_key"],
            "persistent_s",
        )
        self.assertEqual(
            attribution["buckets"][0]["groups"],
            ["global_budget", "pair_l1", "path_l1"],
        )

    def test_round_csv_round_trip_ignores_nested_json_columns(self):
        row = {
            "n_assets": 5,
            "n_periods": 1,
            "round": 0,
            "included_downside": 0,
            "new_rows": 0,
            "nh_used": 4,
            "solver_status": "converged",
            "solver_process_wall_s": 0.1,
            "obj": -1.0,
            "max_violation": 1e-8,
            "min_slack": 1e-6,
            "active_1e-5": 0,
            "near_active_1e-5": 0,
            "inactive_1e-5": 5,
            "violated_1e-5": 0,
            "export_metadata": {"schema_version": 1},
            "row_kernel_plan": {"schema_version": 1},
            "profile": {"downside_s": 0.2},
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rounds.csv"
            _write_round_csv(path, [row])
            with path.open(newline="", encoding="utf-8") as handle:
                reader = csv.DictReader(handle)
                decoded = list(reader)
        self.assertEqual(reader.fieldnames, ROUND_HEADER)
        self.assertEqual(decoded[0]["inactive_1e-5"], "5")
        self.assertEqual(decoded[0]["violated_1e-5"], "0")

    def test_nested_metadata_is_json_serializable(self):
        payload = {
            "export_metadata": {"schema_version": 1, "row_nnz": [1, 2]},
            "row_kernel_plan": {"schema_version": 1, "segments": []},
            "profile": {"solver_wall_s": 1.25},
            "active_set_history": [
                {
                    "round_index": 0,
                    "active_before": 0,
                    "active_after": 2,
                    "new_rows": [1, 3],
                    "stop_reason": None,
                }
            ],
        }
        self.assertEqual(
            json.loads(json.dumps(payload))["profile"]["solver_wall_s"],
            1.25,
        )
        self.assertEqual(
            json.loads(json.dumps(payload))["active_set_history"][0][
                "active_after"
            ],
            2,
        )

    def test_solver_command_includes_optional_row_plan(self):
        command = _solver_command(
            "solver",
            Path("problem.bin"),
            Path("solution.bin"),
            Path("round_00.rpbin"),
        )
        self.assertEqual(
            command,
            [
                "solver",
                "problem.bin",
                "solution.bin",
                "round_00.rpbin",
            ],
        )

    def test_generation_rows_support_multiple_periods(self):
        prob = build_full5(4, N=2, global_budget=(0.0, 0.8))
        with tempfile.TemporaryDirectory() as tmp:
            metadata_path = Path(tmp) / "problem.meta.json"
            export_problem(
                prob,
                Path(tmp) / "problem.bin",
                tau=0.2,
                max_outer=8,
                dykstra_iter=3,
                eps_abs=1e-5,
                eps_rel=1e-4,
                feas_tol=1e-5,
                min_outer=2,
                metadata_out=metadata_path,
            )
            metadata = json.loads(
                metadata_path.read_text(encoding="utf-8")
            )

        base_rows, downside_rows = _generation_rows(metadata)
        self.assertEqual(len(downside_rows), prob["N"] * prob["n_assets"])
        self.assertEqual(
            downside_rows,
            metadata["groups"]["downside"]["g_rows_original"],
        )
        for name in (
            "path_l1",
            "pair_l1",
            "constraints_2",
            "constraints_3",
            "global_budget",
        ):
            group = metadata["groups"].get(name)
            if group:
                self.assertTrue(
                    set(group["g_rows_original"]).issubset(base_rows)
                )

    def test_active_downside_row_mapping_is_period_major(self):
        prob = build_full5(4, N=3, global_budget=(0.0, 0.8))
        common = {
            "tau": 0.2,
            "max_outer": 8,
            "dykstra_iter": 3,
            "eps_abs": 1e-5,
            "eps_rel": 1e-4,
            "feas_tol": 1e-5,
            "min_outer": 2,
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            full_path = root / "full.meta.json"
            export_problem(
                prob,
                root / "full.bin",
                metadata_out=full_path,
                **common,
            )
            full_metadata = json.loads(
                full_path.read_text(encoding="utf-8")
            )
            base_rows, downside_rows = _generation_rows(full_metadata)
            selected = [1, 4, 10]
            active = set(base_rows) | {
                downside_rows[index] for index in selected
            }
            active_path = root / "active.meta.json"
            export_problem(
                prob,
                root / "active.bin",
                active_g_rows=active,
                metadata_out=active_path,
                **common,
            )
            active_metadata = json.loads(
                active_path.read_text(encoding="utf-8")
            )

        group = active_metadata["groups"]["downside"]
        self.assertEqual(
            group["g_rows_original"],
            [downside_rows[index] for index in selected],
        )
        self.assertEqual(len(group["g_rows_exported"]), len(selected))
        self.assertTrue(
            all(
                int(row) < int(active_metadata["n_halfspaces"])
                for row in group["g_rows_exported"]
            )
        )

    def test_run_round_enables_cuda_screening(self):
        """The formal round must request FULL5_SCREEN.

        Regression for the silently skipped host/CUDA row comparison: the
        runner never set ``screen=True``, so the solver printed no ``[screen]``
        record and the consistency check passed on an empty comparison.
        """
        prob = build_full5(4, N=1, global_budget=(0.0, 0.8))
        common = {
            "tau": 0.2,
            "max_outer": 8,
            "dykstra_iter": 3,
            "eps_abs": 1e-5,
            "eps_rel": 1e-4,
            "feas_tol": 1e-5,
            "min_outer": 2,
        }
        args = SimpleNamespace(
            **common,
            check_interval=1,
            inner_check_interval=10,
            precision="double",
            row_batch_size=32,
            row_plan_dir=None,
            timeout=60.0,
            persistent=False,
            graph=False,
            profile=True,
            active_diag=True,
            active_tol=1e-5,
        )
        captured: dict[str, object] = {}

        def fake_run(command, **kwargs):
            captured["env"] = kwargs["env"]
            return SimpleNamespace(
                returncode=1,
                stdout="status=max_outer\n",
                stderr="",
            )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            metadata_path = root / "problem.meta.json"
            export_problem(
                prob,
                root / "problem.bin",
                metadata_out=metadata_path,
                **common,
            )
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            base_rows, downside_rows = _generation_rows(metadata)
            with patch(
                "portfolio.benchmarks.full5_constraint_generation.subprocess.run",
                side_effect=fake_run,
            ):
                _run_round(
                    prob,
                    set(),
                    base_rows,
                    downside_rows,
                    args,
                    np.float64,
                    "solver-that-does-not-exist",
                    root,
                    0,
                )

        env = captured["env"]
        self.assertEqual(env["FULL5_SCREEN"], "1")
        self.assertEqual(env["FULL5_PROFILE"], "1")
        self.assertEqual(env["FULL5_SCREEN_TOL"], "1e-05")


if __name__ == "__main__":
    unittest.main()
