import json

import pytest

from experiments.registry import dependency_closure, dependency_order
from scripts.run_all import (
    PROJECT_ROOT,
    Step,
    fingerprint_bytes,
    fingerprint_input_paths,
    profile_steps,
    project_fingerprint,
    selected_steps,
)
from scripts.verify_run import full5_csv_gate_errors, verify_run


def test_full5_plot_dependency_closure_is_complete():
    assert dependency_closure({"plot_full5"}) == {
        "full5_reference",
        "full5_baseline",
        "full5_gpu",
        "full5_speed_repeat",
        "full5_summary",
        "plot_full5",
    }


def test_dependency_order_places_dependencies_first():
    ordered = dependency_order({"plot_full5"})
    assert ordered[-1] == "plot_full5"
    assert ordered.index("full5_reference") < ordered.index("full5_gpu")
    assert ordered.index("full5_reference") < ordered.index("full5_speed_repeat")
    assert ordered.index("full5_gpu") < ordered.index("full5_summary")
    assert ordered.index("full5_summary") < ordered.index("plot_full5")
    assert ordered.index("full5_speed_repeat") < ordered.index("plot_full5")


def test_selected_steps_expands_explicit_request():
    names = (
        "full5_reference",
        "full5_baseline",
        "full5_gpu",
        "full5_speed_repeat",
        "full5_summary",
        "plot_full5",
    )
    steps = [Step(name, ["echo", name]) for name in names]
    selected = selected_steps(steps, {"plot_full5"}, set())
    assert [step.name for step in selected] == dependency_order({"plot_full5"})


def test_selected_steps_can_disable_dependency_expansion():
    steps = [
        Step("full5_reference", ["echo", "reference"]),
        Step("full5_gpu", ["echo", "gpu"]),
    ]
    selected = selected_steps(
        steps, {"full5_gpu"}, set(), include_dependencies=False
    )
    assert [step.name for step in selected] == ["full5_gpu"]


def test_selected_steps_rejects_unknown_only_experiment():
    steps = [Step("full5_gpu", ["echo", "gpu"], group="full5")]

    with pytest.raises(ValueError, match="unknown --only"):
        selected_steps(steps, {"typo"}, set())


def test_selected_steps_rejects_unknown_group():
    steps = [Step("full5_gpu", ["echo", "gpu"], group="full5")]

    with pytest.raises(ValueError, match="unknown --group"):
        selected_steps(steps, set(), {"not-a-group"})


def test_selected_steps_rejects_empty_intersection():
    steps = [
        Step("full5_gpu", ["echo", "gpu"], group="full5"),
        Step("plot_full5", ["echo", "plot"], group="plots"),
    ]

    with pytest.raises(ValueError, match="matched no steps"):
        selected_steps(steps, {"full5_gpu"}, {"plots"})


def test_box_profile_uses_formal_sequential_gate(tmp_path):
    steps = profile_steps("box", tmp_path)
    assert [step.name for step in steps] == ["full5_box_sequential"]
    command = steps[0].command
    assert command[command.index("--runs") + 1] == "10"
    assert "--allow-incomplete" not in command


def test_persistent_profile_pairs_sequential_and_persistent_runs(tmp_path):
    steps = profile_steps("persistent", tmp_path)
    assert [step.name for step in steps] == [
        "full5_constraint_generation_sequential",
        "full5_constraint_generation_persistent",
    ]
    sequential = steps[0].command
    persistent = steps[1].command
    assert "--persistent" not in sequential
    assert "--persistent" in persistent
    assert "--profile" in persistent
    assert sequential.count("--ns") == persistent.count("--ns") == 1


def test_multiperiod_profile_runs_n1_and_n3(tmp_path):
    steps = profile_steps("multiperiod", tmp_path)
    assert [step.name for step in steps] == [
        "full5_constraint_generation_multiperiod_1",
        "full5_constraint_generation_multiperiod_3",
    ]
    periods = [
        step.command[step.command.index("--periods") + 1]
        for step in steps
    ]
    assert periods == ["1", "3"]
    n1 = steps[0].command
    n3 = steps[1].command
    assert float(n1[n1.index("--global-budget-high") + 1]) == 0.90
    assert float(n3[n3.index("--global-budget-high") + 1]) == 2.70


def test_conformance_profile_covers_declared_n_and_periods(tmp_path):
    steps = profile_steps("conformance", tmp_path)
    assert [step.name for step in steps] == [
        "conformance_reference_N1",
        "conformance_gpu_N1",
        "conformance_reference_N3",
        "conformance_gpu_N3",
    ]
    for step in steps:
        command = step.command
        assert command[command.index("--ns") + 1] == "5,10,20"
        expected_periods = "1" if step.name.endswith("N1") else "3"
        period_flag = (
            "--N"
            if step.name.startswith("conformance_reference")
            else "--periods"
        )
        assert command[command.index(period_flag) + 1] == expected_periods


def test_main_profile_uses_pinned_n1000_instance(tmp_path):
    steps = {
        step.name: step
        for step in profile_steps(
            "main",
            tmp_path,
            dry_run=True,
            include_plots=False,
        )
    }
    for name in ("full5_reference", "full5_gpu"):
        command = steps[name].command
        assert command[command.index("--ns") + 1] == "1000"
        period_flag = "--N" if name == "full5_reference" else "--periods"
        assert command[command.index(period_flag) + 1] == "1"
        assert command[command.index("--global-budget-low") + 1] == "0.0"
        assert command[command.index("--global-budget-high") + 1] == "0.8"
        assert command[command.index("--downside-budget") + 1] == "0.000201"
        assert command[command.index("--a5pair") + 1] == "0.05"

    baseline = steps["full5_baseline"].command
    assert baseline[baseline.index("--ns") + 1] == "1000"
    assert baseline[baseline.index("--N") + 1] == "1"
    assert baseline[baseline.index("--global-budget-high") + 1] == "0.8"
    assert baseline[baseline.index("--downside-budget") + 1] == "0.000201"
    assert baseline[baseline.index("--a5pair") + 1] == "0.05"
    assert baseline[baseline.index("--precision") + 1] == "double"
    for name in ("full5_reference", "full5_gpu"):
        command = steps[name].command
        assert command[command.index("--large-runs") + 1] == "10"


def test_cluster_validation_script_covers_required_profiles():
    script = (PROJECT_ROOT / "scripts" / "cluster_validate.sh").read_text(
        encoding="utf-8"
    )
    assert "python -m pytest -q" in script
    assert "--profile conformance" in script
    assert "--profile main" in script
    assert "--profile persistent" in script
    assert "--profile multiperiod" in script
    assert "scripts/verify_run.py" in script
    assert "scripts/audit_cluster_results.py" in script


def test_fingerprint_normalizes_text_line_endings(tmp_path):
    lf = tmp_path / "lf.py"
    crlf = tmp_path / "crlf.py"
    lf.write_bytes(b"alpha\nbeta\n")
    crlf.write_bytes(b"alpha\r\nbeta\r\n")
    assert fingerprint_bytes(lf) == fingerprint_bytes(crlf)


def test_fingerprint_hashes_binary_verbatim(tmp_path):
    blob = tmp_path / "blob.bin"
    blob.write_bytes(b"\x00\x01\r\n")
    assert fingerprint_bytes(blob) == b"\x00\x01\r\n"


def test_fingerprint_includes_data_and_excludes_temp():
    relative_paths = {
        path.relative_to(PROJECT_ROOT).as_posix()
        for path in fingerprint_input_paths()
    }
    assert "portfolio/data/ff1000_returns.csv" in relative_paths
    assert "scripts/build.py" in relative_paths
    assert "scripts/cluster_validate.sh" not in relative_paths
    assert "scripts/verify_run.py" not in relative_paths
    assert "scripts/plot_report_figures.py" not in relative_paths
    assert all(not path.startswith("temp/") for path in relative_paths)
    assert all("/results/" not in f"/{path}/" for path in relative_paths)
    assert all(
        not any(
            part.startswith("build")
            for part in path.split("/")[:-1]
        )
        for path in relative_paths
    )
    assert len(project_fingerprint()) == 64


def test_verify_run_requires_consistent_fingerprint(tmp_path):
    fingerprint = project_fingerprint()
    run_dir = tmp_path / "run"
    (run_dir / "state").mkdir(parents=True)
    manifest = {
        "project_fingerprint": fingerprint,
        "failed": False,
        "environment": {
            "cuda_toolkit": "release 12.1",
            "mosek": "11.0.1",
        },
        "steps": [
            {
                "name": "custom_step",
                "returncode_ok": True,
            }
        ],
    }
    (run_dir / "manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )
    state = {
        "status": "ok",
        "project_fingerprint": fingerprint,
    }
    (run_dir / "state" / "custom_step.json").write_text(
        json.dumps(state), encoding="utf-8"
    )

    assert verify_run(run_dir, None) == []
    assert verify_run(run_dir, ["custom_step"]) == []
    state["project_fingerprint"] = "b" * 64
    (run_dir / "state" / "custom_step.json").write_text(
        json.dumps(state), encoding="utf-8"
    )
    errors = verify_run(run_dir, ["custom_step"])
    assert "state fingerprint differs from manifest: custom_step" in errors

    state["project_fingerprint"] = "a" * 64
    (run_dir / "state" / "custom_step.json").write_text(
        json.dumps(state), encoding="utf-8"
    )
    manifest["project_fingerprint"] = "a" * 64
    (run_dir / "manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )
    errors = verify_run(run_dir, ["custom_step"])
    assert any(
        error.startswith("current source fingerprint differs from manifest:")
        for error in errors
    )
    assert verify_run(
        run_dir,
        ["custom_step"],
        check_source_fingerprint=False,
    ) == []


def test_verify_run_formal_provenance_requirements(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    manifest = {
        "manifest_schema_version": 2,
        "project_fingerprint": project_fingerprint(),
        "failed": False,
        "run_root_outside_project": False,
        "environment": {
            "cuda_toolkit": "release 12.1",
            "mosek": "11.0.1",
            "git_dirty": True,
        },
        "steps": [],
    }
    (run_dir / "manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )

    errors = verify_run(
        run_dir,
        [],
        require_build_provenance=True,
        require_clean_git=True,
        require_external_run_root=True,
    )
    assert "formal run was produced from a dirty Git worktree" in errors
    assert "manifest has no build provenance" in errors
    assert any(
        "formal run root is inside the repository" in error
        for error in errors
    )

    manifest["run_root_outside_project"] = True
    manifest["environment"].update(
        {
            "git_dirty": False,
            "build": {
                "metadata_sha256": "a" * 64,
                    "metadata": {
                        "selected_builds": ["gpu", "double"],
                        "cuda_arch": "89",
                        "cuda_compiler": "/usr/local/cuda/bin/nvcc",
                        "builds": {"gpu": {}, "double": {}},
                        "binaries": {
                            "solver_cli_gpu": {"sha256": "s" * 64},
                            "solver_cli_double": {"sha256": "t" * 64},
                            "full5_gpu_solver_single": {"sha256": "b" * 64},
                            "full5_gpu_solver_double": {"sha256": "c" * 64},
                        },
                    },
                "binaries": {
                    "solver_cli_gpu": {"sha256": "s" * 64},
                    "solver_cli_double": {"sha256": "t" * 64},
                    "full5_gpu_solver_single": {"sha256": "b" * 64},
                    "full5_gpu_solver_double": {"sha256": "c" * 64},
                },
            },
        }
    )
    (run_dir / "manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )
    assert verify_run(
        run_dir,
        [],
        require_build_provenance=True,
        require_clean_git=True,
        require_external_run_root=True,
    ) == []


def test_verify_run_rejects_empty_formal_profile_steps(tmp_path):
    run_dir = tmp_path / "main"
    run_dir.mkdir()
    manifest = {
        "project_fingerprint": project_fingerprint(),
        "failed": False,
        "profile": "main",
        "environment": {
            "cuda_toolkit": "release 12.2",
            "mosek": "11.2.4",
        },
        "steps": [],
    }
    (run_dir / "manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )

    errors = verify_run(
        run_dir,
        [],
        check_source_fingerprint=False,
    )

    assert "formal run has no required steps" in errors


@pytest.mark.parametrize(
    ("profile", "missing_step"),
    [
        ("conformance", "conformance_gpu_N3"),
        ("persistent", "full5_constraint_generation_persistent"),
        ("multiperiod", "full5_constraint_generation_multiperiod_3"),
    ],
)
def test_verify_run_uses_profile_contract_when_manifest_omits_step(
    tmp_path, profile, missing_step
):
    run_dir = tmp_path / profile
    run_dir.mkdir()
    manifest = {
        "project_fingerprint": project_fingerprint(),
        "failed": False,
        "profile": profile,
        "environment": {
            "cuda_toolkit": "release 12.2",
            "mosek": "11.2.4",
        },
        "steps": [],
    }
    (run_dir / "manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )

    errors = verify_run(
        run_dir,
        None,
        check_source_fingerprint=False,
    )

    assert f"manifest is missing required step: {missing_step}" in errors
    assert "formal run has no required steps" not in errors


def test_full5_csv_gate_rejects_partial_gpu_rows(tmp_path):
    portfolio = tmp_path / "portfolio"
    portfolio.mkdir()
    with (portfolio / "full5_gpu_structured.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        handle.write("n,N,run_status,runs,valid_runs\n")
        handle.write("5,1,partial_accuracy,10,1\n")

    errors = full5_csv_gate_errors(tmp_path)

    assert any(
        "full5_gpu_structured.csv" in error and "partial_accuracy" in error
        for error in errors
    )


def test_full5_csv_gate_checks_canonical_comparison_schema(tmp_path):
    portfolio = tmp_path / "portfolio"
    portfolio.mkdir()
    comparison = portfolio / "full5_comparison.csv"
    comparison.write_text("n,method\n5,mosek\n", encoding="utf-8")

    errors = full5_csv_gate_errors(tmp_path)

    assert any(
        error.startswith("full5_comparison.csv: missing columns")
        for error in errors
    )


def test_verify_run_binding_profile_requires_completed_suite(tmp_path):
    run_dir = tmp_path / "binding"
    portfolio = run_dir / "portfolio"
    portfolio.mkdir(parents=True)
    manifest = {
        "project_fingerprint": project_fingerprint(),
        "failed": False,
        "profile": "binding",
        "environment": {
            "cuda_toolkit": "release 12.1",
            "mosek": "11.0.1",
        },
        "steps": [],
    }
    (run_dir / "manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )
    suite_path = portfolio / "full5_binding_suite.json"
    suite_path.write_text(
        json.dumps({"failed": True, "runs": []}),
        encoding="utf-8",
    )
    errors = verify_run(run_dir, [])
    assert "binding suite reports failed=true" in errors
    assert "binding suite has no run records" in errors

    suite_path.write_text(
        json.dumps(
            {
                "failed": False,
                "config": {"ns": [20], "periods": [1]},
                "runs": [{"n_assets": 20, "status": "completed"}],
            }
        ),
        encoding="utf-8",
    )
    errors = verify_run(run_dir, [])
    assert "binding suite missing completed (n,N): 20,1" in errors
    suite_path.write_text(
        json.dumps(
            {
                "failed": False,
                "config": {"ns": [20], "periods": [1]},
                "runs": [
                    {
                        "n_assets": 20,
                        "n_periods": 1,
                        "status": "completed",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    assert verify_run(run_dir, []) == ["formal run has no required steps"]


def test_verify_run_graph_profile_requires_graph_replay(tmp_path):
    run_dir = tmp_path / "graph"
    portfolio = run_dir / "portfolio"
    portfolio.mkdir(parents=True)
    manifest = {
        "project_fingerprint": project_fingerprint(),
        "failed": False,
        "profile": "graph",
        "environment": {
            "cuda_toolkit": "release 12.1",
            "mosek": "11.0.1",
        },
        "steps": [],
    }
    (run_dir / "manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )
    graph_path = portfolio / "full5_constraint_generation_graph.json"
    graph_path.write_text(
        json.dumps(
            {
                "runs": [
                    {"rounds": [{"profile": {"graph_replays": 0}}]},
                ]
            }
        ),
        encoding="utf-8",
    )
    assert "graph profile recorded no CUDA Graph replays" in verify_run(
        run_dir, []
    )

    graph_path.write_text(
        json.dumps(
            {
                "runs": [
                    {"rounds": [{"profile": {"graph_replays": 7}}]},
                ]
            }
        ),
        encoding="utf-8",
    )
    assert verify_run(run_dir, []) == ["formal run has no required steps"]
