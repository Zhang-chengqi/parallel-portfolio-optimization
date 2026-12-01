"""Regressions for numeric provenance and safe experiment resumption."""

import json

import pytest

from scripts import run_all


@pytest.mark.parametrize("relative", [
    "portfolio/data/instance_manifest.json",
    "cuosqp/configure/osqp_configure.h.in",
    "cuosqp/configure/cmake/Utils.cmake",
])
def test_numeric_configuration_changes_source_fingerprint(
    tmp_path, monkeypatch, relative,
):
    monkeypatch.setattr(run_all, "PROJECT_ROOT", tmp_path)
    source = tmp_path / relative
    source.parent.mkdir(parents=True)
    source.write_text("first", encoding="utf-8")
    run_all.project_fingerprint.cache_clear()
    before = run_all.project_fingerprint()
    source.write_text("changed", encoding="utf-8")
    run_all.project_fingerprint.cache_clear()
    try:
        assert run_all.project_fingerprint() != before
    finally:
        run_all.project_fingerprint.cache_clear()


@pytest.mark.parametrize("old_fingerprint,changed_command,complete", [
    ("old", False, False),
    ("current", True, False),
    ("current", False, False),
    ("current", False, True),
])
def test_resume_only_reuses_rows_from_matching_inputs(
    tmp_path, monkeypatch, old_fingerprint, changed_command, complete,
):
    run_dir = tmp_path / "run"
    output = run_dir / "portfolio" / "full5_reference.csv"
    output.parent.mkdir(parents=True)
    output.write_text("old numeric rows\n", encoding="utf-8")
    command = ["fake-reference", "--out", str(output)]
    old_command = command + (["--a5pair", "0.9"] if changed_command else [])
    state = run_dir / "state" / "full5_reference.json"
    state.parent.mkdir()
    state.write_text(json.dumps({
        "status": "ok" if complete else "failed",
        "project_fingerprint": old_fingerprint,
        "command": old_command,
        "elapsed_s": 7.5,
        "log": "original.log",
    }), encoding="utf-8")
    invoked = []

    def capture(step, env, log_path, dry_run):
        invoked.append(list(step.command))
        return True, 0.0

    monkeypatch.setattr(run_all, "collect_environment", lambda: {})
    monkeypatch.setattr(run_all, "project_fingerprint", lambda: "current")
    monkeypatch.setattr(run_all, "command_output", lambda *a, **kw: "")
    monkeypatch.setattr(run_all, "profile_steps", lambda *a, **kw: [
        run_all.Step("full5_reference", command.copy()),
    ])
    monkeypatch.setattr(run_all, "stream_command", capture)
    monkeypatch.setattr("sys.argv", [
        "run_all", "--profile", "main", "--run-root", str(tmp_path),
        "--run-id", "run", "--resume", "--skip-build", "--skip-plots",
        "--only", "full5_reference",
    ])
    assert run_all.main() == 0
    if complete:
        assert invoked == []
        manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
        reused = manifest["steps"][0]
        assert reused.get("reused") is True
        assert not reused.get("skipped")
        assert reused["elapsed_s"] == 7.5
        assert reused["log"] == "original.log"
    else:
        assert len(invoked) == 1
        expected_resume = old_fingerprint == "current" and not changed_command
        assert ("--resume" in invoked[0]) == expected_resume
