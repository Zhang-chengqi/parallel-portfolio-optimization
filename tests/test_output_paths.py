"""Output locations work after copying the source tree to another machine."""
from pathlib import Path

from portfolio import paths


def test_default_outputs_stay_with_the_project(monkeypatch):
    monkeypatch.delenv('DYAN_RUN_ROOT', raising=False)
    assert paths.run_root() == (paths.PROJECT_ROOT / 'results' / 'runs').resolve()


def test_run_root_can_use_external_storage(monkeypatch, tmp_path):
    monkeypatch.setenv('DYAN_RUN_ROOT', str(tmp_path))
    assert paths.run_root() == tmp_path.resolve()


def test_explicit_run_directory_takes_precedence(monkeypatch, tmp_path):
    monkeypatch.setenv('DYAN_RUN_ROOT', str(tmp_path / 'root'))
    monkeypatch.setenv('DYAN_RUN_DIR', str(tmp_path / 'specific'))
    assert paths.run_dir() == Path(tmp_path / 'specific').resolve()
