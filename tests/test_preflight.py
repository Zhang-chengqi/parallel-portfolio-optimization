"""Check the dependencies used by the experiment validation workflow."""
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import cluster_preflight as preflight


@pytest.mark.parametrize('distribution', ['ubuntu', 'debian', 'rocky', None])
def test_preflight_uses_runtime_dependencies(monkeypatch, tmp_path, distribution):
    original_is_file = Path.is_file
    original_read_text = Path.read_text

    def is_file(path):
        if path.as_posix() == '/etc/os-release':
            return distribution is not None
        return original_is_file(path)

    def read_text(path, *args, **kwargs):
        if path.as_posix() == '/etc/os-release':
            return f'ID={distribution}\nNAME=Test Linux\nVERSION_ID=1\n'
        return original_read_text(path, *args, **kwargs)

    checked = []

    def command(name):
        checked.append(name)
        return None if name in {'rsync', 'tmux'} else name

    monkeypatch.setattr(Path, 'is_file', is_file)
    monkeypatch.setattr(Path, 'read_text', read_text)
    monkeypatch.setattr(preflight.platform, 'system', lambda: 'Linux')
    monkeypatch.setattr(preflight, 'check_command', command)
    monkeypatch.setattr(preflight, 'check_module', lambda name: True)
    monkeypatch.setattr(preflight, 'check_mosek_license', lambda: (True, 'available'))
    monkeypatch.setattr(preflight, 'run_root_is_writable', lambda path: True)
    monkeypatch.setattr(preflight.shutil, 'disk_usage', lambda path: SimpleNamespace(free=20 * 1024**3))
    monkeypatch.setattr(preflight.shutil, 'which', lambda name: name)
    monkeypatch.setattr(preflight.subprocess, 'check_output', lambda args, **kwargs:
                        'Cuda compilation tools, release 12.2\n' if args[0] == 'nvcc'
                        else 'Test GPU, 24564 MiB, 8.9\n')
    # Keep the source/run relationship independent of pytest's temp location.
    monkeypatch.setattr('sys.argv', [
        'preflight', '--project-root', str(tmp_path / 'source'),
        '--run-root', str(tmp_path / 'runs'), '--gpu', '0',
    ])
    assert preflight.main() == 0
    assert not {'rsync', 'tmux'} & set(checked)


@pytest.mark.skipif(__import__('sys').platform != 'linux', reason='Bash workflow')
def test_workflow_resolves_paths_before_changing_directory(tmp_path):
    import os
    import subprocess
    import sys

    project = Path(__file__).resolve().parents[1]
    tools = tmp_path / 'bin'
    tools.mkdir()
    capture = tmp_path / 'arguments.txt'
    stub = tools / 'python'
    stub.write_text('#!/bin/sh\n'
                    'if [ "$1" = "-c" ]; then exec "$REAL_PYTHON" "$@"; fi\n'
                    'printf "%s\\n" "$@" > "$CAPTURE_FILE"\nexit 17\n')
    stub.chmod(0o755)
    env = dict(os.environ, PATH=str(tools) + os.pathsep + os.environ['PATH'],
               REAL_PYTHON=sys.executable, CAPTURE_FILE=str(capture),
               RUN_ROOT='run-output', BUILD_METADATA='metadata.json')
    result = subprocess.run(['bash', str(project / 'scripts/cluster_validate.sh'),
                             os.path.relpath(project, tmp_path), '0'],
                            cwd=tmp_path, env=env, capture_output=True, text=True)
    assert result.returncode == 17
    arguments = capture.read_text().splitlines()
    assert arguments[arguments.index('--project-root') + 1] == str(project)
    assert arguments[arguments.index('--run-root') + 1] == str(tmp_path / 'run-output')
