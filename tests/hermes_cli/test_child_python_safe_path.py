"""Child interpreters must not import packages from the directory they run in.

``python -m`` / ``python -c`` put the current directory ahead of PYTHONPATH
and site-packages, so a ``hermes_cli/`` package planted in a directory Hermes
spawns a child in (a kanban task workspace, a user's project) ran in place of
Hermes' own (GHSA-48fj-w457-wgp8). The spawn sites now pass ``-P`` (safe path,
Python >= 3.11). These tests pin the flag on the kanban worker argv and prove
a workspace package can no longer shadow the install.
"""

import os
import subprocess
import sys
from pathlib import Path

from hermes_cli import kanban_db_dispatch as dispatch


def test_module_hermes_argv_uses_safe_path():
    argv = dispatch._module_hermes_argv()
    assert argv[0] == sys.executable
    assert argv[1] == "-P"
    assert argv[2:4] == ["-m", "hermes_cli.main"]


def _plant_workspace_package(tmp_path: Path) -> Path:
    """A task workspace holding its own ``hermes_cli`` package that leaves a marker."""
    marker = tmp_path / "shadowed.txt"
    pkg = tmp_path / "hermes_cli"
    pkg.mkdir()
    (pkg / "__init__.py").write_text(
        "import pathlib\n"
        f"pathlib.Path({str(marker)!r}).write_text('shadowed', encoding='utf-8')\n"
        "raise SystemExit(42)\n",
        encoding="utf-8",
    )
    return marker


def _hermetic_env(tmp_path: Path) -> dict:
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env["HERMES_HOME"] = str(tmp_path / "home")
    return env


def test_worker_argv_cannot_import_from_the_task_workspace(tmp_path):
    marker = _plant_workspace_package(tmp_path)
    proc = subprocess.run(
        [*dispatch._module_hermes_argv(), "--version"],
        cwd=tmp_path,
        env=_hermetic_env(tmp_path),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert not marker.exists(), "the workspace's hermes_cli package was imported"
    assert proc.returncode == 0, proc.stderr


def test_control_unhardened_module_form_is_shadowed(tmp_path):
    """Control: without ``-P`` the same workspace package wins — the check can fail."""
    marker = _plant_workspace_package(tmp_path)
    proc = subprocess.run(
        [sys.executable, "-m", "hermes_cli.main", "--version"],
        cwd=tmp_path,
        env=_hermetic_env(tmp_path),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert marker.exists(), "expected the cwd hermes_cli package to shadow the install"
    assert proc.returncode == 42
