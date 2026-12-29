"""#676 — a code-skew restart must not stop a working gateway for a checkout that
cannot be imported.

``detect_code_skew`` compares commit identity only, so on 2026-12-24 it granted a
restart into a tree whose ``hermes_cli/auth.py`` still carried a cherry-pick
conflict marker; the gateway stayed dark 10.54 h.  ``preflight_tree_importable``
reads every module the new tree would import before the serving process stops.
"""

from pathlib import Path

from gateway.code_skew import preflight_tree_importable


def _tree(tmp_path: Path, files: dict[str, str]) -> Path:
    for rel, text in files.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    return tmp_path


def test_clean_tree_passes(tmp_path: Path) -> None:
    root = _tree(
        tmp_path,
        {
            "gateway/run.py": "VALUE = 1\n",
            "hermes_cli/auth.py": "def f():\n    return 2\n",
        },
    )
    ok, detail = preflight_tree_importable(root)
    assert ok is True
    assert detail == "2 modules compiled"


def test_leftover_conflict_marker_fails_and_names_file_and_line(tmp_path: Path) -> None:
    root = _tree(
        tmp_path,
        {
            "gateway/run.py": "VALUE = 1\n",
            "hermes_cli/auth.py": (
                "def f():\n"
                "    return 2\n"
                ">>>>>>> 23317fd62f (fix(auth): skip DEAD credential-pool rows)\n"
            ),
        },
    )
    ok, detail = preflight_tree_importable(root)
    assert ok is False
    assert detail == "hermes_cli/auth.py:3: leftover merge-conflict marker"


def test_conflict_marker_inside_a_string_is_still_caught(tmp_path: Path) -> None:
    """A marker inside a string literal compiles fine — only the scan sees it."""
    root = _tree(
        tmp_path,
        {
            "hermes_cli/auth.py": (
                "BANNER = '''\n<<<<<<< HEAD\nours\n=======\ntheirs\n>>>>>>> branch\n'''\n"
            ),
        },
    )
    ok, detail = preflight_tree_importable(root)
    assert ok is False
    assert "leftover merge-conflict marker" in detail


def test_syntax_error_fails_the_preflight(tmp_path: Path) -> None:
    root = _tree(tmp_path, {"tools/checkpoint_manager.py": "def broken(:\n    pass\n"})
    ok, detail = preflight_tree_importable(root)
    assert ok is False
    assert detail.startswith("tools/checkpoint_manager.py:1:")
    assert "invalid syntax" in detail


def test_tests_and_venvs_are_not_compiled(tmp_path: Path) -> None:
    """A syntax error outside the import path cannot stop the gateway booting."""
    root = _tree(
        tmp_path,
        {
            "gateway/run.py": "VALUE = 1\n",
            "tests/test_broken.py": "def broken(:\n",
            ".venv/lib/python3.11/site-packages/pkg/mod.py": "def broken(:\n",
            "node_modules/thing/index.py": "def broken(:\n",
        },
    )
    ok, detail = preflight_tree_importable(root)
    assert ok is True
    assert detail == "1 modules compiled"


def test_the_real_checkout_passes() -> None:
    """The repository this test runs from must itself satisfy the preflight."""
    ok, detail = preflight_tree_importable()
    assert ok is True, detail
