"""#497 — an unreadable path inside a searched tree is a caveat, not a failed search.

``search_files`` treated one permission-denied entry inside a searched tree as a
failure of the whole search whenever nothing in the readable part matched. The
runtime then stamped that error ``Non-retryable: permission_denied``, which tells
the model not to re-run a search a narrower root would have satisfied. Measured
over one week: 72 of 118 ``search_files`` failures were this single environmental
condition, and in 28 sessions no further search followed the refusal.

The rule these tests pin: exit 2 splits by CAUSE. Diagnostics that name an
unreadable path answer "nothing matched in the readable tree" — zero results plus
a warning the caller can act on. A request ripgrep could never honour (malformed
regex, bad glob, missing binary) still fails hard, because the same call can never
succeed and a zero-result answer would hide a broken pattern.
"""

from agent.tool_diagnostics import classify
from tools.environments.local import LocalEnvironment
from tools.file_operations import ShellFileOperations
from tools.file_operations_common import ExecuteResult
from tools.file_operations_search import (
    _is_unreadable_path_error,
    _parse_search_output,
)

_PERMISSION_DENIED = (
    "rg: /srv/private/logs: Permission denied (os error 13)\n"
    "rg: /srv/private/keys: Permission denied (os error 13)\n"
)


def _operations(result):
    """A searcher whose rg transport returns *result* and records each call."""
    operations = ShellFileOperations(LocalEnvironment())
    operations._resolve_command = lambda command: "/usr/bin/rg" if command == "rg" else None
    calls = []

    def fake_run_rg_bounded(words, fetch_limit, timeout, *, merge_stderr=False,
                            native_ok=True, shell_prefix=""):
        calls.append({"words": words, "merge_stderr": merge_stderr})
        return result

    operations._run_rg_bounded = fake_run_rg_bounded
    operations.calls = calls
    return operations


# --- the classifier itself ---------------------------------------------------


def test_unreadable_paths_are_recognised_in_every_posix_and_windows_spelling():
    assert _is_unreadable_path_error("rg: /srv/x: Permission denied (os error 13)")
    assert _is_unreadable_path_error("PermissionDenied: access is denied")
    assert _is_unreadable_path_error("rg: /x: Operation not permitted")


def test_a_bad_request_is_never_excused_by_the_unreadable_path_branch():
    assert not _is_unreadable_path_error("rg: regex parse error: unclosed group")
    assert not _is_unreadable_path_error("rg: error parsing glob '*.{py': unbalanced")
    assert not _is_unreadable_path_error("")
    # A parse error wins even if a permission line appears in the same diagnostics:
    # the request is unusable and a zero answer would hide that.
    assert not _is_unreadable_path_error(
        "rg: regex parse error: unclosed group\nrg: /srv/x: Permission denied")


# --- content search ----------------------------------------------------------


def test_content_search_over_an_unreadable_tree_returns_zero_with_a_warning():
    result = _parse_search_output(
        ExecuteResult(stdout=_PERMISSION_DENIED, exit_code=2, stderr=""),
        "content", limit=10, offset=0, context=0,
        pattern="needle", file_glob=None,
    )

    assert result.error is None, "one unreadable path must not fail the whole search"
    assert result.total_count == 0
    assert result.matches == []
    assert result.warning, "the caveat must reach the caller"
    assert "2 path(s)" in result.warning
    assert "could not be read" in result.warning
    assert "Permission denied" in result.warning


def test_content_search_malformed_regex_still_fails_hard_and_stays_unretryable():
    result = _parse_search_output(
        ExecuteResult(stdout="rg: regex parse error: unclosed group", exit_code=2, stderr=""),
        "content", limit=10, offset=0, context=0,
        pattern="(", file_glob=None,
    )

    assert result.error, "a malformed request must keep failing"
    assert "regex parse error" in result.error
    # ...and the failure taxonomy still calls it a parse error, so the loop guard
    # still refuses to retry the broken pattern. The fix must not blunt that.
    assert classify(result.error)[0] == "parse_error"


# --- filename search ---------------------------------------------------------


def test_filename_search_over_an_unreadable_tree_returns_zero_with_a_warning(tmp_path):
    operations = _operations(ExecuteResult(stdout="", exit_code=2, stderr=_PERMISSION_DENIED))

    result = operations._search_files_rg("*.py", str(tmp_path), limit=10, offset=0)

    assert result.error is None, "an unreadable path must not fail the whole listing"
    assert result.files == []
    assert result.total_count == 0
    assert result.warning and "could not be read" in result.warning
    # Still exactly one invocation — a failed search is never re-run.
    assert len(operations.calls) == 1


def test_filename_search_missing_binary_still_fails_hard(tmp_path):
    operations = _operations(ExecuteResult(
        stdout="", exit_code=127, stderr="rg: command not found"))

    result = operations._search_files_rg("*.py", str(tmp_path), limit=10, offset=0)

    assert result.error, "a broken environment must keep failing, not answer zero"
    assert not result.files
