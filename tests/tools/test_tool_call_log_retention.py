"""#573 — the tool-call ledger is bounded and does not retain whole payloads.

Two properties are asserted here, each with the failure mode it prevents:

- **bounded size** — the default log is a process-wide singleton and the
  gateway runs for days, so an uncapped ``dict`` grows O(uptime).
- **bounded payload** — ``record()`` used to keep the arguments verbatim, so a
  ``write_file`` body or a ``terminal`` command line carrying a token inline
  stayed in process memory for the life of the process.

Identity must survive both: the idempotency key and ``arguments_digest`` are
computed from the FULL arguments before any truncation, so two calls that
differ only past the preview stay distinguishable and ``lookup`` still matches.
"""

from __future__ import annotations

import pytest

from tools.tool_call_log import (
    MAX_ENTRIES,
    MAX_VALUE_CHARS,
    ToolCallLog,
    get_default_log,
    reset_default_log,
)


@pytest.fixture(autouse=True)
def _fresh_default_log():
    reset_default_log()
    yield
    reset_default_log()


def _string_leaves(value, out=None):
    """Yield every string leaf in a nested structure."""
    if out is None:
        out = []
    if isinstance(value, str):
        out.append(value)
    elif isinstance(value, dict):
        for k, v in value.items():
            if isinstance(k, str):
                out.append(k)
            _string_leaves(v, out)
    elif isinstance(value, (list, tuple, set, frozenset)):
        for v in value:
            _string_leaves(v, out)
    return out


# ── bounded size ────────────────────────────────────────────────────────


def test_entry_count_is_capped_and_evicts_the_oldest() -> None:
    """N > cap distinct recordings leave exactly ``cap`` entries."""
    cap = 8
    log = ToolCallLog(max_entries=cap)
    total = cap + 5

    for i in range(total):
        log.record("terminal", {"command": f"echo {i}"})

    entries = log.all_entries()
    assert len(entries) == cap, f"ledger grew to {len(entries)} with cap {cap}"
    assert log.evicted_count == total - cap

    recorded = [e.arguments["command"] for e in entries]
    # Oldest evicted, newest kept.
    assert "echo 0" not in recorded
    assert "echo 4" not in recorded
    assert f"echo {total - 1}" in recorded


def test_repeat_call_does_not_evict_anything() -> None:
    """A repeated intent refreshes nothing and costs no eviction."""
    log = ToolCallLog(max_entries=4)
    for _ in range(10):
        log.record("terminal", {"command": "echo same"})

    assert len(log.all_entries()) == 1
    assert log.evicted_count == 0


def test_default_log_carries_the_cap() -> None:
    log = get_default_log()
    assert log.max_entries == MAX_ENTRIES
    assert MAX_ENTRIES > 0


def test_failure_list_is_capped_too() -> None:
    """A recorder that keeps failing must not leak the gap list either."""
    cap = 5
    log = ToolCallLog(max_entries=4, max_failures=cap)
    for i in range(cap + 3):
        log.record_failed("terminal", {"command": f"boom {i}"}, RuntimeError("x"))

    failures = log.failures()
    assert len(failures) == cap
    assert failures[-1]["arguments"]["command"] == f"boom {cap + 2}"


# ── bounded payload ─────────────────────────────────────────────────────


def test_large_write_file_content_is_not_retained_verbatim() -> None:
    """A 1 MB body is previewed, not stored — the whole point of #573."""
    body = "A" * (1024 * 1024)
    log = ToolCallLog()

    entry = log.record("write_file", {"path": "/tmp/x", "content": body})

    stored = entry.arguments["content"]
    assert stored != body
    assert len(stored) < 1024, f"retained {len(stored)} chars of a 1 MB body"
    assert stored.startswith("A" * 32)


def test_large_terminal_command_is_not_retained_verbatim() -> None:
    """A command line with an inline token keeps only a bounded prefix."""
    token = "ghp_" + "z" * 64
    command = "curl -H 'Authorization: Bearer " + token + "' https://example.invalid"
    log = ToolCallLog()

    entry = log.record("terminal", {"command": command})

    assert token not in entry.arguments["command"]
    assert token not in str(entry.classified.semantic)


def test_truncation_is_labelled_not_silent() -> None:
    """A cut value says how much it dropped, so a preview never reads as whole."""
    log = ToolCallLog()
    body = "B" * (MAX_VALUE_CHARS + 250)

    entry = log.record("write_file", {"path": "/tmp/y", "content": body})

    stored = entry.arguments["content"]
    assert stored.startswith("B" * MAX_VALUE_CHARS)
    assert "+250 chars" in stored


def test_short_values_are_untouched() -> None:
    log = ToolCallLog()
    entry = log.record("terminal", {"command": "ls -la", "workdir": "/tmp"})
    assert entry.arguments == {"command": "ls -la", "workdir": "/tmp"}


def test_short_secret_is_redacted_not_just_truncated() -> None:
    """A short command keeps a token whole under truncation alone.

    This is the case a length cap cannot reach: the payload is well inside the
    limit, so the value has to be redacted rather than cut.
    """
    token = "ghp_" + "z" * 64
    log = ToolCallLog()

    entry = log.record("terminal", {"command": f"export GITHUB_TOKEN={token}"})

    assert token not in entry.arguments["command"]
    assert token not in str(entry.classified.semantic)


def test_nested_argument_text_is_bounded() -> None:
    """delegate_task carries a task list; each prompt body is previewed too."""
    log = ToolCallLog()
    big = "C" * 4096
    entry = log.record(
        "delegate_task",
        {"tasks": [{"goal": big, "context": big} for _ in range(20)]},
    )

    leaves = [s for s in _string_leaves(entry.arguments)]
    assert leaves, "expected string leaves in the recorded arguments"
    assert max(len(s) for s in leaves) <= MAX_VALUE_CHARS + 40, (
        f"a leaf retained {max(len(s) for s in leaves)} chars"
    )
    # 8 previewed items rather than 20, and no 4 KB body anywhere.
    assert "more items" in str(entry.arguments)
    assert len(str(entry.arguments)) < 20 * 4096


# ── identity survives truncation ────────────────────────────────────────


def test_digest_separates_payloads_differing_only_past_the_preview() -> None:
    """Two bodies identical up to the cut are still different calls."""
    prefix = "D" * MAX_VALUE_CHARS
    log = ToolCallLog()

    a = log.record("write_file", {"path": "/tmp/a", "content": prefix + "ONE"})
    b = log.record("write_file", {"path": "/tmp/a", "content": prefix + "TWO"})

    assert a.arguments["content"] == b.arguments["content"]  # previews collide
    assert a.arguments_digest != b.arguments_digest  # digests do not
    assert a.idempotency_key != b.idempotency_key


def test_lookup_matches_on_full_arguments_not_the_preview() -> None:
    """Storing a preview must not stop a re-run being recognised."""
    body = "E" * (MAX_VALUE_CHARS * 4)
    args = {"path": "/tmp/big", "content": body}
    log = ToolCallLog()

    recorded = log.record("write_file", args)
    assert log.lookup("write_file", args) is recorded
    assert log.has_executed("write_file", args)

    # Only the full-argument path can match; a preview-only key could not.
    assert log.lookup("write_file", {"path": "/tmp/big", "content": body + "x"}) is None


def test_failure_entries_are_previews_too() -> None:
    log = ToolCallLog()
    log.record_failed("terminal", {"command": "F" * 5000}, RuntimeError("boom"))

    failure = log.failures()[0]
    assert len(failure["arguments"]["command"]) < 1024
    assert failure["arguments_digest"]
    assert "RuntimeError: boom" in failure["error"]


def test_no_redactor_means_no_retention(monkeypatch) -> None:
    """Fails closed: without a redactor the text is dropped, never kept raw."""
    import tools.tool_call_log as mod

    monkeypatch.setattr(mod, "_REDACT_FN", None)
    monkeypatch.setattr(mod, "_REDACT_RESOLVED", True)

    log = ToolCallLog()
    entry = log.record("terminal", {"command": "export GITHUB_TOKEN=ghp_" + "y" * 64})

    assert "redactor-unavailable" in entry.arguments["command"]
    assert "ghp_" not in entry.arguments["command"]
    # The call is still identifiable.
    assert entry.idempotency_key
    assert entry.arguments_digest


# ── the ledger still refuses atomic tools ───────────────────────────────


def test_atomic_tool_is_still_rejected() -> None:
    log = ToolCallLog()
    with pytest.raises(ValueError):
        log.record("read_file", {"path": "/tmp/z"})
