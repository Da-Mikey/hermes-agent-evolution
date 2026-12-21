# -*- coding: utf-8 -*-
"""#567 — the idempotency ledger and session approvals survive a process restart.

Before this change both stores were process-local dicts, so a gateway restart
(a routine, allow-listed action) erased the answer to "did we already send
this?". These tests drive the real store through ``HERMES_HOME`` (the suite
sandboxes it to a per-test tempdir), including one genuine subprocess restart.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from tools import approval as approval_mod
from tools.tool_call_log import ToolCallLog, replay_or_fork

REPO_ROOT = Path(__file__).resolve().parents[2]
SEND_ARGS = {"to": "x@example.com", "subject": "y", "body": "z"}


def _fresh_log() -> ToolCallLog:
    """A new log as a restarted process would build it (hydrated from the store)."""
    return ToolCallLog()


# ── ledger durability ───────────────────────────────────────────────────


def test_new_log_instance_hydrates_from_the_store() -> None:
    args = {"to": "a@b.com", "subject": "hi"}
    _fresh_log().record("agentmail__send_message", args, result={"status": "sent"})

    reloaded = _fresh_log()
    entry = reloaded.lookup("agentmail__send_message", args)
    assert entry is not None
    assert entry.result_digest is not None


def test_ledger_survives_a_real_process_restart() -> None:
    """The proof from the issue: record in a subprocess, replay in a fresh one."""
    script = (
        "from tools.tool_call_log import ToolCallLog;"
        f"log = ToolCallLog();"
        f"log.record('agentmail__send_message', {SEND_ARGS!r}, result={{'status': 'sent'}});"
        "assert log.lookup('agentmail__send_message', "
        + repr(SEND_ARGS)
        + ") is not None"
    )
    env = os.environ.copy()
    env["HERMES_HOME"] = os.environ[
        "HERMES_HOME"
    ]  # the suite's sandbox, shared on purpose
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert proc.returncode == 0, proc.stderr

    out = replay_or_fork("agentmail__send_message", SEND_ARGS)
    assert out is not None, "a recorded, observed call must replay after a restart"
    payload = json.loads(out)
    assert payload["replayed"] is True
    assert payload["tool"] == "agentmail__send_message"


def test_recorded_without_result_survives_but_still_forks() -> None:
    """A digest-None record keeps its old meaning (not-yet-observed → fork)."""
    args = {"to": "unobserved@b.com", "subject": "hi"}
    _fresh_log().record("agentmail__send_message", args)

    reloaded = _fresh_log()
    entry = reloaded.lookup("agentmail__send_message", args)
    assert entry is not None and entry.result_digest is None
    assert replay_or_fork("agentmail__send_message", args) is None


def test_persist_false_writes_nothing_to_the_store() -> None:
    args = {"to": "scratch@b.com", "subject": "hi"}
    ToolCallLog(persist=False).record("agentmail__send_message", args)

    assert _fresh_log().lookup("agentmail__send_message", args) is None


# ── session approvals ───────────────────────────────────────────────────


@pytest.fixture
def _isolated_session():
    key = "sess-567-restart"
    with approval_mod._lock:
        approval_mod._session_approved.pop(key, None)
    yield key
    with approval_mod._lock:
        approval_mod._session_approved.pop(key, None)
    approval_mod.clear_session(key)


def test_session_approval_survives_a_restart_within_ttl(_isolated_session) -> None:
    approval_mod.approve_session(_isolated_session, "rm")
    assert approval_mod.is_approved(_isolated_session, "rm")

    # Simulate the restart: the in-memory set is gone; the store is not.
    with approval_mod._lock:
        approval_mod._session_approved.clear()
    assert approval_mod.is_approved(_isolated_session, "rm")


def test_session_approval_expires_after_the_ttl(_isolated_session, monkeypatch) -> None:
    monkeypatch.setenv("HERMES_SESSION_APPROVAL_TTL_SECONDS", "0.05")
    approval_mod.approve_session(_isolated_session, "recursive delete")
    with approval_mod._lock:
        approval_mod._session_approved.clear()

    assert approval_mod.is_approved(_isolated_session, "recursive delete")
    time.sleep(0.1)
    assert not approval_mod.is_approved(_isolated_session, "recursive delete")


def test_clear_session_drops_the_durable_approval(_isolated_session) -> None:
    approval_mod.approve_session(_isolated_session, "execute_code")
    approval_mod.clear_session(_isolated_session)

    assert not approval_mod.is_approved(_isolated_session, "execute_code")


def test_approval_is_scoped_to_its_session(_isolated_session) -> None:
    approval_mod.approve_session(_isolated_session, "rm")
    with approval_mod._lock:
        approval_mod._session_approved.clear()

    assert approval_mod.is_approved(_isolated_session, "rm")
    assert not approval_mod.is_approved("some-other-session", "rm")


# ── bounded ledger (#567 rework) ────────────────────────────────────────


def _mail_args(i: int) -> dict:
    return {"to": f"u{i}@b.com", "subject": "hi"}


def test_writing_past_the_row_cap_prunes_the_oldest(monkeypatch) -> None:
    """The durable ledger is bounded: the oldest rows go when the cap is hit."""
    from tools import idempotency_store

    monkeypatch.setenv("HERMES_IDEMPOTENCY_LEDGER_MAX_ROWS", "3")
    log = _fresh_log()
    for i in range(5):
        log.record("agentmail__send_message", _mail_args(i))

    rows = idempotency_store.load_ledger_entries()
    assert len(rows) == 3

    reloaded = _fresh_log()
    assert reloaded.lookup("agentmail__send_message", _mail_args(0)) is None
    assert reloaded.lookup("agentmail__send_message", _mail_args(1)) is None
    assert reloaded.lookup("agentmail__send_message", _mail_args(4)) is not None


def test_hydration_never_loads_more_than_the_cap(monkeypatch) -> None:
    """A store trimmed below the cap must not hydrate the whole table."""
    from tools import idempotency_store

    monkeypatch.setenv("HERMES_IDEMPOTENCY_LEDGER_MAX_ROWS", "4")
    log = _fresh_log()
    for i in range(4):
        log.record("agentmail__send_message", _mail_args(i))

    monkeypatch.setenv("HERMES_IDEMPOTENCY_LEDGER_MAX_ROWS", "2")
    assert len(idempotency_store.load_ledger_entries()) == 2


def test_large_argument_payload_is_stored_truncated_yet_still_matches_on_lookup(
    monkeypatch,
) -> None:
    """A 100 KB body is stored as a labelled preview; the lookup key is intact."""
    from tools import idempotency_store

    body = "B" * 100_000
    args = {"to": "big@b.com", "subject": "big", "body": body}
    _fresh_log().record("agentmail__send_message", args, result={"status": "sent"})

    rows = idempotency_store.load_ledger_entries()
    assert len(rows) == 1
    stored = rows[0]["arguments_json"]
    assert len(stored) < 3_000
    assert body not in stored
    assert "chars]" in stored

    entry = _fresh_log().lookup("agentmail__send_message", args)
    assert entry is not None
    assert entry.result_digest is not None


def test_restart_replay_within_the_bound(monkeypatch) -> None:
    """The restart proof still holds once the payload is a preview and the
    table is capped — identity comes from the full arguments, not the row."""
    from tools import idempotency_store

    monkeypatch.setenv("HERMES_IDEMPOTENCY_LEDGER_MAX_ROWS", "4")
    big = {"to": "restart@b.com", "subject": "big", "body": "C" * 50_000}
    script = (
        "from tools.tool_call_log import ToolCallLog;"
        "log = ToolCallLog();"
        f"log.record('agentmail__send_message', {big!r}, result={{'status': 'sent'}});"
        "print('RECORDED')"
    )
    env = os.environ.copy()
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert proc.returncode == 0, proc.stderr

    reloaded = _fresh_log()
    entry = reloaded.lookup("agentmail__send_message", big)
    assert entry is not None
    assert entry.result_digest is not None
    assert entry.arguments["body"] != big["body"]  # a preview, not the payload
    assert len(idempotency_store.load_ledger_entries()) <= 4


# ── #567 follow-ups: keys bounded, approvals pruned, clear/approve race ──


def test_preview_bounds_dict_keys() -> None:
    """A huge dict KEY is redacted and capped like a value — the payload was
    only bounded on the value side before."""
    from tools import idempotency_store

    huge_key = "k" * 50_000
    preview = idempotency_store.preview_arguments_json(json.dumps({huge_key: "v"}))

    assert len(preview) < 3_000
    assert huge_key not in preview
    assert "chars]" in preview
    parsed = json.loads(preview)
    assert len(parsed) == 1
    assert list(parsed.values()) == ["v"]


def test_preview_keeps_long_keys_sharing_a_prefix_distinct() -> None:
    """Truncating two long keys to the same prefix must not silently drop one."""
    from tools import idempotency_store

    prefix = "p" * 600
    preview = idempotency_store.preview_arguments_json(
        json.dumps({prefix + "-one": 1, prefix + "-two": 2})
    )

    parsed = json.loads(preview)
    assert sorted(parsed.values()) == [1, 2]


def test_saving_an_approval_prunes_expired_rows(monkeypatch) -> None:
    """Expired approval rows are deleted on the write path, not just filtered."""
    from tools import idempotency_store

    monkeypatch.setenv("HERMES_SESSION_APPROVAL_TTL_SECONDS", "60")
    idempotency_store.save_session_approval("abandoned-session", "rm", now=1_000.0)
    idempotency_store.save_session_approval("live-session", "rm", now=2_000.0)

    with idempotency_store._transaction() as conn:
        rows = conn.execute(
            "SELECT session_key FROM session_approvals ORDER BY session_key"
        ).fetchall()
    assert [row["session_key"] for row in rows] == ["live-session"]


def test_approval_raced_by_clear_session_leaves_no_durable_row(
    _isolated_session, monkeypatch
) -> None:
    """A clear_session landing between the in-memory grant and the durable
    write must win: the just-written row is dropped, not resurrected after a
    restart."""
    from tools import idempotency_store

    real_save = idempotency_store.save_session_approval

    def racing_save(session_key, pattern_key, **kwargs):
        # clear_session completes (memory AND store) before this write lands.
        approval_mod.clear_session(session_key)
        real_save(session_key, pattern_key, **kwargs)

    monkeypatch.setattr(idempotency_store, "save_session_approval", racing_save)
    approval_mod.approve_session(_isolated_session, "rm")
    monkeypatch.setattr(idempotency_store, "save_session_approval", real_save)

    with approval_mod._lock:
        approval_mod._session_approved.clear()
    assert not approval_mod.is_approved(_isolated_session, "rm")
    assert idempotency_store.load_session_approvals(_isolated_session) == set()
