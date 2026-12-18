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
