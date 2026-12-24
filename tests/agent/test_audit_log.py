"""Tests for the structured audit event log (#1718)."""

import json
from pathlib import Path

import pytest

from agent.audit_log import (
    EVENT_TOOL_CALL_BLOCKED,
    EVENT_TOOL_CALL_COMPLETE,
    _log_path,
    export_audit_jsonl,
    log_audit_event,
)


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    return tmp_path


def _enable(home: Path) -> None:
    (home / "config.yaml").write_text(
        "security:\n  audit_log: true\n", encoding="utf-8"
    )


def test_log_path_uses_hermes_home(home):
    assert _log_path() == home / "logs" / "audit-events.jsonl"


def test_disabled_by_default_writes_nothing(home):
    log_audit_event("tool_call_start", tool_name="x")
    assert not _log_path().exists()


def test_writes_jsonl_and_redacts(home):
    _enable(home)
    log_audit_event(
        EVENT_TOOL_CALL_COMPLETE,
        session_id="s1",
        turn_id="t1",
        tool_call_id="c1",
        tool_name="read_file",
        task_id="task-x",
        args={"path": "/etc/hosts"},
        result="ok",
        duration_ms=3,
        status="success",
        api_key="super-secret",
    )
    entry = json.loads(_log_path().read_text(encoding="utf-8"))
    assert entry["event"] == "tool_call_complete"
    assert entry["session_id"] == "s1" and entry["tool_name"] == "read_file"
    assert entry["status"] == "success" and "ts" in entry
    assert "api_key" not in entry


def test_export(home):
    _enable(home)
    log_audit_event(EVENT_TOOL_CALL_BLOCKED, tool_name="exec")
    out = home / "export.jsonl"
    assert export_audit_jsonl(str(out)) == str(out) and out.exists()
    text = export_audit_jsonl()
    assert "tool_call_blocked" in text and text.strip().endswith("}")


def test_write_failure_is_silent(home):
    _enable(home)
    (home / "logs").write_text("occupied", encoding="utf-8")
    log_audit_event(EVENT_TOOL_CALL_COMPLETE, tool_name="x")


def test_config_read_failure_warns_once_and_latches(home, monkeypatch, caplog):
    import agent.audit_log as audit_log
    from hermes_cli import config as hermes_config

    monkeypatch.setattr(audit_log, "_config_load_failed", False)

    def _boom():
        raise RuntimeError("config unreadable")

    monkeypatch.setattr(hermes_config, "load_config_readonly", _boom)
    with caplog.at_level("WARNING", logger="agent.audit_log"):
        assert audit_log._is_enabled() is False
        assert audit_log._is_enabled() is False
        # fail-open: a write attempt still returns instead of raising
        log_audit_event(audit_log.EVENT_TOOL_CALL_COMPLETE, tool_name="x")

    warnings = [r for r in caplog.records if "audit log disabled" in r.getMessage()]
    assert len(warnings) == 1, [r.getMessage() for r in caplog.records]
    assert "RuntimeError" in warnings[0].getMessage()
    assert audit_log.config_load_failed() is True
    assert not _log_path().exists()


def test_provider_safeguard_block_is_a_known_event(home):
    import agent.audit_log as audit_log

    assert audit_log.EVENT_PROVIDER_SAFEGUARD_BLOCK in audit_log.KNOWN_EVENTS
    assert EVENT_TOOL_CALL_COMPLETE in audit_log.KNOWN_EVENTS
    assert EVENT_TOOL_CALL_BLOCKED in audit_log.KNOWN_EVENTS
    _enable(home)
    log_audit_event(
        audit_log.EVENT_PROVIDER_SAFEGUARD_BLOCK,
        session_id="s1",
        turn_id="t2",
        status="refused",
        provider="deepseek",
    )
    entry = json.loads(_log_path().read_text(encoding="utf-8"))
    assert entry["event"] == "provider_safeguard_block"
    assert entry["status"] == "refused" and entry["turn_id"] == "t2"
