"""Blocked tool calls leave a record in the structured audit trail (#680).

The pre-dispatch guard, the circuit breaker and the argument contract all
return before the post-execution audit block in ``handle_function_call``, so a
refusal used to leave no trail record at all: an episode that failed because
something refused it read exactly like one that simply errored.
"""

import json

import pytest

from model_tools import handle_function_call


@pytest.fixture(autouse=True)
def _isolated_home(tmp_path, monkeypatch):
    """Point HERMES_HOME at a scratch dir so nothing lands in the real trail."""
    home = tmp_path / "hermes_home"
    (home / "logs").mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_TOOL_ARG_CONTRACT", "0")
    from agent.tool_dedup import reset_tool_dedup

    reset_tool_dedup(None)
    yield home
    reset_tool_dedup(None)


def _trail(home):
    """Read the audit-trail payloads this test wrote (oldest first)."""
    path = home / "logs" / "audit-trail.jsonl"
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(json.loads(line)["payload"]) for line in lines if line.strip()]


def _no_dispatch(*_a, **_kw):
    raise AssertionError("dispatch should not run for a refused call")


def test_arg_contract_refusal_records_one_blocked_event(monkeypatch, _isolated_home):
    monkeypatch.setenv("HERMES_TOOL_ARG_CONTRACT", "1")
    monkeypatch.setattr(
        "model_tools.registry.get_schema",
        lambda name: {
            "parameters": {
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            }
        },
    )
    monkeypatch.setattr("model_tools.registry.dispatch", _no_dispatch)

    result = json.loads(
        handle_function_call("read_file", {}, task_id="t1", session_id="s-blocked")
    )
    assert "error" in result

    blocked = [e for e in _trail(_isolated_home) if e.get("status") == "blocked"]
    assert len(blocked) == 1
    assert blocked[0]["event_type"] == "action"
    assert blocked[0]["tool_name"] == "read_file"
    assert blocked[0]["session_id"] == "s-blocked"
    assert blocked[0]["metadata"]["error_type"] == "arg_contract_violation"


def test_circuit_breaker_refusal_records_blocked_event(monkeypatch, _isolated_home):
    class _TrippedBreaker:
        _consecutive_failures = 5

        def should_trip(self):
            return True

        def seconds_until_retry(self):
            return 30.0

    monkeypatch.setattr(
        "agent.tool_error_recovery.get_breaker", lambda name: _TrippedBreaker()
    )
    monkeypatch.setattr("model_tools.registry.dispatch", _no_dispatch)

    handle_function_call("read_file", {"path": "a.txt"}, task_id="t2")

    blocked = [e for e in _trail(_isolated_home) if e.get("status") == "blocked"]
    assert len(blocked) == 1
    assert blocked[0]["tool_name"] == "read_file"
    assert blocked[0]["metadata"]["error_type"] == "circuit_breaker"


def test_pre_dispatch_guard_refusal_records_blocked_event(monkeypatch, _isolated_home):
    monkeypatch.setattr(
        "hermes_cli.plugins._dispatch_pre_tool_call_hooks",
        lambda *a, **kw: ("blocked by policy", None),
    )
    monkeypatch.setattr("model_tools.registry.dispatch", _no_dispatch)

    handle_function_call("read_file", {"path": "a.txt"}, task_id="t3")

    blocked = [e for e in _trail(_isolated_home) if e.get("status") == "blocked"]
    assert len(blocked) == 1
    assert blocked[0]["tool_name"] == "read_file"
    assert blocked[0]["metadata"]["error_type"] == "plugin_block"


def test_successful_call_still_records_exactly_one_success(monkeypatch, _isolated_home):
    monkeypatch.setattr(
        "model_tools.registry.dispatch", lambda *a, **kw: json.dumps({"ok": True})
    )

    handle_function_call("read_file", {"path": "a.txt"}, task_id="t4")

    events = _trail(_isolated_home)
    assert [e["status"] for e in events] == ["success"]


def test_audit_write_failure_never_blocks_the_refusal(monkeypatch, _isolated_home):
    """Fail-open: an audit write error must not change the refusal itself."""
    import agent.audit_trail as audit_trail

    def _boom(*_a, **_kw):
        raise RuntimeError("disk full")

    monkeypatch.setattr(audit_trail, "record_event", _boom)
    monkeypatch.setattr(
        "hermes_cli.plugins._dispatch_pre_tool_call_hooks",
        lambda *a, **kw: ("blocked by policy", None),
    )
    monkeypatch.setattr("model_tools.registry.dispatch", _no_dispatch)

    result = json.loads(
        handle_function_call("read_file", {"path": "a.txt"}, task_id="t5")
    )
    assert "blocked by policy" in result["error"]
    assert _trail(_isolated_home) == []


def test_reconstruct_run_counts_blocked_ops(monkeypatch, _isolated_home):
    """blocked_ops is reported beside denied_ops; success_rate is unchanged."""
    from agent.audit_trail import reconstruct_run, record_event

    record_event(
        event_type="action",
        session_id="s-sum",
        tool_name="read_file",
        inputs={"path": "a.txt"},
        status="success",
    )
    record_event(
        event_type="action",
        session_id="s-sum",
        tool_name="read_file",
        inputs={"path": "b.txt"},
        status="blocked",
        metadata={"error_type": "plugin_block"},
    )

    summary = reconstruct_run("s-sum")["summary"]
    assert summary["blocked_ops"] == 1
    assert summary["successful_ops"] == 1
    assert summary["success_rate"] == 1.0
