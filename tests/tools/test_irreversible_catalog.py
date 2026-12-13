"""#568 — the irreversible-effect catalog must cover the tools we actually call.

The catalog shipped with five names across three MCP families, two of which are
not installed on this host, while ``terminal`` / ``write_file`` / ``patch``
accounted for ~106,000 audit-trail entries over 112 days and were unregistered.
Its dispatch failure path was a bare ``except Exception: pass``, so a failed
write produced an unrecorded irreversible call with no trace at all.

These tests fail on ``b709c715061`` and pass after: they assert the coverage,
the risk/undo metadata, the failure counter + log line, and — through the real
``invoke_tool`` dispatch path — that a ledger write that fails is visible.
"""

from __future__ import annotations

import logging
from unittest.mock import MagicMock, patch

import pytest

from tools.tool_call_log import (
    NON_ATOMIC_TOOLS,
    ToolCallLog,
    is_non_atomic,
    replay_or_fork,
    record_failure,
)


# ── catalog coverage ────────────────────────────────────────────────────


class TestCatalogCoverage:
    def test_built_in_irreversible_tools_are_registered(self) -> None:
        for name in (
            "terminal",
            "write_file",
            "patch",
            "skill_manage",
            "cronjob",
            "cronjob_manage",
            "delegate_task",
        ):
            assert is_non_atomic(name) is True, f"{name} not in the catalog"

    def test_installed_mcp_family_still_registered(self) -> None:
        # agentmail is the one MCP family with real side effects on this host.
        assert is_non_atomic("mcp__agentmail__send_message") is True

    def test_read_only_tools_stay_atomic(self) -> None:
        # Registering terminal must not sweep in tools whose replay is harmless.
        for name in ("read_file", "search_files", "web_search", "web_extract"):
            assert is_non_atomic(name) is False, f"{name} wrongly registered"

    def test_risk_and_undo_are_declared(self) -> None:
        terminal = NON_ATOMIC_TOOLS["terminal"]
        assert terminal.risk == "high"
        assert terminal.undo is None  # a shell command has no undo

        patch_spec = NON_ATOMIC_TOOLS["patch"]
        assert patch_spec.risk == "medium"
        assert patch_spec.undo == "git"

        # The pre-existing MCP entries keep the conservative default.
        assert NON_ATOMIC_TOOLS["agentmail__send_message"].risk == "high"


# ── failure path: a ledger write that fails must not be silent ──────────


class TestFailureIsVisible:
    def test_record_failed_increments_and_logs(self, caplog) -> None:
        log = ToolCallLog()
        with caplog.at_level(logging.WARNING, logger="tools.tool_call_log"):
            log.record_failed(
                "terminal", {"command": "rm -rf /tmp/x"}, RuntimeError("disk full")
            )

        assert log.failure_count == 1
        assert log.failures()[0]["tool_name"] == "terminal"
        assert "disk full" in log.failures()[0]["error"]
        assert any("FAILED to record" in r.message for r in caplog.records)
        # A failure is a gap, not a record: it must never look like a logged call.
        assert log.all_entries() == []

    def test_record_failure_is_idempotent_safe_when_log_raises(self) -> None:
        broken = MagicMock()
        broken.record_failed.side_effect = RuntimeError("boom")
        with patch("tools.tool_call_log.get_default_log", return_value=broken):
            record_failure(
                "terminal", {"command": "true"}, RuntimeError("boom")
            )  # no raise

    def test_dispatch_records_ledger_gap_through_invoke_tool(self, caplog) -> None:
        """The real dispatch path must surface a failed write, not swallow it."""
        from agent.agent_runtime_helpers import invoke_tool

        agent = MagicMock()
        agent.session_id = "s1"
        agent._current_turn_id = "t1"
        agent._current_api_request_id = "r1"
        agent.valid_tool_names = ["terminal"]
        agent.enabled_toolsets = None
        agent.disabled_toolsets = None
        agent._memory_manager = None

        fake_log = ToolCallLog()
        with (
            patch.object(
                fake_log, "record", side_effect=RuntimeError("ledger unavailable")
            ),
            patch("tools.tool_call_log.get_default_log", return_value=fake_log),
            patch(
                "agent.agent_runtime_helpers._ra",
                return_value=MagicMock(
                    handle_function_call=lambda *a, **k: '{"success": true}'
                ),
            ),
            caplog.at_level(logging.WARNING, logger="tools.tool_call_log"),
        ):
            invoke_tool(
                agent,
                "terminal",
                {"command": "echo hi"},
                "task1",
                skip_tool_execution_middleware=True,
            )

        assert fake_log.failure_count == 1
        assert fake_log.failures()[0]["tool_name"] == "terminal"
        assert any("ledger unavailable" in r.getMessage() for r in caplog.records)


# ── regression guard: widening the catalog must not block real work ─────


class TestWideningDoesNotSuppressRepeats:
    def test_repeated_terminal_never_replays(self) -> None:
        """Recording a call without a result must not make a repeat a replay.

        ``terminal`` is called ~750x/day on this host. If registering it made a
        second identical command replay instead of executing, every retry of a
        failed command would silently return the first attempt's shape.
        """
        log = ToolCallLog()
        log.record("terminal", {"command": "git status --porcelain"})
        with patch("tools.tool_call_log.get_default_log", return_value=log):
            assert (
                replay_or_fork("terminal", {"command": "git status --porcelain"})
                is None
            )

    def test_repeated_write_file_never_replays(self) -> None:
        log = ToolCallLog()
        log.record("write_file", {"path": "/tmp/a", "content": "x"})
        with patch("tools.tool_call_log.get_default_log", return_value=log):
            assert (
                replay_or_fork("write_file", {"path": "/tmp/a", "content": "x"}) is None
            )


def test_clear_resets_failures() -> None:
    log = ToolCallLog()
    log.record_failed("terminal", {"command": "true"}, RuntimeError("x"))
    log.clear()
    assert log.failure_count == 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(pytest.main([__file__, "-v"]))
