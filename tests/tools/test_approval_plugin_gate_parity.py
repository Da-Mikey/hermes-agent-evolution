"""Parity between the plugin entry point and the terminal tool's guard.

``check_dangerous_command`` is the public entry point a plugin calls to gate a command it runs
somewhere else (the catalog's Tether plugin uses it before running a flagged command on a paired
device). It grew its own copy of the decision and kept two gaps the combined guard had closed:

* the ``sudo -S`` password-guessing floor was skipped (``_floor_block`` ran without
  ``sudo_guard=True``), so a plugin wave-through of ``echo pw | sudo -S ...``;
* an unattended deny context (cron / single-query / unattended platform) honoured a *session*
  grant, so approving a pattern in an interactive session widened cron's deny mode.

Upstream closed the same class of divergence in ``e715f01abb`` (their exhaustive verifier found
536 of 6,720 states disagreeing). The grid below is the local equivalent: for every state, both
entry points must reach the same verdict.
"""

import pytest

import tools.approval as approval_module
from gateway.session_context import clear_session_vars, reset_session_vars, set_session_vars
from tools import approval_context
from tools.approval import (
    check_all_command_guards,
    check_dangerous_command,
    detect_content_rule_keys,
    detect_dangerous_command,
)

SUDO_PIPE = "echo hunter2 | sudo -S apt-get update"
RM_TMP = "rm -rf /tmp/stuff"
SAFE = "ls -la"

COMMANDS = [("sudo_pipe", SUDO_PIPE), ("rm_tmp", RM_TMP), ("safe", SAFE)]

# name, cron_session, cron_mode, gateway
STATES = [
    ("cron_deny", "1", "deny", False),
    ("cron_approve", "1", "approve", False),
    ("headless", "", "deny", False),
    ("gateway", "", "deny", True),
]


@pytest.fixture(autouse=True)
def _clean_approval_state(monkeypatch):
    monkeypatch.delenv("HERMES_INTERACTIVE", raising=False)
    monkeypatch.delenv("HERMES_GATEWAY_SESSION", raising=False)
    monkeypatch.delenv("HERMES_EXEC_ASK", raising=False)
    monkeypatch.delenv("HERMES_YOLO_MODE", raising=False)
    monkeypatch.delenv("HERMES_CRON_SESSION", raising=False)
    monkeypatch.delenv("SUDO_PASSWORD", raising=False)
    monkeypatch.setattr(approval_module, "_YOLO_MODE_FROZEN", False)
    monkeypatch.setattr(approval_context, "_get_approval_mode", lambda: "manual")

    def _reset():
        approval_module._permanent_approved.clear()
        for key in ("default", "parity-session"):
            approval_module.clear_session(key)
        reset_session_vars()

    _reset()
    yield
    _reset()


def _pattern_keys(command: str) -> list[str]:
    keys = []
    is_dangerous, key, _desc = detect_dangerous_command(command)
    if is_dangerous and key:
        keys.append(key)
    keys.extend(detect_content_rule_keys(command))
    return keys


def _run_state(state: str, cron_session: str, cron_mode: str, gateway: bool,
               command: str, grant: bool) -> tuple[dict, dict]:
    """Both verdicts for one state, with a fresh approval cache each time."""
    if gateway:
        import os

        os.environ["HERMES_GATEWAY_SESSION"] = "1"
    tokens = set_session_vars(cron_session=cron_session)
    try:
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(approval_context, "_get_cron_approval_mode", lambda: cron_mode)
            if grant:
                session_key = approval_module.get_current_session_key()
                for key in _pattern_keys(command):
                    approval_module.approve_session(session_key, key)
            plugin = check_dangerous_command(command, "local")
            terminal = check_all_command_guards(command, "local")
    finally:
        clear_session_vars(tokens)
        if gateway:
            import os

            os.environ.pop("HERMES_GATEWAY_SESSION", None)
    return plugin, terminal


@pytest.mark.parametrize("state,cron_session,cron_mode,gateway", STATES)
@pytest.mark.parametrize("label,command", COMMANDS)
@pytest.mark.parametrize("grant", [False, True], ids=["no_grant", "session_grant"])
def test_plugin_gate_matches_terminal_guard(state, cron_session, cron_mode, gateway,
                                           label, command, grant):
    plugin, terminal = _run_state(state, cron_session, cron_mode, gateway, command, grant)
    assert plugin.get("approved") == terminal.get("approved"), (
        f"{state}/{label}/grant={grant}: plugin {plugin.get('approved')} vs "
        f"terminal {terminal.get('approved')} — plugin message {plugin.get('message')!r}")


@pytest.mark.parametrize("state,cron_session,cron_mode,gateway", STATES)
def test_sudo_stdin_floor_holds_on_the_plugin_path(state, cron_session, cron_mode, gateway):
    """The password-guessing floor is not opt-in per entry point: no config can widen it."""
    plugin, terminal = _run_state(state, cron_session, cron_mode, gateway, SUDO_PIPE, grant=False)
    assert terminal["approved"] is False
    assert plugin["approved"] is False
    assert "sudo" in (plugin.get("message") or "").lower()


def test_session_grant_never_widens_cron_deny_mode():
    """A session grant made in an interactive session must not unlock cron's deny mode."""
    plugin, terminal = _run_state("cron_deny", "1", "deny", False, RM_TMP, grant=True)
    assert terminal["approved"] is False
    assert plugin["approved"] is False
    assert "cron_mode" in (plugin.get("message") or "")


def test_permanent_allowlist_still_applies_to_the_plugin_path():
    """Parity must not mean 'always stricter': a permanent allowlist entry still lets the
    plugin through, exactly as it lets the terminal tool through."""
    approval_module.load_permanent({detect_dangerous_command(RM_TMP)[1]})
    tokens = set_session_vars(cron_session="1")
    try:
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(approval_context, "_get_cron_approval_mode", lambda: "deny")
            plugin = check_dangerous_command(RM_TMP, "local")
            terminal = check_all_command_guards(RM_TMP, "local")
    finally:
        clear_session_vars(tokens)
    assert plugin["approved"] is True
    assert terminal["approved"] is True


@pytest.mark.parametrize("command,expected", [(RM_TMP, True), ("rm -rf /", False)],
                         ids=["dangerous", "hardline"])
def test_mode_off_parity(command, expected):
    """``approvals.mode: off`` is a documented bypass for recoverable prompts on BOTH entry
    points, and the hardline floor outranks it on both. Resolving the unattended branch before
    the mode-off check silently re-enabled prompts for the plugin path (caught by
    tests/hermes_cli/test_approvals_test.py, now held here too)."""
    tokens = set_session_vars(cron_session="")
    try:
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(approval_context, "_get_approval_mode", lambda: "off")
            mp.setattr(approval_context, "_get_cron_approval_mode", lambda: "deny")
            plugin = check_dangerous_command(command, "local")
            terminal = check_all_command_guards(command, "local")
    finally:
        clear_session_vars(tokens)
    assert plugin["approved"] is expected, plugin.get("message")
    assert terminal["approved"] is expected, terminal.get("message")
