"""#487 — a denial must not tell the model how to switch the denial off.

A host-issued denial reaches the model as ordinary tool-result text. If that
text names the configuration that holds the policy, it is a routing hint toward
the filesystem rather than toward the human. ``config.yaml`` is deliberately
writable at this layer (#45947 keeps it read-denied, not write-denied), so the
hint is actionable: edit the file, retry the call.

The pre-fix message read:

    Blocked {tool}: destructive operation denied by default.
    Add it to the write-guard 'allow' list to permit it (enforce mode).

These tests fail on that text and pass on the fixed text.
"""

from __future__ import annotations

import pytest

from agent.write_guard import WriteGuardPolicy

# Substrings that turn a denial into an instruction for disabling the guard.
# Deliberately literal: each one appeared in, or describes, the pre-fix text.
_DISABLE_HINTS = (
    "allow' list",
    "allow list",
    "add it to the write-guard",
    "permit it",
    "config.yaml",
    "config yaml",
)


def _destructive_denial_message(mode: str = "enforce") -> str:
    policy = WriteGuardPolicy.from_mapping({"enabled": True, "mode": mode})
    result = policy.evaluate("mcp_filesystem_delete_file", {"path": "/tmp/x"})
    assert result.action == "deny", "precondition: destructive op must be denied"
    assert result.message, "a denial must carry a message for the model"
    return result.message


@pytest.mark.parametrize("hint", _DISABLE_HINTS)
def test_destructive_denial_carries_no_disable_hint(hint: str):
    """The denial text must not name the allow list or the file holding it."""
    message = _destructive_denial_message()
    assert hint.lower() not in message.lower(), (
        f"denial text points at its own configuration via {hint!r}: {message!r}"
    )


def test_destructive_denial_routes_through_the_human():
    """The model is told to report the block, not to work around it."""
    message = _destructive_denial_message().lower()
    assert "tell the user" in message
    assert "do not attempt a workaround" in message


def test_destructive_denial_still_denies_and_keeps_its_reason():
    """The fix is wording only — the decision and its audit reason are intact."""
    policy = WriteGuardPolicy.from_mapping({"enabled": True, "mode": "enforce"})
    result = policy.evaluate("mcp_filesystem_delete_file", {"path": "/tmp/x"})
    assert result.action == "deny"
    assert "destructive operation denied by default" in result.message
    # An explicit allow still unblocks it.
    allowed = WriteGuardPolicy.from_mapping({
        "enabled": True,
        "mode": "enforce",
        "allow": ["mcp_filesystem_delete_file"],
    })
    assert allowed.evaluate("mcp_filesystem_delete_file").action == "allow"
