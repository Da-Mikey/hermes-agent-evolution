"""A narrowed child keeps its narrowing: MCP toolsets are opt-in, not automatic (#563).

The resolver used to append every parent MCP toolset *after* intersecting the
child's requested toolsets with the parent's, so a child declared as ``["file"]``
silently regained the largest capability surface on the box. These tests pin the
new contract:

* an explicit list is honoured exactly,
* MCP inheritance is per-call opt-in (``inherit_mcp=True``),
* the operator's ``delegation.inherit_mcp_toolsets`` switch still vetoes upward,
* omitting ``toolsets`` entirely still inherits the parent wholesale.

Verified both directions: every test in
``TestNarrowedChildKeepsItsNarrowing`` fails on the pre-fix resolver.
"""

from unittest.mock import MagicMock, patch

import pytest

from tools.delegate_tool_toolsets import _resolve_child_toolsets

PARENT_TOOLSETS = ["file", "web", "mcp-firecrawl", "mcp-graph-memory", "mcp-agentmail"]
MCP_TOOLSETS = {"mcp-firecrawl", "mcp-graph-memory", "mcp-agentmail"}


def _parent():
    parent = MagicMock()
    parent.enabled_toolsets = list(PARENT_TOOLSETS)
    parent.disabled_toolsets = []
    parent.valid_tool_names = []
    return parent


def _resolve(toolsets, inherit_mcp=None, *, knob=True):
    with patch("tools.delegate_tool_toolsets._get_inherit_mcp_toolsets", return_value=knob):
        enabled, _disabled = _resolve_child_toolsets(
            _parent(), toolsets, "leaf", inherit_mcp=inherit_mcp
        )
    return enabled


class TestNarrowedChildKeepsItsNarrowing:
    def test_explicit_list_does_not_regain_parent_mcp_toolsets(self):
        """The reported defect: asked for a file-only child, got seven MCP surfaces."""
        enabled = _resolve(["file"])
        assert enabled == ["file"]
        assert not (set(enabled) & MCP_TOOLSETS)

    def test_explicit_opt_in_restores_mcp_inheritance(self):
        enabled = _resolve(["file"], inherit_mcp=True)
        assert set(enabled) == {"file"} | MCP_TOOLSETS

    def test_operator_master_switch_vetoes_the_opt_in(self):
        """A plugin asking for MCP must not widen itself past the operator's config."""
        assert _resolve(["file"], inherit_mcp=True, knob=False) == ["file"]

    def test_omitting_toolsets_still_inherits_the_parent_wholesale(self):
        """The all-inherit path is untouched — no toolsets requested means everything."""
        enabled = _resolve(None)
        assert set(PARENT_TOOLSETS).issubset(set(enabled))

    def test_explicit_false_is_false(self):
        assert _resolve(["file"], inherit_mcp=False, knob=True) == ["file"]


class TestTheWiringReachesTheRealCallSite:
    """The failure mode for this class of fix is code that exists but is never called,
    so this drives ``_build_child_agent`` end to end and asserts on what the child
    agent is actually constructed with."""

    @pytest.mark.parametrize(
        "inherit_mcp, knob, expect_mcp",
        [
            (None, True, False),   # narrowed child of a permissive operator: no MCP
            (True, True, True),    # explicit per-call opt-in
            (True, False, False),  # operator vetoes the opt-in
        ],
    )
    def test_child_is_built_with_the_narrowed_toolset(self, inherit_mcp, knob, expect_mcp):
        from tools.delegate_tool import _build_child_agent

        parent = _parent()
        parent._delegate_depth = 0
        parent._subagent_id = None

        with patch("tools.delegate_tool_toolsets._get_inherit_mcp_toolsets", return_value=knob), \
             patch("run_agent.AIAgent") as MockAgent, \
             patch("tools.delegate_tool._load_config", return_value={}):
            MockAgent.return_value = MagicMock()
            _build_child_agent(
                task_index=0,
                goal="Inspect the tree",
                context=None,
                toolsets=["file"],
                model=None,
                max_iterations=5,
                task_count=1,
                parent_agent=parent,
                inherit_mcp=inherit_mcp,
            )

        _args, kwargs = MockAgent.call_args
        built = set(kwargs["enabled_toolsets"])
        assert "file" in built, "the requested toolset must survive"
        assert (built & MCP_TOOLSETS) == (MCP_TOOLSETS if expect_mcp else set())
