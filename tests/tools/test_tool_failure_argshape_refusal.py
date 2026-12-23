"""Correctable argument-shape refusals are `invalid_arguments`, not an opaque persistent_error (#655).

The deferred bridge and the delegation guard phrase their refusals with "requires" and
"takes exactly one", which missed the invalid_arguments rules; and a payload that prints its
own recovery cue must not be stamped non-retryable.
"""

import pytest

from tools.tool_failure_classifier import (
    ToolFailureCategory,
    classify_tool_failure,
)
from tools.tool_search_validation import normalize_tool_call_entries

INVALID = ToolFailureCategory.invalid_arguments
DESIGNED = ToolFailureCategory.designed_refusal
PERSISTENT = ToolFailureCategory.persistent_error


@pytest.mark.parametrize("text", [
    "tool_call requires 'calls' (an array of {name, arguments})",
    "tool_call calls[1] requires a 'name'",
    (
        "tool_call takes exactly one entry for local tools; you sent 3. "
        'Retry with only: {"calls":[{"name":"read_file","arguments":{}}]}. '
        "Only connectors__ names may be batched together."
    ),
    (
        "Task 0 goal contains an unexpanded template marker ('<...>'). "
        "Substitute the real value before calling delegate_task"
    ),
    "Search failed: rg: regex parse error: look-around is not supported",
])
def test_argument_shape_refusal_is_invalid_arguments(text):
    result = classify_tool_failure("tool_call", text)
    assert result.category is INVALID
    assert result.should_retry is False


def test_unrelated_failure_stays_opaque():
    result = classify_tool_failure("tool_call", "something nobody predicted blew up")
    assert result.category is PERSISTENT
    assert "Non-retryable" in result.hint or "non-retryable" in result.hint


def test_payload_with_recovery_cue_is_designed_refusal():
    result = classify_tool_failure(
        "tool_call", "weird failure payload next_action: call it again with x"
    )
    assert result.category is DESIGNED
    assert result.should_retry is True


def test_empty_text_stays_unknown():
    assert classify_tool_failure("tool_call", "").category is ToolFailureCategory.unknown


def test_requires_calls_message_carries_a_corrective_example():
    entries, error = normalize_tool_call_entries({})
    assert entries == []
    assert "requires 'calls'" in error
    assert '{"calls":[{"name":' in error
