"""The loop-guard nudge census (#351).

The guard never emits a tool result: its interventions are appended as ``user``
messages. ``_expected_refusal_class`` reads structured tool envelopes only, so a
guard class that fired 3,394 times in one measured corpus was published as 69.

These tests pin the second pass that fixes it, and — importantly — pin that the
two censuses stay SEPARATE. ``test_old_census_stays_blind_to_the_nudge`` is the
control: it fails if someone later "simplifies" the fix by folding guard nudges
into ``refusals_by_class``, which would mix two denominators (tool calls vs.
assistant turns) and make both figures meaningless.
"""

import json

from scripts.introspection_extract import (
    _loop_guard_nudge_class,
    build_digest,
    scan_session,
)


def _session(tmp_path, name, lines):
    p = tmp_path / f"{name}.jsonl"
    p.write_text("\n".join(json.dumps(o) for o in lines) + "\n", encoding="utf-8")
    return p


def _asst(tool, cid):
    return {
        "role": "assistant",
        "tool_calls": [{"id": cid, "function": {"name": tool, "arguments": "{}"}}],
    }


def _tool(cid, content):
    return {"role": "tool", "tool_call_id": cid, "content": content}


def _user(content):
    return {"role": "user", "content": content}


def _err(message, **extra):
    return json.dumps({"error": message, **extra}, ensure_ascii=False)


#: Real nudge shapes, copied from agent/loop_guard.py and
#: agent/turn_iteration_prep.py, one per bucket.
MONO_TOOL = (
    "[loop-guard] You have called `terminal` (mutating) 4 times in a row without "
    "resolving the task. Pause and re-read the goal."
)
DEAD_END = (
    "[loop-guard] DEAD-END DETECTED (#1312): You have re-issued `terminal` with "
    "the same outcome three times."
)
REREAD = (
    "[loop-guard] You have called `read_file` 5 times with the SAME "
    "path/offset/limit — you already have that file content."
)
SAFETY = (
    "[loop-guard] Second refusal detected (safety). If an alternative path "
    "exists, take it."
)
CRON_STUCK = (
    "[loop-guard] Unattended cron session stuck on `terminal`. End your turn "
    "with a one-line status."
)


class TestLoopGuardNudgeClass:
    def test_marker_must_open_the_message(self):
        """A message that merely QUOTES a nudge is not the guard firing."""
        assert (
            _loop_guard_nudge_class("I saw this: [loop-guard] You have called x")
            is None
        )
        # quote-first, even wrapped in a code fence
        assert (
            _loop_guard_nudge_class("```\n[loop-guard] DEAD-END DETECTED\n```") is None
        )

    def test_leading_whitespace_is_tolerated(self):
        assert _loop_guard_nudge_class("  \n" + MONO_TOOL) == "repeated_call"

    def test_non_string_content_is_ignored(self):
        assert _loop_guard_nudge_class(None) is None
        assert _loop_guard_nudge_class({"error": "[loop-guard] x"}) is None

    def test_each_real_shape_gets_its_own_bucket(self):
        assert _loop_guard_nudge_class(MONO_TOOL) == "repeated_call"
        assert _loop_guard_nudge_class(DEAD_END) == "dead_end"
        assert _loop_guard_nudge_class(REREAD) == "repeated_read"
        assert _loop_guard_nudge_class(SAFETY) == "safety_refusal"
        assert _loop_guard_nudge_class(CRON_STUCK) == "cron_hard_stop"

    def test_reread_is_not_filed_as_a_plain_repetition(self):
        """Ordering regression: the re-read nudge also opens "You have called".

        The specific diagnosis must win, or the whole point of the per-class
        breakdown (knowing WHAT the guard stopped) is lost.
        """
        assert _loop_guard_nudge_class(REREAD) != "repeated_call"

    def test_unknown_shape_is_other_not_dropped(self):
        """A NEW guard message must appear as `other`, never vanish silently."""
        assert (
            _loop_guard_nudge_class("[loop-guard] Something nobody anticipated")
            == "other"
        )

    def test_live_shapes_from_the_session_store(self):
        """Shapes read from 4,344 recorded guard messages, not guessed.

        A table built from the guard's own source comments left these three in
        ``other`` (644 live messages). They are pinned here so the buckets keep
        naming what actually fires.
        """
        assert (
            _loop_guard_nudge_class(
                "[loop-guard] SEMANTIC TEST LOOP: You have run a test/lint command 3 "
                "times in this turn, with at least one failure."
            )
            == "semantic_test_loop"
        )
        assert (
            _loop_guard_nudge_class(
                "[loop-guard] The `delegate_task` tool (mutating) has failed 2 times "
                "in a row with the same approach. STOP repeating it."
            )
            == "repeated_failure"
        )
        assert (
            _loop_guard_nudge_class(
                "[loop-guard] Do not retry or bypass this safety refusal with another "
                "tool, shell write, or reworded content."
            )
            == "safety_refusal"
        )


class TestNudgeCensusThroughTheDigest:
    def test_user_role_nudges_are_counted(self, tmp_path):
        _session(
            tmp_path,
            "s_nudge",
            [_asst("terminal", "c1"), _user(MONO_TOOL), _user(DEAD_END)],
        )
        s = scan_session(tmp_path / "s_nudge.jsonl")
        assert s["refusals_by_class_user_role"] == {
            "repeated_call": 1,
            "dead_end": 1,
        }

    def test_old_census_stays_blind_to_the_nudge(self, tmp_path):
        """THE CONTROL for #351: the envelope census cannot see this, by design.

        If this ever starts reporting loop_guard, the two passes have been
        merged and the denominators no longer mean the same thing.
        """
        _session(
            tmp_path,
            "s_blind",
            [_asst("terminal", "c1"), _user(MONO_TOOL)],
        )
        s = scan_session(tmp_path / "s_blind.jsonl")
        assert s["refusals_by_class"] == {}
        assert s["tool_failures"] == {}

    def test_nudges_from_many_sessions_aggregate(self, tmp_path):
        _session(tmp_path, "s_a", [_asst("terminal", "c1"), _user(MONO_TOOL)])
        _session(tmp_path, "s_b", [_asst("terminal", "c2"), _user(MONO_TOOL)])
        _session(tmp_path, "s_c", [_asst("terminal", "c3"), _user(SAFETY)])
        d = build_digest(tmp_path)
        assert d["signals"]["refusals_by_class_user_role"] == {
            "repeated_call": 2,
            "safety_refusal": 1,
        }

    def test_a_gate_refusal_in_a_tool_result_is_unaffected(self, tmp_path):
        """The pre-existing census keeps working beside the new one."""
        _session(
            tmp_path,
            "s_gate",
            [
                _asst("terminal", "c1"),
                _tool(
                    "c1",
                    _err(
                        "QUESTION ASKED — the tool you just tried is WORK, not "
                        "investigation. The user asked a question; answer it before "
                        "doing work."
                    ),
                ),
                _user(MONO_TOOL),
            ],
        )
        d = build_digest(tmp_path)
        assert d["signals"]["refusals_by_class"] == {"question_gate": 1}
        assert d["signals"]["refusals_by_class_user_role"] == {"repeated_call": 1}

    def test_prose_that_mentions_the_guard_is_not_a_nudge(self, tmp_path):
        _session(
            tmp_path,
            "s_prose",
            [
                _asst("terminal", "c1"),
                _user(
                    "The loop guard said: [loop-guard] You have called `terminal` 4 times."
                ),
            ],
        )
        d = build_digest(tmp_path)
        assert d["signals"]["refusals_by_class_user_role"] == {}
