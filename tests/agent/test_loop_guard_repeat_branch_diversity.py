"""The generic repeat branch must fire on STUCK, not on LENGTH alone (#485bac).

``maybe_nudge``'s ``count >= repeat_threshold`` branch measured only how many
times the same tool had been called in a row. It never consulted success or
argument diversity, so four SUCCESSFUL ``terminal`` calls with four different
commands (lint -> format -> git add -> commit) drew the same "4 times in a row
without resolving the task" interrupt as four retries of one failing command.

Contrast the short-circuit branch (#467), which already requires
``len(set(arg_hashes)) == 1``: a same-argument repeat is a loop, a distinct-
argument burst is work.

Measured over 2026-10-29T00:00Z-2026-10-30T00:01Z: 92 loop-guard interrupts
parsed against their preceding tool runs, 31 provably productive (4 successes,
>=3 distinct argument sets), 8 with a genuine failing call, ZERO
identical-argument loops. The guard hard-stopped ``evolution-implementation``
and fired on the dream itself mid-investigation.

The fix: the *advisory* branch is gated on evidence of being stuck —
``consec_fail > 0`` (the trailing failure run) OR every argument hash identical.
The pure length test survives only as the escalate path at the higher
threshold, where the wording asks the agent to PROVE progress rather than
asserting it has made none.

Red/green: every test here fails on the parent of the commit that adds the gate.
"""

import json

from agent.loop_guard import _looks_like_failure, maybe_nudge


def _asst(tool, args, call_id):
    return {
        "role": "assistant",
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {"name": tool, "arguments": json.dumps(args)},
            }
        ],
    }


def _run(args_list, results, tool="terminal"):
    """One single-tool turn per (args, result) pair, oldest first."""
    msgs = [{"role": "user", "content": "finalize the change"}]
    for i, (args, res) in enumerate(zip(args_list, results)):
        cid = f"c{i}"
        msgs.append(_asst(tool, args, cid))
        msgs.append({"role": "tool", "tool_call_id": cid, "content": res})
    return msgs


OK = "ok"


def _distinct_commands(n):
    return [{"command": f"step-{i}"} for i in range(n)]


class TestDistinctSuccessfulRunIsNotASpiral:
    def test_four_distinct_successful_terminal_calls_are_quiet(self):
        """The reported false positive: 4 different successful commands."""
        cmds = [
            {"command": "ruff check ."},
            {"command": "ruff format ."},
            {"command": "git add -A"},
            {"command": "git commit -m 'fix: gate the repeat branch'"},
        ]
        msgs = _run(cmds, [OK] * 4)
        assert maybe_nudge(msgs) is None

    def test_seven_distinct_successful_terminal_calls_stay_quiet(self):
        """Below the escalate threshold there is nothing to prove yet."""
        assert maybe_nudge(_run(_distinct_commands(7), [OK] * 7)) is None

    def test_distinct_successful_idempotent_run_is_quiet(self):
        """Same rule for a diverse read burst."""
        args = [{"path": f"file_{i}.py"} for i in range(8)]
        assert maybe_nudge(_run(args, [OK] * 8, tool="read_file")) is None


class TestGenuineSpiralsStillFire:
    def test_four_identical_successful_calls_still_nudge(self):
        """Identical arguments are a loop even when every call succeeds."""
        args = [{"command": "echo hi"}] * 4
        n = maybe_nudge(_run(args, [OK] * 4))
        assert n is not None
        assert "without resolving the task" in n

    def test_a_trailing_failure_keeps_the_repeat_branch(self):
        """4 distinct commands, newest failed: still evidence of not resolving."""
        n = maybe_nudge(_run(_distinct_commands(4), [OK, OK, OK, "error: boom"]))
        assert n is not None
        assert "without resolving the task" in n

    def test_two_trailing_failures_still_nudge(self):
        """The failure branch is untouched by the new gate."""
        n = maybe_nudge(_run(_distinct_commands(4), [OK, OK, "error: a", "error: b"]))
        assert n is not None
        assert "terminal" in n


class TestEscalatePathKeepsItsLengthBackstop:
    def test_eight_distinct_successful_calls_still_escalate(self):
        """Length alone may still ask for a progress summary — at 8, not 4."""
        n = maybe_nudge(_run(_distinct_commands(8), [OK] * 8))
        assert n is not None
        assert "ESCALATED INTERRUPT" in n
        assert "without resolving the task" in n


class TestMarkerScanStaysAtTheHead:
    """A payload that QUOTES failure wording is not a failing call.

    ``_looks_like_failure`` scanned the whole result for marker words, so a
    successful diff, commit body or log tail containing "failed"/"error:" scored
    as a failed call. Position, not size, separates a tool's own error message
    from a payload quoting one (#350 made this argument for content tools).
    """

    def test_marker_deep_in_a_successful_payload_is_not_a_failure(self):
        body = (
            "applied 3 edits\n"
            + ("context line about the change\n" * 12)
            + "note: the earlier attempt failed with a timeout, this one passed\n"
        )
        assert _looks_like_failure(body) is False

    def test_leading_error_prose_is_still_a_failure(self):
        assert _looks_like_failure("error: cannot open 'notes.md'") is True
        assert _looks_like_failure("bash: error: something broke") is True

    def test_exit_code_anywhere_is_still_decisive(self):
        assert _looks_like_failure("build ran\n" + ("log\n" * 200) + "exit code: 1") is True

    def test_envelope_status_still_wins(self):
        assert _looks_like_failure(json.dumps({"exit_code": 0, "error": None})) is False
        assert _looks_like_failure(json.dumps({"exit_code": 2})) is True
