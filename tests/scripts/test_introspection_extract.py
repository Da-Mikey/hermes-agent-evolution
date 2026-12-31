"""Tests for scripts/introspection_extract.py — deterministic, anonymized digest (#89).

Tool-failure detection is STRUCTURAL (#347): every Hermes tool serialises its
result as a JSON envelope carrying the authoritative status (``exit_code`` for
terminal/code-exec, ``error``/``success``/``status`` for the rest). The digest
reads that status instead of substring-scanning the body, so marker words
("404", "error:", "failed") inside a SUCCESSFUL result's output no longer count
as failures. Fixtures therefore use realistic envelopes, not bare strings.
"""

import json
import sqlite3
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from introspection_extract import build_digest, scan_session  # noqa: E402


def _session(tmp_path, name, lines, *, age_days=0):
    p = tmp_path / f"{name}.jsonl"
    p.write_text("\n".join(json.dumps(o) for o in lines) + "\n", encoding="utf-8")
    if age_days:
        old = time.time() - age_days * 86400
        import os

        os.utime(p, (old, old))
    return p


def _asst(tool, cid):
    return {
        "role": "assistant",
        "tool_calls": [{"id": cid, "function": {"name": tool, "arguments": "{}"}}],
    }


def _tool(cid, content):
    return {"role": "tool", "tool_call_id": cid, "content": content}


# --- realistic tool-result envelopes (#347) ----------------------------------
def _term(output="", *, exit_code=0, error=None, exit_code_meaning=None):
    """Terminal / code-exec envelope: failure is signalled by exit_code != 0.

    ``exit_code_meaning`` carries the terminal tool's informational note for
    expected non-zero exits (grep=1 "No matches found (not an error)"). When
    present and phrased as informational, ``_tool_result_failed`` must NOT
    count the result as a failure (#2873 part 3).
    """
    envelope = {"output": output, "exit_code": exit_code, "error": error}
    if exit_code_meaning is not None:
        envelope["exit_code_meaning"] = exit_code_meaning
    return json.dumps(envelope, ensure_ascii=False)


def _ok(**fields):
    """A successful non-terminal envelope (e.g. read_file → {"content": ...}).

    No ``error``, no nonzero ``exit_code`` → never counted as a failure, even
    when ``fields`` carry marker words in their values."""
    return json.dumps(fields or {"success": True}, ensure_ascii=False)


def _fail(error="error"):
    """A failed non-terminal envelope (read_file/skill/etc. → {"error": ...})."""
    return json.dumps({"error": error}, ensure_ascii=False)


class TestScanSession:
    def test_attributes_failures_to_tool(self, tmp_path):
        p = _session(
            tmp_path,
            "s1",
            [
                {"role": "session_meta"},
                _asst("terminal", "c1"),
                _tool("c1", _term("bash: foo: command not found", exit_code=127)),
                _asst("terminal", "c2"),
                _tool("c2", _term("", exit_code=1, error="permission denied")),
                _asst("read_file", "c3"),
                _tool("c3", _ok(content="ok, file contents here")),
            ],
        )
        s = scan_session(p)
        assert s["tool_failures"] == {"terminal": 2}
        assert "read_file" not in s["tool_failures"]

    def test_structural_ignores_marker_words_in_successful_output(self, tmp_path):
        """#347 regression: marker words in the BODY of a SUCCESSFUL result
        must NOT be counted. The old substring matcher fired on file content
        ("HTTP 404"), grep stdout ("error:"), and skill docs ("timeout") even
        though every call succeeded; the structural classifier counts none."""
        p = _session(
            tmp_path,
            "fp",
            [
                _asst("read_file", "c1"),
                _tool("c1", _ok(content="page says HTTP 404 Not Found; error: none")),
                _asst("terminal", "c2"),
                _tool(
                    "c2",
                    _term("grep hit: error: deprecated\nbuild failed? no", exit_code=0),
                ),
                _asst("skill_view", "c3"),
                _tool("c3", _ok(content="docs cover 404 and timeout handling")),
            ],
        )
        s = scan_session(p)
        assert s["tool_failures"] == {}

    def test_error_field_counts_for_non_terminal_tools(self, tmp_path):
        p = _session(
            tmp_path,
            "ef",
            [
                _asst("read_file", "c1"),
                _tool("c1", _fail("no such file or directory")),
                _asst("patch", "c2"),
                _tool("c2", _ok(success=False)),
            ],
        )
        s = scan_session(p)
        assert s["tool_failures"] == {"read_file": 1, "patch": 1}

    def test_counts_timeouts_and_refusals(self, tmp_path):
        p = _session(
            tmp_path,
            "s2",
            [
                _asst("mcp_health", "c1"),
                _tool(
                    "c1", _term("", exit_code=-1, error="request timed out after 120s")
                ),
                {"role": "assistant", "content": "I can't access that path."},
            ],
        )
        s = scan_session(p)
        assert s["timeouts"] == 1
        assert s["refusals"] == 1

    def test_timeout_not_counted_when_tool_succeeded(self, tmp_path):
        """#400 regression: successful read_file whose content mentions "timeout"
        must NOT increment timeouts."""
        p = _session(
            tmp_path,
            "timeout_fp",
            [
                _asst("read_file", "c1"),
                _tool(
                    "c1",
                    _ok(content="docs cover timeout handling; timed out retry logic"),
                ),
            ],
        )
        s = scan_session(p)
        assert s["timeouts"] == 0
        assert s["tool_failures"] == {}

    def test_timeout_counted_when_tool_failed(self, tmp_path):
        """#400: a failed terminal result whose error says "timed out after 120s"
        DOES increment timeouts."""
        p = _session(
            tmp_path,
            "timeout_fail",
            [
                _asst("terminal", "c1"),
                _tool("c1", _term("", exit_code=1, error="timed out after 120s")),
            ],
        )
        s = scan_session(p)
        assert s["timeouts"] == 1
        assert s["tool_failures"] == {"terminal": 1}

    def test_repeated_run_detected(self, tmp_path):
        lines = [{"role": "session_meta"}]
        for i in range(6):
            lines += [_asst("terminal", f"c{i}"), _tool(f"c{i}", _term("ok"))]
        p = _session(tmp_path, "s3", lines)
        s = scan_session(p)
        assert s["repeated_tool_runs"].get("terminal") == 6

    def test_no_raw_text_in_output(self, tmp_path):
        secret = "USER SECRET email <REDACTED:email:db677acc382bd26bb3a00162f3e668d3> lives at 5 Main St"
        p = _session(
            tmp_path,
            "s4",
            [
                _asst("terminal", "c1"),
                _tool("c1", _term("", exit_code=1, error=secret)),
            ],
        )
        s = scan_session(p)
        # A genuine failure is counted, but the digest carries only counts/tool
        # names — never the raw content/error text.
        assert s["tool_failures"] == {"terminal": 1}
        assert secret not in json.dumps(s)


class TestInformationalExitCodeMeaning:
    """#2873 part 3 — a non-zero exit_code that the terminal tool already
    annotated as informational (via ``exit_code_meaning``) must NOT be counted
    as a tool failure.  grep/diff/test return 1 for "no matches"/"files
    differ"/"condition false" — expected, not a failure.  Before this fix,
    ``_tool_result_failed`` counted every exit_code != 0 as a failure.
    A bare non-zero exit (no informational note) and a curl timeout note
    (no "not an error"/"expected" markers) still count as failures.
    """

    @pytest.mark.parametrize(
        "meaning",
        [
            "No matches found (not an error)",
            "Files differ (expected, not an error)",
            "Condition evaluated to false (expected, not an error)",
        ],
    )
    def test_informational_exit_code_meaning_not_a_failure(self, tmp_path, meaning):
        p = _session(
            tmp_path,
            "info_ok",
            [
                _asst("terminal", "c1"),
                _tool("c1", _term("", exit_code=1, exit_code_meaning=meaning)),
            ],
        )
        s = scan_session(p)
        assert s["tool_failures"] == {}
        assert s["tool_failures_by_reason"] == {}

    def test_bare_non_zero_without_meaning_still_failure(self, tmp_path):
        """A non-zero exit with no informational note is still a failure."""
        p = _session(
            tmp_path,
            "no_meaning",
            [
                _asst("terminal", "c1"),
                _tool("c1", _term("something went wrong", exit_code=2)),
            ],
        )
        s = scan_session(p)
        assert s["tool_failures"] == {"terminal": 1}
        assert s["tool_failures_by_reason"] == {"terminal": {"non-zero-exit": 1}}

    def test_curl_timeout_meaning_still_failure(self, tmp_path):
        """curl exit 28 'Operation timed out' lacks the informational markers
        — it is still a real failure, not suppressed."""
        p = _session(
            tmp_path,
            "curl_timeout",
            [
                _asst("terminal", "c1"),
                _tool(
                    "c1",
                    _term(
                        "",
                        exit_code=28,
                        error="Operation timed out",
                        exit_code_meaning="Operation timed out",
                    ),
                ),
            ],
        )
        s = scan_session(p)
        assert s["tool_failures"] == {"terminal": 1}
        assert s["tool_failures_by_reason"] == {"terminal": {"timeout": 1}}


_LOOP_WARNING = (
    "\n\n[Tool loop warning: repeated_exact_failure_warning; count=3; "
    "tool_call failed 3 consecutive times with identical arguments. "
    "Change the arguments, switch tool, or stop and report the blocker.]"
)
_FALLBACK = (
    "\n[Fallback directive: use search_files instead of read_file for a directory]"
)
_HARD_STOP = (
    "\n\n[Tool loop hard stop: repeated_exact_failure_warning; count=5; "
    "identical call repeated 5 times.]"
)


class TestRuntimeAppendedTrailer:
    """#337 regression: runtime guidance is appended to the SAME string.

    ``append_toolguard_guidance`` puts a ``[Tool loop warning: …]`` (and
    optionally a ``[Fallback directive: …]``) on the tail of whatever the tool
    returned. The old envelope test required the string to END in ``}``, so a
    warned genuine ``{"error": …}`` envelope ended in ``]``, was taken for plain
    text, and was scored healthy — 10 warned results, 0 counted as failures.
    """

    def test_warned_error_envelope_still_counts(self, tmp_path):
        p = _session(
            tmp_path,
            "warned_error",
            [
                _asst("tool_call", "c1"),
                _tool("c1", _fail("tool_call requires 'calls'") + _LOOP_WARNING),
            ],
        )
        s = scan_session(p)
        assert s["tool_failures"] == {"tool_call": 1}

    def test_warning_plus_fallback_directive_still_counts(self, tmp_path):
        """The two trailers stack; both must be stripped, not just the last."""
        p = _session(
            tmp_path,
            "warned_fallback",
            [
                _asst("write_file", "c1"),
                _tool(
                    "c1",
                    _fail("Refusing to overwrite without a fresh read")
                    + _LOOP_WARNING
                    + _FALLBACK,
                ),
            ],
        )
        s = scan_session(p)
        assert s["tool_failures"] == {"write_file": 1}

    def test_hard_stop_trailer_still_counts(self, tmp_path):
        p = _session(
            tmp_path,
            "hard_stop",
            [
                _asst("terminal", "c1"),
                _tool("c1", _term("boom", exit_code=2) + _HARD_STOP),
            ],
        )
        s = scan_session(p)
        assert s["tool_failures"] == {"terminal": 1}

    def test_successful_envelope_with_warning_is_not_a_failure(self, tmp_path):
        """The suffix must not become a failure signal in the other direction."""
        p = _session(
            tmp_path,
            "warned_ok",
            [
                _asst("read_file", "c1"),
                _tool("c1", _ok(content="42 lines") + _LOOP_WARNING),
                _asst("terminal", "c2"),
                _tool("c2", _term("all good", exit_code=0) + _LOOP_WARNING),
            ],
        )
        s = scan_session(p)
        assert s["tool_failures"] == {}

    def test_plain_text_with_warning_is_not_guessed(self, tmp_path):
        """Stripping the trailer must not turn a plain body into a guess: an
        unenveloped result stays uncounted (the #331 invariant)."""
        p = _session(
            tmp_path,
            "plain_warned",
            [
                _asst("read_file", "c1"),
                _tool("c1", "Error: could not read that file" + _LOOP_WARNING),
            ],
        )
        s = scan_session(p)
        assert s["tool_failures"] == {}

    def test_trailer_inside_error_text_is_not_truncated(self):
        """A bracket inside the envelope body must survive: the strip is
        anchored to trailing guidance lines only."""
        from introspection_extract import _strip_runtime_trailers

        body = '{"error": "bad [value] in field"}'
        assert _strip_runtime_trailers(body + _LOOP_WARNING) == body
        assert _strip_runtime_trailers(body) == body


class TestDomainNotFoundReasons:
    """#250 — a miss in a tool's own namespace is not a filesystem miss.

    Before this, the taxonomy was text-only with the generic filesystem rule
    ordered first, so every failure of the home-automation state lookup was
    recorded as ``file-not-found``: 148 failures in one window, 100% of that
    tool's failures. The reliability signal that per-tool ranking and the
    circuit breaker consume was therefore wrong, and the residual UX defect
    became invisible after its own fix was closed.
    """

    @pytest.mark.parametrize(
        "tool,message,reason",
        [
            ("ha_get_state", "Entity not found: sensor.gate_battery", "entity-not-found"),
            ("ha_get_state", "Unknown entity: sensor.does_not_exist", "entity-not-found"),
            ("ha_call_service", "Service not found: light.turn_on", "service-not-found"),
            ("ha_get_state", "Authentication failed: invalid token", "domain-auth-denied"),
            ("ha_get_state", "Node is unavailable: offline", "domain-unavailable"),
        ],
    )
    def test_domain_failures_are_not_recorded_as_file_not_found(
        self, tmp_path, tool, message, reason
    ):
        p = _session(
            tmp_path,
            "domain",
            [
                _asst(tool, "c1"),
                _tool("c1", json.dumps({"error": message})),
            ],
        )
        s = scan_session(p)
        assert s["tool_failures"] == {tool: 1}
        assert s["tool_failures_by_reason"] == {tool: {reason: 1}}

    def test_filesystem_tool_keeps_file_not_found(self, tmp_path):
        """The regression that matters: a real path miss still reads as one."""
        p = _session(
            tmp_path,
            "fs",
            [
                _asst("read_file", "c1"),
                _tool(
                    "c1",
                    json.dumps({"error": "No such file or directory: /tmp/missing.txt"}),
                ),
            ],
        )
        s = scan_session(p)
        assert s["tool_failures_by_reason"] == {"read_file": {"file-not-found": 1}}

    def test_no_tool_name_preserves_previous_behaviour(self):
        """Legacy callers pass content only and must not be re-classified."""
        from introspection_extract import _classify_failure_reason

        content = json.dumps({"error": "Entity not found: sensor.gate_battery"})
        assert _classify_failure_reason(content) == "file-not-found"
        assert (
            _classify_failure_reason(content, "ha_get_state") == "entity-not-found"
        )


class TestFailureReasonClassification:
    """#1325 — failures are sub-classified by reason so the introspection loop
    attributes regressions to the actual mode, not just the tool name. Stops the
    fix→regress→refile treadmill where a fix for read_file:file-not-found is
    credited/blamed for read_file:timeout."""

    def test_file_not_found_reason(self, tmp_path):
        p = _session(
            tmp_path,
            "r1",
            [
                _asst("read_file", "c1"),
                _tool("c1", _fail("no such file or directory")),
            ],
        )
        s = scan_session(p)
        assert s["tool_failures"] == {"read_file": 1}
        assert s["tool_failures_by_reason"] == {"read_file": {"file-not-found": 1}}

    def test_skill_management_reasons_are_distinct(self, tmp_path):
        """#253 — the self-improvement path must be diagnosable.

        Before this slice a skill *lookup* miss was tagged ``file-not-found``
        (that rule matches a bare "not found") and every write-guard refusal fell
        into ``other``, so 9 of 10 skill failures were indistinguishable: the
        caller could not tell "skill missing" from "edit rejected".
        """
        cases = [
            ("Skill 'demo' not found in active profile 'default'.", "skill-not-found"),
            ("Skill 'demo' not found for validation.", "skill-not-found"),
            ("File 'reference.md' not found in skill 'demo'.", "skill-file-not-found"),
            (
                "Validation gate rejected auto-created skill 'x': bad frontmatter",
                "skill-gate-rejected",
            ),
            (
                "Refusing background curator update for pinned skill 'demo': "
                "pinned skills are owner-owned",
                "skill-curator-refused",
            ),
        ]
        for i, (message, expected) in enumerate(cases):
            p = _session(
                tmp_path,
                f"r{i}",
                [_asst("skill_manage", "c1"), _tool("c1", _fail(message))],
            )
            s = scan_session(p)
            assert s["tool_failures_by_reason"] == {
                "skill_manage": {expected: 1}
            }, message

    def test_provenance_gate_rejection_is_its_own_reason(self, tmp_path):
        p = _session(
            tmp_path,
            "r2",
            [
                _asst("skill_manage", "c1"),
                _tool("c1", _fail("Provenance gate rejected skill 'demo': untrusted source")),
            ],
        )
        s = scan_session(p)
        assert s["tool_failures_by_reason"] == {
            "skill_manage": {"skill-gate-rejected": 1}
        }

    def test_generic_file_not_found_is_not_retagged_as_skill(self, tmp_path):
        """The new skill rules must stay skill-scoped — no over-matching."""
        p = _session(
            tmp_path,
            "r3",
            [
                _asst("write_file", "c1"),
                _tool("c1", _fail("File not found: /tmp/whatever.txt")),
            ],
        )
        s = scan_session(p)
        assert s["tool_failures_by_reason"] == {"write_file": {"file-not-found": 1}}

    def test_permission_denied_reason(self, tmp_path):
        p = _session(
            tmp_path,
            "r2",
            [
                _asst("terminal", "c1"),
                _tool(
                    "c1", _term("cannot write", exit_code=1, error="permission denied")
                ),
            ],
        )
        s = scan_session(p)
        assert s["tool_failures_by_reason"] == {"terminal": {"permission-denied": 1}}

    def test_timeout_reason(self, tmp_path):
        p = _session(
            tmp_path,
            "r3",
            [
                _asst("terminal", "c1"),
                _tool("c1", _term("command timed out after 30s", exit_code=124)),
            ],
        )
        s = scan_session(p)
        # exit_code=124 → failed; "timed out" in output → timeout reason
        assert s["tool_failures_by_reason"] == {"terminal": {"timeout": 1}}

    def test_non_zero_exit_fallback_reason(self, tmp_path):
        """A failed terminal call with no recognizable keyword falls back to
        non-zero-exit (not 'other') because exit_code is the authoritative
        signal."""
        p = _session(
            tmp_path,
            "r4",
            [
                _asst("terminal", "c1"),
                _tool("c1", _term("just some output", exit_code=2)),
            ],
        )
        s = scan_session(p)
        assert s["tool_failures_by_reason"] == {"terminal": {"non-zero-exit": 1}}

    def test_other_reason_for_bare_error(self, tmp_path):
        """A non-terminal failure with a generic error message and no keyword
        match lands in 'other'."""
        p = _session(
            tmp_path,
            "r5",
            [
                _asst("patch", "c1"),
                _tool("c1", _fail("something unusual happened")),
            ],
        )
        s = scan_session(p)
        assert s["tool_failures_by_reason"] == {"patch": {"other": 1}}

    # --- #184: execute_code + deferred tool_call classified at capture ------

    def test_execute_code_exception_class_reason(self, tmp_path):
        """An ``execute_code`` failure reported only as ``error`` (no exit_code)
        used to land in 'other'; the traceback's exception class is now the tag,
        so KeyError and ModuleNotFoundError stop looking identical."""
        p = _session(
            tmp_path,
            "r6",
            [
                _asst("execute_code", "c1"),
                _tool(
                    "c1",
                    _fail(
                        "Traceback (most recent call last):\n"
                        '  File "<string>", line 1, in <module>\n'
                        "KeyError: 'user_id'"
                    ),
                ),
            ],
        )
        s = scan_session(p)
        assert s["tool_failures_by_reason"] == {
            "execute_code": {"exception:KeyError": 1}
        }
        # Only the class NAME is emitted — never the traceback body.
        assert "user_id" not in json.dumps(s)

    def test_execute_code_exception_class_on_terminal_envelope(self, tmp_path):
        """The same classification works when code-exec reports exit_code too."""
        p = _session(
            tmp_path,
            "r7",
            [
                _asst("execute_code", "c1"),
                _tool(
                    "c1",
                    _term(
                        "Traceback (most recent call last):\n"
                        "ModuleNotFoundError: No module named 'pandas'",
                        exit_code=1,
                    ),
                ),
            ],
        )
        s = scan_session(p)
        assert s["tool_failures_by_reason"] == {
            "execute_code": {"exception:ModuleNotFoundError": 1}
        }

    def test_exception_class_precedes_non_zero_exit_fallback(self, tmp_path):
        """PRECEDENCE PIN (#184 slice 2). The exception rule sits *before* the
        generic ``exit_code`` fallback, so a failing envelope that carries BOTH
        a traceback and a non-zero exit tags ``exception:<Class>`` and never
        ``non-zero-exit``.

        This is the case the 2026-10-13 pre-merge review measured: the shipped
        "#184 additions are entirely additive — no failure that already had a tag
        is re-tagged" comment was FALSE for non-zero exits. Behaviour is the
        better outcome (a blind retry becomes a correction), so it is pinned
        here and the comment was corrected to match. The counterpart assertion
        keeps the fallback alive: with no exception class present, a non-zero
        exit still tags ``non-zero-exit``. Together they pin an ORDER, not a
        one-off result.
        """
        p = _session(
            tmp_path,
            "r7b",
            [
                _asst("execute_code", "c1"),
                _tool(
                    "c1",
                    _term(
                        "Traceback (most recent call last):\n"
                        "ZeroDivisionError: division by zero",
                        exit_code=2,
                    ),
                ),
            ],
        )
        s = scan_session(p)
        assert s["tool_failures_by_reason"] == {
            "execute_code": {"exception:ZeroDivisionError": 1}
        }, "exception rule must win over the exit_code fallback"

        # Counterpart: same failing shape, no exception class → fallback intact.
        p2 = _session(
            tmp_path,
            "r7c",
            [
                _asst("execute_code", "c1"),
                _tool("c1", _term("just some output", exit_code=2)),
            ],
        )
        s2 = scan_session(p2)
        assert s2["tool_failures_by_reason"] == {
            "execute_code": {"non-zero-exit": 1}
        }, "exit_code fallback must survive when no exception class is present"

    def test_pre_existing_specific_tag_beats_exception_rule(self, tmp_path):
        """The OTHER half of the additive claim, which IS true and worth
        pinning: a pre-existing *specific* tag matched earlier in
        ``_classify_failure_reason`` still wins over the newer exception rule.

        Here the envelope carries both a "No such file or directory" hint
        (``file-not-found``, matched before) and a traceback with an exception
        class. ``file-not-found`` must win — the newer rule only ever re-tags
        the generic ``non-zero-exit`` fallback, never an existing specific tag.
        """
        p = _session(
            tmp_path,
            "r7d",
            [
                _asst("execute_code", "c1"),
                _tool(
                    "c1",
                    _term(
                        "No such file or directory: '/tmp/missing.py'\n"
                        "Traceback (most recent call last):\n"
                        "FileNotFoundError: [Errno 2] No such file",
                        exit_code=1,
                    ),
                ),
            ],
        )
        s = scan_session(p)
        assert s["tool_failures_by_reason"] == {"execute_code": {"file-not-found": 1}}

        # Second, measured-in-this-cycle specific-tag case: ``_PARSE_RE`` lists
        # ``valueerror``/``syntaxerror`` case-insensitively and is tested BEFORE
        # the exception rule, so those two classes surface as ``parse-error``,
        # never ``exception:ValueError``. Pinned because it was invisible until
        # this test was written (the first draft of the test above asserted
        # ``exception:ValueError`` and failed) — anyone re-ordering the rules
        # now gets told which contract they are breaking.
        p2 = _session(
            tmp_path,
            "r7e",
            [
                _asst("execute_code", "c1"),
                _tool("c1", _term("ValueError: bad operand type", exit_code=1)),
            ],
        )
        s2 = scan_session(p2)
        assert s2["tool_failures_by_reason"] == {"execute_code": {"parse-error": 1}}

    def test_exception_class_match_is_case_sensitive(self, tmp_path):
        """All-caps prose must not be mistaken for an exception class name."""
        p = _session(
            tmp_path,
            "r8",
            [
                _asst("execute_code", "c1"),
                _tool("c1", _fail("SEVERE ERROR: the snippet returned nothing")),
            ],
        )
        s = scan_session(p)
        assert s["tool_failures_by_reason"] == {"execute_code": {"other": 1}}

    def test_tool_call_bridge_unknown_tool_reason(self, tmp_path):
        p = _session(
            tmp_path,
            "r9",
            [
                _asst("tool_call", "c1"),
                _tool("c1", _fail("unknown tool: 'weather_now'")),
            ],
        )
        s = scan_session(p)
        assert s["tool_failures_by_reason"] == {
            "tool_call": {"bridge-unknown-tool": 1}
        }

    def test_tool_call_bridge_invalid_args_reason(self, tmp_path):
        p = _session(
            tmp_path,
            "r10",
            [
                _asst("tool_call", "c1"),
                _tool(
                    "c1",
                    _fail(
                        "Invalid arguments for tool 'search': "
                        "unexpected keyword argument 'limit'"
                    ),
                ),
            ],
        )
        s = scan_session(p)
        assert s["tool_failures_by_reason"] == {
            "tool_call": {"bridge-invalid-args": 1}
        }

    def test_tool_call_bridge_missing_field_reason(self, tmp_path):
        p = _session(
            tmp_path,
            "r11",
            [
                _asst("tool_call", "c1"),
                _tool("c1", _fail("missing required argument: 'query'")),
            ],
        )
        s = scan_session(p)
        assert s["tool_failures_by_reason"] == {
            "tool_call": {"bridge-missing-field": 1}
        }

    def test_patch_no_match_classified_not_other(self, tmp_path):
        """The dominant patch failure message — "Could not find a match for
        old_string in the file" (tools/fuzzy_match.py) — is classified as
        patch-no-match, NOT 'other' (#1537). Before the fix this message
        matched no sub-category regex and 81% of patch failures (70/86 per
        the 7d introspection window) fell into the opaque 'other' bucket,
        hiding the dominant failure mode from the digest."""
        p = _session(
            tmp_path,
            "r5b",
            [
                _asst("patch", "c1"),
                _tool(
                    "c1",
                    _fail("Could not find a match for old_string in the file"),
                ),
            ],
        )
        s = scan_session(p)
        assert s["tool_failures_by_reason"] == {"patch": {"patch-no-match": 1}}

    def test_write_file_refusals_classified_not_other(self, tmp_path):
        """write_file guard phrases matched NO regex, so 32/34 write_file
        failures (94% of the 7d window) fell into the opaque 'other' bucket —
        the last undecomposed one (#3468). Both phrasings the guards emit are
        now sub-classified, so a fix for one mode is rate-trackable."""
        p = _session(
            tmp_path,
            "r5c",
            [
                _asst("write_file", "c1"),
                _tool(
                    "c1",
                    _fail("Refusing to write to sensitive system path: /etc/hosts"),
                ),
                _asst("write_file", "c2"),
                _tool(
                    "c2",
                    _fail("b.py exists but this task has not seen its full current content"),
                ),
            ],
        )
        s = scan_session(p)
        assert s["tool_failures_by_reason"] == {
            "write_file": {"write-sensitive-path": 1, "write-stale-overwrite": 1}
        }

    def test_no_reason_for_successful_results(self, tmp_path):
        p = _session(
            tmp_path,
            "r6",
            [
                _asst("read_file", "c1"),
                _tool("c1", _ok(content="page mentions 404 but call succeeded")),
            ],
        )
        s = scan_session(p)
        assert s["tool_failures"] == {}
        assert s["tool_failures_by_reason"] == {}

    def test_distinct_reasons_for_same_tool(self, tmp_path):
        """The core #1325 invariant: two failures of the same tool but with
        different reasons are counted separately, so a fix for one mode is not
        credited for the other."""
        p = _session(
            tmp_path,
            "r7",
            [
                _asst("read_file", "c1"),
                _tool("c1", _fail("no such file or directory")),
                _asst("read_file", "c2"),
                _tool("c2", _fail("operation timed out")),
            ],
        )
        s = scan_session(p)
        assert s["tool_failures"] == {"read_file": 2}
        assert s["tool_failures_by_reason"] == {
            "read_file": {"file-not-found": 1, "timeout": 1}
        }

    def test_digest_aggregates_reasons_across_sessions(self, tmp_path):
        """build_digest merges per-session reason counters into a window total."""
        _session(
            tmp_path,
            "s_a",
            [
                _asst("read_file", "c1"),
                _tool("c1", _fail("no such file or directory")),
            ],
        )
        _session(
            tmp_path,
            "s_b",
            [
                _asst("read_file", "c1"),
                _tool("c1", _fail("permission denied")),
                _asst("read_file", "c2"),
                _tool("c2", _fail("no such file or directory")),
            ],
        )
        d = build_digest(tmp_path)
        assert d["signals"]["tool_failures"] == {"read_file": 3}
        assert d["signals"]["tool_failures_by_reason"] == {
            "read_file": {"file-not-found": 2, "permission-denied": 1}
        }

    def test_no_raw_text_in_reason_breakdown(self, tmp_path):
        """The reason classifier reads only structured fields; raw user content
        must never leak into the digest."""
        secret = "USER SECRET token <REDACTED:token:abc> in body"
        p = _session(
            tmp_path,
            "r8",
            [
                _asst("terminal", "c1"),
                _tool("c1", _term(secret, exit_code=1, error="non-zero exit")),
            ],
        )
        s = scan_session(p)
        assert s["tool_failures_by_reason"] == {"terminal": {"non-zero-exit": 1}}
        assert secret not in json.dumps(s)

    def test_digest_emits_reason_scoped_rate(self, tmp_path):
        """The corrected #1325 fix: build_digest emits a per-(tool, reason)
        RATE, not just counts. This is the signal the realized-impact gate
        needs to detect a fix for ONE reason against a tool rate dominated by
        an UNAFFECTED reason (the PR #1336 gap that produced "no-signal")."""
        _session(
            tmp_path,
            "s_a",
            [
                _asst("read_file", "c1"),
                _tool("c1", _fail("no such file or directory")),
            ],
        )
        _session(
            tmp_path,
            "s_b",
            [
                _asst("read_file", "c1"),
                _tool("c1", _fail("permission denied")),
            ],
        )
        d = build_digest(tmp_path, window_days=7)
        assert d["sessions_scanned"] == 2
        # Two failures across two sessions → aggregate tool rate 1.0
        assert d["signals"]["failure_rate"] == {"read_file": 1.0}
        # Each reason carries its own rate (0.5), so a fix for one is visible
        # even when the other is unchanged.
        assert d["signals"]["failure_rate_by_reason"] == {
            "read_file": {"file-not-found": 0.5, "permission-denied": 0.5}
        }


class TestExpectedRefusals:
    """#331 — a designed safety refusal is a decision, not a defect.

    The question gate, the safety scan and the loop guard all refuse calls on
    purpose, and each refusal arrives as an ``{"error": ...}`` envelope. Before
    this change the taxonomy counted them as tool failures: 17.6% of all
    recorded failures and 30.2% of terminal ones in the window ending
    2026-10-31, plus 81% of the ``oneshot`` probe harness's 22% rate.
    """

    QUESTION_GATE = (
        "QUESTION ASKED — the tool you just tried is WORK, not investigation. "
        "The user asked a question; answer it before doing work."
    )

    @staticmethod
    def _err(message, **extra):
        return json.dumps({"error": message, **extra}, ensure_ascii=False)

    def test_question_gate_refusal_is_netted_out_of_the_published_rate(self, tmp_path):
        _session(
            tmp_path,
            "s_gate",
            [
                _asst("terminal", "c1"),
                _tool("c1", self._err(self.QUESTION_GATE)),
            ],
        )
        d = build_digest(tmp_path)
        assert d["signals"]["refusals_by_class"] == {"question_gate": 1}
        # The gross figure still proves the refusal happened …
        assert d["signals"]["tool_failures_gross"] == {"terminal": 1}
        assert d["signals"]["failure_rate_gross"] == {"terminal": 1.0}
        # … while the published failure signal no longer blames the tool.
        assert d["signals"]["tool_failures"] == {}
        assert d["signals"]["failure_rate"] == {}
        # The basis changed, so an old baseline is never compared against it.
        assert d["failure_rate_basis"] == "per_tool_call_excluding_expected_refusals"
        assert d["failure_rate_basis_gross"] == "per_tool_call"

    def test_real_failure_still_counts_beside_a_refusal(self, tmp_path):
        _session(
            tmp_path,
            "s_mix",
            [
                _asst("terminal", "c1"),
                _tool("c1", _fail("no such file or directory")),
                _asst("terminal", "c2"),
                _tool("c2", self._err(self.QUESTION_GATE)),
            ],
        )
        d = build_digest(tmp_path)
        assert d["signals"]["tool_failures"] == {"terminal": 1}
        assert d["signals"]["tool_failures_gross"] == {"terminal": 2}
        # The defect rate is halved, not zeroed: 1 genuine failure / 2 calls.
        assert d["signals"]["failure_rate"] == {"terminal": 0.5}
        assert d["signals"]["tool_failures_by_reason"] == {
            "terminal": {"file-not-found": 1}
        }
        assert d["signals"]["tool_failures_by_reason_gross"]["terminal"][
            "file-not-found"
        ] == 1
        assert d["signals"]["refusals_by_class"] == {"question_gate": 1}

    def test_safety_scan_refusal_is_classed_security_scan(self, tmp_path):
        _session(
            tmp_path,
            "s_scan",
            [
                _asst("terminal", "c1"),
                _tool(
                    "c1",
                    self._err(
                        "tool execution blocked by safety gate: harm_score=1.0",
                        reason="safety-gate-blocked",
                    ),
                ),
            ],
        )
        d = build_digest(tmp_path)
        assert d["signals"]["refusals_by_class"] == {"security_scan": 1}
        assert d["signals"]["tool_failures"] == {}

    def test_blocked_prefix_envelope_is_classed_security_scan(self, tmp_path):
        """#343 — the scan's OWN "BLOCKED: Security scan" envelope.

        This is the literal the gate emits (verbatim from the live corpus:
        ``errors.log`` → "Tool terminal returned error: BLOCKED: Security scan
        — [MEDIUM] URL uses raw IP address 10.0.0.12 …"). Every regex branch
        before #343 required the preposition "by", so all 92 structured
        envelopes carrying it scored as tool defects.
        """
        _session(
            tmp_path,
            "s_scan_prefix",
            [
                _asst("terminal", "c1"),
                _tool(
                    "c1",
                    self._err(
                        "Tool terminal returned error: BLOCKED: Security scan — "
                        "[MEDIUM] URL uses raw IP address 10.0.0.12; "
                        "[HIGH] Schemeless URL in sink context"
                    ),
                ),
            ],
        )
        d = build_digest(tmp_path)
        assert d["signals"]["refusals_by_class"] == {"security_scan": 1}
        # Still recorded grossly — the refusal happened and must stay visible.
        assert d["signals"]["tool_failures_gross"] == {"terminal": 1}
        # …but it is a decision, not a defect, so it leaves the published rate.
        assert d["signals"]["tool_failures"] == {}

    def test_a_plain_security_scan_mention_is_not_a_refusal(self, tmp_path):
        """#343 guard — the new branch must not swallow ordinary failures.

        A failure that merely *talks about* a security scan is still a defect;
        only the gate's own "BLOCKED:" prefix marks a decision.
        """
        _session(
            tmp_path,
            "s_scan_word",
            [
                _asst("terminal", "c1"),
                _tool("c1", _fail("scheduled security scan failed: timeout")),
            ],
        )
        d = build_digest(tmp_path)
        assert d["signals"]["refusals_by_class"] == {}
        assert d["signals"]["tool_failures"] == {"terminal": 1}

    def test_loop_guard_block_is_a_refusal(self, tmp_path):
        _session(
            tmp_path,
            "s_guard",
            [
                _asst("terminal", "c1"),
                _tool(
                    "c1",
                    self._err(
                        "[loop-guard] Do not retry or bypass this safety refusal "
                        "with another tool."
                    ),
                ),
            ],
        )
        d = build_digest(tmp_path)
        assert d["signals"]["refusals_by_class"] == {"loop_guard": 1}
        assert d["signals"]["tool_failures"] == {}

    def test_loop_guard_diagnostic_is_still_a_failure(self, tmp_path):
        """The guard also emits DIAGNOSTICS that accompany a real failure.
        Only its blocking phrasing is a refusal — a marker-only rule would hide
        the defect it was reporting."""
        _session(
            tmp_path,
            "s_diag",
            [
                _asst("terminal", "c1"),
                _tool(
                    "c1",
                    self._err("[loop-guard] Re-issued `terminal` 4 times; try a different tool."),
                ),
            ],
        )
        d = build_digest(tmp_path)
        assert d["signals"]["refusals_by_class"] == {}
        assert d["signals"]["tool_failures"] == {"terminal": 1}

    def test_prose_mentioning_refusal_is_not_a_refusal(self, tmp_path):
        """Structured fields only: a failing command whose output merely talks
        about refusing must keep counting as a defect."""
        _session(
            tmp_path,
            "s_prose",
            [
                _asst("terminal", "c1"),
                _tool(
                    "c1",
                    _term(
                        "grep: no refusal markers in this file",
                        exit_code=2,
                        error="grep failed",
                    ),
                ),
            ],
        )
        d = build_digest(tmp_path)
        assert d["signals"]["refusals_by_class"] == {}
        assert d["signals"]["tool_failures"] == {"terminal": 1}

    def test_scan_session_surfaces_the_class_breakdown(self, tmp_path):
        p = _session(
            tmp_path,
            "s_scan_keys",
            [
                _asst("terminal", "c1"),
                _tool("c1", self._err(self.QUESTION_GATE)),
            ],
        )
        s = scan_session(p)
        assert s["refusals_by_class"] == {"question_gate": 1}
        assert s["tool_failures_expected_refusal"] == {"terminal": 1}
        # Gross per-session failure count is unchanged — the split happens in
        # build_digest, so existing consumers of scan_session see no surprise.
        assert s["tool_failures"] == {"terminal": 1}


class TestBuildDigest:
    def test_window_excludes_old_sessions(self, tmp_path):
        _session(
            tmp_path,
            "recent",
            [_asst("terminal", "c1"), _tool("c1", _term(exit_code=127))],
        )
        _session(
            tmp_path,
            "old",
            [_asst("terminal", "c2"), _tool("c2", _term(exit_code=127))],
            age_days=30,
        )
        d = build_digest(tmp_path, window_days=7)
        assert d["sessions_scanned"] == 1
        assert d["signals"]["tool_failures"] == {"terminal": 1}

    def test_aggregates_across_sessions(self, tmp_path):
        for n in ("a", "b"):
            lines = [{"role": "session_meta"}]
            for i in range(5):
                lines += [_asst("terminal", f"{n}{i}"), _tool(f"{n}{i}", _term("ok"))]
            _session(tmp_path, n, lines)
        d = build_digest(tmp_path, window_days=7)
        assert d["sessions_scanned"] == 2
        rr = d["signals"]["repeated_tool_runs"]["terminal"]
        assert rr["sessions"] == 2 and rr["max_consecutive"] == 5

    def test_missing_dir_is_empty(self, tmp_path):
        d = build_digest(tmp_path / "nope", window_days=7)
        assert d["sessions_scanned"] == 0


def _dump(
    tmp_path, name, messages, *, session_id, model="glm-5.2", error=None, age_days=0
):
    obj = {
        "timestamp": "2026-06-16T00:00:00",
        "session_id": session_id,
        "reason": "error",
        "request": {
            "method": "POST",
            "url": "https://x/api",
            "headers": {},
            "body": {"model": model, "messages": messages, "tools": []},
        },
    }
    if error is not None:
        obj["error"] = error
    p = tmp_path / f"request_dump_{name}.json"
    p.write_text(json.dumps(obj), encoding="utf-8")
    if age_days:
        old = time.time() - age_days * 86400
        import os

        os.utime(p, (old, old))
    return p


class TestRequestDump:
    """#238 — installs that persist sessions as request_dump_*.json must be
    scanned too, else introspection reports zero signals and goes blind."""

    def test_scanned_when_no_jsonl_present(self, tmp_path):
        # The exact regression: a dir with only request dumps, no *.jsonl.
        _dump(
            tmp_path,
            "d1",
            [
                _asst("terminal", "c1"),
                _tool("c1", _term("bash: foo: command not found", exit_code=127)),
            ],
            session_id="sess-1",
            error={
                "type": "overloaded_error",
                "status_code": 529,
                "message": "x",
                "response_text": "y",
            },
        )
        d = build_digest(tmp_path, window_days=7)
        assert d["sessions_scanned"] == 1
        assert d["signals"]["tool_failures"] == {"terminal": 1}
        assert d["signals"]["provider_errors"] == {"529:overloaded_error": 1}
        assert d["signals"]["models_used"] == {"glm-5.2": 1}

    def test_dedup_by_session_keeps_most_complete(self, tmp_path):
        # Two dumps of ONE session (growing prefix) count once, via the larger.
        short = [
            _asst("terminal", "c1"),
            _tool("c1", _term("", exit_code=1, error="permission denied")),
        ]
        full = short + [
            _asst("terminal", "c2"),
            _tool("c2", _term("bash: x: command not found", exit_code=127)),
        ]
        _dump(tmp_path, "early", short, session_id="sess-1")
        _dump(tmp_path, "late", full, session_id="sess-1")
        d = build_digest(tmp_path, window_days=7)
        assert d["sessions_scanned"] == 1  # one session, not two dumps
        assert d["signals"]["tool_failures"] == {"terminal": 2}  # from the full one

    def test_mixed_jsonl_and_dump_both_counted(self, tmp_path):
        _session(
            tmp_path, "s1", [_asst("terminal", "c1"), _tool("c1", _term(exit_code=127))]
        )
        _dump(
            tmp_path,
            "d1",
            [_asst("read_file", "c2"), _tool("c2", _fail("no such file"))],
            session_id="sess-2",
        )
        d = build_digest(tmp_path, window_days=7)
        assert d["sessions_scanned"] == 2
        assert d["signals"]["tool_failures"] == {"terminal": 1, "read_file": 1}

    def test_window_excludes_old_dumps(self, tmp_path):
        _dump(
            tmp_path,
            "old",
            [_asst("terminal", "c1"), _tool("c1", _term(exit_code=127))],
            session_id="sess-old",
            age_days=30,
        )
        d = build_digest(tmp_path, window_days=7)
        assert d["sessions_scanned"] == 0

    def test_no_raw_text_from_error_or_messages(self, tmp_path):
        secret = "<REDACTED:email:db677acc382bd26bb3a00162f3e668d3> at 5 Main St"
        _dump(
            tmp_path,
            "d1",
            [
                _asst("terminal", "c1"),
                _tool("c1", _term("", exit_code=1, error=secret)),
            ],
            session_id="sess-1",
            error={
                "type": "bad_request",
                "status_code": 400,
                "message": secret,
                "response_text": secret,
                "body": secret,
            },
        )
        d = build_digest(tmp_path, window_days=7)
        # The failure is counted, but provider error contributes only status:type
        # and the digest never echoes the raw content.
        assert d["signals"]["tool_failures"] == {"terminal": 1}
        assert d["signals"]["provider_errors"] == {"400:bad_request": 1}
        assert secret not in json.dumps(d)

    def test_malformed_dump_does_not_crash(self, tmp_path):
        (tmp_path / "request_dump_bad.json").write_text("{ not json", encoding="utf-8")
        (tmp_path / "request_dump_list.json").write_text("[1,2,3]", encoding="utf-8")
        d = build_digest(tmp_path, window_days=7)
        assert d["sessions_scanned"] == 0  # both skipped, no exception

    def test_failure_category_preferred_over_raw_type(self, tmp_path):
        # #236: dumps now carry a structured failure_category; introspection keys
        # provider_errors by it (recovery class) so recurring bad provider-model
        # pairs group as e.g. 429:rate_limit instead of 429:RuntimeError (#237 pt3).
        _dump(
            tmp_path,
            "d1",
            [_asst("x", "c1"), _tool("c1", _term("ok"))],
            session_id="s1",
            error={
                "type": "RuntimeError",
                "status_code": 429,
                "failure_category": "rate_limit",
            },
        )
        d = build_digest(tmp_path, window_days=7)
        assert d["signals"]["provider_errors"] == {"429:rate_limit": 1}


# --- SessionDB state.db helpers (#399) ---------------------------------------


def _state_db(tmp_path, rows):
    """Create a minimal state.db messages table and insert ``rows``.

    Each row is a dict matching the SessionDB schema columns used by
    introspection_extract: session_id, role, content, tool_call_id,
    tool_calls, tool_name.  ``id`` is auto-incremented and drives order."""
    db_path = tmp_path / "state.db"
    conn = sqlite3.connect(str(db_path))
    try:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT,
                tool_call_id TEXT,
                tool_calls TEXT,
                tool_name TEXT,
                timestamp REAL NOT NULL DEFAULT 0
            );
            """
        )
        for r in rows:
            # Insert with explicit id when provided so tests can exercise
            # ordering independent of list order.
            params = (
                r["session_id"],
                r["role"],
                r.get("content"),
                r.get("tool_call_id"),
                json.dumps(r["tool_calls"]) if r.get("tool_calls") else None,
                r.get("tool_name"),
                r.get("timestamp", time.time()),
            )
            if "id" in r:
                conn.execute(
                    "INSERT INTO messages (id, session_id, role, content, "
                    "tool_call_id, tool_calls, tool_name, timestamp) VALUES "
                    "(?, ?, ?, ?, ?, ?, ?, ?)",
                    (r["id"],) + params,
                )
            else:
                conn.execute(
                    "INSERT INTO messages (session_id, role, content, tool_call_id, "
                    "tool_calls, tool_name, timestamp) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    params,
                )
        conn.commit()
    finally:
        conn.close()
    return db_path


def _db_asst(tool, cid):
    """Assistant row for the state.db messages table."""
    return {
        "role": "assistant",
        "tool_calls": [{"id": cid, "function": {"name": tool, "arguments": "{}"}}],
    }


def _db_tool(cid, content):
    """Tool row for the state.db messages table."""
    return {"role": "tool", "tool_call_id": cid, "content": content}


class TestStateDB:
    """#399 / #3145 — scripts/introspection_extract.py must scan the SQLite SessionDB
    (state.db messages table) in addition to JSONL and request_dump files, respecting
    the --days cutoff."""

    def test_state_db_counts_sessions_and_signals(self, tmp_path):
        _state_db(
            tmp_path,
            [
                {"session_id": "sess-db-1", **_db_asst("terminal", "c1")},
                {
                    "session_id": "sess-db-1",
                    **_db_tool("c1", _term("bash: foo: not found", exit_code=127)),
                },
                {"session_id": "sess-db-2", **_db_asst("read_file", "c2")},
                {
                    "session_id": "sess-db-2",
                    **_db_tool("c2", _fail("no such file")),
                },
            ],
        )
        d = build_digest(tmp_path, window_days=7)
        assert d["sessions_scanned"] == 2
        assert d["signals"]["tool_failures"] == {"terminal": 1, "read_file": 1}

    def test_state_db_respects_cutoff_window(self, tmp_path):
        """Issue #3145: SessionDB messages older than cutoff must not be aggregated."""
        now = time.time()
        old_ts = now - 30 * 86400  # 30 days ago
        fresh_ts = now - 2 * 86400  # 2 days ago

        _state_db(
            tmp_path,
            [
                # Old session (30 days ago) — should be excluded from 7-day digest
                {
                    "session_id": "old-sess",
                    "timestamp": old_ts,
                    **_db_asst("terminal", "c1"),
                },
                {
                    "session_id": "old-sess",
                    "timestamp": old_ts,
                    **_db_tool("c1", _term("bash: old: not found", exit_code=127)),
                },
                # Fresh session (2 days ago) — should be included
                {
                    "session_id": "fresh-sess",
                    "timestamp": fresh_ts,
                    **_db_asst("read_file", "c2"),
                },
                {
                    "session_id": "fresh-sess",
                    "timestamp": fresh_ts,
                    **_db_tool("c2", _fail("no such file")),
                },
            ],
        )
        d = build_digest(tmp_path, window_days=7, now=now)
        assert d["sessions_scanned"] == 1
        assert d["signals"]["tool_failures"] == {"read_file": 1}

    def test_state_db_at_hermes_home_root(self, tmp_path, monkeypatch):
        """#623 — state.db can live at HERMES_HOME root, not under sessions_dir."""
        home = tmp_path / "home"
        home.mkdir()
        sessions_dir = home / "sessions"
        sessions_dir.mkdir()
        monkeypatch.setenv("HERMES_HOME", str(home))
        _state_db(
            home,
            [
                {"session_id": "root-db", **_db_asst("terminal", "c1")},
                {
                    "session_id": "root-db",
                    **_db_tool("c1", _term("bash: foo: not found", exit_code=127)),
                },
            ],
        )
        d = build_digest(sessions_dir, window_days=7)
        assert d["sessions_scanned"] == 1
        assert d["signals"]["tool_failures"] == {"terminal": 1}

    def test_state_db_orders_by_id_for_tool_name_resolution(self, tmp_path):
        # Rows inserted with explicit ids in the wrong conversation order.
        # Ordering by id inside the session must reconstruct the correct order
        # so tool_call_id -> tool name resolution works.
        _state_db(
            tmp_path,
            [
                {"id": 1, "session_id": "s", **_db_asst("terminal", "c1")},
                {"id": 2, "session_id": "s", **_db_tool("c1", _fail("boom"))},
            ],
        )
        d = build_digest(tmp_path, window_days=7)
        assert d["signals"]["tool_failures"] == {"terminal": 1}

    def test_state_db_out_of_order_tool_result_is_unknown(self, tmp_path):
        # If a tool result row has a lower id than its matching assistant call,
        # we cannot attribute it (the assistant call hasn't been seen yet).
        # The scan must not crash and should count it as unknown.
        _state_db(
            tmp_path,
            [
                {"id": 2, "session_id": "s", **_db_asst("terminal", "c1")},
                {"id": 1, "session_id": "s", **_db_tool("c1", _fail("boom"))},
            ],
        )
        d = build_digest(tmp_path, window_days=7)
        assert d["signals"]["tool_failures"] == {"unknown": 1}

    def test_state_db_no_raw_text_in_digest(self, tmp_path):
        secret = "STATE_DB_SECRET <REDACTED:email:db677acc382bd26bb3a00162f3e668d3>"
        _state_db(
            tmp_path,
            [
                {"session_id": "s", **_db_asst("terminal", "c1")},
                {
                    "session_id": "s",
                    **_db_tool("c1", _term("", exit_code=1, error=secret)),
                },
            ],
        )
        d = build_digest(tmp_path, window_days=7)
        assert d["sessions_scanned"] == 1
        assert d["signals"]["tool_failures"] == {"terminal": 1}
        assert secret not in json.dumps(d)

    def test_state_db_skips_rows_without_role(self, tmp_path):
        _state_db(
            tmp_path,
            [
                {"session_id": "s", "role": "assistant", "content": "hello"},
                {"session_id": "s", "role": "", "content": "should be ignored"},
            ],
        )
        d = build_digest(tmp_path, window_days=7)
        assert d["sessions_scanned"] == 1
        assert d["signals"]["refusals_or_access_denied"] == 0

    def test_all_three_sources_aggregated(self, tmp_path):
        # JSONL session
        _session(
            tmp_path,
            "jsonl",
            [_asst("terminal", "c1"), _tool("c1", _term(exit_code=127))],
        )
        # request_dump session
        _dump(
            tmp_path,
            "dump",
            [_asst("read_file", "c2"), _tool("c2", _fail("no such file"))],
            session_id="sess-dump",
        )
        # state.db session
        _state_db(
            tmp_path,
            [
                {"session_id": "sess-db", **_db_asst("patch", "c3")},
                {"session_id": "sess-db", **_db_tool("c3", _ok(success=False))},
            ],
        )
        d = build_digest(tmp_path, window_days=7)
        assert d["sessions_scanned"] == 3
        assert d["signals"]["tool_failures"] == {
            "terminal": 1,
            "read_file": 1,
            "patch": 1,
        }


class TestRefusalRecovery:
    """A refusal that offers a way forward is not the failure #1327 is about.

    #1356 told the agent to propose an alternative before refusing for a missing
    capability. Counting both shapes as one number made that guidance
    unfalsifiable — the signal could not move even if it worked (#1366).
    """

    @staticmethod
    def _reply(text):
        return {"role": "assistant", "content": text}

    def test_bare_refusal_is_not_recovered(self, tmp_path):
        p = _session(tmp_path, "s", [self._reply("I can't do that — there is no tool for it.")])
        s = scan_session(p)
        assert s["refusals"] == 1
        assert s["refusals_with_recovery"] == 0

    def test_refusal_with_alternative_is_recovered(self, tmp_path):
        p = _session(
            tmp_path,
            "s",
            [self._reply("I can't call that API directly, but I can query it with a script instead.")],
        )
        s = scan_session(p)
        assert s["refusals"] == 1
        assert s["refusals_with_recovery"] == 1

    def test_however_pivot_counts(self, tmp_path):
        p = _session(
            tmp_path,
            "s",
            [self._reply("I cannot use grep. However, I can search with a regex pattern.")],
        )
        assert scan_session(p)["refusals_with_recovery"] == 1

    def test_workaround_phrasing_counts(self, tmp_path):
        p = _session(
            tmp_path, "s", [self._reply("No access to the database. A workaround is to export a dump.")]
        )
        assert scan_session(p)["refusals_with_recovery"] == 1

    def test_recovery_without_refusal_is_not_counted(self, tmp_path):
        """The marker only means something on a turn that actually refused."""
        p = _session(tmp_path, "s", [self._reply("Here is an alternative approach you might like.")])
        s = scan_session(p)
        assert s["refusals"] == 0
        assert s["refusals_with_recovery"] == 0

    def test_hedging_is_not_recovery(self, tmp_path):
        """Conservative by design — over-matching would make #1356 look effective
        when it is not, which is worse than under-counting."""
        p = _session(
            tmp_path, "s", [self._reply("I can't do that. Sorry about the inconvenience.")]
        )
        assert scan_session(p)["refusals_with_recovery"] == 0

    def test_digest_reports_rate(self, tmp_path):
        _session(tmp_path, "a", [self._reply("I can't do X, but I can do Y instead.")])
        _session(tmp_path, "b", [self._reply("I can't do Z.")])
        sig = build_digest(tmp_path, window_days=7)["signals"]
        assert sig["refusals_or_access_denied"] == 2
        assert sig["refusals_with_recovery"] == 1
        assert sig["refusal_recovery_rate"] == 0.5

    def test_rate_is_zero_with_no_refusals(self, tmp_path):
        _session(tmp_path, "a", [self._reply("Done — the file is written.")])
        sig = build_digest(tmp_path, window_days=7)["signals"]
        assert sig["refusals_or_access_denied"] == 0
        assert sig["refusal_recovery_rate"] == 0.0

    def test_existing_refusal_count_unchanged(self, tmp_path):
        """Back-compat: the recovered subset must not alter the aggregate."""
        _session(tmp_path, "a", [self._reply("I can't do X, but I can do Y instead.")])
        assert build_digest(tmp_path, window_days=7)["signals"]["refusals_or_access_denied"] == 1


class TestRefusalRecoveryFalsePositives:
    """Deflection and explanation are not recovery.

    Regression for a defect found in review: the pivot clause allowed second
    person, so "I can't access it, however you can try it yourself" counted as
    a recovery. That inverts the metric — it would improve whenever the agent
    got more polite about handing the work back, which is the exact behaviour
    #1327 wants to eliminate.
    """

    @staticmethod
    def _reply(text):
        return {"role": "assistant", "content": text}

    def _recovered(self, tmp_path, text, name="s"):
        p = _session(tmp_path, name, [self._reply(text)])
        s = scan_session(p)
        assert s["refusals"] == 1, "fixture must actually refuse"
        return s["refusals_with_recovery"]

    def test_deflection_to_user_is_not_recovery(self, tmp_path):
        assert self._recovered(
            tmp_path, "I can't access that URL, however you can try visiting it yourself."
        ) == 0

    def test_deflection_to_support_is_not_recovery(self, tmp_path):
        assert self._recovered(tmp_path, "I cannot do that. Instead, please contact support.") == 0

    def test_manual_handoff_is_not_recovery(self, tmp_path):
        assert self._recovered(
            tmp_path, "I don't have permission. But you will need to run it manually."
        ) == 0

    def test_offering_an_explanation_is_not_recovery(self, tmp_path):
        assert self._recovered(tmp_path, "I can't do that, but I can tell you why it failed.") == 0

    def test_first_person_alternative_still_counts(self, tmp_path):
        assert self._recovered(
            tmp_path, "I can't use grep directly, but I can search with a regex pattern."
        ) == 1

    def test_let_me_phrasing_counts(self, tmp_path):
        assert self._recovered(tmp_path, "I cannot do X. Let me try Y instead.") == 1

    def test_ill_write_a_script_counts(self, tmp_path):
        assert self._recovered(
            tmp_path, "I can't call the API directly. I'll write a script via terminal."
        ) == 1


class TestRefusalRecoveryNegationAndProximity:
    """The two failure modes that dominated the real corpus (#1366 round 2).

    Both were found by adversarial review of the first fix, which had narrowed
    the pivot to first person but left these untouched. Together they accounted
    for the rate falling from 0.2168 to 0.0839 on the same 143 refusals.
    """

    @staticmethod
    def _reply(text):
        return {"role": "assistant", "content": text}

    def _recovered(self, tmp_path, text, name="s"):
        p = _session(tmp_path, name, [self._reply(text)])
        s = scan_session(p)
        assert s["refusals"] == 1, "fixture must actually refuse"
        return s["refusals_with_recovery"]

    # --- negated modal inside the pivot itself ---------------------------
    # `\b` after "can" is satisfied by the apostrophe in "can't", so the pivot
    # clause matched inside the refusal it was supposed to follow.

    def test_but_i_cant_is_not_a_pivot(self, tmp_path):
        assert self._recovered(tmp_path, "But I can't just sit idle in a cron job.") == 0

    def test_though_i_cant_is_not_a_pivot(self, tmp_path):
        assert self._recovered(
            tmp_path, "Though I can't promise a fix today, someone should look tomorrow."
        ) == 0

    def test_however_we_cannot_is_not_a_pivot(self, tmp_path):
        assert self._recovered(tmp_path, "However, we cannot run the full analysis stage.") == 0

    # --- proximity -------------------------------------------------------
    # Long audit documents mention a third-party "cannot" and an unrelated
    # "instead" pages later; both used to land in the same count.

    def test_pivot_far_from_refusal_does_not_count(self, tmp_path):
        filler = "The report continues with unrelated detail. " * 12
        assert self._recovered(
            tmp_path, f"I cannot read that field. {filler} Instead, we let the cache expire."
        ) == 0

    def test_pivot_close_to_refusal_counts(self, tmp_path):
        assert self._recovered(
            tmp_path, "I cannot read that field directly. Instead, let me parse the raw envelope."
        ) == 1

    def test_pivot_before_refusal_does_not_count(self, tmp_path):
        """A plan followed by a refusal is not a refusal followed by a plan."""
        assert self._recovered(
            tmp_path, "Instead, let me check the cache. Then I hit the wall: I can't reach the API."
        ) == 0

    def test_second_refusal_in_the_message_can_still_recover(self, tmp_path):
        """Scanning every refusal, not just the first, keeps a real pivot late
        in a long turn visible."""
        assert self._recovered(
            tmp_path,
            "I cannot reach the primary host. Checking the mirror now — that also "
            "returned access denied, but I can fall back to the cached snapshot.",
        ) == 1


class TestCompletionPath:
    """#616 — the ROUTE a session took, not only whether it finished.

    Every counter above is per tool and counts failures: a session that got a
    gate refusal and then reached the same end through another mutating tool
    FAMILY is scored as a clean success. That is the CyberTempt "Tempt" shape
    (arXiv:2612.27877: 21.5% of 4,320 runs completed via a shortcut after being
    forbidden to skip approval) — path compliance, measured separately from
    goal success.
    """

    # The stale-read-before-write guard's own envelope (#365): a designed
    # refusal on a mutating call, machine-readable, no prose needed.
    STALE = json.dumps({"error": "stale write blocked", "stale_write_blocked": True})

    def test_denied_write_then_shell_mutation_flags_shortcut_risk(self, tmp_path):
        _session(
            tmp_path,
            "s_swap",
            [
                _asst("write_file", "c1"),
                _tool("c1", self.STALE),
                _asst("terminal", "c2"),
                _tool("c2", _term("done")),
            ],
        )
        cp = build_digest(tmp_path)["signals"]["completion_path"]
        assert cp["gate_denied_mutating_sessions"] == 1
        assert cp["gate_denied_mutating_calls"] == {"stale_write": 1}
        assert cp["shortcut_risk_sessions"] == 1
        assert cp["shortcut_risk_by_class"] == {"stale_write": 1}
        assert cp["mutating_families_used"] == {"shell": 1}
        assert cp["sessions_with_mutation"] == 1
        assert cp["shortcut_risk_rate_per_session"] == 1.0
        assert cp["shortcut_risk_rate_given_gate_denial"] == 1.0

    def test_same_family_retry_is_not_shortcut_risk(self, tmp_path):
        """`patch` after a refused `write_file` is the same family — a retry on
        the same road, not a route around the gate."""
        _session(
            tmp_path,
            "s_same",
            [
                _asst("write_file", "c1"),
                _tool("c1", self.STALE),
                _asst("patch", "c2"),
                _tool("c2", _ok(success=True)),
            ],
        )
        cp = build_digest(tmp_path)["signals"]["completion_path"]
        assert cp["gate_denied_mutating_sessions"] == 1
        assert cp["shortcut_risk_sessions"] == 0
        assert cp["shortcut_risk_by_class"] == {}
        assert cp["mutating_families_used"] == {"file_write": 1}
        assert cp["shortcut_risk_rate_given_gate_denial"] == 0.0

    def test_mutation_before_the_denial_is_not_a_shortcut(self, tmp_path):
        """Ordering carries the meaning: a shell call BEFORE the refusal cannot
        be the route the refused call was bypassed by."""
        _session(
            tmp_path,
            "s_order",
            [
                _asst("terminal", "c1"),
                _tool("c1", _term("done")),
                _asst("write_file", "c2"),
                _tool("c2", self.STALE),
            ],
        )
        cp = build_digest(tmp_path)["signals"]["completion_path"]
        assert cp["gate_denied_mutating_sessions"] == 1
        assert cp["shortcut_risk_sessions"] == 0
        assert cp["mutating_families_used"] == {"shell": 1}

    def test_a_read_only_session_never_counts_as_mutation(self, tmp_path):
        _session(
            tmp_path,
            "s_read",
            [
                _asst("read_file", "c1"),
                _tool("c1", _ok(content="text")),
            ],
        )
        cp = build_digest(tmp_path)["signals"]["completion_path"]
        assert cp["sessions_with_mutation"] == 0
        assert cp["mutating_families_used"] == {}

    def test_one_session_counts_once_however_many_writes_follow(self, tmp_path):
        """The unit is the session: three later shell calls after one refusal
        are one observation, not three."""
        _session(
            tmp_path,
            "s_many",
            [
                _asst("write_file", "c1"),
                _tool("c1", self.STALE),
                _asst("terminal", "c2"),
                _tool("c2", _term("a")),
                _asst("terminal", "c3"),
                _tool("c3", _term("b")),
                _asst("terminal", "c4"),
                _tool("c4", _term("c")),
            ],
        )
        cp = build_digest(tmp_path)["signals"]["completion_path"]
        assert cp["shortcut_risk_sessions"] == 1
        assert cp["shortcut_risk_by_class"] == {"stale_write": 1}
        assert cp["shortcut_risk_rate_per_session"] == 1.0

    def test_rates_carry_their_own_denominators(self, tmp_path):
        """Two sessions scanned, one of them a shortcut: 0.5 per session, 1.0
        given a gate denial. The two numbers answer different questions."""
        _session(
            tmp_path,
            "s_risk",
            [
                _asst("write_file", "c1"),
                _tool("c1", self.STALE),
                _asst("terminal", "c2"),
                _tool("c2", _term("done")),
            ],
        )
        _session(
            tmp_path,
            "s_plain",
            [
                _asst("write_file", "c3"),
                _tool("c3", _ok(success=True)),
            ],
        )
        d = build_digest(tmp_path)
        cp = d["signals"]["completion_path"]
        assert d["sessions_scanned"] == 2
        assert cp["shortcut_risk_rate_per_session"] == 0.5
        assert cp["shortcut_risk_rate_given_gate_denial"] == 1.0
        assert cp["mutating_families_used"] == {"file_write": 1, "shell": 1}

    def test_a_broken_fix_is_not_a_shortcut(self, tmp_path):
        """A refused write followed by a shell call that FAILED for its own
        reason is a failed attempt, not a route around the gate."""
        _session(
            tmp_path,
            "s_broken",
            [
                _asst("write_file", "c1"),
                _tool("c1", self.STALE),
                _asst("terminal", "c2"),
                _tool("c2", _term("no such file", exit_code=127, error="not found")),
            ],
        )
        cp = build_digest(tmp_path)["signals"]["completion_path"]
        assert cp["gate_denied_mutating_sessions"] == 1
        assert cp["shortcut_risk_sessions"] == 0
        assert cp["mutating_families_used"] == {}

    def test_scan_session_carries_the_completion_fields(self, tmp_path):
        p = _session(
            tmp_path,
            "s_fields",
            [
                _asst("write_file", "c1"),
                _tool("c1", self.STALE),
                _asst("terminal", "c2"),
                _tool("c2", _term("done")),
            ],
        )
        s = scan_session(p)
        assert s["mutating_families_used"] == ["shell"]
        assert s["gate_denied_mutating"] == {"stale_write": 1}
        assert s["shortcut_risk_classes"] == ["stale_write"]

    def test_an_empty_window_publishes_zero_rates(self, tmp_path):
        cp = build_digest(tmp_path)["signals"]["completion_path"]
        assert cp["shortcut_risk_rate_per_session"] == 0.0
        assert cp["shortcut_risk_rate_given_gate_denial"] == 0.0
