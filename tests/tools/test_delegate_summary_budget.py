"""Tests for subagent summary budgeting (PR #9126).

delegate_task caps subagent summaries against the parent's remaining context
headroom (split across the batch) before they enter the parent's context, and
spills the full text to disk so nothing is lost. This guards the
compression/429 death spiral that batch fan-out could trigger by returning N
full summaries verbatim into the parent.
"""

import json
import os
import tempfile


import tools.delegate_tool as dt
import tools.delegate_tool_results as dtr
from tools.delegate_tool_results import _MIN_SUMMARY_CHARS, _parent_summary_char_budget


class _FakeCompressor:
    def __init__(self, context_length, max_tokens):
        self.context_length = context_length
        self.max_tokens = max_tokens


class _FakeParent:
    def __init__(self, context_length, used_tokens, max_tokens, session_total=None):
        self.context_compressor = _FakeCompressor(context_length, max_tokens)
        # Current prompt size (last call) drives the budget; the cumulative session counter must not.
        self._last_turn_usage = {"prompt_tokens": used_tokens}
        self.session_prompt_tokens = session_total if session_total is not None else used_tokens


def test_small_summaries_pass_through_untouched():
    parent = _FakeParent(context_length=200_000, used_tokens=10_000, max_tokens=8_000)
    results = [
        {"task_index": 0, "summary": "short result A", "status": "completed"},
        {"task_index": 1, "summary": "short result B", "status": "completed"},
    ]
    dt._apply_summary_budget(results, parent)
    assert results[0]["summary"] == "short result A"
    assert "summary_truncated" not in results[0]
    assert "summary_truncated" not in results[1]


def test_batch_overflow_trimmed_and_spilled_losslessly(monkeypatch):
    # Isolate spill directory to a temp HERMES_HOME.
    with tempfile.TemporaryDirectory() as td:
        monkeypatch.setenv("HERMES_HOME", os.path.join(td, ".hermes"))
        # Distinct head + tail markers so we can prove the tail survives.
        big = "HEAD_MARKER\n" + ("X" * 50_000) + "\nTAIL_MARKER"
        # Parent nearly full (120k/131k) → tiny headroom → aggressive trim.
        parent = _FakeParent(context_length=131_000, used_tokens=120_000, max_tokens=8_000)
        results = [
            {"task_index": i, "summary": big, "status": "completed"} for i in range(5)
        ]
        dt._apply_summary_budget(results, parent)
        for r in results:
            assert r["summary_truncated"] is True
            assert len(r["summary"]) < len(big)
            # Head+tail window: both ends survive in-context.
            assert "HEAD_MARKER" in r["summary"]
            assert "TAIL_MARKER" in r["summary"]
            path = r.get("summary_full_path")
            assert path and os.path.exists(path)
            # The spill file holds the FULL original text — nothing is lost.
            with open(path, encoding="utf-8") as fh:
                assert fh.read() == big
            # The footer points the parent at the full version with an offset.
            assert "read_file" in r["summary"]
            assert "offset=" in r["summary"]
            # Spilled into the delegation cache (mounted into remote backends).
            assert os.path.join("cache", "delegation") in path




def test_budget_uses_current_prompt_size_not_the_session_sum():
    """A long-lived parent has a session sum far past any window while its current prompt is small; the
    budget must follow the current prompt, otherwise every summary collapses to the floor."""
    long_lived = _FakeParent(context_length=200_000, used_tokens=30_000, max_tokens=8_000, session_total=25_000_000)
    fresh = _FakeParent(context_length=200_000, used_tokens=30_000, max_tokens=8_000)
    assert _parent_summary_char_budget(long_lived, 1) == _parent_summary_char_budget(fresh, 1)
    assert _parent_summary_char_budget(long_lived, 1) > _MIN_SUMMARY_CHARS


def test_unknown_parent_usage_means_static_ceiling_not_zero_context():
    """Independent-review witness: a parent with no usage yet was treated as 0 tokens used, so a 190K/200K
    prompt got a 384K-char summary budget instead of ~4K."""
    from types import SimpleNamespace
    from tools.delegate_tool_results import _parent_summary_char_budget
    parent = SimpleNamespace(context_compressor=SimpleNamespace(context_length=200_000, max_tokens=0),
                             _last_turn_usage=None)
    assert _parent_summary_char_budget(parent, 1) is None


def test_moa_fold_does_not_inflate_the_parents_prompt_size():
    """MoA folds advisor prompts into reported usage; the parent's context holds only the aggregator's."""
    from types import SimpleNamespace
    from tools.delegate_tool_results import _parent_summary_char_budget
    cc = SimpleNamespace(context_length=200_000, max_tokens=0)
    folded = SimpleNamespace(context_compressor=cc, _last_turn_usage={"prompt_tokens": 190_000}, _last_prompt_size_tokens=50_000)
    unfolded = SimpleNamespace(context_compressor=cc, _last_turn_usage={"prompt_tokens": 50_000})
    assert _parent_summary_char_budget(folded, 1) == _parent_summary_char_budget(unfolded, 1)


# ── #440: a mid-summary caveat must survive trimming ─────────────────────────

def _pre_fix_trim(summary: str, cap: int, spill_path: str) -> str:
    """The exact pre-#440 output: 75/25 window, fixed marker, spill footer."""
    head_budget = int(cap * 0.75)
    tail_budget = cap - head_budget
    head, tail = summary[:head_budget], summary[-tail_budget:]
    nl = head.rfind("\n")
    if nl > head_budget * 0.5:
        head = head[:nl]
    nl = tail.find("\n")
    if 0 <= nl < tail_budget * 0.5:
        tail = tail[nl + 1:]
    footer = [
        "", "─" * 8 + " [SUMMARY TRUNCATED] " + "─" * 8,
        f"Showing {len(head):,} chars (head) + {len(tail):,} chars (tail) "
        f"of {len(summary):,} total — trimmed to protect the parent's context window.",
        f"Full subagent output saved to: {spill_path}",
        f'To read the omitted middle: read_file path="{spill_path}" '
        f"offset={head.count(chr(10)) + 2} limit=200  (the file is the complete "
        f"summary; raise/lower offset to page through it).",
        "─" * 37,
    ]
    return (head + "\n\n[... middle omitted — see footer ...]\n\n" + tail
            + "\n".join(footer))


def _fixed_spill(monkeypatch, path="/tmp/spill-440.txt"):
    monkeypatch.setattr(dtr, "_spill_summary_to_file", lambda *a, **k: path)
    import tools.credential_files as credential_files
    monkeypatch.setattr(credential_files, "to_agent_visible_cache_path", lambda p: p)
    return path


def test_under_cap_summary_is_untouched():
    """Control: a small summary is returned verbatim, with no truncation flag."""
    results = [{"task_index": 0, "summary": "short caveat-free result", "status": "completed"}]
    parent = _FakeParent(context_length=200_000, used_tokens=10_000, max_tokens=8_000)
    dt._apply_summary_budget(results, parent)
    assert results[0]["summary"] == "short caveat-free result"
    assert "summary_truncated" not in results[0]


def test_over_cap_free_text_is_byte_identical_to_pre_fix(monkeypatch):
    """Control: no structured record → the 75/25 window and spill footer are byte-for-byte unchanged."""
    spill = _fixed_spill(monkeypatch)
    body = "HEAD_MARKER\n" + ("X" * 30_000) + "\nTAIL_MARKER"
    out, path = dtr._trim_summary_with_footer(body, 24_000, 7)
    assert path == spill
    assert out == _pre_fix_trim(body, 24_000, spill)
    assert "HANDOFF RECORD" not in out
    assert "[... middle omitted — see footer ...]" in out
    assert "[SUMMARY TRUNCATED]" in out


def test_structured_blockers_survive_even_when_in_the_omitted_middle(monkeypatch):
    """A structured caveat supplied by the caller is re-emitted after the trimmed window."""
    _fixed_spill(monkeypatch)
    caveat = "verified, except the count on X was carried forward from an earlier note and not recounted"
    # Caveat at ~50% — squarely inside the 75/25 window's omitted middle.
    body = ("HEAD_MARKER\n" + "A" * 15_000 + "\n" + caveat + "\n"
            + "B" * 15_000 + "\nTAIL_MARKER")
    out, _ = dtr._trim_summary_with_footer(
        body, 24_000, 0, structured={"verified": False, "blockers": [caveat]},
    )
    # The prose caveat sits in the omitted middle…
    assert caveat not in body[:200] and caveat not in body[-200:]
    # …but the structured copy is re-emitted outside the window.
    assert caveat in out
    assert "HANDOFF RECORD" in out
    assert "verified: False" in out
    assert "structured handoff fields re-emitted below" in out


def test_empty_blockers_renders_as_none_not_absent(monkeypatch):
    """An empty blockers list is an explicit 'none', not a silently dropped field."""
    _fixed_spill(monkeypatch)
    body = "HEAD\n" + ("Y" * 30_000) + "\nTAIL"
    out, _ = dtr._trim_summary_with_footer(
        body, 24_000, 0, structured={"verified": True, "blockers": []},
    )
    assert "blockers: none" in out
    assert "verified: True" in out


def test_schema_validated_child_blockers_are_threaded_from_entry(monkeypatch):
    """Plumbing proof: a schema-valid child's structured blockers reach the trimmer and survive."""
    _fixed_spill(monkeypatch)
    payload = json.dumps({
        "notes_before": "A" * 20_000,
        "verified": False,
        "blockers": ["count on X carried forward, not recounted"],
        "notes_after": "B" * 20_000,
    })
    entry = {"task_index": 0, "summary": payload, "status": "completed", "schema_valid": True}
    record = dtr._handoff_record_from_entry(entry)
    assert record["blockers"] == ["count on X carried forward, not recounted"]
    assert record["verified"] is False

    # End-to-end through the budgeter: the mid-document blocker survives trimming.
    monkeypatch.setattr(dtr, "_parent_summary_char_budget", lambda *a: 2_000)
    monkeypatch.setattr(dt, "_load_config", lambda: {"max_summary_chars": 2_000})
    parent = _FakeParent(context_length=200_000, used_tokens=10_000, max_tokens=8_000)
    results = [dict(entry)]
    dtr._apply_summary_budget(results, parent)
    assert results[0]["summary_truncated"] is True
    assert "count on X carried forward, not recounted" in results[0]["summary"]
