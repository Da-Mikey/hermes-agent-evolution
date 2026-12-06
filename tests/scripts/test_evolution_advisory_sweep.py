"""#480 — certify advisories COVERAGE, never the row count.

The GHSA feed answer is newest-first and capped at 100 rows. A capped response
looks exactly like a healthy one: same row count, same shape, no truncation
marker — only the span of ``published_at`` reveals it. Measured on 2026-12-01, a
24.8 h request returned 100 rows spanning 2.97 h; six hours earlier the same query
returned 100 rows spanning 10 seconds.

These tests pin the rule the sweep exists to enforce: a capped response may never
certify emptiness or coverage. ``complete: true`` needs the span, and anything the
sweep cannot resolve is a NAMED gap.
"""

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import scripts.evolution_advisory_sweep as sweep_mod  # noqa: E402

# The window that exposed the defect, verbatim.
WINDOW_START = datetime(2026, 11, 29, 12, 0, tzinfo=timezone.utc)
WINDOW_END = datetime(2026, 11, 30, 12, 50, tzinfo=timezone.utc)
WINDOW_HOURS = round((WINDOW_END - WINDOW_START).total_seconds() / 3600, 2)


def _rows(count, end, spread_seconds=10.0):
    """*count* distinct advisories published inside the last *spread_seconds* before *end*."""
    base = end - timedelta(seconds=spread_seconds)
    return [
        {"ghsa_id": f"GHSA-{i:04d}",
         "published_at": sweep_mod._fmt_ts(base + timedelta(milliseconds=100 * i))}
        for i in range(count)
    ]


def _capped_fetch(per_page=100, spread_seconds=10.0, calls=None):
    """A feed that always answers with a full page of very recent rows (the spike)."""
    def fetch(lo, hi):
        if calls is not None:
            calls.append((lo, hi))
        return _rows(per_page, hi, spread_seconds)
    return fetch


# --- the sweep -----------------------------------------------------------------


def test_a_window_under_the_row_cap_is_complete():
    result = sweep_mod.sweep(WINDOW_START, WINDOW_END, lambda lo, hi: _rows(11, hi, 60))

    assert result["complete"] is True
    assert result["gaps"] == []
    assert result["row_count"] == 11
    assert result["covered_hours"] == pytest.approx(WINDOW_HOURS, abs=0.05)


def test_the_measured_spike_is_incomplete_even_though_the_row_count_looks_healthy():
    """100 rows over 10 s of a 24.8 h window: the exact shape that certified a gap."""
    calls = []
    result = sweep_mod.sweep(WINDOW_START, WINDOW_END, _capped_fetch(calls=calls))

    assert result["row_count"] == 100, "the row count is what a naive check calls success"
    assert result["complete"] is False, "a capped response must never certify coverage"
    assert result["gaps"], "the unswept region must be named"
    assert result["gaps"][0]["start"] == sweep_mod._fmt_ts(WINDOW_START)
    assert result["covered_hours"] < WINDOW_HOURS * 0.15
    # Halving bounds the work: log2(window/floor) levels, never a linear walk.
    assert len(calls) < 300


def test_the_realistic_spike_resolves_in_a_handful_of_queries():
    """A page reaching back ~3 h through a 24.8 h window is the measured real shape."""
    calls = []

    def fetch(lo, hi):
        calls.append((lo, hi))
        span = hi - lo
        cover = min(timedelta(hours=3), span)
        base = hi - cover
        step = cover / 100
        return [{"ghsa_id": f"GHSA-{i:03d}",
                 "published_at": sweep_mod._fmt_ts(base + step * i)} for i in range(100)]

    result = sweep_mod.sweep(WINDOW_START, WINDOW_END, fetch)

    assert result["complete"] is True, "each page is followed into the unknown prefix"
    assert result["covered_hours"] == pytest.approx(WINDOW_HOURS, abs=0.05)
    assert len(calls) <= 15, f"a 3 h-per-page feed should resolve cheaply, took {len(calls)}"


def test_a_capped_response_that_still_covers_the_window_passes_without_bisecting():
    calls = []

    def fetch(lo, hi):
        calls.append(1)
        span = hi - lo
        # Newest-first page that nonetheless reaches back to the window start.
        return [{"ghsa_id": f"GHSA-{i:03d}",
                 "published_at": sweep_mod._fmt_ts(hi - span * i / 100)} for i in range(100)]

    result = sweep_mod.sweep(WINDOW_START, WINDOW_END, fetch)

    assert result["complete"] is True
    assert len(calls) == 1, "a cap that covers the span costs one query, not a bisection"


def test_a_window_that_stays_capped_at_the_floor_is_a_named_gap_not_an_exception():
    result = sweep_mod.sweep(WINDOW_START, WINDOW_END, _capped_fetch(),
                             floor=timedelta(minutes=15))

    assert result["complete"] is False
    assert result["gaps"]
    reasons = " ".join(gap["reason"] for gap in result["gaps"])
    assert "floor" in reasons


def test_rows_from_every_slice_are_kept_and_deduplicated():
    result = sweep_mod.sweep(WINDOW_START, WINDOW_END, _capped_fetch())

    ids = [row["ghsa_id"] for row in result["rows"]]
    assert result["row_count"] == 100
    assert len(ids) == len(set(ids)), "the same advisory must not be collected twice"


def test_an_unreadable_published_at_never_fakes_a_covered_span():
    def fetch(lo, hi):
        return [{"ghsa_id": f"GHSA-{i:03d}", "published_at": None} for i in range(100)]

    result = sweep_mod.sweep(WINDOW_START, WINDOW_END, fetch)

    assert result["complete"] is False
    assert "no readable published_at" in result["gaps"][0]["reason"]


# --- the report line and the CLI ------------------------------------------------


def test_health_line_names_the_gap_region():
    result = sweep_mod.sweep(WINDOW_START, WINDOW_END, _capped_fetch())

    line = sweep_mod.health_line(result)

    assert line.startswith("advisories: ")
    assert f"{WINDOW_HOURS:g} h requested" in line
    assert "gap " in line and ".." in line


def test_health_line_says_zero_gaps_only_when_the_span_was_covered():
    result = sweep_mod.sweep(WINDOW_START, WINDOW_END, lambda lo, hi: _rows(11, hi, 60))

    assert sweep_mod.health_line(result).endswith("0 gaps")


def test_main_writes_the_sidecar_and_exits_zero_on_incomplete(tmp_path, monkeypatch):
    monkeypatch.setattr(sweep_mod, "fetch_window", _capped_fetch())
    out = tmp_path / "advisories.json"

    rc = sweep_mod.main(["--start", "2026-11-29T12:00Z", "--end", "2026-11-30T12:50Z",
                         "--out", str(out)])

    assert rc == 0, "INCOMPLETE with a gap list is a correct outcome, not a failure"
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["complete"] is False
    assert payload["gaps"]
    assert payload["requested"]["hours"] == WINDOW_HOURS


def test_main_rejects_an_inverted_window():
    assert sweep_mod.main(["--start", "2026-11-30T12:00Z", "--end", "2026-11-29T12:00Z"]) == 2


# --- the fetcher ----------------------------------------------------------------


def test_fetch_window_asks_for_the_exact_published_range(monkeypatch):
    seen = {}

    class _Proc:
        returncode = 0
        stdout = "[]"
        stderr = ""

    def fake_run(cmd, **kwargs):
        seen["cmd"] = cmd
        return _Proc()

    monkeypatch.setattr(sweep_mod.subprocess, "run", fake_run)

    assert sweep_mod.fetch_window(WINDOW_START, WINDOW_END, per_page=100) == []
    query = seen["cmd"][-1]
    assert "published=2026-11-29T12:00:00Z..2026-11-30T12:50:00Z" in query
    assert "per_page=100" in query


def test_fetch_window_surfaces_a_gh_failure(monkeypatch):
    class _Proc:
        returncode = 1
        stdout = ""
        stderr = "gh: Not Found (HTTP 404)"

    monkeypatch.setattr(sweep_mod.subprocess, "run", lambda *a, **k: _Proc())

    with pytest.raises(RuntimeError, match="HTTP 404"):
        sweep_mod.fetch_window(WINDOW_START, WINDOW_END)
