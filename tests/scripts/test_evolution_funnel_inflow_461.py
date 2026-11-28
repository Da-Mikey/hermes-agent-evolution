"""Inflow keys the funnel reads vs. keys a producer actually writes (#461).

Three of the four inflow figures were 0 in 122/122 recorded rows — not quiet, but
unwritable: the reader quoted key names no stage ever emitted, and one key it did
quote (`issues_created`) was renamed on 2026-11-24 while the stage kept filing a
report a day. These tests pin the read side to the producers' real vocabulary.
"""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import evolution_funnel as ef  # noqa: E402
from evolution_funnel import compute_funnel  # noqa: E402

D = "2026-11-26"


def _write(p: Path, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj), encoding="utf-8")


@pytest.fixture(autouse=True)
def _no_real_gh(monkeypatch):
    monkeypatch.setattr(ef, "_gh_pr_list_merged", lambda *a, **k: None, raising=False)


def _issues(tmp_path, obj):
    _write(tmp_path / "issues" / f"{D}.json", obj)


class TestIssuesCreatedReadsTheProducersKey:
    def test_issues_list_is_counted(self, tmp_path):
        """The 2026-11-24 rename: the stage writes `issues`, not `issues_created`.

        Before #461 this returned 0 while the stage had filed an issue report —
        the exact shape that made the metric a constant.
        """
        _issues(tmp_path, {"issues": [{"number": 453}], "filed_count": 1})
        r = compute_funnel(tmp_path, D)
        assert r["issues_created"] == 1

    def test_legacy_issues_created_list_still_counts(self, tmp_path):
        """Artifacts already on disk keep reading correctly."""
        _issues(tmp_path, {"issues_created": [{"number": 442}]})
        r = compute_funnel(tmp_path, D)
        assert r["issues_created"] == 1

    def test_filed_count_alone_is_enough(self, tmp_path):
        """An int count is as good as a list when the list is absent."""
        _issues(tmp_path, {"filed_count": 2, "declined_count": 1})
        r = compute_funnel(tmp_path, D)
        assert r["issues_created"] == 2

    def test_zero_filed_is_reported_as_zero_not_missing(self, tmp_path):
        _issues(tmp_path, {"issues": [], "filed_count": 0})
        r = compute_funnel(tmp_path, D)
        assert r["issues_created"] == 0


class TestInflowFiguresAreDerived:
    def test_research_proposals_is_filed_plus_declined(self, tmp_path):
        """`total_proposals` has no producer; the total is filed + declined."""
        _issues(tmp_path, {"filed_count": 3, "declined_count": 7})
        r = compute_funnel(tmp_path, D)
        assert r["research_proposals"] == 10
        assert r["proposals_passed_filter"] == 3

    def test_passed_filter_is_the_filed_count(self, tmp_path):
        """The field had no defined meaning; it is now DECIDED as 'cleared
        triage and filed'. A producer that states it explicitly still wins."""
        _issues(tmp_path, {"filed_count": 2, "declined_count": 5})
        assert compute_funnel(tmp_path, D)["proposals_passed_filter"] == 2

        _issues(tmp_path, {"filed_count": 2, "declined_count": 5, "proposals_passed_filter": 4})
        assert compute_funnel(tmp_path, D)["proposals_passed_filter"] == 4

    def test_explicit_total_still_wins(self, tmp_path):
        _issues(tmp_path, {"total_proposals": 9, "filed_count": 3, "declined_count": 1})
        assert compute_funnel(tmp_path, D)["research_proposals"] == 9

    def test_list_only_sidecar_is_internally_consistent(self, tmp_path):
        """A sidecar with just a list must not report 1 filed but 0 proposals."""
        _issues(tmp_path, {"issues": [{"number": 1}, {"number": 2}]})
        r = compute_funnel(tmp_path, D)
        assert r["issues_created"] == 2
        assert r["proposals_passed_filter"] == 2
        assert r["research_proposals"] == 2

    def test_empty_sidecar_stays_zero(self, tmp_path):
        """No producer keys at all is still 0 — and must not crash."""
        _issues(tmp_path, {})
        r = compute_funnel(tmp_path, D)
        assert r["issues_created"] == 0
        assert r["research_proposals"] == 0


class TestIntrospectionPatternsReadsTheProducersKey:
    def test_patterns_key_is_counted(self, tmp_path):
        """Every daily artifact writes `patterns`; `patterns_found` is a shim."""
        _write(tmp_path / "introspection" / f"{D}.json", {"patterns": [{"p": i} for i in range(10)]})
        assert compute_funnel(tmp_path, D)["introspection_patterns"] == 10

    def test_shim_is_still_accepted(self, tmp_path):
        _write(tmp_path / "introspection" / f"{D}.json", {"patterns_found": [{"p": 1}, {"p": 2}]})
        assert compute_funnel(tmp_path, D)["introspection_patterns"] == 2

    def test_bare_list_still_accepted(self, tmp_path):
        _write(tmp_path / "introspection" / f"{D}.json", [{"p": 1}])
        assert compute_funnel(tmp_path, D)["introspection_patterns"] == 1
