# -*- coding: utf-8 -*-
"""Tests for the confidence gate at stage boundaries (issue #1339)."""

from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone

from evolution.lib.stage_gate import (
    ACCEPT,
    CANNOT_DETERMINE,
    DEFAULT_CONFIDENCE_THRESHOLD,
    REFINE,
    RESTART,
    GateDecision,
    decide,
)
from evolution.lib.stage_result import StageResult


def _result(confidence: int, evidence: list[str] | None = None) -> StageResult:
    return StageResult(
        result={"payload": True},
        evidence_pointers=list(evidence or []),
        confidence=confidence,
        stage="local_triage",
        timestamp="2026-07-27T00:00:00+00:00",
    )


class TestAcceptBranch:
    def test_at_threshold_accepts(self):
        d = decide(_result(DEFAULT_CONFIDENCE_THRESHOLD, ["a.json"]))
        assert d.branch == ACCEPT
        assert d.proceeds is True

    def test_above_threshold_accepts(self):
        assert decide(_result(95, ["a.json"])).branch == ACCEPT

    def test_accept_without_evidence_is_cannot_determine(self):
        """#281 — confidence cannot substitute for evidence.

        This assertion used to be the opposite (``test_accept_without_evidence
        _still_accepts``), which was exactly the defect: a boundary could mark
        itself done on a confidence number and an empty evidence set.
        """
        d = decide(_result(90))
        assert d.branch == CANNOT_DETERMINE
        assert d.proceeds is False

    def test_accept_retains_evidence(self):
        d = decide(_result(90, ["a.json", "b.json"]))
        assert d.retained_evidence == ["a.json", "b.json"]


class TestRefineBranch:
    def test_below_threshold_with_evidence_refines(self):
        d = decide(_result(50, ["a.json"]))
        assert d.branch == REFINE
        assert d.proceeds is False

    def test_refine_carries_evidence_forward(self):
        """Refine preserves reliable findings rather than discarding them."""
        d = decide(_result(50, ["a.json", "b.json"]))
        assert d.retained_evidence == ["a.json", "b.json"]

    def test_wrap_default_confidence_lands_in_refine(self):
        """StageResult.wrap assigns 50 when evidence exists but confidence is
        unset. That must NOT be silently accepted — an un-assessed stage is not
        a confident one."""
        sr = StageResult.wrap(result={}, evidence_pointers=["a.json"], stage="s")
        assert sr.confidence == 50
        assert decide(sr).branch == REFINE

    def test_explicit_recoverable_overrides_absent_evidence(self):
        """A model judging the trajectory recoverable wins over the proxy."""
        d = decide(_result(20), recoverable=True)
        assert d.branch == REFINE


class TestRestartBranch:
    def test_below_threshold_without_evidence_restarts(self):
        d = decide(_result(10))
        assert d.branch == RESTART
        assert d.proceeds is False

    def test_restart_discards_evidence(self):
        d = decide(_result(10))
        assert d.retained_evidence == []

    def test_explicit_not_recoverable_overrides_present_evidence(self):
        """A model judging the trajectory too noisy wins over the proxy."""
        d = decide(_result(20, ["a.json"]), recoverable=False)
        assert d.branch == RESTART
        assert d.retained_evidence == []


class TestThresholdHandling:
    def test_custom_threshold_respected(self):
        assert decide(_result(60, ["a.json"]), threshold=50).branch == ACCEPT
        assert decide(_result(60, ["a.json"]), threshold=80).branch == REFINE

    def test_threshold_clamped(self):
        assert decide(_result(100, ["a.json"]), threshold=500).branch == ACCEPT
        # #281 — evidence is required for ACCEPT, so cite one and keep asserting
        # the clamp itself.
        assert decide(_result(0, ["a.json"]), threshold=-10).branch == ACCEPT

    def test_confidence_clamped(self):
        sr = StageResult(confidence=1000, stage="s", evidence_pointers=["a"])
        assert decide(sr).confidence == 100

    def test_default_threshold_is_conservative(self):
        """A conservative tau is what stops runaway looping (#1339)."""
        assert DEFAULT_CONFIDENCE_THRESHOLD == 70


class TestDecisionRecord:
    def test_to_dict_round_trip(self):
        d = decide(_result(50, ["a.json"]))
        as_dict = d.to_dict()
        assert as_dict["branch"] == REFINE
        assert as_dict["stage"] == "local_triage"
        assert as_dict["retained_evidence"] == ["a.json"]

    def test_log_line_names_stage_and_branch(self):
        line = decide(_result(50, ["a.json"])).log_line()
        assert "[stage-gate]" in line
        assert "local_triage" in line
        assert "REFINE" in line

    def test_unknown_stage_label(self):
        assert decide(StageResult(confidence=90)).stage == "unknown"

    def test_is_a_gate_decision(self):
        assert isinstance(decide(_result(90)), GateDecision)


class TestDecisionLedger:
    """Persisted decisions are what the per-boundary rates are computed from (#1340)."""

    def test_record_and_load_round_trip(self, tmp_path):
        from evolution.lib.stage_gate import load_decisions, record_decision

        ledger = tmp_path / "stage_gate.jsonl"
        record_decision(ledger, decide(_result(90, ["a.json"])))
        record_decision(ledger, decide(_result(50, ["a.json"])))
        recs = load_decisions(ledger)
        assert [r["branch"] for r in recs] == [ACCEPT, REFINE]

    def test_missing_ledger_is_empty(self, tmp_path):
        from evolution.lib.stage_gate import load_decisions

        assert load_decisions(tmp_path / "absent.jsonl") == []

    def test_malformed_lines_skipped(self, tmp_path):
        from evolution.lib.stage_gate import load_decisions, record_decision

        ledger = tmp_path / "stage_gate.jsonl"
        record_decision(ledger, decide(_result(90, ["a.json"])))
        with open(ledger, "a", encoding="utf-8") as fh:
            fh.write("not json\n")
            fh.write('{"branch": "bogus"}\n')
        assert len(load_decisions(ledger)) == 1

    def test_record_never_raises_on_bad_path(self, tmp_path):
        """Instrumentation must not take a live boundary down."""
        from evolution.lib.stage_gate import record_decision

        target = tmp_path / "file"
        target.write_text("x", encoding="utf-8")
        record_decision(target / "nested" / "ledger.jsonl", decide(_result(90)))


class TestReviewCriticLedger:
    """Adversarial reviewer-to-critic verdicts share the stage-gate ledger (#92)."""

    def test_record_and_load_are_distinct_streams(self, tmp_path):
        from evolution.lib.stage_gate import (
            load_decisions,
            record_decision,
            record_review_critic_verdict,
        )

        ledger = tmp_path / "stage_gate.jsonl"
        record_decision(ledger, decide(_result(90, ["a.json"])))
        record_review_critic_verdict(
            ledger,
            verdict="rework",
            reviewer_ok=True,
            dissent=True,
            grounded=True,
            failure_mode="unbounded retry",
        )
        # branch decisions are unaffected by critic records, and vice versa
        assert [r["branch"] for r in load_decisions(ledger)] == [ACCEPT]

    def test_record_critic_verdict_never_raises(self, tmp_path):
        from evolution.lib.stage_gate import record_review_critic_verdict

        target = tmp_path / "file"
        target.write_text("x", encoding="utf-8")
        record_review_critic_verdict(
            target / "nested" / "ledger.jsonl",
            verdict="proceed",
            reviewer_ok=True,
            dissent=False,
            grounded=False,
        )

    def test_outcome_keeps_unscored_distinct_from_measured_rework(self, tmp_path):
        """#257: an unscored block must not read as a measured rework in the ledger."""
        import json

        from evolution.lib.stage_gate import record_review_critic_verdict

        ledger = tmp_path / "stage_gate.jsonl"
        # same legacy verdict, different truth: non-measurement vs a real failure
        record_review_critic_verdict(
            ledger,
            verdict="rework",
            outcome="unscored",
            reviewer_ok=False,
            dissent=False,
            grounded=False,
        )
        record_review_critic_verdict(
            ledger,
            verdict="rework",
            outcome="fail",
            reviewer_ok=False,
            dissent=False,
            grounded=False,
        )
        recs = [json.loads(line) for line in ledger.read_text().splitlines()]
        assert [r["verdict"] for r in recs] == ["rework", "rework"]
        assert [r["outcome"] for r in recs] == ["unscored", "fail"]
        # the records differ by more than their timestamp
        assert (recs[0]["verdict"], recs[0]["outcome"]) != (
            recs[1]["verdict"],
            recs[1]["outcome"],
        )

    def test_legacy_caller_omitting_outcome_still_records_one(self, tmp_path):
        """Backward compatibility: callers predating #257 keep working two-valued."""
        import json

        from evolution.lib.stage_gate import record_review_critic_verdict

        ledger = tmp_path / "stage_gate.jsonl"
        record_review_critic_verdict(
            ledger, verdict="rework", reviewer_ok=False, dissent=True, grounded=True
        )
        record_review_critic_verdict(
            ledger, verdict="proceed", reviewer_ok=True, dissent=False, grounded=False
        )
        recs = [json.loads(line) for line in ledger.read_text().splitlines()]
        assert [r["outcome"] for r in recs] == ["fail", "pass"]


class TestGateRates:
    @staticmethod
    def _recs(*branches, stage="local_triage"):
        return [{"branch": b, "stage": stage} for b in branches]

    def test_rates_per_boundary(self):
        from evolution.lib.stage_gate import compute_gate_rates

        rates = compute_gate_rates(self._recs(ACCEPT, ACCEPT, REFINE, RESTART))
        b = rates["local_triage"]
        assert b["total"] == 4
        assert b["stage_refine_rate"] == 0.25
        assert b["stage_restart_rate"] == 0.25

    def test_boundaries_counted_separately(self):
        from evolution.lib.stage_gate import compute_gate_rates

        recs = self._recs(RESTART, RESTART, stage="a") + self._recs(ACCEPT, ACCEPT, stage="b")
        rates = compute_gate_rates(recs)
        assert rates["a"]["stage_restart_rate"] == 1.0
        assert rates["b"]["stage_restart_rate"] == 0.0

    def test_empty_records(self):
        from evolution.lib.stage_gate import compute_gate_rates

        assert compute_gate_rates([]) == {}


class TestGateFlags:
    @staticmethod
    def _recs(*branches, stage="local_triage"):
        return [{"branch": b, "stage": stage} for b in branches]

    def test_high_restart_rate_flagged(self):
        from evolution.lib.stage_gate import compute_gate_rates, gate_flags

        rates = compute_gate_rates(self._recs(RESTART, RESTART, ACCEPT, ACCEPT))
        flags = gate_flags(rates)
        assert len(flags) == 1
        assert flags[0].startswith("HIGH_STAGE_RESTART_RATE:local_triage")

    def test_at_threshold_not_flagged(self):
        """25% is the alert threshold — strictly above it fires."""
        from evolution.lib.stage_gate import compute_gate_rates, gate_flags

        rates = compute_gate_rates(self._recs(RESTART, ACCEPT, ACCEPT, ACCEPT))
        assert rates["local_triage"]["stage_restart_rate"] == 0.25
        assert gate_flags(rates) == []

    def test_small_sample_not_flagged(self):
        """One unlucky restart on a boundary that ran once is not 100% mis-tuned."""
        from evolution.lib.stage_gate import compute_gate_rates, gate_flags

        rates = compute_gate_rates(self._recs(RESTART))
        assert gate_flags(rates) == []

    def test_format_is_empty_without_rates(self):
        from evolution.lib.stage_gate import format_gate_rates

        assert format_gate_rates({}) == ""

    def test_format_names_each_boundary(self):
        from evolution.lib.stage_gate import compute_gate_rates, format_gate_rates

        out = format_gate_rates(compute_gate_rates(self._recs(ACCEPT, REFINE)))
        assert "gate[local_triage]" in out
        assert "refine 50%" in out
        assert "restart 0%" in out
        assert "(n=2)" in out

    def test_format_carries_no_pipe(self):
        """The health line's flags must remain the last `|`-separated segment —
        `evolution_watchdog.check_health` keys on it ending in `| healthy`."""
        from evolution.lib.stage_gate import compute_gate_rates, format_gate_rates

        out = format_gate_rates(compute_gate_rates(self._recs(ACCEPT, RESTART)))
        assert "|" not in out


class TestMeasuredConfidence:
    """#571 — confidence must be a function of the inputs, not a constant.

    The live ledger held 124 rows of ``(local_triage, refine, 50, 70)`` while
    ``retained_evidence`` took 93 distinct values: fresh input, identical
    output.  The 50 was ``StageResult.wrap``'s placeholder, so no run could ever
    differ.  These tests fix a clock and vary the evidence, which the placeholder
    could not distinguish.
    """

    NOW = datetime(2026, 12, 14, 8, 0, tzinfo=timezone.utc)

    @staticmethod
    def _score(*args, **kwargs):
        # Imported here, not at module scope: on the base revision the name
        # does not exist, and a module-level import would turn the whole file
        # into a collection error instead of failing these tests alone.
        from evolution.lib.stage_gate import score_confidence

        return score_confidence(*args, **kwargs)

    def _artifact(self, path, *, age_hours=1.0, text="{}"):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        stamp = (self.NOW - timedelta(hours=age_hours)).timestamp()
        os.utime(path, (stamp, stamp))
        return str(path)

    def test_different_completeness_produces_different_confidence(self, tmp_path):
        """The issue's Test 1: two inputs, two numbers."""
        full = [self._artifact(tmp_path / f"sidecar{i}.json") for i in range(3)]
        partial = [self._artifact(tmp_path / "sidecar0.json")]

        high, high_axes = self._score(full, expected=3, now=self.NOW)
        low, low_axes = self._score(partial, expected=3, now=self.NOW)

        assert high != low
        assert high >= DEFAULT_CONFIDENCE_THRESHOLD > low
        assert high_axes["evidence_present"] == 3
        assert low_axes["evidence_present"] == 1
        assert high_axes["evidence_expected"] == low_axes["evidence_expected"] == 3

    def test_full_fresh_evidence_is_accepted_by_the_gate(self, tmp_path):
        """A healthy cycle must be able to clear τ — otherwise the gate is dead
        instrumentation that only ever refines."""
        evidence = [self._artifact(tmp_path / f"s{i}.json") for i in range(3)]
        confidence, _ = self._score(evidence, expected=3, now=self.NOW)
        assert decide(_result(confidence, evidence)).branch == ACCEPT

    def test_missing_sidecar_refines(self, tmp_path):
        evidence = [self._artifact(tmp_path / f"s{i}.json") for i in range(2)]
        confidence, axes = self._score(evidence, expected=3, now=self.NOW)
        assert axes["evidence_completeness"] == 0.667
        assert decide(_result(confidence, evidence)).branch == REFINE

    def test_stale_input_scores_lower_than_fresh(self, tmp_path):
        fresh = [self._artifact(tmp_path / "fresh.json", age_hours=1)]
        stale = [self._artifact(tmp_path / "stale.json", age_hours=96)]
        fresh_score, fresh_axes = self._score(fresh, now=self.NOW)
        stale_score, stale_axes = self._score(stale, now=self.NOW)
        assert fresh_axes["input_freshness"] == 0.979
        assert stale_axes["input_freshness"] == 0.0
        assert stale_score < fresh_score

    def test_empty_sidecar_counts_as_present_but_invalid(self, tmp_path):
        """Existing-but-empty is the case a digest cannot show and a boolean
        ``exists`` would call healthy: it must split the two axes."""
        evidence = [self._artifact(tmp_path / "empty.json", text="")]
        confidence, axes = self._score(evidence, now=self.NOW)
        assert axes["evidence_completeness"] == 1.0
        assert axes["schema_validity"] == 0.0
        assert confidence < DEFAULT_CONFIDENCE_THRESHOLD

    def test_absent_evidence_scores_zero(self, tmp_path):
        confidence, axes = self._score(
            [str(tmp_path / "nope.json")], expected=3, now=self.NOW
        )
        assert confidence == 0
        assert axes["evidence_present"] == 0
        assert axes["input_freshness"] == 0.0

    def test_no_evidence_at_all_is_zero_not_fifty(self):
        """``StageResult.wrap`` would have turned this into 50; the scorer must
        not, or a boundary with nothing to read looks identical to one that
        read everything and merely declined to assess it."""
        confidence, _ = self._score([], now=self.NOW)
        assert confidence == 0


class TestLedgerStampsTimeAndAxes:
    """#571 — every appended record carries a parseable ``ts`` and non-empty axes."""

    def test_record_carries_ts_and_the_measured_axes(self, tmp_path):
        from evolution.lib.stage_gate import load_decisions, record_decision

        now = datetime(2026, 12, 14, 8, 30, tzinfo=timezone.utc)
        ledger = tmp_path / "stage_gate.jsonl"
        axes = {"evidence_completeness": 0.667, "input_freshness": 0.979}

        record_decision(
            ledger, decide(_result(50, ["a.json"])), axes=axes, now=now
        )
        rec = load_decisions(ledger)[0]

        assert datetime.fromisoformat(rec["ts"]) == now
        assert rec["ts"].endswith("+00:00")
        assert rec["axes"] == axes

    def test_record_without_measured_axes_still_has_both_fields(self, tmp_path):
        """The shape contract holds for callers that pass no axes at all."""
        from evolution.lib.stage_gate import load_decisions, record_decision

        ledger = tmp_path / "stage_gate.jsonl"
        record_decision(ledger, decide(_result(90, ["a.json"])))
        rec = load_decisions(ledger)[0]

        assert datetime.fromisoformat(rec["ts"]).tzinfo is not None
        assert rec["axes"]
        assert rec["axes"]["evidence_completeness"] == 1.0

    def test_records_are_datable_apart(self, tmp_path):
        """Orderable but undatable was the defect: two rows must now be
        separable in time."""
        from evolution.lib.stage_gate import load_decisions, record_decision

        ledger = tmp_path / "stage_gate.jsonl"
        first = datetime(2026, 12, 13, 19, 18, tzinfo=timezone.utc)
        second = first + timedelta(days=1)
        record_decision(ledger, decide(_result(50, ["a.json"])), now=first)
        record_decision(ledger, decide(_result(50, ["a.json"])), now=second)

        stamps = [datetime.fromisoformat(r["ts"]) for r in load_decisions(ledger)]
        assert stamps == [first, second]
        assert stamps[1] - stamps[0] == timedelta(days=1)
