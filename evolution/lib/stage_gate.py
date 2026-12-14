# -*- coding: utf-8 -*-
"""Confidence-gated Accept/Refine/Restart branch for stage boundaries (#1339).

Slice B of the AREX loop (#1330).  Slice A (#1338) gave every stage a uniform
:class:`~evolution.lib.stage_result.StageResult`; this module is the gate that
*acts* on the confidence carried in it.

Four branches, decided at a stage boundary:

* **Accept**  — ``confidence >= threshold`` **and** at least one evidence
  pointer.  Proceed as normal.
* **Refine**  — below threshold but the trajectory is recoverable: keep the
  evidence already gathered and re-investigate only the gaps.
* **Restart** — below threshold and the trajectory is too noisy to salvage:
  discard it and reinitialize from the original problem.
* **Cannot determine** — the evidence a decision would have to rest on is
  absent (#281): either no evidence pointer at all, or a ``required_facts``
  entry no pointer names.  Confidence cannot substitute for evidence, so this
  outcome holds even at confidence 100.  It is *not* a rejection — nothing has
  been disproved; the stage must go and gather the missing fact.

On recoverability
-----------------
The issue specifies the recoverable-vs-noisy call is "produced by the model
running the stage".  A deterministic script has no model, so ``decide`` takes an
explicit ``recoverable`` argument for callers that *do* have a judgement, and
falls back to a conservative structural proxy when it is ``None``: a result with
evidence pointers has something concrete to build on and is refinable; a result
with none is indistinguishable from noise and restarts.

The threshold defaults to 70 — deliberately conservative, per the issue's
"conservative τ prevents runaway looping" criterion.  Note the interaction with
:meth:`StageResult.wrap`, which assigns 50 to any result that has evidence but
no self-assessed confidence: such a result lands in Refine, not Accept, so an
un-assessed stage is never silently trusted.

That 50 is a *placeholder*, not a measurement, and a boundary that always leans
on it records the same 50 forever — which is exactly what
``evolution/stage_gate.jsonl`` did in 124 of 124 rows (#571).  :func:`score_confidence`
is the antidote: it derives the number from axes that can be measured (evidence
completeness, input freshness, schema validity), so a boundary's confidence
moves when its inputs move, and a constant is then a finding rather than an
artefact of the default.

Pure Python, no external dependencies, no side effects on import — matching the
rest of ``evolution/lib``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from evolution.lib.stage_result import StageResult

__all__ = [
    "ACCEPT",
    "REFINE",
    "RESTART",
    "CANNOT_DETERMINE",
    "DEFAULT_CONFIDENCE_THRESHOLD",
    "FRESHNESS_AXIS_SHARE",
    "DEFAULT_MAX_EVIDENCE_AGE_HOURS",
    "RESTART_RATE_ALERT_THRESHOLD",
    "GateDecision",
    "decide",
    "score_confidence",
    "record_decision",
    "record_review_critic_verdict",
    "load_decisions",
    "compute_gate_rates",
    "gate_flags",
    "format_gate_rates",
]

ACCEPT = "accept"
REFINE = "refine"
RESTART = "restart"
#: Fourth outcome (#281): the gate cannot honestly decide, because the evidence
#: a decision would have to rest on is absent.  Distinct from RESTART — the
#: trajectory may be perfectly sound; what is missing is proof.  A boolean is
#: the wrong return type for an admission decision.
CANNOT_DETERMINE = "cannot_determine"

#: Conservative default τ.  See module docstring on the 50-confidence interaction.
DEFAULT_CONFIDENCE_THRESHOLD = 70

#: A boundary restarting more than this share of the time is mis-tuned, not
#: merely unlucky — the τ is too high for the confidence that boundary can
#: realistically self-assess, or the stage genuinely has no evidence to work
#: with.  Either way it warrants investigation rather than silent looping
#: (#1340).
RESTART_RATE_ALERT_THRESHOLD = 0.25

#: Completeness multiplies the score; freshness and validity split the remainder
#: (#571).  A weighted *mean* cannot express this boundary's real failure: with
#: the other two axes at 1.0, a mean stays above τ however the weights are set as
#: soon as a missing input has to fail the gate on its own.  Multiplying is the
#: honest shape — an input the stage never read scales down every claim made
#: about it, and 2 of 3 sidecars cannot score as high as 3 of 3.
#:
#: Share of the remainder carried by freshness; validity takes the rest.  An
#: even split, because a stale input and an empty input degrade a result the
#: same way.
FRESHNESS_AXIS_SHARE = 0.5

#: How old the newest evidence may be before the freshness axis reaches 0.
#: Two daily cycles: sidecars are written the evening before a morning triage
#: (~13h old, perfectly current), so a one-day cadence must not read as stale —
#: but if the pipeline skipped a day the input is no longer this cycle's.
DEFAULT_MAX_EVIDENCE_AGE_HOURS = 48.0


@dataclass
class GateDecision:
    """The branch taken at one stage boundary, with the reasoning that got there.

    Attributes
    ----------
    branch
        One of :data:`ACCEPT`, :data:`REFINE`, :data:`RESTART`.
    stage
        Name of the stage this decision was made for.
    confidence
        The confidence that was gated on.
    threshold
        The τ it was compared against.
    reason
        One line, human-readable — this is what gets logged.
    retained_evidence
        Evidence pointers carried forward.  Populated for Accept and Refine;
        empty for Restart, which by definition discards the trajectory.
    """

    branch: str
    stage: str
    confidence: int
    threshold: int
    reason: str
    retained_evidence: list[str]
    #: Required facts (#281) that no evidence pointer named.  Non-empty only on
    #: a CANNOT_DETERMINE decision, and recorded in the ledger so the outcome is
    #: diagnosable without re-running the stage.
    missing_facts: list[str] = field(default_factory=list)

    @property
    def proceeds(self) -> bool:
        """True when the pipeline may consume the result as-is (Accept only)."""
        return self.branch == ACCEPT

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable dict representation."""
        return {
            "branch": self.branch,
            "stage": self.stage,
            "confidence": self.confidence,
            "threshold": self.threshold,
            "reason": self.reason,
            "retained_evidence": list(self.retained_evidence),
            "missing_facts": list(self.missing_facts),
        }

    def log_line(self) -> str:
        """Single-line log record for the boundary (#1339 success criterion)."""
        return (
            f"[stage-gate] {self.stage}: {self.branch.upper()} "
            f"(confidence={self.confidence}, threshold={self.threshold}) — {self.reason}"
        )


def _missing_required_facts(required: list[str], evidence: list[str]) -> list[str]:
    """Required facts (#281) that no evidence pointer names.

    A fact counts as covered when some evidence pointer mentions it (case
    -insensitive substring), so a stage can declare ``"pytest full suite"`` and
    satisfy it by citing the run's log path.  Blank facts are ignored.
    """
    if not required:
        return []
    haystack = " ".join(str(e) for e in evidence).lower()
    missing: list[str] = []
    for fact in required:
        name = fact.strip()
        if name and name.lower() not in haystack:
            missing.append(name)
    return missing


def decide(
    stage_result: StageResult,
    *,
    threshold: int = DEFAULT_CONFIDENCE_THRESHOLD,
    recoverable: bool | None = None,
) -> GateDecision:
    """Choose Accept / Refine / Restart for a completed stage.

    Parameters
    ----------
    stage_result
        The tuple emitted at this boundary (#1338).
    threshold
        τ — confidence at or above which the result is accepted.  Clamped to
        0–100 to match ``StageResult``'s own clamping.
    recoverable
        Explicit recoverable-vs-noisy judgement from the model running the
        stage.  When ``None``, falls back to the structural proxy described in
        the module docstring (evidence present ⇒ recoverable).

    Returns
    -------
    GateDecision
        Always returned — the gate never raises, so a stage boundary cannot be
        taken down by its own instrumentation.
    """
    threshold = max(0, min(100, threshold))
    confidence = max(0, min(100, int(stage_result.confidence)))
    evidence = list(stage_result.evidence_pointers)
    stage = stage_result.stage or "unknown"
    required = [str(f) for f in (getattr(stage_result, "required_facts", None) or [])]

    # #281 — a fact the result declares it rests on, with no evidence pointer
    # naming it, is a hole no confidence number can paper over.  Checked first
    # so it holds at confidence 100.
    missing = _missing_required_facts(required, evidence)
    if missing:
        return GateDecision(
            branch=CANNOT_DETERMINE,
            stage=stage,
            confidence=confidence,
            threshold=threshold,
            reason=(
                f"required fact(s) not covered by any evidence pointer: "
                f"{', '.join(missing)} — cannot determine from what was gathered"
            ),
            retained_evidence=evidence,
            missing_facts=missing,
        )

    if confidence >= threshold:
        # #281 — confidence is a claim about the evidence, so it cannot stand in
        # for the evidence.  Absent an evidence pointer the honest answer is
        # "cannot determine", not "accept".
        if not evidence:
            return GateDecision(
                branch=CANNOT_DETERMINE,
                stage=stage,
                confidence=confidence,
                threshold=threshold,
                reason=(
                    "confidence at or above threshold but no evidence pointer — "
                    "an accepted result must cite at least one"
                ),
                retained_evidence=[],
                missing_facts=[],
            )
        return GateDecision(
            branch=ACCEPT,
            stage=stage,
            confidence=confidence,
            threshold=threshold,
            reason=f"confidence at or above threshold; {len(evidence)} evidence pointer(s)",
            retained_evidence=evidence,
        )

    is_recoverable = bool(evidence) if recoverable is None else bool(recoverable)

    if is_recoverable:
        return GateDecision(
            branch=REFINE,
            stage=stage,
            confidence=confidence,
            threshold=threshold,
            reason=(
                f"below threshold but recoverable — retaining {len(evidence)} "
                f"evidence pointer(s) and re-investigating the gaps"
            ),
            retained_evidence=evidence,
        )

    return GateDecision(
        branch=RESTART,
        stage=stage,
        confidence=confidence,
        threshold=threshold,
        reason=(
            "below threshold with no salvageable evidence — discarding the "
            "trajectory and reinitializing from the original problem"
        ),
        retained_evidence=[],
    )


# ── Confidence as a measurement, not a constant (#571) ──────────────────────
# StageResult.wrap's 50 is a placeholder for "we have data, we did not assess
# it". A boundary that never assesses therefore logs 50 forever: the live
# ledger held 124 identical (local_triage, refine, 50, 70) rows while
# retained_evidence took 93 distinct values, so fresh input produced a constant
# output and "stuck for how long" had no answer. These functions replace the
# constant with a number derived from things that can be measured, so the gate
# can discriminate and a flat line becomes evidence of a real problem.


def _share(numerator: float, denominator: float) -> float:
    """Clamp a ratio into 0.0–1.0; a zero denominator scores 0.0."""
    if denominator <= 0:
        return 0.0
    return max(0.0, min(1.0, numerator / denominator))


def score_confidence(
    evidence: list[str] | None,
    *,
    expected: int | None = None,
    now: datetime | None = None,
    max_age_hours: float = DEFAULT_MAX_EVIDENCE_AGE_HOURS,
) -> tuple[int, dict[str, float | int]]:
    """Derive ``(confidence, axes)`` from measurable properties of the evidence.

    Three axes, each 0.0–1.0, composed into the 0–100 integer :func:`decide`
    gates on:

    ``evidence_completeness``
        How many of the expected artifacts are actually on disk.  ``expected``
        is what the stage *meant* to read (a caller that knows it wanted three
        sidecars passes 3); it defaults to the number of pointers supplied, and
        never drops below that, so a surplus pointer cannot score above 1.0.
    ``input_freshness``
        Linear falloff of the newest artifact's age to 0 at ``max_age_hours``.
        A week-old sidecar that parses perfectly is still a stale read.
    ``schema_validity``
        Share of expected artifacts that are non-empty.  An empty file exists
        but carries nothing, so it counts toward completeness and against
        validity — the two axes disagreeing is itself the diagnosis.

    The returned dict is the ledger's ``axes`` field.  It also carries
    ``evidence_present`` / ``evidence_expected`` as integers, so a record says
    "2 of 3" without the reader having to divide.

    Composition is ``completeness × mean(freshness, validity)`` — see
    :data:`FRESHNESS_AXIS_SHARE` for why completeness multiplies rather than
    averages.  Worked examples at τ = 70: 3 of 3 present, 13h old, all
    non-empty → 86 (accept); 2 of 3 → 58 (refine); 3 of 3 but two days stale →
    50 (refine); nothing on disk → 0 (restart).

    Reads the filesystem (``stat`` only — never file contents) and never
    raises: an unreadable path counts as absent.
    """
    paths = [str(p).strip() for p in (evidence or []) if str(p or "").strip()]
    denominator = max(len(paths), int(expected or 0), 1)

    present = 0
    valid = 0
    newest_mtime: float | None = None
    for raw in paths:
        try:
            st = Path(raw).stat()
        except OSError:
            continue
        present += 1
        if st.st_size > 0:
            valid += 1
        if newest_mtime is None or st.st_mtime > newest_mtime:
            newest_mtime = st.st_mtime

    if newest_mtime is None:
        freshness = 0.0
    else:
        reference = (now or datetime.now(timezone.utc)).timestamp()
        age_hours = max(0.0, (reference - newest_mtime) / 3600.0)
        freshness = _share(max_age_hours - age_hours, max_age_hours)

    axes: dict[str, float | int] = {
        "evidence_completeness": round(_share(present, denominator), 3),
        "input_freshness": round(freshness, 3),
        "schema_validity": round(_share(valid, denominator), 3),
        "evidence_present": present,
        "evidence_expected": denominator,
    }
    weighted = float(axes["evidence_completeness"]) * (
        FRESHNESS_AXIS_SHARE * float(axes["input_freshness"])
        + (1.0 - FRESHNESS_AXIS_SHARE) * float(axes["schema_validity"])
    )
    return max(0, min(100, round(100 * weighted))), axes


# ── Observability: per-boundary branch rates (#1340, slice C) ───────────────
# A gate that nobody measures is a gate nobody can tune. decide() returns a
# decision; these persist it and turn a cycle's worth of decisions into the two
# rates the AREX loop is judged on, plus the alert flag.


def _fallback_axes(decision: GateDecision) -> dict[str, float]:
    """Coarse axes for a decision recorded without measured sub-scores.

    Never empty: the ledger's shape contract (#571) is that every record says
    *something* about why its confidence is what it is, even when the caller
    has no measurement to offer.  Evidence retained at all is the one thing
    every decision can be scored on without touching the filesystem.
    """
    return {"evidence_completeness": 1.0 if decision.retained_evidence else 0.0}


def record_decision(
    ledger_file: Path,
    decision: GateDecision,
    *,
    axes: dict[str, float | int] | None = None,
    now: datetime | None = None,
) -> None:
    """Append one gate decision to the JSONL ledger.

    Two fields beyond the decision itself (#571):

    ``ts``
        ISO-8601 UTC instant.  The ledger is append-only and was previously
        orderable but not datable, so "how long has this stage been stuck?" was
        unanswerable.  ``record_review_critic_verdict`` already stamps this;
        branch decisions now match it.
    ``axes``
        The sub-scores behind ``confidence``.  A bare integer cannot be
        diagnosed; with the axes, a 50 reads as "2 of 3 inputs, 5h old, 2
        parse" and the next action is obvious.  Defaults to
        :func:`_fallback_axes`, so no existing caller changes behaviour.

    Never raises: this is instrumentation attached to a live pipeline boundary,
    and losing a metrics line must not take the stage down with it.
    """
    try:
        ledger_file.parent.mkdir(parents=True, exist_ok=True)
        record = decision.to_dict()
        record["ts"] = (now or datetime.now(timezone.utc)).isoformat()
        record["axes"] = dict(axes) if axes else _fallback_axes(decision)
        with open(ledger_file, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, sort_keys=True) + "\n")
    except OSError:
        pass


def record_review_critic_verdict(
    ledger_file: Path,
    *,
    verdict: str,
    outcome: str = "",
    reviewer_ok: bool,
    dissent: bool,
    grounded: bool,
    failure_mode: str = "",
    agreement_reason: str = "",
) -> None:
    """Append one adversarial reviewer-to-critic verdict to the stage-gate ledger.

    Distinct from :func:`record_decision` (which logs the accept/refine/restart
    branch): this records the outcome of the reviewer-to-critic adversarial gate
    (#92) so disagreement verdicts are inspectable in the SAME append-only
    ledger. Records carry a ``kind`` discriminator so :func:`load_decisions`
    (which filters on ``branch``) skips them rather than confusing critic
    verdicts with branch decisions. Never raises — instrumentation must not
    take a pipeline boundary down with it.

    ``outcome`` is the three-valued truth (#257: ``pass``/``fail``/``unscored``)
    while ``verdict`` keeps the legacy ``rework``/``proceed`` vocabulary. An
    *unscored* block — a reviewer that produced no measurable verdict at all —
    is logged with ``outcome="unscored"``, so it is never indistinguishable from
    a measured rework in the ledger. Callers that omit ``outcome`` keep working:
    it is derived two-valued from ``verdict``.
    """
    try:
        ledger_file.parent.mkdir(parents=True, exist_ok=True)
        measured_outcome = outcome or ("fail" if verdict == "rework" else "pass")
        with open(ledger_file, "a", encoding="utf-8") as fh:
            fh.write(
                json.dumps(
                    {
                        "kind": "review_critic",
                        "verdict": verdict,
                        "outcome": measured_outcome,
                        "reviewer_ok": bool(reviewer_ok),
                        "dissent": bool(dissent),
                        "grounded": bool(grounded),
                        "failure_mode": failure_mode,
                        "agreement_reason": agreement_reason,
                        "recorded_at": datetime.now(timezone.utc).isoformat(),
                    },
                    sort_keys=True,
                )
                + "\n"
            )
    except OSError:
        pass


def load_decisions(ledger_file: Path) -> list[dict[str, Any]]:
    """Read the decision ledger, skipping malformed lines."""
    if not ledger_file.exists():
        return []
    out: list[dict[str, Any]] = []
    try:
        lines = ledger_file.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    for ln in lines:
        ln = ln.strip()
        if not ln:
            continue
        try:
            rec = json.loads(ln)
        except (json.JSONDecodeError, ValueError):
            continue
        if isinstance(rec, dict) and rec.get("branch") in (
            ACCEPT,
            REFINE,
            RESTART,
            CANNOT_DETERMINE,
        ):
            out.append(rec)
    return out


def compute_gate_rates(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Aggregate decisions into per-boundary branch rates.

    Returns ``{stage: {total, accept, refine, restart, stage_refine_rate,
    stage_restart_rate}}``.  Rates are shares of that boundary's decisions, so
    a boundary that ran twice is not compared on equal footing with one that ran
    two hundred times — read ``total`` alongside the rate.
    """
    by_stage: dict[str, dict[str, Any]] = {}
    for rec in records:
        # Coerced to str so the key type is guaranteed homogeneous. A ledger
        # line carrying a non-string stage (a second writer, a hand-edited
        # line, a GateDecision built directly — the dataclass validates
        # nothing) would otherwise make `sorted(rates.items())` raise
        # TypeError in gate_flags. compute_health catches Exception broadly,
        # so that would silently drop the rates AND the alert, reporting
        # "healthy" while a real restart breach sat in the ledger — and the
        # ledger is append-only and never rotated, so one bad line would
        # blind the feature permanently.
        stage = str(rec.get("stage") or "unknown")
        bucket = by_stage.setdefault(
            stage,
            {"total": 0, ACCEPT: 0, REFINE: 0, RESTART: 0, CANNOT_DETERMINE: 0},
        )
        bucket["total"] += 1
        bucket[rec["branch"]] += 1
    for bucket in by_stage.values():
        total = bucket["total"] or 1
        bucket["stage_refine_rate"] = round(bucket[REFINE] / total, 4)
        bucket["stage_restart_rate"] = round(bucket[RESTART] / total, 4)
        # #281 — an undetermined boundary is neither healthy nor restarting; it
        # is a gate whose evidence was absent, and that deserves its own rate.
        bucket["stage_cannot_determine_rate"] = round(
            bucket[CANNOT_DETERMINE] / total, 4
        )
    return by_stage


def gate_flags(
    rates: dict[str, dict[str, Any]],
    *,
    restart_threshold: float = RESTART_RATE_ALERT_THRESHOLD,
    min_decisions: int = 4,
) -> list[str]:
    """Alert flags for mis-tuned boundaries (#1340).

    ``min_decisions`` guards against a single unlucky restart on a boundary that
    has only run once reading as a 100% restart rate.
    """
    flags: list[str] = []
    for stage, bucket in sorted(rates.items()):
        if bucket["total"] < min_decisions:
            continue
        if bucket["stage_restart_rate"] > restart_threshold:
            flags.append(
                f"HIGH_STAGE_RESTART_RATE:{stage}="
                f"{bucket['stage_restart_rate']:.0%}"
            )
    return flags


def format_gate_rates(rates: dict[str, dict[str, Any]]) -> str:
    """Per-boundary rates as they appear in the evolution-health line body.

    Emitted WITHOUT a leading marker and with no trailing ``|``: the health
    line's flags must stay the last segment after the final pipe, because
    ``evolution_watchdog.check_health`` keys on the line ending in
    ``| healthy``. This belongs beside ``effort_budget`` in the body, under the
    same constraint.

    Returns ``""`` for an empty mapping so the caller can concatenate it
    unconditionally.
    """
    if not rates:
        return ""
    return " ".join(
        f"gate[{stage}]=refine {b['stage_refine_rate']:.0%}/"
        f"restart {b['stage_restart_rate']:.0%} (n={b['total']})"
        for stage, b in sorted(rates.items())
    )
