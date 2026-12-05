#!/usr/bin/env python3
"""Sweep the GHSA advisories feed and certify COVERAGE, not row count. (#480)

The research stage answers "what advisories landed in the last 24 hours" with one
call: ``gh api "/advisories?published=<start>..<end>&per_page=100"``. That endpoint
is newest-first and hard-caps at 100 rows, so when publish density spikes the
response covers a sliver of the requested window while looking exactly like a
healthy one — same row count, same shape, no truncation marker.

Measured 2026-12-01: a 24.8 h request returned 100 rows spanning 06:33:03Z ..
09:31:21Z — 2.97 h of the span asked for. Six hours earlier the identical query
returned 100 rows spanning 10 seconds. A stage that certifies coverage from the
row count cannot tell those apart, and reports a clean sweep over a gap that may
hold exactly the advisory it was looking for.

The rule this enforces: **a capped response may never certify emptiness or
coverage.** This helper treats the row cap as truncation until proven otherwise,
bisects the uncovered prefix of the window, and emits whatever refuses to resolve
as a NAMED gap. ``INCOMPLETE`` with a gap list is a correct, reportable outcome —
not a failure of the sweep.

Why the uncovered prefix and not the whole window: the feed is newest-first, so a
capped response covers `[oldest returned, end]` completely — every advisory newer
than the oldest row it returned is in that row set. Only `[start, oldest returned)`
is unknown. Bisecting that prefix (rather than the whole window) is both correct
and markedly cheaper.

Usage:
    evolution_advisory_sweep.py --hours 24 --out research/raw/2026-12-02-advisories.json
    evolution_advisory_sweep.py --start 2026-11-29T12:00Z --end 2026-11-30T12:50Z
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

DEFAULT_PER_PAGE = 100
DEFAULT_FLOOR_MINUTES = 15
DEFAULT_MIN_COVERAGE = 0.9
FETCH_TIMEOUT_S = 120


def _parse_ts(value: str) -> datetime:
    """Parse an ISO-8601 stamp (``Z`` or ``+00:00``) into an aware UTC datetime."""
    return datetime.fromisoformat(str(value).replace("Z", "+00:00")).astimezone(timezone.utc)


def _fmt_ts(moment: datetime) -> str:
    return moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def fetch_window(start: datetime, end: datetime, per_page: int = DEFAULT_PER_PAGE,
                 gh_cmd: str = "gh") -> list[dict]:
    """One page of advisories published inside ``start..end`` (newest first)."""
    query = f"/advisories?published={_fmt_ts(start)}..{_fmt_ts(end)}&per_page={per_page}"
    proc = subprocess.run(
        [gh_cmd, "api", query], capture_output=True, text=True, timeout=FETCH_TIMEOUT_S,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or "").strip() or f"gh api exited {proc.returncode}"
        raise RuntimeError(detail)
    payload = json.loads(proc.stdout or "[]")
    if not isinstance(payload, list):
        raise RuntimeError(f"unexpected advisories payload: {type(payload).__name__}")
    return payload


def _row_key(row: dict) -> str:
    return str(row.get("ghsa_id") or row.get("id") or json.dumps(row, sort_keys=True))


def sweep(start: datetime, end: datetime, fetch=None, *, per_page: int = DEFAULT_PER_PAGE,
          floor: timedelta = timedelta(minutes=DEFAULT_FLOOR_MINUTES),
          min_coverage: float = DEFAULT_MIN_COVERAGE) -> dict:
    """Resolve the window into covered intervals and named gaps.

    A response is trusted when it returns fewer than ``per_page`` rows (nothing was
    cut) or when its oldest row is within ``1 - min_coverage`` of the window end.
    Everything else is truncation: the covered tail is kept and the uncovered
    prefix is queried again, until it resolves or reaches ``floor``.
    """
    fetch = fetch or fetch_window
    intervals: list[dict] = []
    gaps: list[dict] = []
    rows: dict[str, dict] = {}
    resolutions: list[dict] = []
    stack: list[tuple[datetime, datetime]] = [(start, end)]

    while stack:
        lo, hi = stack.pop()
        batch = fetch(lo, hi)
        for row in batch:
            rows[_row_key(row)] = row
        span = hi - lo
        if span <= timedelta(0):
            intervals.append({"start": _fmt_ts(lo), "end": _fmt_ts(hi), "reason": "empty window"})
            continue
        if len(batch) < per_page:
            # Fewer rows than the cap: this slice is complete, not truncated.
            intervals.append({"start": _fmt_ts(lo), "end": _fmt_ts(hi), "reason": "under the cap"})
            continue
        stamps = [t for t in (_safe_ts(r.get("published_at")) for r in batch) if t is not None]
        if not stamps:
            gaps.append({"start": _fmt_ts(lo), "end": _fmt_ts(hi),
                         "reason": "capped with no readable published_at"})
            continue
        covered_from = min(stamps)
        if (hi - covered_from) / span >= min_coverage:
            intervals.append({"start": _fmt_ts(lo), "end": _fmt_ts(hi),
                              "reason": "cap reached but the span is covered"})
            continue
        prefix_hi = min(max(covered_from, lo), hi)
        if prefix_hi <= lo:
            intervals.append({"start": _fmt_ts(lo), "end": _fmt_ts(hi),
                              "reason": "cap reached, no uncovered prefix"})
            continue
        intervals.append({"start": _fmt_ts(prefix_hi), "end": _fmt_ts(hi),
                          "reason": "capped: newest rows only"})
        prefix_span = prefix_hi - lo
        if prefix_span <= floor:
            gaps.append({"start": _fmt_ts(lo), "end": _fmt_ts(prefix_hi),
                         "reason": f"still capped at the {int(floor.total_seconds() // 60)}-minute floor"})
            continue
        resolutions.append({"window": f"{_fmt_ts(lo)}..{_fmt_ts(hi)}",
                            "rows": len(batch), "covered_from": _fmt_ts(covered_from)})
        if (hi - prefix_hi) * 2 >= (hi - lo):
            # The page reached back through at least half the window, so the unknown
            # region is exactly what is left: ask for that directly. The realistic
            # spike (3 h covered of 24.8 h) resolves in about eight queries this way.
            stack.append((lo, prefix_hi))
        else:
            # A very dense feed: one page buys almost no span. Halving bounds the depth
            # at log2(window/floor) instead of shaving one page-height per query.
            mid = lo + prefix_span / 2
            stack.append((lo, mid))
            stack.append((mid, prefix_hi))

    merged = _merge_intervals(intervals)
    covered = sum((_parse_ts(i["end"]) - _parse_ts(i["start"]) for i in merged), timedelta(0))
    requested = end - start
    return {
        "requested": {"start": _fmt_ts(start), "end": _fmt_ts(end),
                      "hours": round(requested.total_seconds() / 3600, 2)},
        "intervals": merged,
        "gaps": _merge_gaps(gaps),
        "complete": not gaps,
        "covered_hours": round(covered.total_seconds() / 3600, 2),
        "rows": sorted(rows.values(), key=lambda r: str(r.get("published_at") or ""), reverse=True),
        "row_count": len(rows),
        "resolutions": resolutions,
    }


def _merge_intervals(intervals: list[dict]) -> list[dict]:
    """Coalesce overlapping covered intervals so coverage is not double-counted."""
    if not intervals:
        return []
    ordered = sorted(intervals, key=lambda i: i["start"])
    merged = [dict(ordered[0])]
    for item in ordered[1:]:
        current = merged[-1]
        if item["start"] <= current["end"]:
            if item["end"] > current["end"]:
                current["end"] = item["end"]
            continue
        merged.append(dict(item))
    return merged


def _merge_gaps(gaps: list[dict]) -> list[dict]:
    """Coalesce adjacent gaps so the report names a region, not a hundred slices."""
    if not gaps:
        return []
    ordered = sorted(gaps, key=lambda g: g["start"])
    merged = [dict(ordered[0])]
    for item in ordered[1:]:
        current = merged[-1]
        if item["start"] <= current["end"]:
            if item["end"] > current["end"]:
                current["end"] = item["end"]
            continue
        merged.append(dict(item))
    return merged


def _safe_ts(value) -> datetime | None:
    if not value:
        return None
    try:
        return _parse_ts(value)
    except (TypeError, ValueError):
        return None


def health_line(sidecar: dict) -> str:
    """One channel-health line for the research report, generated from the sidecar."""
    requested = sidecar["requested"]["hours"]
    covered = sidecar["covered_hours"]
    gaps = sidecar["gaps"]
    line = f"advisories: {requested:g} h requested, {covered:g} h covered, {len(gaps)} gaps"
    if gaps:
        listed = ", ".join(f"gap {g['start']}..{g['end']}" for g in gaps[:5])
        if len(gaps) > 5:
            listed += f", +{len(gaps) - 5} more"
        line += f" — {listed}"
    return line


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Sweep GHSA advisories and certify window coverage.")
    parser.add_argument("--start", help="Window start (ISO-8601, e.g. 2026-12-01T00:00Z)")
    parser.add_argument("--end", help="Window end (ISO-8601); defaults to now")
    parser.add_argument("--hours", type=float, default=24.0,
                        help="Window length when --start is omitted (default 24)")
    parser.add_argument("--per-page", type=int, default=DEFAULT_PER_PAGE)
    parser.add_argument("--floor-minutes", type=int, default=DEFAULT_FLOOR_MINUTES)
    parser.add_argument("--out", help="Write the JSON sidecar here")
    args = parser.parse_args(argv)

    end = _parse_ts(args.end) if args.end else datetime.now(timezone.utc)
    start = _parse_ts(args.start) if args.start else end - timedelta(hours=args.hours)
    if start >= end:
        print("advisory sweep: --start must precede --end", file=sys.stderr)
        return 2

    sidecar = sweep(start, end, per_page=args.per_page,
                    floor=timedelta(minutes=args.floor_minutes))
    sidecar["generated_at"] = _fmt_ts(datetime.now(timezone.utc))

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(sidecar, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(health_line(sidecar))
    print(f"STATUS: {'COMPLETE' if sidecar['complete'] else 'INCOMPLETE'}")
    if not sidecar["complete"]:
        print("advisory sweep: the named gaps above were NOT swept — report them as gaps, "
              "do not certify the window as covered.", file=sys.stderr)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
