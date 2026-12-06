#!/bin/bash
# Evolution research web-health preflight gate (issue #108).
#
# WHY: the research stage's web path can be dead (firecrawl HTTP 402 / MCP
# circuit-break, DNS outage, quota exhaustion) with no health gate at stage
# start. A dead web surface left the stage free to emit a plausible-looking
# report — or, at best, rely on manual discipline to admit it was blocked.
#
# HOW: probe a few cheap, independent endpoints (the research feeds' hosts).
#   - All probes fail  -> write a BLOCKED report + a degraded flag, then
#                        print {"wakeAgent": false} so no LLM tokens are spent
#                        and no plausible-looking findings can be fabricated.
#   - Any probe works  -> clear the degraded flag and fall through to the
#                        standard write-access gate (evolution_access_gate.sh),
#                        which owns the final wake decision.
#
# The scheduler's wake-gate contract: the LAST stdout line must be the JSON.
# We always exit 0 so the printed JSON — not the exit code — is the single
# source of truth (a nonzero exit would wake the agent unconditionally).
set +e

ENVF="${HERMES_HOME:-$HOME/.hermes}/.env"
[ -f "$ENVF" ] && { set -a; . "$ENVF" 2>/dev/null; set +a; }

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RESEARCH_DIR="${HERMES_HOME:-$HOME/.hermes}/evolution/research"
DATE="$(date +%F)"
STAMP="$(date '+%Y-%m-%d %H:%M:%S %Z')"
FLAG="$RESEARCH_DIR/.web-degraded"

# Probe list: independent hosts behind the research stage's web surface.
PROBES=(
    "https://arxiv.org"
    "https://huggingface.co"
    "https://duckduckgo.com"
)

_results=""
_ok=0
for url in "${PROBES[@]}"; do
    if curl -fsS -m 8 -o /dev/null "$url" 2>/dev/null; then
        _ok=1
        _results="$_results $url=ok"
    else
        _results="$_results $url=FAIL"
    fi
done

if [ "$_ok" = "0" ]; then
    # Web surface is down — fail LOUDLY: durable BLOCKED report + degraded
    # flag, and skip the agent entirely.
    mkdir -p "$RESEARCH_DIR"
    cat > "$RESEARCH_DIR/$DATE.md" <<EOF
# Evolution Research Report — $DATE

**Status: BLOCKED — web surface unreachable at research-stage start (issue #108).**

The web-health preflight failed for every probed endpoint at $STAMP:
- https://arxiv.org — FAIL
- https://huggingface.co — FAIL
- https://duckduckgo.com — FAIL

No research was attempted and no findings were produced. The degraded flag
(\`$FLAG\`) records this cycle as web-degraded so sibling stages know there is
no fresh web-derived signal. Retry at the next scheduled slot; do NOT consume
stale or fabricated findings from this cycle.
EOF
    date -u +"%Y-%m-%dT%H:%M:%SZ" > "$FLAG"
    echo "evolution research web-gate: ALL web probes FAILED ($_results) — wrote BLOCKED report $RESEARCH_DIR/$DATE.md, skipping agent." >&2
    echo '{"wakeAgent": false}'
    exit 0
fi

# Web is fine — clear any previous degraded flag so the signal is stateful.
rm -f "$FLAG" 2>/dev/null

# #299: fetch and source-aware-parse the arXiv /new listings ONCE, here, before
# the agent wakes. This gate is the real pre-agent code path for the research
# stage, which has only the web+file toolsets and therefore cannot fetch a
# listing itself. The JSONL below is what the skill reads INSTEAD of pushing the
# listing through the generic web extractor — that extractor returns ~200 bytes
# and no paper ids for a listing page, which is why two consecutive cycles had
# to declare "abstracts only".
#
# Reconciliation is asserted in-stage (--assert-reconcile): the parsed per-
# category counts must equal the page's own /new block totals. On mismatch we
# discard the parse, drop a reason sidecar and continue with the documented
# extractor fallback rather than proceeding on a silent partial parse.
ARXIV_RAW_DIR="$RESEARCH_DIR/raw"
ARXIV_JSONL="$ARXIV_RAW_DIR/$DATE.jsonl"
ARXIV_ERR="$ARXIV_RAW_DIR/$DATE.error.txt"
ARXIV_PROBE="$SCRIPT_DIR/evolution_arxiv_listing.py"
PYBIN="${HERMES_PYTHON:-python3}"

if [ -f "$ARXIV_PROBE" ] && command -v "$PYBIN" >/dev/null 2>&1; then
    mkdir -p "$ARXIV_RAW_DIR"
    if "$PYBIN" "$ARXIV_PROBE" \
        --categories "${EVOLUTION_ARXIV_CATEGORIES:-cs.AI,cs.LG,cs.CL}" \
        --out "$ARXIV_JSONL" \
        --assert-reconcile \
        >"$ARXIV_RAW_DIR/.probe.log" 2>&1; then
        rm -f "$ARXIV_ERR" 2>/dev/null
        echo "evolution research web-gate: arXiv listings parsed -> $ARXIV_JSONL ($(wc -l <"$ARXIV_JSONL" | tr -d ' ') records, ids+abstracts)"
    else
        _rc=$?
        rm -f "$ARXIV_JSONL" 2>/dev/null
        {
            echo "arXiv listing probe FAILED for $DATE at $STAMP (exit $_rc)."
            echo "The parsed listing was DISCARDED — no partial parse is trusted."
            echo "Fallback: read the listings with web_extract (generic extractor),"
            echo "and state in the report that ids/abstracts may not survive it."
            echo "--- probe output ---"
            cat "$ARXIV_RAW_DIR/.probe.log" 2>/dev/null
        } >"$ARXIV_ERR"
        cat "$ARXIV_ERR"
    fi
else
    echo "evolution research web-gate: arXiv listing probe unavailable ($ARXIV_PROBE) — research must use the web_extract fallback"
fi

# --- GHSA advisories: certify COVERAGE, not the row count (#480) --------------
#
# ``gh api "/advisories?published=...&per_page=100"`` is newest-first and hard-caps
# at 100 rows, so a dense publish window returns a sliver of the span asked for
# while looking exactly like a healthy page — same row count, same shape, no
# truncation marker. Measured 2026-12-01: a 24.8 h request covered 2.97 h; six
# hours earlier the identical query covered 10 seconds. The sweep treats the cap as
# truncation until the span proves otherwise and emits a sidecar naming its gaps.
# INCOMPLETE is a reportable outcome; it is NOT a probe failure.
ADVISORY_RAW_DIR="$RESEARCH_DIR/raw"
ADVISORY_JSON="$ADVISORY_RAW_DIR/$DATE-advisories.json"
ADVISORY_ERR="$ADVISORY_RAW_DIR/$DATE-advisories.error.txt"
ADVISORY_SWEEP="$SCRIPT_DIR/evolution_advisory_sweep.py"

if [ -f "$ADVISORY_SWEEP" ] && command -v "$PYBIN" >/dev/null 2>&1; then
    mkdir -p "$ADVISORY_RAW_DIR"
    if "$PYBIN" "$ADVISORY_SWEEP" \
        --hours "${EVOLUTION_ADVISORY_HOURS:-24}" \
        --out "$ADVISORY_JSON" \
        >"$ADVISORY_RAW_DIR/.advisory.log" 2>&1; then
        rm -f "$ADVISORY_ERR" 2>/dev/null
        echo "evolution research web-gate: advisory sweep -> $ADVISORY_JSON"
        cat "$ADVISORY_RAW_DIR/.advisory.log"
    else
        _rc=$?
        rm -f "$ADVISORY_JSON" 2>/dev/null
        {
            echo "Advisory sweep FAILED for $DATE at $STAMP (exit $_rc)."
            echo "Advisory coverage is UNKNOWN for this window — do NOT report the feed as swept."
            echo "Fallback: query gh api /advisories by hand and state the span you actually covered."
            echo "--- probe output ---"
            cat "$ADVISORY_RAW_DIR/.advisory.log" 2>/dev/null
        } >"$ADVISORY_ERR"
        cat "$ADVISORY_ERR"
    fi
else
    echo "evolution research web-gate: advisory sweep unavailable ($ADVISORY_SWEEP) — report advisory coverage as UNKNOWN."
fi

# Fall through to the standard write-access gate, which prints its own status
# line(s) and the final {"wakeAgent": true|false} JSON.
if [ -f "$SCRIPT_DIR/evolution_access_gate.sh" ]; then
    # shellcheck disable=SC1090
    ( source "$SCRIPT_DIR/evolution_access_gate.sh" )
    exit 0
fi

echo "evolution research web-gate: web OK ($_results) but evolution_access_gate.sh not found — cannot confirm write access, not waking" >&2
echo '{"wakeAgent": false}'
