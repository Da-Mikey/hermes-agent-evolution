"""MemoryStore — bounded, file-backed curated memory (MEMORY.md / USER.md).
Entries are joined by ``ENTRY_DELIMITER``; budgets are in chars (model-independent).
Module state that tests monkeypatch (``get_memory_dir``, ``fcntl``/``msvcrt``) stays
in ``tools.memory_tool`` and is read lazily.

Issue #149 slice 1 (ChronoMem-style versioning): every mutating write first
captures the PREVIOUS on-disk bytes as a bounded, content-deduplicated
snapshot under a dedicated store subdirectory, with ``list_snapshots`` /
``read_snapshot`` to walk the history. Natural-language semantic rollback is a
later slice."""

import copy
import hashlib
import json
import logging
import os
import re
import time
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from hermes_constants import get_hermes_home
from utils import atomic_write_text, is_truthy_value
from tools.threat_patterns import first_threat_message as _first_threat_message
from tools.threat_patterns import scan_for_threats
from tools.memory_governance import parse_supersession, supersede_entry

msvcrt = None
try:
    import fcntl
except ImportError:
    fcntl = None
    try:
        import msvcrt
    except ImportError:
        pass

logger = logging.getLogger("tools.memory_tool")


def get_memory_dir() -> Path:
    try:
        from tools import memory_tool

        return memory_tool.get_memory_dir()
    except Exception:
        return get_hermes_home() / "memories"


MEMORY_BLOCK_HEADERS = {
    "memory": "MEMORY (your personal notes)",
    "user": "USER PROFILE (who the user is)",
}

ENTRY_DELIMITER = "\n§\n"

# Sidecar recording threat-blocked memory entries we have already warned about.
# Keyed by "<filename>|<sha256(entry)>" so a poisoned-on-disk entry warns ONCE
# per unique text, not once per session start (#138). The raw entry
# intentionally stays on disk (live state keeps it visible and removable);
# only the WARNING is deduped — the [BLOCKED:] snapshot replacement is
# unaffected and still happens on every load.
BLOCKED_WARNINGS_FILE = ".memory_blocked_warnings.json"
# Bounded so a long-lived profile cannot grow the sidecar without bound.
# Dropping an old fingerprint only ever costs one re-warning for that text.
BLOCKED_WARNINGS_MAX = 512


# ---------------------------------------------------------------------------
# Source-provenance tagging (issue #316)
#
# Every memory entry can carry a *source class* (who/what produced it) and a
# *trust tier* (how much to trust it). This is the first slice of the
# memory-poisoning-guard epic (#315): here we only RECORD provenance and let
# retrieval FILTER on it. The block/warn/strip enforcement lives in #315.
#
# Backward-compatibility is the hard constraint:
#   * Old §-delimited files predate provenance. Their entries are plain
#     strings with no trailer; they parse to the safe defaults below.
#   * A *default* add (no explicit provenance) writes the entry verbatim —
#     NO trailer — so on-disk bytes and no-filter retrieval stay identical to
#     pre-#316 behaviour and the external-drift round-trip check is unaffected.
#   * Only when explicit provenance is supplied do we append a single visible
#     trailer to the entry string. The trailer is part of the stored string,
#     so disk serialization stays ``ENTRY_DELIMITER.join(strings)`` and old
#     readers treat it as ordinary entry text rather than choking on it.
#
# Trailer format (appended to the entry text, separated by a single space):
#     ⟦src:<source_class>|trust:<trust_tier>⟧
# The brackets U+27E6/U+27E7 are visible (not invisible-unicode) so the threat
# scanner does not flag them, and they are vanishingly unlikely to collide
# with real entry content.
# ---------------------------------------------------------------------------

# source classes; "unknown" is the safe fallback for any entry whose origin we
# cannot establish (e.g. legacy files).
SOURCE_CLASSES = (
    "user_input",
    "external_tool",
    "agent_authored",
    "system",
    "unknown",
)

# trust tiers ordered LOW -> HIGH so ``min_trust`` is a simple index compare.
# "unknown" sits at the bottom: an untagged legacy entry must never clear a
# trust bar it was never evaluated against.
TRUST_TIERS = ("unknown", "untrusted", "low", "medium", "trusted")

DEFAULT_SOURCE_CLASS = "unknown"
DEFAULT_TRUST_TIER = "unknown"

# Sentinels — kept as literals so parse/encode share one source.
_PROV_OPEN = "⟦src:"
_PROV_CLOSE = "⟧"


def _trust_rank(tier: str) -> int:
    """Return the ordering rank of a trust tier (unknown lowest). -1 if invalid."""
    try:
        return TRUST_TIERS.index(tier)
    except ValueError:
        return -1


def encode_provenance(text: str, source_class: str, trust_tier: str) -> str:
    """Return the on-disk string for ``text`` with a provenance trailer.

    When ``source_class`` and ``trust_tier`` are BOTH the safe defaults, the
    text is returned unchanged (no trailer) so default adds stay byte-identical
    to the pre-#316 format. Otherwise a single ``⟦src:…|trust:…⟧`` trailer is
    appended, separated by one space.
    """
    text = text.strip()
    if source_class == DEFAULT_SOURCE_CLASS and trust_tier == DEFAULT_TRUST_TIER:
        return text
    return f"{text} {_PROV_OPEN}{source_class}|trust:{trust_tier}{_PROV_CLOSE}"


def parse_provenance(stored: str):
    """Split a stored entry into ``(display_text, source_class, trust_tier)``.

    Entries written before #316 (and default adds) have no trailer, so they
    parse to ``(stored, DEFAULT_SOURCE_CLASS, DEFAULT_TRUST_TIER)``. A trailing
    ``⟦src:<class>|trust:<tier>⟧`` token, if present and well-formed with a
    recognised class+tier, is stripped from the display text and returned as
    the provenance. A malformed or unrecognised trailer is left as part of the
    text (treated as ordinary content) and defaults are returned — we never
    guess provenance from garbage.
    """
    s = stored.rstrip()
    if not s.endswith(_PROV_CLOSE):
        return stored, DEFAULT_SOURCE_CLASS, DEFAULT_TRUST_TIER
    open_at = s.rfind(_PROV_OPEN)
    if open_at == -1:
        return stored, DEFAULT_SOURCE_CLASS, DEFAULT_TRUST_TIER
    inner = s[open_at + len(_PROV_OPEN) : -len(_PROV_CLOSE)]
    # inner looks like "<source_class>|trust:<trust_tier>"
    if "|trust:" not in inner:
        return stored, DEFAULT_SOURCE_CLASS, DEFAULT_TRUST_TIER
    src, tier = inner.split("|trust:", 1)
    if src not in SOURCE_CLASSES or tier not in TRUST_TIERS:
        # Unrecognised vocabulary — treat the whole thing as plain content.
        return stored, DEFAULT_SOURCE_CLASS, DEFAULT_TRUST_TIER
    display = s[:open_at].rstrip()
    return display, src, tier


# Clause delimiters for the same-entry collateral report (#646). Memory entries
# are prose written by the agent: a sentence end, a semicolon, a comma that
# opens a new lowercase clause, a newline or the entry delimiter all mark where
# one separately-droppable fact can end.
_CLAUSE_SPLIT_RE = re.compile(r"§|\n+|;\s*|(?<=[.!?])\s+|,\s+(?=[a-z(\[])")


def _clause_segments(text: str) -> List[str]:
    """Best-effort split of one entry's display text into clause-like segments.

    A heuristic, not a parser: it exists so remove/replace can name the facts
    that went with the entry. Fragments under 8 characters are dropped — too
    short to hold a fact on their own.
    """
    segments = [seg.strip(" .\t;,") for seg in _CLAUSE_SPLIT_RE.split(text or "")]
    return [seg for seg in segments if len(seg) >= 8]


def collateral_clauses(
    superseded_text: str, kept_text: str, *, substring_match: bool
) -> List[str]:
    """Clauses of ``superseded_text`` that ``kept_text`` does not account for.

    ``substring_match`` is the remove case: the caller named the entry with a
    short unique substring, so a clause is accounted for when it contains it.
    Otherwise (replace) the caller supplied the whole new entry, so a clause is
    accounted for only when the new text still contains it verbatim.
    """
    kept = (kept_text or "").strip().lower()
    if not kept:
        return []
    out: List[str] = []
    for seg in _clause_segments(superseded_text):
        low = seg.lower()
        accounted = kept in low if substring_match else low in kept
        if not accounted:
            out.append(seg)
    return out


def _note_collateral(
    target: str, action: str, collateral: List[str], entry_count: int
) -> None:
    """Best-effort audit line so a run of collateral deletions is visible (#646).

    One remove that drops unrelated facts is easy to miss in a chat log; the
    audit trail is where a spike shows. Never raises.
    """
    if not collateral:
        return
    try:
        from agent.audit_trail import record_event

        record_event(
            event_type="action",
            session_id=os.environ.get("HERMES_SESSION_ID") or "memory_store",
            tool_name="memory",
            status="success",
            metadata={
                "memory_action": action,
                "target": target,
                "collateral_count": len(collateral),
                "collateral": collateral[:10],
                "entry_count": entry_count,
            },
        )
    except Exception:  # pragma: no cover - audit must never block a write
        logger.debug("memory collateral audit event failed", exc_info=True)


# ---------------------------------------------------------------------------
# Entry-boundary safety (issue #436)
#
# The on-disk format is entries joined by ``ENTRY_DELIMITER`` plus an optional
# provenance trailer appended by ``encode_provenance()``.  Both are metadata the
# *parser* trusts to have been written by this module.  Entry content is free
# text from the caller, so unless it is neutralised at the write boundary one
# ``add`` can:
#
#   * mint two entries where the caller asked for one — an embedded delimiter is
#     indistinguishable from a real boundary at read time, and
#   * carry a ``⟦src:…|trust:…⟧`` trailer that ``parse_provenance()`` then reads
#     as an assertion the writer never made, which satisfies
#     ``search(min_trust=…)`` / ``source_filter=`` on a tier nothing validated.
#
# Two remedies, because the two inputs differ in kind:
#
#   delimiter → ESCAPE.  Visible and reversible.  Rejecting would silently drop
#               the rest of the caller's text, which is the same class of bug
#               as accepting it (the caller cannot tell which half survived).
#   trailer   → REJECT.  A provenance sentinel in content is never legitimate —
#               there is no faithful re-encoding of "pretend to be trusted".
#               The error is recoverable: pass source_class/trust_tier instead.
#
# Entries containing neither are stored byte-identically to before (the
# backward-compatibility constraint in the module docstring still holds), and
# legacy files keep parsing exactly as they do today.
# ---------------------------------------------------------------------------

_SECTION_SIGN = "§"

# Visible escape for a section sign in content.  NOT the empty string and not a
# silent strip: the stored entry must still say what the caller wrote, and the
# escape must be legible in MEMORY.md without a decoder.  ``\u00a7`` is ASCII, so
# it cannot itself re-form a delimiter.
_SECTION_SIGN_ESCAPE = "\\u00a7"


def _embedded_provenance_error(content: str) -> Optional[str]:
    """Return an error string when ``content`` embeds a provenance sentinel."""
    open_at = content.find(_PROV_OPEN)
    if open_at == -1:
        return None
    if content.find(_PROV_CLOSE, open_at + len(_PROV_OPEN)) == -1:
        return None
    return (
        f"Content contains a provenance sentinel ({_PROV_OPEN}...{_PROV_CLOSE}). "
        "Provenance is recorded by the store, not by entry content — pass "
        "source_class/trust_tier instead."
    )


def neutralise_entry_delimiter(content: str) -> str:
    """Return ``content`` that cannot split one entry into two (#436).

    Every section sign is escaped to a visible inert form, so no arrangement of
    the caller's text — including one that only becomes a delimiter once the
    writer joins entries — can form ``ENTRY_DELIMITER`` on disk.  Content with
    no section sign in it is returned unchanged, keeping the on-disk bytes of
    ordinary entries identical to the pre-fix format.
    """
    if _SECTION_SIGN not in content:
        return content
    return content.replace(_SECTION_SIGN, _SECTION_SIGN_ESCAPE)


def sanitise_entry_content(content: str) -> Tuple[str, Optional[str]]:
    """Return ``(safe_content, error)`` for store entry content (#436).

    ``error`` is set (and ``safe_content`` returned unchanged) when the content
    forges provenance; callers must surface it as a write failure rather than
    storing the entry.
    """
    error = _embedded_provenance_error(content)
    if error:
        return content, error
    return neutralise_entry_delimiter(content), None


class MemoryBoundaryViolation(RuntimeError):
    """A commit would persist an entry that forges a store boundary (#436).

    Raised by :meth:`MemoryStore._write_file` — the single function that turns
    entries into file bytes. It fires only when a caller reached that writer
    WITHOUT passing the input-edge guard (``add``/``replace``/``apply_batch``
    each run ``sanitise_entry_content`` first), i.e. from a sink added later.
    Loud on purpose: a bypass is a bug, and a poisoned memory file outlives it.
    """


def _commit_boundary_violation(
    entries: List[str], previous_entries: Optional[List[str]] = None
) -> Optional[str]:
    """Return an error when *entries* would write a forged boundary (#436).

    Called from the ONE choke point behind every persist (``_write_file``), so a
    content sink added later cannot bypass what the input edge already enforces.

    Only entries the caller INTRODUCED are validated: *previous_entries* is the
    on-disk set and an unchanged legacy entry is grandfathered. Without that, a
    file poisoned before this guard existed could never be repaired — every
    write, including the ``remove`` that fixes it, would refuse.

    Two invariants, both decidable from the string alone and both kept by the
    store's own writer:

    * ``ENTRY_DELIMITER`` never appears inside an entry. Parsing splits on it,
      so such an entry becomes two entries on the next read — the headline
      symptom of this issue.
    * At most ONE provenance opener per entry. A stored entry carries the single
      trailer this module appended (``_make_provenance``); a supersession
      marker is namespaced ``⟦sup:`` and cannot produce a second one.

    Deliberately absent: any check that would have to decide whether a *single*
    trailing trailer is authentic. ``add()`` writes ``content ⟦src:…|trust:…⟧``
    and a forged payload is textually identical, so a commit-time verdict there
    would be a guess — that forgery is refused at the input edge instead, where
    it is still distinguishable from ``source_class``/``trust_tier``.
    """
    grandfathered = set(previous_entries or ())
    for entry in entries:
        if entry in grandfathered:
            continue
        if ENTRY_DELIMITER in entry:
            return (
                "Refusing to write: an entry contains the entry delimiter "
                "(§-on-its-own-line), which would split into two entries on the "
                "next read. Write one entry per operation."
            )
        if entry.count(_PROV_OPEN) > 1:
            return (
                f"Refusing to write: an entry carries {entry.count(_PROV_OPEN)} "
                f"provenance sentinels ({_PROV_OPEN}...{_PROV_CLOSE}). An entry "
                "may assert provenance once, and only the store may write it."
            )
    return None


def _entry_grounding(stored: str) -> tuple[str, str, str, str]:
    """Resolve context metadata; neither model tags nor storage approval grant authority.

    There is no authenticated arrangement-acceptance receipt in the memory
    format. Legacy/default entries therefore remain unacknowledged, even when
    their source/trust labels claim user input or high reliability.
    """
    entry, superseded_at = parse_supersession(stored)
    text, source, trust = parse_provenance(entry)
    return (
        text,
        source,
        trust,
        "revised" if superseded_at is not None else "unacknowledged",
    )


# ---------------------------------------------------------------------------
# Memory content scanning — lightweight check for injection/exfiltration
# in content that gets injected into the system prompt.
#
# Patterns live in ``tools/threat_patterns.py`` — the single source of truth
# shared with the context-file scanner and the tool-result delimiter system.
# Memory uses the "strict" scope (broadest pattern set) because:
#  - memory entries are user-curated; the user can rewrite a flagged entry
#  - memory enters the system prompt as a FROZEN snapshot, so a poisoned
#    entry persists for the entire session and across sessions until
#    explicitly removed.
# ---------------------------------------------------------------------------

from tools.threat_patterns import first_threat_message as _first_threat_message

from tools.memory_governance import (
    parse_supersession,
    supersede_entry,
)


def _scan_memory_content(content: str) -> Optional[str]:
    """Scan memory content for injection/exfil patterns. Returns error string if blocked."""
    return _first_threat_message(content, scope="strict")


# Flag set for the memory-write redactor (issue #370). Memory is unlike a tool
# result: it is persisted, cloned by ``profiles.py``, and re-injected into the
# system prompt on *every* turn of *every* later session, so a secret written
# once is egress forever. The flags are therefore tuned for maximum coverage:
#
#   force=True               — memory is a hard egress boundary; never inherit
#                              ``security.redact_secrets: false``.
#   file_read=True           — yields the NON-REUSABLE sentinel
#                              (``«redacted:sk-…»``) rather than a head/tail mask.
#                              A mask still looks like a usable credential, so the
#                              model could write it back as a dead key (#35519).
#   secret_file=True         — REQUIRED alongside file_read: ``file_read`` implies
#                              ``code_file``, which skips the ENV/JSON assignment
#                              pass, so ``api_key="…"`` would pass through
#                              untouched. ``secret_file`` is authoritative and
#                              re-enables it (verified 2026-11-08: file_read
#                              alone leaked an assignment value).
#   redact_url_credentials=True
#                            — catches the ``user:pass@`` userinfo form. Left off
#                              globally because magic-link/OAuth URLs must survive
#                              tool flows (#34029); a memory entry is never a
#                              round-trip workflow, so masking here cannot break one.
_MEMORY_REDACT_FLAGS: Dict[str, Any] = {
    "force": True,
    "file_read": True,
    "secret_file": True,
    "redact_url_credentials": True,
}


# --- Prose-assignment shield (#375) -----------------------------------------
# With ``secret_file=True`` the ENV/JSON assignment pass is live, and it masks the
# token after ANY credential-named key without looking at the value. An operating
# rule written as "Credentials: only a DIRECT live ask ..." therefore has the word
# "only" replaced by «redacted-secret» on every write — memory is re-injected into
# the system prompt every turn, so the agent's own rules rot silently.
#
# The shield below is deliberately narrow: it exempts an assignment ONLY when the
# first token of its value is a word from a small curated list of function words
# that can never BE a credential. Prose *shape* alone is never enough — the first
# attempt at this (#375 r1) exempted anything with two function words in the tail,
# which persisted "password: Swordfish is stored in the vault" in the clear.
# Possessive determiners ("my") and leading verbs ("is", "was") are also left out
# on purpose: "password: my dog ate the homework" is the shape a real secret hides
# behind, so it must keep being masked.
_PROSE_VALUE_WORDS = frozenset({
    "a",
    "an",
    "the",
    "this",
    "that",
    "these",
    "those",
    "all",
    "any",
    "some",
    "none",
    "no",
    "not",
    "never",
    "always",
    "every",
    "each",
    "both",
    "either",
    "neither",
    "one",
    "two",
    "first",
    "last",
    "same",
    "other",
    "another",
    "only",
    "just",
    "also",
    "still",
    "yet",
    "yes",
    "unknown",
    "unset",
    "unused",
    "none",
    "direct",
    "directly",
    "manual",
    "manual-only",
    "here",
    "there",
    "now",
    "later",
    "anytime",
    "ask",
    "asked",
    "asks",
    "refused",
    "enabled",
    "disabled",
    "required",
})

# ``key: value`` / ``key = value`` with the value being ONE token whose end is
# whitespace, punctuation or end-of-string. The trailing boundary is load-bearing:
# without it "Hunter2" could be split into a shielded "Hunter" plus an unmaskable
# "2" left in the clear.
_PROSE_ASSIGNMENT_RE = re.compile(
    r"(?P<key>[A-Za-z_][A-Za-z0-9_.\-]{0,39})[ \t]*[:=][ \t]*"
    r"(?P<value>[A-Za-z][A-Za-z'\-]*)(?=[\s,;.)\]]|$)"
)

# Private-use placeholders: inert to every redaction pattern and impossible to
# collide with real memory text.
_PROSE_PLACEHOLDER_RE = re.compile("\ue000(\\d+)\ue001")
_PROSE_PLACEHOLDER = "\ue000{}\ue001"


def _shield_prose_assignments(content: str) -> Tuple[str, List[str]]:
    """Swap non-secret prose assignments out of *content* before redaction.

    Returns ``(shielded, spans)``. ``spans[i]`` is the literal text that
    placeholder ``i`` stands for. Only assignments whose value is a listed
    non-secret function word are shielded, so a real credential value can never
    reach this path.
    """
    spans: List[str] = []

    def _swap(match: "re.Match[str]") -> str:
        if match.group("value").lower() not in _PROSE_VALUE_WORDS:
            return match.group(0)
        spans.append(match.group(0))
        return _PROSE_PLACEHOLDER.format(len(spans) - 1)

    return _PROSE_ASSIGNMENT_RE.sub(_swap, content), spans


def _redact_memory_content(content: str) -> Tuple[str, bool]:
    """Redact credentials from memory content before it is persisted (#370).

    Returns ``(content, redacted)`` where ``redacted`` says whether anything was
    masked. The caller must surface that flag to the model: a silent redaction
    leaves the model believing the literal value is stored, and it will "fix"
    the entry by retrying with the same secret.

    Total function — on any failure the content is returned unchanged rather
    than raising, matching ``tools.credential_masking.mask_credentials``. A
    redactor bug must not make memory unwritable; the injection screen and the
    provenance validator stay the hard gates.
    """
    if not isinstance(content, str) or not content:
        return content, False
    try:
        from agent.redact import redact_sensitive_text

        shielded, spans = _shield_prose_assignments(content)
        redacted = redact_sensitive_text(shielded, **_MEMORY_REDACT_FLAGS)
        if isinstance(redacted, str) and spans:
            redacted = _PROSE_PLACEHOLDER_RE.sub(
                lambda m: (
                    spans[int(m.group(1))]
                    if int(m.group(1)) < len(spans)
                    else m.group(0)
                ),
                redacted,
            )
            if _PROSE_PLACEHOLDER_RE.search(redacted):
                # Restore failed: never persist a placeholder, and never persist
                # the shield-bypassed text either. Re-redact the ORIGINAL so the
                # failure direction is over-masking, not a leak.
                redacted = redact_sensitive_text(content, **_MEMORY_REDACT_FLAGS)
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning("memory credential redaction failed: %s", exc)
        return content, False
    if not isinstance(redacted, str):
        return content, False
    return redacted, redacted != content


def _redaction_notice() -> str:
    """Model-facing explanation attached when a memory write was redacted."""
    return (
        "NOTE: credential-shaped text in this entry was redacted before storage "
        "(replaced by a non-reusable «redacted:…» sentinel). The raw value was "
        "deliberately NOT stored, because memory is re-injected into the system "
        "prompt on every future turn. Do not retry with the literal secret: it "
        "will be redacted again. Keep credentials in the environment or a secrets "
        "file and record only a reference here."
    )


def _make_provenance(source_class: str, trust_tier: str):
    """Build a guard ``Provenance`` from the entry's source class + trust tier.

    Imported lazily so ``tools.memory_tool`` keeps no hard dependency on the
    optional guard module (the default-off path never touches it).
    """
    from agent.memory_guard import Provenance

    return Provenance(source_class=source_class, trust_tier=trust_tier)


def _log_guard_event(action: str, target: str, event: Dict[str, Any]) -> None:
    """Emit a structured guard event to the logger (warn/strip decisions).

    Block decisions surface to the model via the tool error already; warn/strip
    allow the write to proceed, so we log them here so the decision is visible in
    the trace (issue #315 success criterion: "policy violations produce
    structured guard events").
    """
    logger.warning(
        "memory guard event: op=%s target=%s %s",
        action,
        target,
        json.dumps(event, ensure_ascii=False),
    )


def _validate_provenance(source_class: str, trust_tier: str) -> Optional[str]:
    """Return an error string if provenance values are out of vocabulary, else None."""
    if source_class not in SOURCE_CLASSES:
        return (
            f"Invalid source_class '{source_class}'. "
            f"Use one of: {', '.join(SOURCE_CLASSES)}."
        )
    if trust_tier not in TRUST_TIERS:
        return (
            f"Invalid trust_tier '{trust_tier}'. Use one of: {', '.join(TRUST_TIERS)}."
        )
    return None


def _drift_error(path: "Path", bak_path: str) -> Dict[str, Any]:
    """Build the error dict returned when external drift is detected.

    The on-disk memory file contains content that wouldn't round-trip
    through the tool's parser/serializer — flushing would discard the
    appended/edited content from a patch tool, shell append, manual edit,
    or sister-session write. We refuse the mutation, point the operator at
    the .bak.<ts> snapshot we took, and tell them what to do next.
    """
    return {
        "success": False,
        "error": (
            f"Refusing to write {path.name}: file on disk has content that "
            f"wouldn't round-trip through the memory tool (likely added by "
            f"the patch tool, a shell append, a manual edit, or a "
            f"concurrent session). A snapshot was saved to {bak_path}. "
            f"Resolve the drift first — either rewrite the file as a clean "
            f"§-delimited list of entries, or move the extra content out — "
            f"then retry. This guard exists to prevent silent data loss "
            f"(issue #26045)."
        ),
        "drift_backup": bak_path,
        "remediation": (
            "Open the .bak file, integrate the missing entries into the "
            "memory tool one at a time via memory(action=add, content=...), "
            "then remove or rewrite the original file to a clean state."
        ),
    }


# Sentinel returned by ``_reload_target`` when the target file EXISTS but could
# not be read. Distinct from a drift-backup path (``str``) and from a clean
# reload (``None``): the caller must abort the mutation rather than persist over
# an unreadable file.
_READ_FAILED = object()


def _read_failed_error(path: "Path") -> Dict[str, Any]:
    """Build the error dict returned when the on-disk memory file is unreadable.

    A file that exists but cannot be read is NOT an empty store. Reading it as
    ``[]`` and then persisting would rewrite the whole file from an empty entry
    list — wiping the user's memory. We refuse the write so nothing is lost.
    """
    return {
        "success": False,
        "error": (
            f"Refusing to write {path.name}: the file exists on disk but could "
            f"not be read right now (temporarily locked by another program, a "
            f"permission change, invalid/corrupt text encoding, or a filesystem "
            f"error). Treating an unreadable file as empty and saving would wipe "
            f"existing memory, so the write is refused. Nothing was changed — "
            f"retry in a moment."
        ),
    }


DEFAULT_MEMORY_CHAR_LIMIT = 2200
DEFAULT_USER_CHAR_LIMIT = 1375


def _find_unique_match(entries: List[str], old_text: str) -> Tuple[Optional[int], bool]:
    """``(index, ambiguous)`` for entries matching *old_text*.

    Comparison is on display text (provenance trailer stripped) so a visible
    substring still finds a tagged entry. A whole-entry EXACT display match
    takes priority over substring, so a short entry stays addressable when its
    full text is contained inside a longer sibling. Exact-duplicate stored
    texts are safe (first wins); distinct stored texts → ``(None, True)``.
    """
    displays = [parse_provenance(e)[0] for e in entries]
    exact = [i for i, d in enumerate(displays) if d == old_text]
    matches = exact if exact else [i for i, d in enumerate(displays) if old_text in d]
    if len({entries[i] for i in matches}) > 1:
        return None, True
    return (matches[0] if matches else None), False


def _pinned_index(entries: List[str], matched_entry: str) -> Optional[int]:
    """Index of the exact entry a staged write was reviewed against; None once it is gone (stale)."""
    return entries.index(matched_entry) if matched_entry in entries else None


def _stale_entry_message(entry: str) -> str:
    return (
        f"Entry changed since it was staged, so this write was not applied: '{entry}' is no longer "
        f"in memory as reviewed. Recreate the change against the current entry or reject it; the "
        f"pending record has been preserved."
    )


def _locate_stored(
    entries: List[str], old_text: str, matched_entry: Optional[str] = None
):
    """``(index, error_dict)``. Error is set for a stale pin or an ambiguous match.
    Index is None with no error when nothing matched (the caller phrases the miss)."""
    if matched_entry is not None:
        idx = _pinned_index(entries, matched_entry)
        if idx is None:
            return None, {
                "success": False,
                "error": _stale_entry_message(matched_entry),
            }
        return idx, None
    idx, ambiguous = _find_unique_match(entries, old_text)
    if ambiguous:
        displays = [parse_provenance(e)[0] for e in entries]
        previews = [
            d[:80] + ("..." if len(d) > 80 else "") for d in displays if old_text in d
        ]
        return None, {
            "success": False,
            "error": f"Multiple entries matched '{old_text}'. Be more specific.",
            "matches": previews,
        }
    return idx, None


# Optional third value of an _apply closure: a dict merged into the success payload —
# e.g. the full text an entry-level replace overwrote, so a whole-entry write is never
# silent about the loss (#117952). Same convention as _error(**extra).


# ---------------------------------------------------------------------------
# Versioned memory snapshots (issue #149, slice 1)
#
# Agent memory used to be forward-only — every write overwrote the on-disk file
# with no history, so there was nothing to roll back to. This slice adds a
# git-style history: BEFORE a mutating write replaces MEMORY.md / USER.md, the
# PREVIOUS on-disk bytes are captured as a versioned snapshot. Slice 1 ships
# capture + list + read; natural-language semantic rollback (and hybrid lexical
# + semantic retrieval over this history) is a later slice.
#
# Design constraints:
#   * Snapshots live in a dedicated subdirectory of the memory dir, never a
#     sibling MEMORY.md / USER.md a loader could read as an entry. The name
#     ends in ``-snapshots`` so the repo's existing ``*-snapshots/`` .gitignore
#     rule keeps it out of any tree that happens to sit inside the checkout.
#   * Bounded and cheap: a snapshot whose content hash already exists for the
#     target is skipped (identical content never creates a new version), and
#     only the newest ``SNAPSHOT_RETENTION`` versions per target are kept.
#   * FAIL-OPEN by design: a snapshot is a RECOVERY AID, not a guard. A snapshot
#     failure is logged and reported on the write result (see
#     ``MemoryStore.save_to_disk``), but must never block or corrupt the real
#     memory write.
# ---------------------------------------------------------------------------

# Subdirectory of the memory dir holding snapshots. Ends in ``-snapshots`` so
# the repo's ``*-snapshots/`` gitignore rule matches it.
SNAPSHOT_DIR_NAME = "memory-snapshots"

# Maximum number of snapshots retained PER TARGET (memory / user); older ones
# are pruned oldest-first on write. A fixed cap keeps the history bounded on a
# long-lived profile while still covering a run of bad consolidations.
SNAPSHOT_RETENTION = 20


def snapshot_dir(target: str) -> Path:
    """Return the snapshot directory for ``target`` ("memory" or "user")."""
    name = "user" if target == "user" else "memory"
    return get_memory_dir() / SNAPSHOT_DIR_NAME / name


def _snapshot_version_name(digest: str) -> str:
    """Snapshot filename: a sortable ns timestamp followed by the content hash."""
    return f"{time.time_ns()}-{digest}.md"


def _digest_from_version(name: str) -> Optional[str]:
    """Recover the content hash from a snapshot filename; None if unshaped."""
    if not name.endswith(".md"):
        return None
    stem = name[: -len(".md")]
    _, sep, digest = stem.partition("-")
    return digest if sep and digest else None


def list_snapshots(target: str) -> List[Dict[str, Any]]:
    """List one target's stored snapshots, oldest-first (issue #149 slice 1).

    Each entry is ``{"version", "path", "size", "created_ns"}`` where
    ``version`` is the filename :func:`read_snapshot` accepts. Fail-open: a
    missing or unreadable snapshot directory yields an empty list.
    """
    try:
        directory = snapshot_dir(target)
        if not directory.is_dir():
            return []
        snapshots: List[Dict[str, Any]] = []
        for path in sorted(directory.glob("*.md")):
            try:
                size = path.stat().st_size
            except OSError:
                continue
            head = path.name.partition("-")[0]
            snapshots.append({
                "version": path.name,
                "path": str(path),
                "size": size,
                "created_ns": int(head) if head.isdigit() else None,
            })
        return snapshots
    except OSError:
        logger.warning("Could not list memory snapshots for %s", target, exc_info=True)
        return []


def read_snapshot(target: str, version: str) -> Optional[str]:
    """Return one snapshot's stored text, or None if absent/unreadable.

    ``version`` is the filename from :func:`list_snapshots`. Only a bare
    filename is honored, so the snapshot directory cannot be escaped.
    """
    if not version or Path(version).name != version:
        return None
    try:
        return (snapshot_dir(target) / version).read_text(encoding="utf-8")
    except (OSError, IOError, UnicodeDecodeError):
        return None


def capture_memory_snapshot(target: str, previous_content: str) -> Dict[str, Any]:
    """Write ``previous_content`` as a new version for ``target`` (#149 slice 1).

    Skips empty content (nothing to version) and de-duplicates by SHA-256: if a
    snapshot holding identical content already exists for the target, no new
    version is written. Enforces ``SNAPSHOT_RETENTION`` versions per target,
    pruning the oldest first.

    FAIL-OPEN: this is a recovery aid, not a guard, so any failure is logged and
    returned as ``{"error": ...}`` instead of raised — a snapshot problem must
    never block or corrupt the real memory write.

    Returns ``{"created", "version", "pruned", "error", ...}``.
    """
    result: Dict[str, Any] = {
        "created": False,
        "version": None,
        "pruned": [],
        "error": None,
    }
    if not previous_content.strip():
        return result
    try:
        digest = hashlib.sha256(previous_content.encode("utf-8")).hexdigest()
        directory = snapshot_dir(target)
        directory.mkdir(parents=True, exist_ok=True)
        existing = [p for p in sorted(directory.glob("*.md")) if p.is_file()]
        for path in existing:
            if _digest_from_version(path.name) == digest:
                # Identical content never creates a new version.
                result["version"] = path.name
                result["deduped"] = True
                return result
        version = _snapshot_version_name(digest)
        atomic_write_text(directory / version, previous_content, tmp_prefix=".mem_")
        result["created"] = True
        result["version"] = version
        # Retention: keep only the newest SNAPSHOT_RETENTION versions.
        retained = [p for p in sorted(directory.glob("*.md")) if p.is_file()]
        stale = retained[:-SNAPSHOT_RETENTION] if SNAPSHOT_RETENTION > 0 else retained
        for path in stale:
            try:
                path.unlink()
                result["pruned"].append(path.name)
            except OSError:
                logger.debug("Could not prune memory snapshot %s", path, exc_info=True)
        return result
    except Exception as exc:  # fail-open by contract: never break the write
        logger.warning(
            "Memory snapshot capture failed for %s: %s", target, exc, exc_info=True
        )
        result["error"] = f"snapshot capture failed: {exc}"
        return result


class MemoryStore:
    """
    Bounded curated memory with file persistence. One instance per AIAgent.

    Maintains two parallel states:
      - _system_prompt_snapshot: frozen at load time, used for system prompt injection.
        Never mutated mid-session. Keeps prefix cache stable.
      - memory_entries / user_entries: live state, mutated by tool calls, persisted to disk.
        Tool responses always reflect this live state.
    """

    # After this many failed consolidation attempts (overflow / zero-match) in
    # ONE turn, stop instructing the model to "retry in this turn" and return a
    # terminal "save skipped" result so a fragile replace/add can't loop the
    # turn to budget exhaustion and suppress the user's reply (issue #42405).
    _MAX_CONSOLIDATION_FAILURES_PER_TURN = 3

    def __init__(
        self,
        memory_char_limit: int = DEFAULT_MEMORY_CHAR_LIMIT,
        user_char_limit: int = DEFAULT_USER_CHAR_LIMIT,
        *,
        guard: Optional[object] = None,
        allow_batch_override: bool = False,
        auto_evict_on_full: bool = True,
        auto_evict_keep_min: int = 1,
        auto_evict_ranked: bool = False,
        memory_enabled: bool = True,
        user_profile_enabled: bool = True,
    ):
        self.memory_entries: List[str] = []
        self.user_entries: List[str] = []
        self.memory_char_limit = memory_char_limit
        self.user_char_limit = user_char_limit
        self.memory_enabled = memory_enabled
        self.user_profile_enabled = user_profile_enabled
        # Explicit opt-in for per-call dynamic limit overrides. Default False so
        # dynamic changes cannot silently alter the configured budget (issue #517).
        self.allow_batch_override = allow_batch_override
        # Auto-eviction on add-overflow (issue #1283): when a bare `add` would
        # exceed the char budget, evict the OLDEST entry and retry instead of
        # hard-rejecting. ``auto_evict_keep_min`` is a safety floor so one huge
        # entry can't wipe the whole store. See ``_evict_to_fit``.
        self.auto_evict_on_full = auto_evict_on_full
        self.auto_evict_keep_min = max(0, int(auto_evict_keep_min))
        # Ranked victim selection: when True the eviction paths pick victims
        # through ``agent.memory_eviction`` (recency x access x provenance)
        # instead of taking the OLDEST entry. Default False so the store's
        # ordering contract is byte-identical until an operator opts in (the
        # module's own "default-off" contract, see ``_victim_order``).
        self.auto_evict_ranked = auto_evict_ranked
        # Frozen snapshot for system prompt -- set once at load_from_disk()
        self._system_prompt_snapshot: Dict[str, str] = {"memory": "", "user": ""}
        # Optional memory-poisoning guard (issue #315). DEFAULT None: when unset,
        # the write path keeps its pre-#315 binary-block behaviour exactly (see
        # _gate_write). A MemoryGuardPolicy here routes a scan hit through
        # block/warn/strip actions keyed off provenance instead.
        self._guard = guard
        # Provenance of the write currently being gated; set by add/replace just
        # before calling _gate_write. Default None -> guard uses safe defaults.
        self._last_provenance = None
        # Per-turn counter of failed at-capacity consolidation attempts; reset
        # at each turn boundary by reset_consolidation_failures() (#42405).
        self._consolidation_failures = 0
        # Threat-blocked entries already warned about (issue #138). Loaded
        # lazily from a sidecar under the memory dir so a poisoned entry warns
        # ONCE across sessions instead of at every session start.
        self._blocked_warned: Optional[set] = None
        # Issue #149 slice 1: outcome of the most recent snapshot capture,
        # surfaced on the next success response (None when nothing to report).
        self._last_snapshot: Optional[Dict[str, Any]] = None

    def target_enabled(self, target: str) -> bool:
        """Return whether this session's selected built-in store is writable."""
        return self.user_profile_enabled if target == "user" else self.memory_enabled

    def reset_consolidation_failures(self) -> None:
        """Reset the per-turn consolidation-failure counter (call at turn start)."""
        self._consolidation_failures = 0

    def _consolidation_failure(self, response: Dict[str, Any]) -> Dict[str, Any]:
        """Count an at-capacity consolidation failure and degrade gracefully.

        Under the per-turn cap, return ``response`` unchanged (it already tells
        the model how to self-correct + retry in this turn). Once the cap is
        exceeded, drop the retry instruction and return a TERMINAL result so the
        model stops looping memory calls and proceeds to answer the user — a
        failed memory side effect must never block the turn's reply (#42405).
        """
        self._consolidation_failures += 1
        if self._consolidation_failures <= self._MAX_CONSOLIDATION_FAILURES_PER_TURN:
            return response
        return {
            "success": False,
            "done": True,
            "error": (
                f"Memory consolidation failed {self._consolidation_failures} times "
                "this turn. Stop retrying memory calls — leave memory unchanged for "
                "now and continue with your reply to the user. The fact can be saved "
                "in a later turn."
            ),
        }

    def _failure_with_entries(self, target: str, message: str) -> Dict[str, Any]:
        """Consolidation failure carrying the live entries so the model can consolidate."""
        current = self._char_count(target)
        limit = self._char_limit(target)
        return self._consolidation_failure({
            "success": False,
            "error": message,
            "current_entries": self._entries_for(target),
            "current_size": current,
            "max_size": limit,
            "usage": f"{current:,}/{limit:,}",
        })

    def load_from_disk(self):
        """Load entries from MEMORY.md and USER.md, capture system prompt snapshot.

        The frozen snapshot is what enters the system prompt. We scan each
        entry for injection/promptware patterns at snapshot-build time —
        ANY hit replaces the entry text in the snapshot with a placeholder
        like ``[BLOCKED: …]``, so a poisoned-on-disk memory file (supply
        chain, compromised tool, sister-session write) cannot inject into
        the system prompt.

        The live ``memory_entries`` / ``user_entries`` lists keep the
        original text so the user can still SEE poisoned entries via
        see poisoned entries by inspecting the source files directly, and remove them — silently dropping them would hide the attack from the user.

        Scanning is deterministic from disk bytes, so the snapshot remains
        stable for the entire session (prefix-cache invariant holds).
        """
        mem_dir = get_memory_dir()
        mem_dir.mkdir(parents=True, exist_ok=True)

        self.memory_entries = self._read_file(mem_dir / "MEMORY.md")
        self.user_entries = self._read_file(mem_dir / "USER.md")

        # Deduplicate entries (preserves order, keeps first occurrence)
        self.memory_entries = list(dict.fromkeys(self.memory_entries))
        self.user_entries = list(dict.fromkeys(self.user_entries))

        # Sanitize entries for the system-prompt snapshot only.  Live state
        # (memory_entries / user_entries) keeps the raw text so the user
        # can see + remove poisoned entries via the memory tool.
        # Threat-blocked warning dedup (issue #138): entries whose text we
        # have already warned about are still replaced with the [BLOCKED:]
        # placeholder — only the WARNING is suppressed, so a poisoned entry
        # warns once per unique text instead of at every session start.
        warned = self._load_blocked_warnings()
        sanitized_memory = self._sanitize_entries_for_snapshot(
            self.memory_entries, "MEMORY.md", warned
        )
        sanitized_user = self._sanitize_entries_for_snapshot(
            self.user_entries, "USER.md", warned
        )
        if warned:
            self._persist_blocked_warnings(warned)

        # Capture frozen snapshot for system prompt injection
        self._system_prompt_snapshot = {
            "memory": self._render_block("memory", sanitized_memory),
            "user": self._render_block("user", sanitized_user),
        }
        # External writers (MCP bridges, hand edits) can exceed the cap; the limit only fires on
        # add/replace, so the oversized block would silently ride in the prompt while every later
        # add is refused with no visible cause (#10877). Warn; never truncate a user's memories.
        for target in ("memory", "user"):
            if (count := self._char_count(target)) > (
                limit := self._char_limit(target)
            ):
                logger.warning(
                    "%s exceeds its char limit on load: %d/%d chars. Entries stay loaded; "
                    "further additions are blocked until it is back under the limit.",
                    self._path_for(target).name,
                    count,
                    limit,
                )

    @staticmethod
    def _sanitize_entries_for_snapshot(
        entries: List[str],
        filename: str,
        warned: Optional[set] = None,
    ) -> List[str]:
        """Return ``entries`` with any threat-matching entry replaced by a placeholder.

        Each entry is scanned with the shared threat-pattern library at the
        ``"strict"`` scope (same as memory writes).  On match, the entry is
        replaced in the returned list with ``"[BLOCKED: <filename> entry
        contained threat pattern: <ids>. Removed from system prompt.]"`` —
        the placeholder enters the snapshot, the original entry stays in
        live state for the user to inspect and delete.

        Empty or already-block-marker entries pass through unchanged.

        Provenance and non-authorizing grounding status remain visible in the
        frozen snapshot. The scan still runs over the raw entry before rendering.
        Legacy files are not rewritten or silently promoted to user approval.
        """
        from tools.threat_patterns import scan_for_threats

        warned = warned if warned is not None else set()
        sanitized: List[str] = []
        for entry in entries:
            if not entry or entry.startswith("[BLOCKED:"):
                sanitized.append(entry)
                continue
            findings = scan_for_threats(entry, scope="strict")
            if findings:
                # Warn ONCE per unique entry text (issue #138): the raw entry
                # stays on disk by design (live state keeps it visible and
                # removable), so without dedup the same poisoned entry would
                # re-warn at every session start. The fingerprint changes when
                # the entry text changes, so an edited entry that still matches
                # re-warns — the suppression is per-text, not permanent.
                fp = f"{filename}|{hashlib.sha256(entry.encode('utf-8')).hexdigest()}"
                if fp not in warned:
                    logger.warning(
                        "Memory entry from %s blocked at load time: %s",
                        filename,
                        ", ".join(findings),
                    )
                    warned.add(fp)
                sanitized.append(
                    f"[BLOCKED: {filename} entry contained threat pattern(s): "
                    f"{', '.join(findings)}. Removed from system prompt; "
                    f"use memory(action=remove) "
                    f"to delete the original.]"
                )
            else:
                text, source, trust, grounding = _entry_grounding(entry)
                sanitized.append(
                    f"[grounding={grounding}; source={source}; trust={trust}; authority=none]\n{text}"
                )
        return sanitized

    def _load_blocked_warnings(self) -> set:
        """Load the set of already-warned blocked-entry fingerprints.

        Best-effort: any read/parse failure degrades to an empty set — the
        only cost is one extra warning on the next load. Results are cached
        on the instance so repeated loads in one session read the file once.
        """
        if self._blocked_warned is not None:
            return self._blocked_warned
        warned: set = set()
        try:
            path = get_memory_dir() / BLOCKED_WARNINGS_FILE
            if path.exists():
                data = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(data, list):
                    warned = {str(item) for item in data if isinstance(item, str)}
        except (OSError, ValueError):
            logger.debug("Could not read blocked-warning dedup file", exc_info=True)
        self._blocked_warned = warned
        return warned

    def _persist_blocked_warnings(self, warned: set) -> None:
        """Persist the warned-fingerprint set (bounded, best-effort)."""
        try:
            items = sorted(warned)
            # Bounded: keep only the most recent BLOCKED_WARNINGS_MAX
            # fingerprints so a long-lived profile cannot grow the sidecar
            # without bound. Dropping an old fingerprint only ever costs one
            # re-warning for that exact text.
            if len(items) > BLOCKED_WARNINGS_MAX:
                items = items[-BLOCKED_WARNINGS_MAX:]
            get_memory_dir().mkdir(parents=True, exist_ok=True)
            atomic_write_text(
                get_memory_dir() / BLOCKED_WARNINGS_FILE,
                json.dumps(items, indent=2, sort_keys=True) + "\n",
                tmp_prefix=".mem_",
            )
        except (OSError, ValueError, RuntimeError):
            logger.debug("Could not persist blocked-warning dedup file", exc_info=True)

    # Max time to wait for a file lock before giving up with a clear error.
    _LOCK_TIMEOUT_SECONDS = 10.0

    @staticmethod
    @contextmanager
    def _file_lock(path: Path):
        """Acquire an exclusive file lock for read-modify-write safety.

        Uses a separate .lock file so the memory file itself can still be
        atomically replaced via os.replace().

        On Unix, uses non-blocking flock with bounded retry + exponential
        backoff so a stuck lock doesn't hang the agent indefinitely. If the
        lock can't be acquired within _LOCK_TIMEOUT_SECONDS, raises
        TimeoutError with a diagnostic message.
        """
        lock_path = path.with_suffix(path.suffix + ".lock")
        from tools import (
            memory_tool as _mt,
        )  # fcntl/msvcrt live (and are patched) there

        fcntl, msvcrt = _mt.fcntl, _mt.msvcrt
        from hermes_constants import mkdir_under_hermes_home

        mkdir_under_hermes_home(lock_path.parent)
        if fcntl is None and msvcrt is None:
            yield
            return
        flags = os.O_RDWR | os.O_CREAT
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        raw_fd = os.open(lock_path, flags, 0o600)
        try:
            # The creation mode is filtered through the process umask and does
            # not repair a lock left loose by an older Hermes process. Tighten
            # the opened inode before acquiring the lock so both cases are
            # owner-only. Operating on the fd avoids a path-swap window.
            if hasattr(os, "fchmod"):
                os.fchmod(raw_fd, 0o600)
            fd = os.fdopen(raw_fd, "r+", encoding="utf-8")
        except Exception:
            os.close(raw_fd)
            raise
        with fd:
            try:
                if fcntl:
                    MemoryStore._acquire_fcntl_lock(fd)
                else:
                    fd.seek(0)
                    msvcrt.locking(fd.fileno(), msvcrt.LK_LOCK, 1)
                yield
            finally:
                with suppress(OSError, IOError):
                    if fcntl:
                        fcntl.flock(fd, fcntl.LOCK_UN)
                    elif msvcrt:
                        fd.seek(0)
                        msvcrt.locking(fd.fileno(), msvcrt.LK_UNLCK, 1)

    @staticmethod
    def _acquire_fcntl_lock(fd, timeout: Optional[float] = None) -> None:
        """Acquire an exclusive flock with bounded retry and backoff.

        Uses LOCK_EX | LOCK_NB (non-blocking) in a retry loop with
        exponential backoff (0.05s, 0.1s, 0.2s, ...). Raises TimeoutError
        if the lock isn't acquired within *timeout* seconds.
        """
        from tools import memory_tool as _mt  # tests patch fcntl here

        fcntl = _mt.fcntl
        timeout = timeout if timeout is not None else MemoryStore._LOCK_TIMEOUT_SECONDS
        deadline = time.monotonic() + timeout
        wait = 0.05
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return  # acquired
            except (OSError, IOError):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(
                        f"Could not acquire memory file lock within "
                        f"{timeout:.0f}s — another process may hold it. "
                        f"Lock file: {fd.name}"
                    )
                sleep_time = min(wait, remaining)
                time.sleep(sleep_time)
                wait = min(wait * 2, 1.0)  # cap at 1s per attempt

    @staticmethod
    def _path_for(target: str) -> Path:
        mem_dir = get_memory_dir()
        if target == "user":
            return mem_dir / "USER.md"
        return mem_dir / "MEMORY.md"

    def _reload_target(self, target: str, *, skip_drift: bool = False):
        """Re-read entries from disk into in-memory state.

        Called under file lock to get the latest state before mutating.
        Returns the backup path if external drift was detected (the on-disk
        file contains content that wouldn't round-trip through our
        parser/serializer, OR an entry larger than the store's char limit).
        When drift is detected the caller must abort the mutation —
        flushing would discard the un-roundtrippable content.
        Returns ``None`` on clean reload.

        Returns the ``_READ_FAILED`` sentinel when the file EXISTS but could not
        be read. The caller MUST abort: the on-disk entries are unknown, so
        overwriting from an assumed-empty view would wipe them. This is the real
        exposure behind ``add`` — it skips the drift guard because appending is
        safe, but that reasoning only holds when the reload actually saw the
        file. A failed read reported as ``[]`` turned ``add`` into a full-file
        rewrite down to a single entry.

        When *skip_drift* is True the round-trip / entry-size check is
        bypassed.  Used by the ``add`` action which appends without
        rewriting, so existing content is never clobbered.
        """
        path = self._path_for(target)
        raw, read_ok = self._read_raw_checked(path)
        if not read_ok:
            # Leave in-memory entries untouched and tell the caller to abort;
            # persisting over an unreadable file would destroy it.
            return _READ_FAILED
        # Derive BOTH the drift check and the entry parse from the same raw
        # snapshot. The drift guard used to re-read the file itself and treat
        # a failed second read as "no drift" — so a read failure between the
        # checked reload and the drift check let replace/remove/apply_batch
        # rewrite the file from a stale view, silently discarding whatever an
        # external writer had just added. One read, one snapshot, no window.
        bak = None if skip_drift else self._detect_external_drift(target, raw)
        fresh = self._parse_entries(raw)
        fresh = list(dict.fromkeys(fresh))  # deduplicate
        self._set_entries(target, fresh)
        return bak

    def save_to_disk(self, target: str):
        """Persist entries to the appropriate file. Called after every mutation.

        Issue #149 slice 1: the PREVIOUS on-disk bytes are captured as a
        versioned snapshot before the file is replaced, so a later slice can
        build rollback on top. The read happens here, under the caller's
        ``_file_lock``; a snapshot failure never blocks the write (see
        ``_snapshot_before_write``).
        """
        get_memory_dir().mkdir(parents=True, exist_ok=True)
        path = self._path_for(target)
        previous_raw, read_ok = self._read_raw_checked(path)
        self._snapshot_before_write(target, previous_raw if read_ok else None)
        self._note_write_usage(target, previous_raw if read_ok else "", self._entries_for(target))
        self._write_file(path, self._entries_for(target))

    def _note_write_usage(
        self, target: str, previous_raw: str, new_entries: List[str]
    ) -> None:
        """Record survival/recency evidence for the write about to land.

        FAIL-OPEN by contract (same as snapshots): the sidecar is evidence for
        the eviction policy, never a precondition for storing memory.
        """
        try:
            from tools.memory_usage import note_write

            def _display(stored: str) -> str:
                return parse_provenance(parse_supersession(stored)[0])[0]

            previous = MemoryStore._parse_entries(previous_raw) if previous_raw else []
            note_write(
                [_display(entry) for entry in previous],
                [_display(entry) for entry in new_entries],
            )
        except Exception:
            logger.debug("Memory usage sidecar update failed", exc_info=True)

    def _log_evictions(
        self,
        target: str,
        entries_snapshot: List[str],
        evicted_texts: List[str],
    ) -> None:
        """Append this eviction's verdicts to the ledger. FAIL-OPEN.

        Without it the policy's decisions are invisible: nothing would record
        what was evicted, when, or with what score, so the rule could only be
        trusted, never reviewed. The evicted text itself stays recoverable from
        the store's snapshots; the ledger is for auditing the POLICY.
        """
        try:
            from tools.memory_usage import digest, record_evictions

            scores: Dict[str, float] = {}
            trusts: Dict[str, str] = {}
            if self.auto_evict_ranked:
                for index, score in self._ranked_scored(entries_snapshot):
                    display, _superseded = parse_supersession(entries_snapshot[index])
                    text, _source, trust = parse_provenance(display)
                    key = digest(text)
                    scores[key] = score
                    trusts[key] = trust
            record_evictions(
                target,
                evicted_texts,
                reason="ranked" if self.auto_evict_ranked else "fifo",
                scores=scores,
                trust_tiers=trusts,
            )
        except Exception:
            logger.debug("Memory eviction ledger append failed", exc_info=True)

    def _snapshot_before_write(self, target: str, previous_raw: Optional[str]) -> None:
        """Record the pre-write on-disk content as a snapshot (issue #149 slice 1).

        Called with the previous file text while the caller holds ``_file_lock``,
        immediately before the file is atomically replaced. Sets
        ``self._last_snapshot`` so ``_success_response`` can surface the outcome.

        FAIL-OPEN: the snapshot is a recovery aid, not a guard — a capture
        failure is logged and reported on the write result, but the memory write
        itself always proceeds. ``previous_raw`` is None when the previous file
        exists but could not be read.
        """
        if previous_raw is None:
            self._last_snapshot = {
                "error": "previous memory content unreadable; snapshot skipped"
            }
            logger.warning(
                "Skipped memory snapshot for %s: previous content unreadable", target
            )
            return
        try:
            self._last_snapshot = capture_memory_snapshot(target, previous_raw)
        except Exception as exc:  # defensive: capture is already fail-open
            self._last_snapshot = {"error": f"snapshot capture failed: {exc}"}
            logger.warning(
                "Memory snapshot failed for %s: %s", target, exc, exc_info=True
            )

    def _entries_for(self, target: str) -> List[str]:
        if target == "user":
            return self.user_entries
        return self.memory_entries

    def _set_entries(self, target: str, entries: List[str]):
        if target == "user":
            self.user_entries = entries
        else:
            self.memory_entries = entries

    def _char_count(self, target: str) -> int:
        entries = self._entries_for(target)
        if not entries:
            return 0
        return len(ENTRY_DELIMITER.join(entries))

    def _usage(self, target: str) -> str:
        """``current/limit`` for recoverable tool errors (approval-time inventory)."""
        limit = self._char_limit(target)
        return f"{self._char_count(target):,}/{limit:,}"

    def _victim_order(
        self,
        entries: List[str],
        exclude_stored: Optional[str] = None,
    ) -> List[int]:
        """Indices of ``entries`` in eviction order: least valuable first.

        ``auto_evict_ranked`` off returns insertion order (index 0 = oldest),
        which is the store's original #1283 contract.

        When on, the order comes from :mod:`agent.memory_eviction` — recency x
        access x provenance. Two of those dimensions are inert on this store,
        and saying so is the point: the helper never fabricates the signal it
        does not have.

        * **access** — nothing records per-entry reads (the whole file is
          injected every turn, so every entry ties), so each scores neutrally
          and the factor multiplies nothing away.
        * **recency** — a §-delimited file carries no per-entry timestamp, so
          the entry's POSITION stands in for its age — the same proxy the FIFO
          path already relied on. One day per position keeps the score monotone
          in position while letting a trust tier move an entry about a
          half-life step.
        * **provenance** — read from the entry's own ``⟦src:…|trust:…⟧``
          trailer: the one dimension carrying real evidence. A superseded entry
          is additionally sunk to the bottom, because it is already retired.
        """
        if not self.auto_evict_ranked:
            order = list(range(len(entries)))
        else:
            order = self._ranked_indices(entries)
        if exclude_stored is not None:
            order = [i for i in order if entries[i] != exclude_stored]
        return order

    def _ranked_indices(self, entries: List[str]) -> List[int]:
        """Rank ``entries`` with the shared eviction policy; least valuable first."""
        return [index for index, _score in self._ranked_scored(entries)]

    def _ranked_scored(self, entries: List[str]) -> List[Tuple[int, float]]:
        """``(index, score)`` pairs, least valuable first.

        Two of the policy's three dimensions are inert here and the code says so
        rather than inventing data: **access** has no read signal (the whole
        file is injected every turn) and **recency** has no timestamp in the
        format. Both are supplied instead from evidence the store does have,
        via :mod:`tools.memory_usage`: an entry's real first-seen time, and how
        many store rewrites it has survived. Entries with no usage record yet
        fall back to the original position-as-age proxy, so a store that has
        never recorded usage ranks exactly as it did before.

        **Provenance** comes from the entry's own ``⟦src:…|trust:…⟧`` trailer.
        A superseded entry sinks to the bottom: it is already retired.
        """
        from agent.memory_eviction import MemoryEntry, rank_entries

        from tools.memory_usage import digest as usage_digest
        from tools.memory_usage import load_usage

        usage = load_usage()
        now = time.time()
        count = len(entries)
        candidates: List[MemoryEntry] = []
        for index, stored in enumerate(entries):
            display, superseded_at = parse_supersession(stored)
            text, source, trust = parse_provenance(display)
            if superseded_at is not None:
                trust = "untrusted"
            record = usage.get(usage_digest(text))
            # Position stands in for age only when nothing better was recorded.
            created = (
                record["first_seen"]
                if record and record.get("first_seen")
                else now - (count - 1 - index) * 86400.0
            )
            # Laplace-smoothed: an entry with no history scores low but is not
            # annihilated, and one survival always outranks none.
            survivals = int(record.get("survivals", 0)) if record else 0
            candidates.append(
                MemoryEntry(
                    id=f"{index:06d}",
                    content=text,
                    created_at=created,
                    last_access=created,
                    access_count=survivals + 1,
                    source_class=source,
                    trust_tier=trust,
                )
            )
        scored = rank_entries(candidates, now=now)
        # Ascending value, oldest-first on ties so a flat store (no provenance,
        # no usage) still evicts exactly as the FIFO path did.
        ascending = sorted(scored, key=lambda pair: (pair[1], int(pair[0].id)))
        return [(int(entry.id), score) for entry, score in ascending]

    def _evict_to_fit(
        self,
        target: str,
        new_entry: str,
        limit: int,
    ) -> Optional[Tuple[List[str], List[str]]]:
        """Evict the least valuable entries until ``new_entry`` fits ``limit``.

        Returns ``(evicted_display_texts, surviving_entries)`` in eviction
        order, or ``None`` when the add still doesn't fit — e.g. the single new
        entry alone exceeds the limit, or the safety floor
        (``auto_evict_keep_min``) was reached before it fit. The caller must
        treat ``None`` as "give up and return the consolidation-failure
        response" so behaviour degrades gracefully to the pre-#1283 path.

        Survivors come back explicitly rather than being inferred from the
        victim count: the ranked policy can evict a middle entry, so a caller
        that dropped ``len(evicted)`` entries off the front would delete the
        wrong ones.

        We never evict below ``auto_evict_keep_min`` entries. Only the
        ``memory`` target is eligible; ``user`` profile facts are scarce and
        high-value, so they keep the manual-consolidation path.
        """
        if not self.auto_evict_on_full or target != "memory":
            return None

        entries = self._entries_for(target)
        order = self._victim_order(entries)
        remaining = list(entries)
        evicted: List[str] = []
        cursor = 0

        while True:
            if len(ENTRY_DELIMITER.join(remaining + [new_entry])) <= limit:
                return evicted, remaining
            # Can't evict further without breaching the safety floor.
            if len(remaining) <= self.auto_evict_keep_min:
                return None
            while cursor < len(order) and entries[order[cursor]] not in remaining:
                cursor += 1
            if cursor >= len(order):
                return None
            victim = entries[order[cursor]]
            remaining.remove(victim)
            evicted.append(parse_provenance(victim)[0])
            cursor += 1

    def _batch_failure(self, target: str, message: str) -> Dict[str, Any]:
        """Batch-abort failure WITHOUT ``current_entries``: the store did not change and the
        caller already holds the inventory, so echoing it made each consolidation retry
        grow the context it was invoked to shrink (#97316)."""
        if "all-or-nothing" not in message:
            message = message + " No operations were applied (batch is all-or-nothing)."
        return self._consolidation_failure({
            "success": False,
            "error": message,
            "usage": self._usage(target),
        })

    def _mutate(
        self, target: str, mutate, *, skip_drift: bool = False
    ) -> Dict[str, Any]:
        """Lock, re-read from disk, run ``mutate(entries, limit)`` -> ``(new_entries, message)``
        or an error dict, then persist and return the success response. The reload aborts
        on an existing-but-unreadable file (even append-only ``add`` rewrites the whole
        file) and, unless *skip_drift*, on external drift (flushing would discard
        un-roundtrippable content). Drift check and parse use the SAME raw snapshot —
        a failed second read used to count as "no drift". The closure may return a
        third value, a dict merged into the success payload (``_error``'s ``**extra``
        convention) — e.g. the full text a replace overwrote (#117952). ANY dict the closure
        returns is passed through verbatim and nothing is persisted: error dicts, or the
        success payload of a read-only closure (``resolve_entry``, ``resolve_batch_entries``)."""
        path = self._path_for(target)
        with self._file_lock(path):
            raw, read_ok = self._read_raw_checked(path)
            if not read_ok:
                return _read_failed_error(path)
            bak = None if skip_drift else self._detect_external_drift(target, raw)
            self._set_entries(target, list(dict.fromkeys(self._parse_entries(raw))))
            if bak:
                return _drift_error(path, bak)
            result = mutate(self._entries_for(target), self._char_limit(target))
            if isinstance(result, dict):
                return result
            self._set_entries(target, result[0])
            from hermes_constants import mkdir_under_hermes_home

            mkdir_under_hermes_home(path.parent)
            self._snapshot_before_write(target, raw)
            self._note_write_usage(target, raw, result[0])
            self._write_file(path, result[0])
            extra_fields = result[2] if len(result) > 2 else {}
            return self._success_response(target, result[1], **extra_fields)

    def _evict_replacement_to_fit(
        self,
        target: str,
        entries: List[str],
        new_text: str,
        limit: int,
    ) -> Optional[Tuple[List[str], List[str]]]:
        """Evict the least valuable OTHER entries until the list fits ``limit``.

        Issue #129 — the replace-path twin of ``_evict_to_fit`` (#1283): the
        add path auto-evicts on overflow but replace still hard-rejected, so
        nightly consolidation (dreaming) writes at cap died with
        'Replacement would put memory at N/M chars'. The caller passes the
        working list ALREADY containing the replacement at its target index;
        this evicts by the same policy as the add path, never the replacement
        itself.

        Returns ``(evicted_display_texts, surviving_entries)`` — texts in
        eviction order plus the exact surviving list — or ``None`` when it
        still doesn't fit (the replacement alone exceeds the limit, or the
        safety floor ``auto_evict_keep_min`` was reached). Callers must treat
        ``None`` as "give up and return the consolidation-failure response",
        exactly like the add path. Only the ``memory`` target is eligible;
        ``user`` facts are scarce/high-value and keep the manual path.
        """
        if not self.auto_evict_on_full or target != "memory":
            return None

        working = list(entries)
        order = self._victim_order(entries, exclude_stored=new_text)
        evicted: List[str] = []
        cursor = 0

        while True:
            if len(ENTRY_DELIMITER.join(working)) <= limit:
                return evicted, working
            # Can't evict further without breaching the safety floor.
            if len(working) <= self.auto_evict_keep_min:
                return None
            while cursor < len(order) and entries[order[cursor]] not in working:
                cursor += 1
            if cursor >= len(order):
                return None
            victim = entries[order[cursor]]
            working.remove(victim)
            evicted.append(parse_provenance(victim)[0])
            cursor += 1

    def _char_limit(self, target: str, dynamic_limit: Optional[int] = None) -> int:
        """Return the effective char limit for ``target``.

        Per-issue #517, a caller may pass a one-off ``dynamic_limit`` to
        ``apply_batch``. It is only honoured for the ``memory`` target when
        ``self.allow_batch_override`` is True; the ``user`` target always uses
        its configured limit. The system-prompt snapshot always uses the
        configured limits, so a dynamic batch override cannot invalidate the
        prefix cache.
        """
        if target == "user":
            return self.user_char_limit
        if dynamic_limit is None or not self.allow_batch_override:
            return self.memory_char_limit
        return int(dynamic_limit)

    def _gate_write(self, content: str):
        """Decide whether ``content`` may be written, reusing the threat scanner.

        Returns ``(error, effective_content, guard_event)``:

        * ``error`` — a non-None error string means BLOCK the write.
        * ``effective_content`` — the content to actually store (may differ from
          the input only when a guard ``strip`` action fired).
        * ``guard_event`` — an optional structured dict describing a warn/strip
          decision, for the caller to log; ``None`` for the legacy path and for
          clean content.

        DEFAULT-OFF / BACKWARD-COMPAT (issue #315): when ``self._guard`` is
        ``None`` (the default) this collapses to the pre-#315 behaviour — the
        existing binary ``_scan_memory_content`` block — so clean writes pass and
        poisoned writes are refused exactly as before, with no strip/warn and no
        event. The guard only participates when explicitly configured on.
        """
        if self._guard is None:
            # Legacy path: binary block, byte-identical to pre-#315.
            return _scan_memory_content(content), content, None

        # The entry's provenance is already resolved by the caller into
        # self._last_provenance; the guard routes its action off the source
        # class. It reuses the existing scanner internally for detection.
        outcome = self._guard.evaluate(content, self._last_provenance)
        if not outcome.allowed:
            return outcome.message, content, None
        if outcome.action in ("warn", "strip"):
            return None, outcome.content, outcome.to_event()
        # allow (clean content, or an explicit allow rule): no event.
        return None, outcome.content, None

    def add(
        self,
        target: str,
        content: str,
        source_class: str = DEFAULT_SOURCE_CLASS,
        trust_tier: str = DEFAULT_TRUST_TIER,
    ) -> Dict[str, Any]:
        """Append a new entry. Returns error if it would exceed the char limit.

        ``source_class`` / ``trust_tier`` tag the entry's provenance (#316).
        When both are the safe defaults the entry is stored verbatim (no
        trailer) so the on-disk format is byte-identical to pre-#316.
        """
        content = content.strip()
        if not content:
            return {"success": False, "error": "Content cannot be empty."}

        # Boundary guard (#436): one add must mint exactly ONE entry, and any
        # provenance trailer on disk must be one this module wrote — not one the
        # caller smuggled in as text. Applied before the threat scan so the
        # scanner and the parser see the same string.
        content, boundary_error = sanitise_entry_content(content)
        if boundary_error:
            return {"success": False, "error": boundary_error}

        prov_error = _validate_provenance(source_class, trust_tier)
        if prov_error:
            return {"success": False, "error": prov_error}

        # Scan the user-visible content (not the provenance trailer) for
        # injection/exfiltration before accepting. With no guard configured
        # (default) this is the pre-#315 binary block; a configured guard may
        # instead warn (store as-is) or strip (store the excised content).
        if self._guard is not None:
            self._last_provenance = _make_provenance(source_class, trust_tier)
        scan_error, content, guard_event = self._gate_write(content)
        if scan_error:
            return {"success": False, "error": scan_error}
        if guard_event is not None:
            _log_guard_event("add", target, guard_event)

        # Credential redaction (issue #370): the injection screen above blocks a
        # narrow assignment-syntax secret shape and lets everything else through,
        # and what it lets through is persisted and re-injected into the system
        # prompt on every future turn. Redact the value here — the write still
        # succeeds, the secret does not survive.
        content, redacted = _redact_memory_content(content)

        # The string actually stored on disk carries the optional trailer.
        stored = encode_provenance(content, source_class, trust_tier)

        with self._file_lock(self._path_for(target)):
            # Re-read from disk under lock to pick up writes from other sessions.
            # For add (append-only), we skip the drift guard — appending never
            # clobbers existing content, so round-trip mismatches from prior
            # tool-written entries in the same session are harmless.  The drift
            # guard remains active for replace/remove where full-file rewrite
            # would discard un-roundtrippable content (issue #26045).
            #
            # But "append never clobbers" only holds when the reload actually
            # read the file. add rewrites the WHOLE file from the parsed
            # entries, so a file that exists but read as empty (transient lock,
            # permission blip, I/O error) would be rewritten down to just the
            # new entry — wiping every prior memory. Refuse instead.
            if self._reload_target(target, skip_drift=True) is _READ_FAILED:
                return _read_failed_error(self._path_for(target))

            entries = self._entries_for(target)
            limit = self._char_limit(target)

            # Reject exact duplicates (compare on the stored form, which
            # includes provenance — a re-tag of the same text is not a dup).
            if stored in entries:
                # A duplicate add is a deliberate re-assertion of this fact —
                # the strongest usage signal this store can observe.
                try:
                    from tools.memory_usage import note_reaffirmation

                    note_reaffirmation(parse_provenance(stored)[0])
                except Exception:
                    logger.debug("Memory reaffirmation not recorded", exc_info=True)
                return self._success_response(
                    target, "Entry already exists (no duplicate added)."
                )

            # Calculate what the new total would be
            new_entries = entries + [stored]
            new_total = len(ENTRY_DELIMITER.join(new_entries))

            if new_total > limit:
                # Auto-eviction (issue #1283): try to make room by evicting
                # the least valuable entries instead of hard-rejecting and
                # forcing a multi-call read/evict/rewrite spiral.
                # ``_evict_to_fit`` returns ``(evicted_texts, survivors)`` on
                # success or None when the add still can't fit (giant entry,
                # or the safety floor was reached) — in which case we fall
                # through to the existing consolidation-failure response.
                # Survivors are taken as given: the ranked policy may evict a
                # middle entry, so dropping ``len(evicted)`` entries off the
                # front would delete the wrong ones.
                outcome = self._evict_to_fit(target, stored, limit)
                if outcome is not None:
                    evicted, surviving = outcome
                    self._log_evictions(target, entries, evicted)
                    working = list(surviving)
                    working.append(stored)
                    self._set_entries(target, working)
                    self.save_to_disk(target)
                    label = "least-valuable" if self.auto_evict_ranked else "oldest"
                    logger.info(
                        "memory auto-evicted %d %s entr%s to fit a new add "
                        "(target=%s)",
                        len(evicted),
                        label,
                        "y" if len(evicted) == 1 else "ies",
                        target,
                    )
                    resp = self._success_response(
                        target,
                        f"Entry added; auto-evicted {len(evicted)} {label} "
                        f"entr{'y' if len(evicted) == 1 else 'ies'} to make room.",
                    )
                    # Surface exactly what was dropped — never silent.
                    resp["evicted"] = evicted
                    if redacted:
                        resp["redacted"] = True
                        # Separate key: "_success_response" owns "note" and sets
                        # the anti-thrash "do not repeat it" instruction there.
                        resp["redaction_note"] = _redaction_notice()
                    return resp

                current = self._char_count(target)
                return self._consolidation_failure({
                    "success": False,
                    "error": (
                        f"Memory at {current:,}/{limit:,} chars. "
                        f"Adding this entry ({len(content)} chars) would exceed the limit. "
                        f"Consolidate now: use 'replace' to merge overlapping entries into "
                        f"shorter ones or 'remove' stale or less important entries (see "
                        f"current_entries below), then retry this add — all in this turn."
                    ),
                    "current_entries": entries,
                    "current_size": current,
                    "max_size": limit,
                    "would_be_size": new_total,
                    "usage": f"{current:,}/{limit:,}",
                })

            entries.append(stored)
            self._set_entries(target, entries)
            self.save_to_disk(target)

        resp = self._success_response(target, "Entry added.")
        if redacted:
            # Never a silent redaction: the model must know the literal was not
            # stored, or it will "fix" the entry by retrying with the secret.
            resp["redacted"] = True
            resp["redaction_note"] = _redaction_notice()
        return resp

    def replace(
        self,
        target: str,
        old_text: str,
        new_content: str,
        source_class: str = DEFAULT_SOURCE_CLASS,
        trust_tier: str = DEFAULT_TRUST_TIER,
        matched_entry: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Find entry containing old_text substring, replace it with new_content.

        ``source_class`` / ``trust_tier`` re-tag the replacement's provenance
        (#316). Defaults keep the stored form trailer-free (byte-compatible).
        The ``old_text`` match runs against each entry's DISPLAY text so a user
        matching on visible content still finds an entry that carries a trailer.
        """
        old_text = old_text.strip()
        new_content = new_content.strip()
        if not old_text:
            return {"success": False, "error": "old_text cannot be empty."}
        if not new_content:
            return {
                "success": False,
                "error": "new_content cannot be empty. Use 'remove' to delete entries.",
            }

        # Boundary guard (#436) — same invariant as add(): a replacement is one
        # entry, and it cannot carry a trailer the caller forged.
        new_content, boundary_error = sanitise_entry_content(new_content)
        if boundary_error:
            return {"success": False, "error": boundary_error}

        prov_error = _validate_provenance(source_class, trust_tier)
        if prov_error:
            return {"success": False, "error": prov_error}

        # Scan replacement content for injection/exfiltration. Guard-off
        # (default) = pre-#315 binary block; guard-on may warn or strip.
        if self._guard is not None:
            self._last_provenance = _make_provenance(source_class, trust_tier)
        scan_error, new_content, guard_event = self._gate_write(new_content)
        if scan_error:
            return {"success": False, "error": scan_error}
        if guard_event is not None:
            _log_guard_event("replace", target, guard_event)

        # Credential redaction (issue #370) — same boundary as add(): a
        # replacement can smuggle a secret in just as easily as a fresh entry.
        new_content, redacted = _redact_memory_content(new_content)

        stored_new = encode_provenance(new_content, source_class, trust_tier)

        with self._file_lock(self._path_for(target)):
            bak = self._reload_target(target)
            if bak is _READ_FAILED:
                return _read_failed_error(self._path_for(target))
            if bak:
                return _drift_error(self._path_for(target), bak)

            entries = self._entries_for(target)
            idx, loc_err = _locate_stored(entries, old_text, matched_entry)
            if loc_err:
                return loc_err
            if idx is None:
                return self._consolidation_failure({
                    "success": False,
                    "error": f"No entry matched '{old_text}'. Check current_entries below and retry with the exact text of the entry you want to replace.",
                    "current_entries": entries,
                })
            # old_text only locates the entry. content is the COMPLETE new
            # entry (#117952) — surface the full text that was overwritten so
            # a whole-entry write is never silent.
            overwritten = entries[idx]
            # #646 — clauses of the entry being superseded that the new content
            # does not carry forward.
            collateral = collateral_clauses(
                parse_provenance(overwritten)[0], new_content, substring_match=False
            )
            limit = self._char_limit(target)

            # Check that replacement doesn't blow the budget
            test_entries = entries.copy()
            test_entries[idx] = stored_new
            new_total = len(ENTRY_DELIMITER.join(test_entries))

            if new_total > limit:
                # Issue #129 — mirror the add-path auto-eviction (#1283) for
                # replace-overflow: evict the OLDEST entries (never the entry
                # being replaced) until the replaced set fits, instead of
                # hard-rejecting the nightly consolidation (dreaming) writes
                # that run at cap. ``None`` degrades to the pre-#129 response.
                outcome = self._evict_replacement_to_fit(
                    target, test_entries, stored_new, limit
                )
                if outcome is not None:
                    evicted, surviving = outcome
                    self._log_evictions(target, test_entries, evicted)
                    self._set_entries(target, surviving)
                    self.save_to_disk(target)
                    label = "least-valuable" if self.auto_evict_ranked else "oldest"
                    logger.info(
                        "memory replace overflow: evicted %d %s entr%s to fit",
                        len(evicted),
                        label,
                        "y" if len(evicted) == 1 else "ies",
                    )
                    resp = self._success_response(
                        target,
                        "Entry replaced (evicted %d %s entr%s to make room)."
                        % (len(evicted), label, "y" if len(evicted) == 1 else "ies"),
                        replaced_entry=overwritten,
                        collateral=collateral,
                        collateral_count=len(collateral),
                    )
                    _note_collateral(target, "replace", collateral, len(surviving))
                    if redacted:
                        resp["redacted"] = True
                        resp["redaction_note"] = _redaction_notice()
                    return resp
                current = self._char_count(target)
                return self._consolidation_failure({
                    "success": False,
                    "error": (
                        f"Replacement would put memory at {new_total:,}/{limit:,} chars. "
                        f"Shorten the new content, or 'remove' other stale or less important "
                        f"entries to make room (see current_entries below), then retry — all "
                        f"in this turn."
                    ),
                    "current_entries": entries,
                    "current_size": current,
                    "max_size": limit,
                    "would_be_size": new_total,
                    "usage": f"{current:,}/{limit:,}",
                })

            entries[idx] = stored_new
            self._set_entries(target, entries)
            self.save_to_disk(target)

        resp = self._success_response(
            target,
            "Entry replaced.",
            replaced_entry=overwritten,
            collateral=collateral,
            collateral_count=len(collateral),
        )
        _note_collateral(target, "replace", collateral, len(entries))
        if redacted:
            resp["redacted"] = True
            resp["redaction_note"] = _redaction_notice()
        return resp

    def remove(
        self, target: str, old_text: str, matched_entry: Optional[str] = None
    ) -> Dict[str, Any]:
        """Remove the entry containing old_text substring."""
        old_text = old_text.strip()
        if not old_text:
            return {"success": False, "error": "old_text cannot be empty."}

        with self._file_lock(self._path_for(target)):
            bak = self._reload_target(target)
            if bak is _READ_FAILED:
                return _read_failed_error(self._path_for(target))
            if bak:
                return _drift_error(self._path_for(target), bak)

            entries = self._entries_for(target)
            idx, loc_err = _locate_stored(entries, old_text, matched_entry)
            if loc_err:
                return loc_err
            if idx is None:
                return self._consolidation_failure({
                    "success": False,
                    "error": f"No entry matched '{old_text}'. Check current_entries below and retry with the exact text of the entry you want to remove.",
                    "current_entries": entries,
                })
            removed_entry = entries.pop(idx)
            self._set_entries(target, entries)
            self.save_to_disk(target)

        # #646 — the whole entry goes, by contract; say which of its clauses
        # old_text never named, so a fact that leaves with it is not silent.
        collateral = collateral_clauses(
            parse_provenance(removed_entry)[0], old_text, substring_match=True
        )
        resp = self._success_response(
            target,
            "Entry removed.",
            removed_entry=removed_entry,
            collateral=collateral,
            collateral_count=len(collateral),
        )
        _note_collateral(target, "remove", collateral, len(entries))
        return resp

    def compact(
        self,
        target: str,
        target_size: int = None,
        prefer: str = "longest",
    ) -> Dict[str, Any]:
        """Shorten entries until the store fits ``target_size`` or no more can be trimmed.

        This is the explicit compact/shorten helper requested in #516. It is a
        destructive operation in the sense that entry text is shortened, but it
        preserves the *semantic ordering* of entries and never drops an entry
        entirely. The agent can call it before a write that would otherwise fail.

        * ``target_size`` — goal in characters. Defaults to ``_char_limit`` so
          the result is guaranteed to fit.
        * ``prefer`` — which entries to trim first. ``longest`` (default) trims
          the longest entries first because they yield the biggest reductions.
          ``oldest`` trims the earliest entries first; in a §-delimited file
          that is insertion order, so it matches "oldest first".

        Trimming strategy: remove trailing sentences/words, keeping the first
        sentence/phrase intact. We never truncate mid-word in a way that
        leaves the leading entry meaningless.

        Returns a structured result including ``bytes_saved``, ``entries_changed``,
        and the usual ``usage``/``current_size``/``max_size`` fields.
        """
        if target not in {"memory", "user"}:
            return {
                "success": False,
                "error": f"Invalid target '{target}'. Use 'memory' or 'user'.",
            }
        if prefer not in {"longest", "oldest"}:
            return {"success": False, "error": "prefer must be 'longest' or 'oldest'."}

        limit = self._char_limit(target)
        goal = min(target_size if target_size is not None else limit, limit)

        with self._file_lock(self._path_for(target)):
            bak = self._reload_target(target)
            if bak:
                return _drift_error(self._path_for(target), bak)

            entries = self._entries_for(target)
            start_total = self._char_count(target)
            if start_total <= goal:
                resp = self._success_response(
                    target,
                    message=f"Memory already fits ({start_total:,} chars ≤ {goal:,}). No compaction needed.",
                )
                resp["bytes_saved"] = 0
                resp["entries_changed"] = 0
                return resp

            # Resolve display text (strip provenance trailers) for trimming; we
            # re-encode provenance on the shortened entry so tags are preserved.
            parsed = [parse_provenance(e) for e in entries]

            if prefer == "longest":
                order = sorted(
                    range(len(entries)), key=lambda i: len(parsed[i][0]), reverse=True
                )
            else:
                order = list(range(len(entries)))

            working_text = [text for text, _, _ in parsed]
            working_src = [src for _, src, _ in parsed]
            working_tier = [tier for _, _, tier in parsed]

            overage = start_total - goal
            changed_indices: set = set()
            for idx in order:
                if overage <= 0:
                    break
                text = working_text[idx]
                if not text:
                    continue
                # Trim from the end. A half-length floor left a single 300-char
                # entry at 150 when the caller asked for 50 — the result is
                # supposed to fit. _shorten_text still stops on a word boundary.
                min_keep = 1
                room_to_trim = len(text) - min_keep
                if room_to_trim <= 0:
                    continue
                trim = min(room_to_trim, overage + 1)
                trimmed = self._shorten_text(text, trim)
                if trimmed != text:
                    working_text[idx] = trimmed
                    changed_indices.add(idx)
                    overage -= len(text) - len(trimmed)

            new_entries = [
                encode_provenance(working_text[i], working_src[i], working_tier[i])
                for i in range(len(entries))
            ]
            new_total = len(ENTRY_DELIMITER.join(new_entries)) if new_entries else 0
            bytes_saved = start_total - new_total
            self._set_entries(target, new_entries)
            self.save_to_disk(target)

        resp = self._success_response(
            target, message=f"Compacted {len(changed_indices)} entr(y/ies)."
        )
        resp["bytes_saved"] = bytes_saved
        resp["entries_changed"] = len(changed_indices)
        resp["target_size"] = goal
        resp["current_size"] = new_total
        resp["max_size"] = limit
        resp["usage"] = (
            f"{min(100, int((new_total / limit) * 100)) if limit else 0}% — {new_total:,}/{limit:,} chars"
        )
        return resp

    @staticmethod
    def _shorten_text(text: str, trim_chars: int) -> str:
        """Remove up to ``trim_chars`` from the end of ``text`` at word/sentence boundaries.

        Tries, in order: sentence boundary, clause boundary (comma/semicolon),
        word boundary, then hard character truncation. Always returns a
        non-empty string with the leading portion preserved.
        """
        # Work on the raw text; provenance is handled by the caller.
        target_len = max(1, len(text) - trim_chars)
        if target_len >= len(text):
            return text

        # 1. Sentence boundary before target length.
        for i in range(target_len, len(text)):
            if text[i] in ".!?":
                candidate = text[: i + 1].rstrip()
                if (
                    len(candidate) <= len(text) - trim_chars
                    or len(candidate) <= target_len
                ):
                    return candidate
        # 2. Clause boundary.
        for i in range(target_len, len(text)):
            if text[i] in ",;:":
                candidate = text[:i].rstrip()
                if candidate and (
                    len(candidate) <= len(text) - trim_chars
                    or len(candidate) <= target_len
                ):
                    return candidate
        # 3. Word boundary.
        for i in range(target_len, -1, -1):
            if text[i].isspace():
                candidate = text[:i].rstrip()
                if candidate:
                    return candidate
        # 4. Hard truncate (preserve at least one char).
        return text[: max(1, target_len)].rstrip()

    def search(
        self,
        target: str,
        source_filter: Optional[object] = None,
        min_trust: Optional[str] = None,
        include_superseded: bool = False,
    ) -> List[Dict[str, Any]]:
        """Return live entries as provenance-resolved rows, optionally filtered.

        Each row is ``{"text": <display>, "source_class": ..., "trust_tier": ...}``.
        Entries with no provenance trailer (legacy + default adds) resolve to
        the safe defaults. With NO filters this returns every entry in order —
        the no-filter call is the byte-compatible "read everything" path.

        Filters (#316 retrieval-time selection — tagging only, no enforcement):
          * ``source_filter``: a source_class string or iterable of them; keep
            entries whose source_class is in the set.
          * ``min_trust``: a trust tier; keep entries whose tier ranks >= it.
          * ``include_superseded`` (#2437): when False (default), superseded
            entries are hidden from recall. When True, every superseded row
            carries an extra ``superseded_at`` timestamp field (``None`` for
            live entries).
        """
        if isinstance(source_filter, str):
            allowed = {source_filter}
        elif source_filter is None:
            allowed = None
        else:
            allowed = set(source_filter)

        min_rank = _trust_rank(min_trust) if min_trust is not None else None

        rows: List[Dict[str, Any]] = []
        for entry in self._entries_for(target):
            # Supersession marker is OUTERMOST, so parse it before provenance
            # (parse_supersession returns the display text with any provenance
            # trailer still attached).
            entry_display, sup_ts = parse_supersession(entry)
            if sup_ts is not None and not include_superseded:
                continue
            text, src, tier = parse_provenance(entry_display)
            if allowed is not None and src not in allowed:
                continue
            if min_rank is not None and _trust_rank(tier) < min_rank:
                continue
            row = {
                "text": text,
                "source_class": src,
                "trust_tier": tier,
                "grounding": _entry_grounding(entry)[3],
                "authorizes_actions": False,
            }
            if sup_ts is not None:
                row["superseded_at"] = sup_ts
            rows.append(row)
        return rows

    def supersede(self, target: str, old_text: str) -> Dict[str, Any]:
        """Mark the entry containing *old_text* as superseded (#2437).

        Temporal governance: bytes stay on disk (audit trail) but recall
        hides the entry unless ``include_superseded=True``. First
        supersession wins — if the matched entry is already superseded, the
        original timestamp is preserved and the operation is a no-op.
        Runs under the file lock like replace/remove.
        """
        old_text = (old_text or "").strip()
        if not old_text:
            return {"success": False, "error": "old_text cannot be empty."}
        with self._file_lock(self._path_for(target)):
            bak = self._reload_target(target)
            if bak is _READ_FAILED:
                return _read_failed_error(self._path_for(target))
            if bak:
                return _drift_error(self._path_for(target), bak)
            entries = self._entries_for(target)
            result = supersede_entry(entries, old_text)
            if not result.get("success"):
                return self._consolidation_failure({
                    "success": False,
                    "error": result.get("error", "supersede failed."),
                    "current_entries": entries,
                })
            self.save_to_disk(target)
            msg = (
                "Entry already superseded (no change)."
                if result.get("already_superseded")
                else "Entry superseded; hidden from default recall."
            )
            return self._success_response(target, msg)

    def apply_batch(
        self,
        target: str,
        operations: List[Dict[str, Any]],
        memory_char_limit: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Apply a sequence of add/replace/remove ops to one target atomically.

        All operations are validated and applied against the FINAL budget --
        intermediate overflow is irrelevant. This lets the model free space
        (remove/replace) and add new entries in a SINGLE tool call instead of
        the multi-turn consolidate-then-retry dance that re-sends the whole
        conversation context several times.

        Semantics: all-or-nothing. If any op is malformed, doesn't match, or
        the net result would exceed the char limit, NOTHING is written and an
        error is returned describing the first failure plus the live state.

        ``memory_char_limit`` is an optional per-call override for the 'memory'
        target only. It is ignored unless ``self.allow_batch_override`` is True,
        which keeps the configured budget the default and prevents dynamic
        overrides from silently changing behavior (issue #517). The frozen
        system-prompt snapshot always uses the configured limit, so a one-off
        override cannot invalidate the per-conversation prompt cache.
        """
        if not operations:
            return {"success": False, "error": "operations list is empty."}

        # Scan every add/replace content for injection/exfil BEFORE touching
        # disk -- a single poisoned op rejects the whole batch.
        for i, op in enumerate(operations):
            act = (op or {}).get("action")
            new_content = (op or {}).get("content")
            if act in {"add", "replace"} and new_content:
                scan_error = _scan_memory_content(new_content)
                if scan_error:
                    return {
                        "success": False,
                        "error": f"Operation {i + 1}: {scan_error}",
                    }

        with self._file_lock(self._path_for(target)):
            bak = self._reload_target(target)
            if bak is _READ_FAILED:
                return _read_failed_error(self._path_for(target))
            if bak:
                return _drift_error(self._path_for(target), bak)

            # Work on a copy; only commit if the whole batch validates.
            working: List[str] = list(self._entries_for(target))
            replaced_entries: Dict[int, str] = {}
            removed_entries: Dict[int, str] = {}
            limit = self._char_limit(target, dynamic_limit=memory_char_limit)
            redacted = False

            for i, op in enumerate(operations):
                op = op or {}
                act = op.get("action")
                content = (op.get("content") or op.get("new_text") or "").strip()
                old_text = (op.get("old_text") or "").strip()
                pos = f"Operation {i + 1} ({act or 'unknown'})"

                # Credential redaction (#370). This batch path writes into
                # ``working`` directly and never calls add()/replace(), so it needs
                # its own call site — and it is the one that carries the real
                # exposure (every credential-shaped payload measured on the live
                # store was an ``operations[].content``). Redact per-op so the
                # dedupe/locate logic below matches on the stored form.
                if act in {"add", "replace"} and content:
                    content, op_redacted = _redact_memory_content(content)
                    redacted = redacted or op_redacted

                # Boundary guard (#436). This path writes into ``working``
                # directly and never calls add()/replace(), so it needs its own
                # call site — and it is the RECOMMENDED path (the tool schema
                # tells the model to send every change as one ``operations``
                # call). Without this, one batch op could mint two entries, or a
                # forged provenance trailer could satisfy ``min_trust``.
                # Per-op so the abort names the offending index, and
                # all-or-nothing: nothing is committed below.
                if act in {"add", "replace"} and content:
                    content, boundary_error = sanitise_entry_content(content)
                    if boundary_error:
                        return self._batch_error(
                            target, f"{pos}: {boundary_error}", limit=limit
                        )

                if act == "add":
                    if not content:
                        return self._batch_error(
                            target, f"{pos}: content is required.", limit=limit
                        )
                    if content in working:
                        continue  # idempotent -- skip duplicate, don't fail the batch
                    working.append(content)

                elif act == "replace":
                    if not old_text:
                        return self._batch_error(
                            target, f"{pos}: old_text is required.", limit=limit
                        )
                    if not content:
                        return self._batch_error(
                            target,
                            f"{pos}: content is required (use action='remove' to delete).",
                            limit=limit,
                        )
                    idx, loc_err = _locate_stored(
                        working, old_text, op.get("matched_entry")
                    )
                    if loc_err:
                        return self._batch_error(
                            target, f"{pos}: {loc_err['error']}", limit=limit
                        )
                    if idx is None:
                        return self._batch_error(
                            target,
                            f"{pos}: no entry matched '{old_text}'.",
                            limit=limit,
                        )
                    replaced_entries[i + 1] = working[idx]
                    working[idx] = content

                elif act == "remove":
                    if not old_text:
                        return self._batch_error(
                            target, f"{pos}: old_text is required.", limit=limit
                        )
                    idx, loc_err = _locate_stored(
                        working, old_text, op.get("matched_entry")
                    )
                    if loc_err:
                        return self._batch_error(
                            target, f"{pos}: {loc_err['error']}", limit=limit
                        )
                    if idx is None:
                        return self._batch_error(
                            target,
                            f"{pos}: no entry matched '{old_text}'.",
                            limit=limit,
                        )
                    removed_entries[i + 1] = working[idx]
                    working.pop(idx)

                else:
                    return self._batch_error(
                        target,
                        f"{pos}: unknown action. Use add, replace, or remove.",
                        limit=limit,
                    )

            # Budget check against the FINAL state only.
            orig_entries = self._entries_for(target)
            if orig_entries and not working:
                # #103419: a consolidation batch that removes the last entry would
                # commit an empty file as a normal successful write. Refuse; single
                # remove() is the deliberate-wipe path.
                label = self._path_for(target).name
                return self._batch_failure(
                    target,
                    (
                        f"Refusing to empty {label}: this batch would remove every entry from a "
                        f"previously non-empty store. Keep at least one entry — merge overlapping "
                        f"entries into a shorter one instead of removing the last one. To delete the "
                        f"final entry deliberately, use single remove() calls."
                    ),
                )
            new_total = len(ENTRY_DELIMITER.join(working)) if working else 0
            if new_total > limit:
                current = self._char_count(target)
                return self._consolidation_failure({
                    "success": False,
                    "error": (
                        f"After applying all {len(operations)} operations, memory would be at "
                        f"{new_total:,}/{limit:,} chars -- over the limit. Remove or shorten more "
                        f"entries in the same batch (see current_entries below), then retry."
                    ),
                    "current_entries": self._entries_for(target),
                    "current_size": current,
                    "max_size": limit,
                    "would_be_size": new_total,
                    "usage": f"{current:,}/{limit:,}",
                })

            # Commit.
            self._set_entries(target, working)
            self.save_to_disk(target)

        extra: Dict[str, Any] = {}
        if replaced_entries:
            extra["replaced_entries"] = replaced_entries
        if removed_entries:
            extra["removed_entries"] = removed_entries
        if redacted:
            # #370: never a silent redaction — say so, or the model re-sends the
            # same secret believing the write failed to store it literally.
            extra["redacted"] = True
            extra["redaction_note"] = _redaction_notice()
        return self._success_response(
            target, f"Applied {len(operations)} operation(s).", limit=limit, **extra
        )

    def _batch_error(
        self, target: str, message: str, limit: Optional[int] = None
    ) -> Dict[str, Any]:
        """Batch-abort error without ``current_entries``.

        The store did not change. Echoing it made each consolidation retry pay
        the whole file back and grow the context the batch was meant to shrink
        (#97316). Single-op misses still return ``current_entries`` — the model
        has no other inventory on that path. Once the per-turn cap is hit,
        ``_consolidation_failure`` drops every field except the terminal error.
        """
        current = self._char_count(target)
        effective_limit = limit if limit is not None else self._char_limit(target)
        return self._consolidation_failure({
            "success": False,
            "error": message + " No operations were applied (batch is all-or-nothing).",
            "current_size": current,
            "max_size": effective_limit,
            "usage": f"{current:,}/{effective_limit:,}",
        })

    def resolve_entry(self, target: str, old_text: str, verb: str) -> Dict[str, Any]:
        """Full entry *old_text* selects now, under the lock, or the error a direct edit would return."""
        old_text = (old_text or "").strip()
        with self._file_lock(self._path_for(target)):
            bak = self._reload_target(target, skip_drift=True)
            if bak is _READ_FAILED:
                return _read_failed_error(self._path_for(target))
            entries = self._entries_for(target)
            idx, loc_err = _locate_stored(entries, old_text, None)
            if loc_err:
                return loc_err
            if idx is None:
                return self._consolidation_failure({
                    "success": False,
                    "error": (
                        f"No entry matched '{old_text}'. Check current_entries below and retry with the "
                        f"exact text of the entry you want to {verb}."
                    ),
                    "current_entries": entries,
                })
            return {"success": True, "matched_entry": entries[idx]}

    def resolve_batch_entries(
        self, target: str, operations: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Dry-run match of a batch under the lock. Success carries ``matched_entries`` (None for add)."""
        if not operations:
            return {"success": False, "error": "operations list is empty."}
        for i, op in enumerate(operations):
            act = (op or {}).get("action")
            new_content = (op or {}).get("content")
            if act in {"add", "replace"} and new_content:
                scan_error = _scan_memory_content(new_content)
                if scan_error:
                    return {
                        "success": False,
                        "error": f"Operation {i + 1}: {scan_error}",
                    }
        with self._file_lock(self._path_for(target)):
            bak = self._reload_target(target, skip_drift=True)
            if bak is _READ_FAILED:
                return _read_failed_error(self._path_for(target))
            working = list(self._entries_for(target))
            matched: List[Optional[str]] = []
            for i, op in enumerate(operations):
                op = op or {}
                act = op.get("action")
                content = (op.get("content") or op.get("new_text") or "").strip()
                old_text = (op.get("old_text") or "").strip()
                pos = f"Operation {i + 1} ({act or 'unknown'})"
                if act == "add":
                    if not content:
                        return {
                            "success": False,
                            "error": f"{pos}: content is required.",
                        }
                    matched.append(None)
                    if content not in working:
                        working.append(content)
                    continue
                if act not in ("replace", "remove"):
                    return {
                        "success": False,
                        "error": f"{pos}: unknown action. Use add, replace, or remove.",
                    }
                if not old_text:
                    return {"success": False, "error": f"{pos}: old_text is required."}
                if act == "replace" and not content:
                    return {
                        "success": False,
                        "error": f"{pos}: content is required (use action='remove' to delete).",
                    }
                idx, loc_err = _locate_stored(working, old_text, None)
                if loc_err:
                    return {"success": False, "error": f"{pos}: {loc_err['error']}"}
                if idx is None:
                    return {
                        "success": False,
                        "error": f"{pos}: no entry matched '{old_text}'.",
                    }
                matched.append(working[idx])
                if act == "replace":
                    working[idx] = content
                else:
                    working.pop(idx)
            return {"success": True, "matched_entries": matched}

    def format_for_system_prompt(self, target: str) -> Optional[str]:
        """
        Return the frozen snapshot for system prompt injection.

        This returns the state captured at load_from_disk() time, NOT the live
        state. Mid-session writes do not affect this. This keeps the system
        prompt stable across all turns, preserving the prefix cache.

        Returns None if the snapshot is empty (no entries at load time).
        """
        block = self._system_prompt_snapshot.get(target, "")
        return block if block else None

    # -- Internal helpers --

    @staticmethod
    def _previews(entries: List[str], width: int = 80) -> List[str]:
        """Truncated one-line previews of entries for error feedback."""
        return [e[:width] + ("..." if len(e) > width else "") for e in entries]

    def _success_response(
        self, target: str, message: str = None, limit: Optional[int] = None, **extra
    ) -> Dict[str, Any]:
        # A successful write means the consolidation loop made progress, so the
        # per-turn failure budget resets (the cap counts consecutive failures,
        # not lifetime ones within a turn) (#42405).
        self._consolidation_failures = 0
        entries = self._entries_for(target)
        current = self._char_count(target)
        effective_limit = limit if limit is not None else self._char_limit(target)
        pct = (
            min(100, int((current / effective_limit) * 100))
            if effective_limit > 0
            else 0
        )

        # The success response is intentionally TERMINAL: it confirms the write
        # landed and tells the model to stop. We do NOT echo the full entries
        # list here -- dumping it invites the model to "find more to fix" and
        # re-issue the same operations (observed thrash: the correct batch on
        # call 1, then 5 redundant repeats). Entries are only shown on the
        # error/over-budget paths, where the model genuinely needs them to
        # decide what to consolidate.
        resp = {
            "success": True,
            "done": True,
            "target": target,
            "usage": f"{pct}% — {current:,}/{effective_limit:,} chars",
            "entry_count": len(entries),
        }
        if message:
            resp["message"] = message
        if extra:
            resp.update(extra)
        # Issue #149 slice 1: surface the snapshot outcome of this write, if any.
        # Read-and-clear so an unrelated response never echoes a stale result.
        # getattr: callers that bypass __init__ (e.g. __new__ in tests) lack it.
        snapshot = getattr(self, "_last_snapshot", None)
        self._last_snapshot = None
        if snapshot:
            if snapshot.get("error"):
                resp["snapshot_error"] = snapshot["error"]
            elif snapshot.get("created") and snapshot.get("version"):
                resp["snapshot_version"] = snapshot["version"]
        resp["note"] = "Write saved. This update is complete — do not repeat it."
        return resp

    def _render_block(self, target: str, entries: List[str]) -> str:
        """Render a system prompt block with header and usage indicator."""
        if not entries:
            return ""

        limit = self._char_limit(target)
        content = ENTRY_DELIMITER.join(entries)
        # Annotation overhead is prompt context, not persisted memory budget.
        current = self._char_count(target)
        pct = min(100, int((current / limit) * 100)) if limit > 0 else 0

        if target == "user":
            header = (
                f"{MEMORY_BLOCK_HEADERS['user']} [{pct}% — {current:,}/{limit:,} chars]"
            )
        else:
            header = f"{MEMORY_BLOCK_HEADERS['memory']} [{pct}% — {current:,}/{limit:,} chars]"

        separator = "═" * 46
        return f"{separator}\n{header}\n{separator}\n{content}"

    @staticmethod
    def _read_raw_checked(path: Path) -> Tuple[str, bool]:
        """Read a memory file's raw text, distinguishing unreadable from empty.

        Returns ``(raw, read_ok)``. ``read_ok`` is False ONLY when the file
        EXISTS but could not be read — an absent file is a clean ``("", True)``.
        Invalid UTF-8 counts as unreadable too: the bytes on disk hold content
        we cannot faithfully round-trip, so a rewrite would corrupt or discard
        it just like a failed read. Read-modify-write callers must treat
        ``read_ok=False`` as "abort" rather than "empty store", or a transient
        read failure would let them persist over — and wipe — the on-disk
        memory (issue #26045 is about the same class: never rewrite a file
        from a view that isn't the real one).

        No file locking needed: _write_file uses atomic rename, so readers
        always see either the previous complete file or the new complete file.
        """
        if not path.exists():
            return "", True
        try:
            # utf-8-sig strips a leading UTF-8 BOM (Notepad-edited memory
            # files on Windows) and is byte-identical to utf-8 otherwise.
            # Plain utf-8 kept U+FEFF glued to the first entry, corrupting
            # matching/dedup for that entry forever (#10878 / PR #10888).
            # Decode errors stay STRICT on purpose: errors="replace" would
            # hand read-modify-write callers a lossy view that a subsequent
            # save persists over the real bytes — the wipe class documented
            # above. Undecodable bytes must surface as read_ok=False.
            return path.read_text(encoding="utf-8-sig"), True
        except (OSError, IOError, UnicodeDecodeError):
            return "", False

    @staticmethod
    def _parse_entries(raw: str) -> List[str]:
        """Split raw memory-file text into stripped, non-empty entries."""
        if not raw.strip():
            return []
        # Use ENTRY_DELIMITER for consistency with _write_file. Splitting by "§"
        # alone would incorrectly split entries that contain "§" in their content.
        entries = [e.strip() for e in raw.split(ENTRY_DELIMITER)]
        return [e for e in entries if e]

    @staticmethod
    def _read_entries_checked(path: Path) -> Tuple[List[str], bool]:
        """Read + parse a memory file, distinguishing unreadable from empty.

        Returns ``(entries, read_ok)`` — see ``_read_raw_checked`` for the
        ``read_ok`` contract.
        """
        raw, read_ok = MemoryStore._read_raw_checked(path)
        if not read_ok:
            return [], False
        return MemoryStore._parse_entries(raw), True

    @staticmethod
    def _read_file(path: Path) -> List[str]:
        """Read a memory file and split into entries (empty list on any error).

        Retained for read-only callers (``load_from_disk``) that build in-memory
        state without persisting; a failed read degrading to ``[]`` there is
        harmless because nothing is written back. Read-modify-write paths use
        ``_read_raw_checked`` so they can refuse to overwrite an unreadable
        file — see ``_reload_target``.
        """
        return MemoryStore._read_entries_checked(path)[0]

    def _detect_external_drift(self, target: str, raw: str) -> Optional[str]:
        """Return a backup-path string if on-disk content shows external drift.

        *raw* is the file content already read by the caller's checked read
        (``_read_raw_checked``). Drift detection MUST operate on that same
        snapshot — an earlier version re-read the file here and treated a
        failed second read as "no drift", which let a mutation proceed from a
        stale first snapshot and rewrite away content an external writer added
        between the two reads.

        The memory file is supposed to be a list of small entries the tool
        wrote, joined by §. Detect drift via two signals:

        1. Round-trip mismatch — re-parsing and re-serializing the file
           doesn't produce identical bytes (rare; would catch oddly-encoded
           delimiters).
        2. Entry-size overflow — any single parsed entry exceeds the
           store's whole-file char limit. The tool budgets the ENTIRE store
           against that limit; no single tool-written entry can exceed it.
           When we see one entry larger than the limit, an external writer
           (patch tool, shell append, manual edit, sister session) appended
           free-form content into what the tool will treat as one entry.
           Flushing would then truncate that entry to the model's new
           content, discarding the appended bytes — issue #26045.

        Returns the absolute path of the .bak file when drift was found and
        backed up; returns None when the file looks tool-shaped.

        Note: this is an INSTANCE method (not static) because we need the
        per-target char_limit for signal #2.
        """
        path = self._path_for(target)
        if not raw.strip():
            return None

        parsed = [e.strip() for e in raw.split(ENTRY_DELIMITER) if e.strip()]
        roundtrip = ENTRY_DELIMITER.join(parsed)

        char_limit = self._char_limit(target)
        max_entry_len = max((len(e) for e in parsed), default=0)

        drift_detected = (raw.strip() != roundtrip) or (max_entry_len > char_limit)
        if not drift_detected:
            return None

        # Drift confirmed — snapshot the file so the operator can recover
        # whatever the external writer added, then return the .bak path so
        # the caller can refuse the mutation.
        ts = int(time.time())
        bak_path = path.with_suffix(path.suffix + f".bak.{ts}")
        try:
            bak_path.write_text(raw, encoding="utf-8")
        except (OSError, IOError):
            return str(bak_path) + " (BACKUP FAILED — file unchanged on disk)"
        return str(bak_path)

    @staticmethod
    def _write_file(path: Path, entries: List[str]):
        """Atomic temp-file + rename so readers never see a truncated file.

        open("w") + flock truncates before the lock is acquired, racing
        concurrent readers. Callers hold ``_file_lock``: a bare write from an
        earlier snapshot drops concurrent entries (#119668).

        This is the ONE choke point every persist goes through, so the #436
        boundary invariant is enforced HERE as well as at the input edge: a sink
        added later inherits the guard instead of silently bypassing it.
        ``_commit_boundary_violation`` refuses (raises, nothing written) before
        the temp file is even created, and grandfathers entries already on disk
        so an old poisoned file stays repairable.
        """
        previous_raw, read_ok = MemoryStore._read_raw_checked(path)
        violation = _commit_boundary_violation(
            entries, MemoryStore._parse_entries(previous_raw) if read_ok else []
        )
        if violation:
            raise MemoryBoundaryViolation(violation)
        content = ENTRY_DELIMITER.join(entries) if entries else ""
        try:
            atomic_write_text(path, content, tmp_prefix=".mem_")
        except (OSError, IOError) as e:
            raise RuntimeError(f"Failed to write memory file {path}: {e}")


def load_on_disk_store() -> "MemoryStore":
    """Build a fresh on-disk :class:`MemoryStore`, honoring configured char limits.

    Use this from any context that has no live agent (the messaging gateway, the
    Desktop GUI, the bare CLI ``/memory`` handler) but still needs to read or
    apply approved memory writes. Mirrors how the live agent constructs its store
    in ``agent/agent_init.py`` — including the user's ``memory.memory_char_limit``
    / ``memory.user_char_limit`` overrides — so an approval applied without a live
    agent enforces the SAME caps as one applied with one.

    Falls back to the built-in defaults if config can't be loaded, so this can
    never raise on a missing/unreadable config.
    """
    memory_char_limit = DEFAULT_MEMORY_CHAR_LIMIT
    user_char_limit = DEFAULT_USER_CHAR_LIMIT
    memory_enabled = True
    user_profile_enabled = True
    allow_batch_override = False
    try:
        from hermes_cli.config import load_config

        config = load_config() or {}
        mem_cfg = get_builtin_memory_config(config)
        memory_enabled, user_profile_enabled = get_builtin_memory_store_flags(config)
        memory_char_limit = int(mem_cfg.get("memory_char_limit", memory_char_limit))
        user_char_limit = int(mem_cfg.get("user_char_limit", user_char_limit))
        allow_batch_override = bool(
            mem_cfg.get("allow_batch_memory_char_limit_override", False)
        )
    except Exception:
        pass  # config optional - fall back to defaults rather than break /memory

    store = MemoryStore(
        memory_char_limit=memory_char_limit,
        user_char_limit=user_char_limit,
        allow_batch_override=allow_batch_override,
        memory_enabled=memory_enabled,
        user_profile_enabled=user_profile_enabled,
    )
    store.load_from_disk()
    return store
