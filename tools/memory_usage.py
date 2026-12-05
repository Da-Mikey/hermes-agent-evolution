"""Per-entry usage evidence for the memory store: survival counts + an eviction ledger.

The ranked eviction policy (:mod:`agent.memory_eviction`) wants three things —
recency, access and provenance. The §-delimited store carries none of them
natively: no timestamps, no read counts, provenance only if an entry was tagged.
This module supplies the missing two from what the store genuinely knows.

**Survivals, not reads.** MEMORY.md is injected whole on every turn, so "how
often was this entry read" is a constant and says nothing. What does
differentiate entries is how long they have *held their place*: a fact that has
come through thirty consolidation rewrites intact has proven more than one
written yesterday. ``survivals`` counts exactly that — incremented for every
entry present in both the previous and the new state of the file.

**Reaffirmation.** A duplicate ``add`` of an existing entry is a deliberate
re-assertion of that fact — the strongest access signal this store can observe —
so it is worth several survivals, not one.

**An eviction ledger.** The policy's verdicts are otherwise invisible: nothing
records what was evicted, when, or why. ``.memory_evictions.jsonl`` keeps the
last few hundred so the rule can be reviewed against its outcomes instead of
being trusted.

Everything here is FAIL-OPEN: a sidecar problem must never block or corrupt a
memory write. Callers treat every return as advisory.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

logger = logging.getLogger("tools.memory_tool")

USAGE_FILE = ".memory_usage.json"
EVICTION_LOG_FILE = ".memory_evictions.jsonl"

# A re-asserted fact is worth this many ordinary survivals.
REAFFIRM_BONUS = 3

# Bounded ledger: keep the newest N records once the file grows past this.
EVICTION_LOG_MAX_BYTES = 512 * 1024
EVICTION_LOG_KEEP = 400


def _dir() -> Path:
    from tools.memory_tool_store import get_memory_dir

    return get_memory_dir()


def usage_path() -> Path:
    return _dir() / USAGE_FILE


def eviction_log_path() -> Path:
    return _dir() / EVICTION_LOG_FILE


def digest(text: str) -> str:
    """Stable identity for an entry: its display text, normalised."""
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()[:16]


def load_usage() -> Dict[str, Dict[str, Any]]:
    """Read the usage sidecar. Missing/corrupt/unreadable all yield ``{}``."""
    try:
        raw = usage_path().read_text(encoding="utf-8")
        data = json.loads(raw)
    except (OSError, IOError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    clean: Dict[str, Dict[str, Any]] = {}
    for key, value in data.items():
        if not isinstance(value, dict):
            continue
        try:
            clean[str(key)] = {
                "first_seen": float(value.get("first_seen") or 0.0),
                "last_seen": float(value.get("last_seen") or 0.0),
                "survivals": int(value.get("survivals") or 0),
            }
        except (TypeError, ValueError):
            continue
    return clean


def save_usage(usage: Dict[str, Dict[str, Any]]) -> bool:
    """Persist the usage sidecar atomically. Fail-open."""
    try:
        directory = _dir()
        directory.mkdir(parents=True, exist_ok=True)
        tmp = directory / (USAGE_FILE + ".tmp")
        tmp.write_text(json.dumps(usage, separators=(",", ":"), sort_keys=True), encoding="utf-8")
        os.replace(tmp, usage_path())
        return True
    except (OSError, IOError, TypeError, ValueError):
        logger.debug("Could not persist memory usage sidecar", exc_info=True)
        return False


def note_write(
    previous_texts: Sequence[str],
    new_texts: Sequence[str],
    now: Optional[float] = None,
    usage: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Dict[str, Any]]:
    """Update survival/recency evidence across one store write.

    * entries present in both states → ``survivals += 1``, ``last_seen = now``
    * entries that appear for the first time → ``first_seen = now``, ``survivals = 0``
      (a fact with no history has proven nothing yet)
    * entries no longer present → dropped, so the sidecar stays bounded

    Returns the updated mapping; also writes it back unless persistence fails.
    """
    now_ts = time.time() if now is None else now
    index = dict(usage if usage is not None else load_usage())
    before = {digest(t) for t in previous_texts}
    after = {digest(t) for t in new_texts}

    updated: Dict[str, Dict[str, Any]] = {}
    for key in after:
        record = index.get(key)
        if record is None:
            updated[key] = {"first_seen": now_ts, "last_seen": now_ts, "survivals": 0}
            continue
        survivals = record["survivals"] + (1 if key in before else 0)
        updated[key] = {
            "first_seen": record["first_seen"] or now_ts,
            "last_seen": now_ts,
            "survivals": survivals,
        }
    save_usage(updated)
    return updated


def note_reaffirmation(text: str, now: Optional[float] = None) -> bool:
    """A duplicate add re-asserted this entry: credit it several survivals."""
    now_ts = time.time() if now is None else now
    index = load_usage()
    key = digest(text)
    record = index.get(key)
    if record is None:
        index[key] = {"first_seen": now_ts, "last_seen": now_ts, "survivals": REAFFIRM_BONUS}
    else:
        record["last_seen"] = now_ts
        record["survivals"] = record["survivals"] + REAFFIRM_BONUS
    return save_usage(index)


def record_evictions(
    target: str,
    evicted_texts: Iterable[str],
    *,
    reason: str = "",
    scores: Optional[Dict[str, float]] = None,
    trust_tiers: Optional[Dict[str, str]] = None,
    now: Optional[float] = None,
) -> bool:
    """Append one JSON line per evicted entry to the ledger. Fail-open.

    The text is truncated: the ledger is for reviewing the POLICY, and the
    evicted entry itself is recoverable from the store's snapshots.
    """
    now_ts = time.time() if now is None else now
    scores = scores or {}
    trust_tiers = trust_tiers or {}
    lines: List[str] = []
    for text in evicted_texts:
        key = digest(text)
        lines.append(
            json.dumps(
                {
                    "ts": now_ts,
                    "target": target,
                    "reason": reason,
                    "digest": key,
                    "trust": trust_tiers.get(key, "unknown"),
                    "score": round(float(scores[key]), 6) if key in scores else None,
                    "text": text[:200],
                },
                ensure_ascii=False,
            )
        )
    if not lines:
        return False
    try:
        path = eviction_log_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as handle:
            handle.write("\n".join(lines) + "\n")
        _rotate_if_large(path)
        return True
    except (OSError, IOError, TypeError, ValueError):
        logger.debug("Could not append to the memory eviction ledger", exc_info=True)
        return False


def _rotate_if_large(path: Path) -> None:
    """Keep the ledger bounded: retain the newest ``EVICTION_LOG_KEEP`` records."""
    try:
        if path.stat().st_size <= EVICTION_LOG_MAX_BYTES:
            return
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        kept = lines[-EVICTION_LOG_KEEP:]
        path.write_text("\n".join(kept) + "\n", encoding="utf-8")
    except (OSError, IOError):
        logger.debug("Could not rotate the memory eviction ledger", exc_info=True)


def fingerprint_for_ranking(entries: Sequence[str]) -> Dict[str, Dict[str, Any]]:
    """Convenience: the usage records for a set of stored entries, by digest."""
    usage = load_usage()
    return {digest(text): usage.get(digest(text), {}) for text in entries}
