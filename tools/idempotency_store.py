# -*- coding: utf-8 -*-
"""Durable backing for the idempotency ledger and session approval cache (#567).

Both stores used to live only in process memory: ``tools.tool_call_log.ToolCallLog``
kept a dict and ``tools.approval._session_approved`` kept a set. A gateway restart
— an allow-listed, routine action — therefore erased the evidence that an
irreversible intent had already executed, and forgot every session approval.

This module is the persistence layer only. It owns two tables in a small
per-profile sqlite file (``<hermes home>/idempotency_ledger.db``, WAL):

``idempotency_ledger``
    one row per recorded non-atomic call, keyed by idempotency key:
    ``(tool_name, arguments_json, result_digest, recorded_at)``.

``session_approvals``
    one row per session-scoped approval: ``(session_key, pattern_key,
    approved_at)``. Rows expire after :func:`approval_ttl_seconds` so a durable
    approval does not silently become a permanent one.

Why a dedicated file and not ``state.db``: ``state.db`` is the session store, with
its own migration, lock-owner and corruption-repair regime; sibling stores
(``verification_evidence.db``) already follow the per-store-file pattern.

Every function is safe to call when the database cannot be opened — the caller
decides whether a failure is fatal (the ledger records it as a gap) or merely
worth a warning (an approval the user already gave).

The durable ledger is bounded at write time (#567 rework): the stored payload is
a redacted, truncated preview and the table keeps only the newest
:func:`max_ledger_rows` rows. A store that persists every full argument payload,
forever, would be a worse leak than the in-memory one it replaced.
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

logger = logging.getLogger(__name__)

#: How long a session-scoped approval survives a restart. Overridable by env so
#: a test (or an operator) can shorten it without touching the code.
DEFAULT_APPROVAL_TTL_SECONDS = 12 * 60 * 60
APPROVAL_TTL_ENV = "HERMES_SESSION_APPROVAL_TTL_SECONDS"

#: Row cap for the durable ledger — the same number as the in-memory store's
#: ``MAX_ENTRIES`` (#574), so the two bounds cannot disagree. Newest rows win:
#: the oldest are deleted at write time and hydration reads at most this many.
#: Overridable by env so a test (or an operator) can shrink it without touching
#: the code.
MAX_LEDGER_ROWS = 2048
LEDGER_MAX_ROWS_ENV = "HERMES_IDEMPOTENCY_LEDGER_MAX_ROWS"

#: Preview shape, shared with the in-memory bound (#574): a retained string is
#: redacted then cut to MAX_PREVIEW_VALUE_CHARS with a visible '…[+N chars]'
#: marker, containers keep at most MAX_PREVIEW_ITEMS items, and nesting stops
#: at MAX_PREVIEW_DEPTH. A stored row is a preview, never the whole payload.
MAX_PREVIEW_VALUE_CHARS = 512
MAX_PREVIEW_ITEMS = 8
MAX_PREVIEW_DEPTH = 3

# Resolved lazily by _resolve_redactor() — agent.redact is not imported at
# module load, so this module stays importable from anywhere in the tree.
_REDACT_FN: Any = None
_REDACT_RESOLVED = False


def max_ledger_rows() -> int:
    """Row cap for the durable ledger, overridable by env for tests/ops."""
    raw = (os.environ.get(LEDGER_MAX_ROWS_ENV) or "").strip()
    if raw:
        try:
            value = int(raw)
            if value > 0:
                return value
        except ValueError:
            logger.warning(
                "idempotency_store: ignoring non-numeric %s=%r",
                LEDGER_MAX_ROWS_ENV,
                raw,
            )
    return MAX_LEDGER_ROWS


def _resolve_redactor() -> Any:
    """Resolve the project redactor once, without a module-load import cycle."""
    global _REDACT_FN, _REDACT_RESOLVED
    if not _REDACT_RESOLVED:
        _REDACT_RESOLVED = True
        try:
            from agent.redact import redact_sensitive_text as _fn

            _REDACT_FN = _fn
        except Exception:
            _REDACT_FN = None
    return _REDACT_FN


def _preview_text(text: str) -> str:
    """Redact, then bound, one string value. Fails closed on the redactor."""
    redact = _resolve_redactor()
    if redact is None:
        return "<redactor-unavailable: value not retained>"
    try:
        text = redact(text, force=True)
    except Exception:
        return "<redaction-failed: value not retained>"
    if len(text) <= MAX_PREVIEW_VALUE_CHARS:
        return text
    return (
        text[:MAX_PREVIEW_VALUE_CHARS]
        + f"…[+{len(text) - MAX_PREVIEW_VALUE_CHARS} chars]"
    )


def _preview_key(key: Any, taken: Set[str]) -> str:
    """Redact, bound and de-duplicate one dict key.

    Keys used to be copied verbatim, so one 50k-char key kept the stored
    preview unbounded even though every value was capped (#567 follow-up).
    Keys get the same redact-then-cap treatment as string values and are
    always strings: JSON object keys are strings, and a non-str key breaks
    ``json.dumps(..., sort_keys=True)``. A cap can collapse two long keys
    onto the same prefix, so a collision gets a numeric suffix rather than
    silently overwriting the first entry.
    """
    raw = str(key)
    candidate = _preview_text(raw)
    suffix = 2
    while candidate in taken:
        candidate = _preview_text(f"{raw}#{suffix}")
        suffix += 1
    return candidate


def _preview_value(value: Any, depth: int = 0) -> Any:
    if depth > MAX_PREVIEW_DEPTH:
        return "<…: depth limit>"
    if isinstance(value, str):
        return _preview_text(value)
    if isinstance(value, dict):
        out: Dict[str, Any] = {}
        for k, v in list(value.items())[:MAX_PREVIEW_ITEMS]:
            out[_preview_key(k, set(out))] = _preview_value(v, depth + 1)
        if len(value) > MAX_PREVIEW_ITEMS:
            marker = _preview_key("…", set(out))
            out[marker] = f"<+{len(value) - MAX_PREVIEW_ITEMS} keys>"
        return out
    if isinstance(value, (list, tuple)):
        out_list = [
            _preview_value(v, depth + 1) for v in list(value)[:MAX_PREVIEW_ITEMS]
        ]
        if len(value) > MAX_PREVIEW_ITEMS:
            out_list.append(f"<+{len(value) - MAX_PREVIEW_ITEMS} items>")
        return out_list
    return value


def preview_arguments_json(arguments_json: str) -> str:
    """Return a bounded, redacted preview of an argument payload.

    The idempotency key lives in its own column and is computed from the FULL
    arguments before this runs, so trimming the payload cannot change which
    call a row answers for — ``lookup`` / ``replay_or_fork`` still match.
    """
    try:
        parsed = json.loads(arguments_json)
    except (TypeError, ValueError):
        return _preview_text(str(arguments_json))
    return json.dumps(_preview_value(parsed), sort_keys=True, default=str)


_SCHEMA_DDL = (
    """
    CREATE TABLE IF NOT EXISTS idempotency_ledger (
        idempotency_key TEXT PRIMARY KEY,
        tool_name       TEXT NOT NULL,
        arguments_json  TEXT NOT NULL,
        result_digest   TEXT,
        recorded_at     TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS session_approvals (
        session_key TEXT NOT NULL,
        pattern_key TEXT NOT NULL,
        approved_at REAL NOT NULL,
        PRIMARY KEY (session_key, pattern_key)
    )
    """,
)


def db_path() -> Path:
    """Location of the store: one file per profile home."""
    from hermes_constants import get_hermes_home

    return get_hermes_home() / "idempotency_ledger.db"


def _ensure_schema(conn: sqlite3.Connection) -> None:
    for ddl in _SCHEMA_DDL:
        conn.execute(ddl)
    conn.commit()


def _connect() -> sqlite3.Connection:
    from hermes_cli.sqlite_util import open_db

    return open_db(
        db_path(), db_label="idempotency_ledger.db", initialize=_ensure_schema
    )


def _transaction():
    from hermes_cli.sqlite_util import transaction

    return transaction(_connect())


# ── idempotency ledger ──────────────────────────────────────────────────


def load_ledger_entries() -> List[Dict[str, Any]]:
    """Return the persisted ledger rows, oldest first, bounded to the cap.

    Rows past :func:`max_ledger_rows` are never hydrated: a store that was
    written before the bound existed must not be read whole into process
    memory on the first lookup after a restart.
    """
    with _transaction() as conn:
        rows = conn.execute(
            "SELECT idempotency_key, tool_name, arguments_json, result_digest, recorded_at "
            "FROM idempotency_ledger ORDER BY recorded_at DESC, rowid DESC LIMIT ?",
            (max_ledger_rows(),),
        ).fetchall()
    entries = [
        {
            "idempotency_key": row["idempotency_key"],
            "tool_name": row["tool_name"],
            "arguments_json": row["arguments_json"],
            "result_digest": row["result_digest"],
            "recorded_at": row["recorded_at"],
        }
        for row in rows
    ]
    entries.reverse()
    return entries


def save_ledger_entry(
    *,
    idempotency_key: str,
    tool_name: str,
    arguments_json: str,
    result_digest: Optional[str],
    recorded_at: str,
) -> None:
    """Insert or update one ledger row (first-writer-wins on the call itself,
    the digest is refreshed when a result is later observed).

    The payload is stored as a bounded preview (:func:`preview_arguments_json`)
    and the table is pruned to the newest :func:`max_ledger_rows` rows, so the
    durable ledger cannot grow without limit.
    """
    bounded_json = preview_arguments_json(arguments_json)
    with _transaction() as conn:
        conn.execute(
            "INSERT INTO idempotency_ledger "
            "(idempotency_key, tool_name, arguments_json, result_digest, recorded_at) "
            "VALUES (?, ?, ?, ?, ?) "
            "ON CONFLICT(idempotency_key) DO UPDATE SET "
            "result_digest = COALESCE(excluded.result_digest, idempotency_ledger.result_digest)",
            (idempotency_key, tool_name, bounded_json, result_digest, recorded_at),
        )
        conn.execute(
            "DELETE FROM idempotency_ledger WHERE idempotency_key NOT IN ("
            "SELECT idempotency_key FROM idempotency_ledger "
            "ORDER BY recorded_at DESC, rowid DESC LIMIT ?"
            ")",
            (max_ledger_rows(),),
        )


def clear_ledger() -> None:
    with _transaction() as conn:
        conn.execute("DELETE FROM idempotency_ledger")


# ── session approvals ───────────────────────────────────────────────────


def approval_ttl_seconds() -> float:
    """TTL for a persisted session-scoped approval, in seconds."""
    raw = (os.environ.get(APPROVAL_TTL_ENV) or "").strip()
    if raw:
        try:
            value = float(raw)
            if value > 0:
                return value
        except ValueError:
            logger.warning(
                "idempotency_store: ignoring non-numeric %s=%r", APPROVAL_TTL_ENV, raw
            )
    return float(DEFAULT_APPROVAL_TTL_SECONDS)


def save_session_approval(
    session_key: str, pattern_key: str, *, now: Optional[float] = None
) -> None:
    """Persist one session approval, stamped with the approval time.

    Also prunes rows that have already expired: they were filtered at read
    time but never deleted, so the table grew without bound for abandoned
    session keys (#567 follow-up). The write path is the natural caller
    because every approval writes exactly one row.
    """
    stamp = time.time() if now is None else now
    cutoff = stamp - approval_ttl_seconds()
    with _transaction() as conn:
        conn.execute(
            "INSERT INTO session_approvals (session_key, pattern_key, approved_at) "
            "VALUES (?, ?, ?) ON CONFLICT(session_key, pattern_key) "
            "DO UPDATE SET approved_at = excluded.approved_at",
            (session_key, pattern_key, stamp),
        )
        conn.execute(
            "DELETE FROM session_approvals WHERE approved_at < ?", (cutoff,)
        )


def load_session_approvals(
    session_key: str, *, now: Optional[float] = None
) -> Set[str]:
    """Return the still-unexpired persisted approvals for ``session_key``."""
    moment = time.time() if now is None else now
    cutoff = moment - approval_ttl_seconds()
    with _transaction() as conn:
        rows = conn.execute(
            "SELECT pattern_key FROM session_approvals "
            "WHERE session_key = ? AND approved_at >= ?",
            (session_key, cutoff),
        ).fetchall()
    return {row["pattern_key"] for row in rows}


def prune_expired_approvals(*, now: Optional[float] = None) -> int:
    """Delete expired approval rows; returns how many were removed."""
    moment = time.time() if now is None else now
    cutoff = moment - approval_ttl_seconds()
    with _transaction() as conn:
        cursor = conn.execute(
            "DELETE FROM session_approvals WHERE approved_at < ?", (cutoff,)
        )
        return cursor.rowcount if cursor.rowcount is not None else 0


def clear_session_approvals(session_key: str) -> None:
    with _transaction() as conn:
        conn.execute(
            "DELETE FROM session_approvals WHERE session_key = ?", (session_key,)
        )
