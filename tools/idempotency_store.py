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
"""

from __future__ import annotations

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
    """Return every persisted ledger row, oldest first."""
    with _transaction() as conn:
        rows = conn.execute(
            "SELECT idempotency_key, tool_name, arguments_json, result_digest, recorded_at "
            "FROM idempotency_ledger ORDER BY recorded_at"
        ).fetchall()
    return [
        {
            "idempotency_key": row["idempotency_key"],
            "tool_name": row["tool_name"],
            "arguments_json": row["arguments_json"],
            "result_digest": row["result_digest"],
            "recorded_at": row["recorded_at"],
        }
        for row in rows
    ]


def save_ledger_entry(
    *,
    idempotency_key: str,
    tool_name: str,
    arguments_json: str,
    result_digest: Optional[str],
    recorded_at: str,
) -> None:
    """Insert or update one ledger row (first-writer-wins on the call itself,
    the digest is refreshed when a result is later observed)."""
    with _transaction() as conn:
        conn.execute(
            "INSERT INTO idempotency_ledger "
            "(idempotency_key, tool_name, arguments_json, result_digest, recorded_at) "
            "VALUES (?, ?, ?, ?, ?) "
            "ON CONFLICT(idempotency_key) DO UPDATE SET "
            "result_digest = COALESCE(excluded.result_digest, idempotency_ledger.result_digest)",
            (idempotency_key, tool_name, arguments_json, result_digest, recorded_at),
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
    """Persist one session approval, stamped with the approval time."""
    stamp = time.time() if now is None else now
    with _transaction() as conn:
        conn.execute(
            "INSERT INTO session_approvals (session_key, pattern_key, approved_at) "
            "VALUES (?, ?, ?) ON CONFLICT(session_key, pattern_key) "
            "DO UPDATE SET approved_at = excluded.approved_at",
            (session_key, pattern_key, stamp),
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
