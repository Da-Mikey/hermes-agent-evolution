"""Tool-call log with semantic-intent / syntactic-noise field classification.

#2236 — Slice A of replay-or-fork semantics (#2225).

Non-atomic tools (those with irreversible real-world side effects — sending an
email, charging a payment, consuming a single-use token) are cataloged. Every
call to such a tool is recorded with two classes of arguments:

- **semantic-intent** fields — what the user actually wants to happen
  (``recipient``, ``amount``, ``memo``). Two calls with the same semantic
  intent are *the same action* and must not be re-executed after a restore.
- **syntactic-noise** fields — per-call randomness that should NOT be treated
  as intent (``trace_id``, ``nonce``, ``request_id``). The LLM re-synthesizes
  these on every call, so a bare argument hash would wrongly signal "different
  call" after restore and defeat server-side idempotency detection.

The analyzer classifies each field and infers a stable **idempotency key**
from the semantic-intent fields alone. Slice B (#2237) will consult this key
at checkpoint-restore time to replay-or-fork.

This module is standalone — it records and classifies only. Wiring into the
MCP dispatch path happens in Slice B.
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# ── Non-atomic tool registry ────────────────────────────────────────────
#
# Tools with irreversible real-world side effects. A checkpoint-restore that
# re-runs one of these can cause a duplicate send, double charge, or token
# resurrection. Read-only / idempotent tools (search, read, list) are NOT
# listed — replaying them is harmless.

# Canonical tool names. The MCP prefix mirrors how tools are surfaced to the
# agent (``mcp__<server>__<tool>``); bare names cover non-MCP built-ins.
NON_ATOMIC_TOOLS: Dict[str, "NonAtomicToolSpec"] = {}


@dataclass(frozen=True)
class NonAtomicToolSpec:
    """Catalog entry for an irreversible tool.

    ``semantic_fields`` — argument keys that define the action's intent.
    ``noise_fields`` — argument keys that are per-call randomness.
    Unlisted fields default to noise (safer: only an explicit match counts
    as repeated intent).
    """

    name: str
    semantic_fields: tuple[str, ...] = ()
    noise_fields: tuple[str, ...] = ()
    # ``risk`` — how bad a duplicate execution is: "high" for an action that
    # cannot be undone at all (a sent email, a shell command), "medium" for one
    # that is recoverable only inside a git working tree.
    risk: str = "high"
    # ``undo`` — how the effect can be reversed, or None when it cannot.
    # "git" means the file-level effect is recoverable while inside a repo.
    undo: Optional[str] = None


def register_non_atomic_tool(
    name: str,
    semantic_fields: tuple[str, ...] = (),
    noise_fields: tuple[str, ...] = (),
    risk: str = "high",
    undo: Optional[str] = None,
) -> None:
    """Register a tool as non-atomic (irreversible side effect)."""
    spec = NonAtomicToolSpec(
        name=name,
        semantic_fields=tuple(f.lower() for f in semantic_fields),
        noise_fields=tuple(f.lower() for f in noise_fields),
        risk=risk,
        undo=undo,
    )
    NON_ATOMIC_TOOLS[name.lower()] = spec


# Seed registry with the known irreversible tool families. The canonical
# names mirror the MCP server tool-naming convention used elsewhere.
register_non_atomic_tool(
    "agentmail__send_message",
    semantic_fields=("to", "subject", "body", "cc", "bcc"),
    noise_fields=("message_id", "request_id", "trace_id"),
)
register_non_atomic_tool(
    "agentmail__send_draft",
    semantic_fields=("draft_id", "to"),
    noise_fields=("request_id",),
)
register_non_atomic_tool(
    "github__create_issue",
    semantic_fields=("owner", "repo", "title", "body"),
    noise_fields=("client_mutation_id",),
)
register_non_atomic_tool(
    "github__create_repo",
    semantic_fields=("name", "owner"),
    noise_fields=("client_mutation_id",),
)
register_non_atomic_tool(
    "stripe__create_payment",
    semantic_fields=("amount", "currency", "customer", "description"),
    noise_fields=("idempotency_key", "request_id", "nonce"),
)

# ── Built-in (non-MCP) tools with real-world effects (#568) ─────────────
#
# The five MCP entries above cover families this host mostly does not install.
# These are the tools the agent actually calls, and each can leave the host in
# a state no restore can recover: a shell command that moved a file outside a
# repo, a write into ~/.ssh, a cron job that now runs every night. Recorded so
# an unrecorded irreversible call becomes visible instead of assumed absent.
register_non_atomic_tool(
    "terminal",
    semantic_fields=("command", "workdir"),
    noise_fields=("timeout", "background", "notify", "heartbeat", "pty"),
    risk="high",
    undo=None,
)
register_non_atomic_tool(
    "write_file",
    semantic_fields=("path", "content"),
    risk="medium",
    undo="git",
)
register_non_atomic_tool(
    "patch",
    semantic_fields=("path", "old_string", "new_string", "replace_all"),
    risk="medium",
    undo="git",
)
register_non_atomic_tool(
    "skill_manage",
    semantic_fields=("action", "name", "content", "path"),
    risk="medium",
    undo="git",
)
register_non_atomic_tool(
    "cronjob",
    semantic_fields=("action", "job_id", "name", "prompt", "schedule", "enabled"),
    noise_fields=("deliver",),
    risk="medium",
    undo=None,
)
# The surfaced name of the cron tool is ``cronjob_manage`` (model_tools maps
# the legacy ``cronjob`` alias onto it); both are registered so a dispatch
# under either name is recorded.
register_non_atomic_tool(
    "cronjob_manage",
    semantic_fields=("action", "job_id", "name", "prompt", "schedule", "enabled"),
    noise_fields=("deliver",),
    risk="medium",
    undo=None,
)
register_non_atomic_tool(
    "delegate_task",
    semantic_fields=("goal", "tasks", "context"),
    noise_fields=("memory_briefing",),
    risk="medium",
    undo=None,
)

# Generic noise-field suffixes — any field matching these is noise regardless
# of the tool. Catches per-call randomness without an explicit registry entry.
_NOISE_FIELD_PATTERNS = (
    "trace_id",
    "request_id",
    "nonce",
    "idempotency_key",
    "client_mutation_id",
    "correlation_id",
    "x_request_id",
)


def is_non_atomic(tool_name: str) -> bool:
    """Return True if ``tool_name`` is registered as non-atomic.

    Matching is case-insensitive and also recognizes the MCP
    ``mcp__<server>__<tool>`` form by stripping the prefix.
    """
    key = tool_name.lower()
    if key in NON_ATOMIC_TOOLS:
        return True
    if "__" in key:
        # mcp__server__tool → try the server__tool tail
        parts = key.split("__")
        if len(parts) >= 2:
            tail = "__".join(parts[-2:])
            if tail in NON_ATOMIC_TOOLS:
                return True
            bare = parts[-1]
            if bare in NON_ATOMIC_TOOLS:
                return True
    return False


def _get_spec(tool_name: str) -> Optional[NonAtomicToolSpec]:
    key = tool_name.lower()
    if key in NON_ATOMIC_TOOLS:
        return NON_ATOMIC_TOOLS[key]
    if "__" in key:
        parts = key.split("__")
        if len(parts) >= 2:
            tail = "__".join(parts[-2:])
            if tail in NON_ATOMIC_TOOLS:
                return NON_ATOMIC_TOOLS[tail]
            bare = parts[-1]
            if bare in NON_ATOMIC_TOOLS:
                return NON_ATOMIC_TOOLS[bare]
    return None


# ── Field classifier ────────────────────────────────────────────────────


@dataclass(frozen=True)
class ClassifiedFields:
    """Result of splitting a tool call's arguments by intent class."""

    semantic: Dict[str, Any] = field(default_factory=dict)
    noise: Dict[str, Any] = field(default_factory=dict)


def classify_fields(tool_name: str, arguments: Dict[str, Any]) -> ClassifiedFields:
    """Split ``arguments`` into semantic-intent and syntactic-noise fields.

    A field is semantic if it is listed in the tool's ``semantic_fields``.
    A field is noise if it matches a noise pattern OR is listed in
    ``noise_fields``. Fields that match neither default to **noise** —
    this is the safe direction, because treating an unknown field as intent
    would suppress a legitimate re-execution.
    """
    spec = _get_spec(tool_name)
    arguments = arguments or {}
    semantic: Dict[str, Any] = {}
    noise: Dict[str, Any] = {}

    for raw_key, value in arguments.items():
        key = str(raw_key).lower()
        if spec and key in spec.semantic_fields:
            semantic[raw_key] = value
        elif spec and key in spec.noise_fields:
            noise[raw_key] = value
        elif any(pat in key for pat in _NOISE_FIELD_PATTERNS):
            noise[raw_key] = value
        else:
            # Unknown field → default to noise (safe direction).
            noise[raw_key] = value

    return ClassifiedFields(semantic=semantic, noise=noise)


# ── Idempotency key inference ───────────────────────────────────────────


def infer_idempotency_key(tool_name: str, arguments: Dict[str, Any]) -> str:
    """Return a stable idempotency key derived from semantic-intent fields.

    Two calls produce the SAME key iff their semantic intent is identical,
    regardless of syntactic-noise fields. Used by Slice B (#2237) to decide
    replay (same key) vs fork (different key) on checkpoint-restore.
    """
    classified = classify_fields(tool_name, arguments)
    # Sort keys for deterministic serialization.
    payload = json.dumps(classified.semantic, sort_keys=True, default=str)
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return f"{tool_name.lower()}:{digest[:16]}"


# ── Tool-call log ────────────────────────────────────────────────────────


@dataclass
class LoggedToolCall:
    """A recorded non-atomic tool call."""

    tool_name: str
    arguments: Dict[str, Any]
    idempotency_key: str
    classified: ClassifiedFields
    recorded_at: str
    result_digest: Optional[str] = None  # set when the result is observed


class ToolCallLog:
    """Thread-safe append-only log of non-atomic tool calls.

    The log is keyed by idempotency key so a restore-time lookup can answer
    "has this exact intent already executed?" in O(1). Slice B consults this
    to replay-or-fork.

    #567 — the log is backed by a sqlite store (``tools.idempotency_store``) so
    a gateway restart no longer erases the evidence that an irreversible
    intent was already executed. Entries are loaded on construction and
    written through on :meth:`record`. ``persist=False`` gives the old
    in-memory-only behaviour for callers that want a scratch log.
    """

    def __init__(self, *, persist: bool = True) -> None:
        self._lock = threading.Lock()
        self._entries: Dict[str, LoggedToolCall] = {}
        # #568 — a write that failed is itself a fact worth keeping. Kept apart
        # from _entries so a failure can never be mistaken for a recorded call.
        self._failures: List[Dict[str, Any]] = []
        # #613 — keys hydrated from the durable store. A row this process did
        # NOT record belongs to an earlier process, so an entry in here with
        # result_digest None is a dispatch whose outcome was never observed in
        # the process that ran it (crash, kill, restore) — unknown external
        # effect, not a same-session retry. See :func:`replay_or_fork`.
        self._hydrated_keys: set[str] = set()
        self._persist = persist
        if persist:
            self._load_persisted()

    def _load_persisted(self) -> None:
        """Hydrate entries recorded by an earlier process. Never raises: an
        unreadable store leaves an empty log rather than breaking dispatch."""
        try:
            from tools import idempotency_store

            rows = idempotency_store.load_ledger_entries()
        except Exception as exc:
            logger.warning(
                "tool_call_log: could not restore the persisted ledger (%s: %s) — "
                "starting with an empty log",
                type(exc).__name__,
                exc,
            )
            return
        for row in rows:
            try:
                arguments = json.loads(row["arguments_json"])
            except (TypeError, ValueError):
                arguments = {}
            key = row["idempotency_key"]
            self._hydrated_keys.add(key)
            self._entries[key] = LoggedToolCall(
                tool_name=row["tool_name"],
                arguments=arguments,
                idempotency_key=key,
                classified=classify_fields(row["tool_name"], arguments),
                recorded_at=row["recorded_at"],
                result_digest=row["result_digest"],
            )

    def record(
        self,
        tool_name: str,
        arguments: Dict[str, Any],
        result: Any = None,
    ) -> LoggedToolCall:
        """Record a non-atomic tool call. No-op for atomic tools.

        Returns the :class:`LoggedToolCall`. If the same idempotency key
        already exists, the existing entry is preserved (first-writer-wins)
        and its ``result_digest`` is updated if a ``result`` is supplied.
        """
        if not is_non_atomic(tool_name):
            # Atomic tools are never logged — replay is harmless.
            raise ValueError(f"{tool_name!r} is not a non-atomic tool")

        classified = classify_fields(tool_name, arguments)
        key = infer_idempotency_key(tool_name, arguments)
        entry = LoggedToolCall(
            tool_name=tool_name,
            arguments=dict(arguments or {}),
            idempotency_key=key,
            classified=classified,
            recorded_at=datetime.now(timezone.utc).isoformat(),
            result_digest=_digest_result(result),
        )
        with self._lock:
            existing = self._entries.get(key)
            if existing is not None:
                if result is not None:
                    existing.result_digest = entry.result_digest
                merged = existing
            else:
                self._entries[key] = entry
                merged = entry
        if self._persist:
            # Write-through. A store that cannot be written raises here so the
            # dispatch path records the gap (record_dispatch → record_failure)
            # instead of this call vanishing silently.
            self._persist_entry(merged)
        return merged

    def _persist_entry(self, entry: LoggedToolCall) -> None:
        from tools import idempotency_store

        idempotency_store.save_ledger_entry(
            idempotency_key=entry.idempotency_key,
            tool_name=entry.tool_name,
            arguments_json=json.dumps(entry.arguments, sort_keys=True, default=str),
            result_digest=entry.result_digest,
            recorded_at=entry.recorded_at,
        )

    def lookup(
        self, tool_name: str, arguments: Dict[str, Any]
    ) -> Optional[LoggedToolCall]:
        """Return the logged entry for this intent, or None if unseen."""
        key = infer_idempotency_key(tool_name, arguments)
        with self._lock:
            return self._entries.get(key)

    def has_executed(self, tool_name: str, arguments: Dict[str, Any]) -> bool:
        """True if a call with identical semantic intent is logged."""
        return self.lookup(tool_name, arguments) is not None

    def all_entries(self) -> List[LoggedToolCall]:
        with self._lock:
            return list(self._entries.values())

    def record_failed(
        self,
        tool_name: str,
        arguments: Dict[str, Any],
        error: Any,
    ) -> Dict[str, Any]:
        """Record that a non-atomic call could NOT be written to the ledger.

        This is a ledger **gap**, not a call record: the call may have run and
        left no trace. Kept in a separate list so it can never be read as
        "nothing happened", and logged at WARNING so it reaches the trail.

        Never raises — it is called from an ``except`` handler.
        """
        failure = {
            "tool_name": tool_name,
            "arguments": dict(arguments or {}),
            "error": f"{type(error).__name__}: {error}",
            "recorded_at": datetime.now(timezone.utc).isoformat(),
        }
        with self._lock:
            self._failures.append(failure)
            count = len(self._failures)
        logger.warning(
            "tool_call_log: FAILED to record non-atomic call %r (%s) — "
            "an irreversible call may be untraced (ledger gap #%d)",
            tool_name,
            failure["error"],
            count,
        )
        return failure

    @property
    def failure_count(self) -> int:
        """Number of writes to this ledger that failed (trail gaps)."""
        with self._lock:
            return len(self._failures)

    def failures(self) -> List[Dict[str, Any]]:
        with self._lock:
            return list(self._failures)

    def from_prior_process(self, idempotency_key: str) -> bool:
        """True when this entry was hydrated from the store, not recorded here.

        An entry from an earlier process whose ``result_digest`` is still None
        is an unresolved dispatch: the call was recorded at dispatch time and
        the process that issued it never came back with a result. (#613)
        """
        with self._lock:
            return idempotency_key in self._hydrated_keys

    def resolve_unknown_effect(self, idempotency_key: str) -> bool:
        """Release the unknown-effect hold on one intent after a human decision.

        Drops the entry from this process and, when persisting, deletes the
        ledger row so the hold does not come back on the next restart. The
        next identical call is then free to execute (fork). Returns True when
        a prior-process entry was actually released. (#613)
        """
        with self._lock:
            had = idempotency_key in self._hydrated_keys
            self._entries.pop(idempotency_key, None)
            self._hydrated_keys.discard(idempotency_key)
        if self._persist:
            from tools import idempotency_store

            idempotency_store.delete_ledger_entry(idempotency_key)
        return had

    def unresolved_prior_intents(self) -> List[LoggedToolCall]:
        """Prior-process dispatches whose outcome was never observed. (#613)"""
        with self._lock:
            keys = set(self._hydrated_keys)
            return [
                entry
                for key, entry in self._entries.items()
                if key in keys and entry.result_digest is None
            ]

    def clear(self) -> None:
        """Drop every entry — memory and, when persisted, the stored ledger.

        An explicit wipe, not a restart: a new process hydrates from the store
        (see ``_load_persisted``), so surviving a restart does not depend on
        this method keeping anything.
        """
        with self._lock:
            self._entries.clear()
            self._failures.clear()
            self._hydrated_keys.clear()
        if self._persist:
            from tools import idempotency_store

            idempotency_store.clear_ledger()


def _digest_result(result: Any) -> Optional[str]:
    if result is None:
        return None
    try:
        payload = json.dumps(result, sort_keys=True, default=str)
    except (TypeError, ValueError):
        payload = str(result)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


# ── Replay-or-fork decision (Slice B, #2237) ─────────────────────────────


def replay_or_fork(tool_name: str, arguments: Dict[str, Any]) -> Optional[str]:
    """Decide replay vs fork for a non-atomic tool call.

    Returns a JSON string to **replay** (the call already executed with this
    exact semantic intent and its result was observed) or ``None`` to
    **execute normally** (fork). Read-only / atomic tools always return
    ``None`` — replaying them is harmless and they are never logged.

    A third outcome exists (#613): when the same intent was dispatched by an
    earlier process and no result was ever observed, replay_or_fork returns an
    ``outcome_uncertain`` marker — nothing executes until the user decides
    (see :meth:`ToolCallLog.resolve_unknown_effect`).

    Slice B (#2237): after a checkpoint-restore, a previously-succeeded
    non-atomic call must NOT be re-executed (that would duplicate a real-world
    side effect — a second email, a double charge). This consults the
    tool-call log's idempotency key to answer "has this exact intent already
    executed successfully?". A call whose intent differs from anything logged
    returns ``None`` (fork) so it is never silently re-run as a duplicate.
    """
    if not is_non_atomic(tool_name):
        return None
    log = get_default_log()
    existing = log.lookup(tool_name, arguments)
    # Only replay calls whose result was actually observed (result_digest set).
    if existing is not None and existing.result_digest is not None:
        return json.dumps(
            {
                "success": True,
                "replayed": True,
                "tool": tool_name,
                "idempotency_key": existing.idempotency_key,
                "note": (
                    "This non-atomic tool call already executed with identical "
                    "semantic intent (see idempotency_key). Replaying the prior "
                    "result instead of re-executing to avoid a duplicate "
                    "real-world side effect."
                ),
            },
            ensure_ascii=False,
        )
    # #613 — a call recorded by an EARLIER process whose result was never
    # observed (digest None) is an unknown external effect, not a fresh
    # intent: re-executing it could duplicate a real-world side effect. Hold
    # it for an explicit decision instead of forking.
    #
    # The hold is deliberately narrow. An entry recorded by THIS process with
    # digest None is a same-session repeat — the dispatch path records the
    # intent before running the tool and does not write the digest back
    # (#573), so a record-in-process can never be read as "unknown". Those
    # still fork; blocking them would stop every repeated command.
    if existing is not None and log.from_prior_process(existing.idempotency_key):
        return json.dumps(
            {
                "success": False,
                "executed": False,
                "replayed": False,
                "outcome_uncertain": True,
                "requires_decision": True,
                "tool": tool_name,
                "idempotency_key": existing.idempotency_key,
                "error": (
                    "An identical non-atomic call was dispatched by an earlier "
                    "process and its outcome was never recorded. Nothing ran "
                    "now: re-executing it could duplicate a real-world side "
                    "effect. Ask the user whether to run it again; if they "
                    "confirm, release the hold for this key with "
                    "`python3 -m tools.tool_call_log --resolve "
                    f"{existing.idempotency_key}` (run from the hermes-agent "
                    "source tree) and re-issue the call."
                ),
            },
            ensure_ascii=False,
        )
    return None


# Module-level singleton — the default log used by the agent session.
# Slice B will reset/restore this on checkpoint-restore.
_default_log: Optional[ToolCallLog] = None
_default_log_lock = threading.Lock()


def get_default_log() -> ToolCallLog:
    """Return the process-wide default :class:`ToolCallLog`."""
    global _default_log
    with _default_log_lock:
        if _default_log is None:
            _default_log = ToolCallLog()
        return _default_log


def reset_default_log() -> ToolCallLog:
    """Clear and return the default log (used on checkpoint-restore)."""
    log = get_default_log()
    log.clear()
    return log


# ── Dispatch-path recording (#2236, hardened by #568) ────────────────────


def record_failure(tool_name: str, arguments: Dict[str, Any], error: Any) -> None:
    """Record a ledger write that failed. Never raises.

    Resolves the default log through the module global so a test can patch
    ``tools.tool_call_log.get_default_log`` and see the failure land.
    """
    try:
        get_default_log().record_failed(tool_name, arguments, error)
    except Exception:  # pragma: no cover — the logger is the last resort
        logger.warning(
            "tool_call_log: could not record a ledger failure for %r: %s",
            tool_name,
            error,
            exc_info=True,
        )


def record_dispatch(tool_name: str, arguments: Dict[str, Any]) -> bool:
    """Record a dispatched call when the tool is non-atomic. Never raises.

    Returns True when the call was written to the ledger, False for an atomic
    tool or when the write failed. A failed write is itself recorded (see
    :func:`record_failure`) so an unrecorded irreversible call leaves a trace
    instead of vanishing into a bare ``except: pass``.

    Only the call is recorded here, without a result — so ``result_digest``
    stays ``None`` and :func:`replay_or_fork` will not replay it. Registering
    high-frequency tools (``terminal``, ``write_file``) therefore cannot
    suppress a legitimate repeat execution.
    """
    try:
        if not is_non_atomic(tool_name):
            return False
        get_default_log().record(tool_name, arguments)
        return True
    except Exception as exc:
        record_failure(tool_name, arguments, exc)
        return False


# ── CLI: release an unknown-effect hold (#613) ───────────────────────────


def _main(argv: Optional[List[str]] = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        prog="python3 -m tools.tool_call_log",
        description=(
            "List non-atomic calls an earlier process dispatched without ever "
            "recording an outcome, or release the hold on one of them after "
            "the user has confirmed it may run again."
        ),
    )
    parser.add_argument(
        "--list-unknown",
        action="store_true",
        help="list prior-process dispatches whose outcome was never observed",
    )
    parser.add_argument(
        "--resolve",
        metavar="IDEMPOTENCY_KEY",
        help="release the unknown-effect hold on this key so it may run again",
    )
    args = parser.parse_args(argv)
    if args.resolve:
        released = get_default_log().resolve_unknown_effect(args.resolve)
        if released:
            print(f"released {args.resolve}")
            return 0
        print(f"no unresolved prior-process entry for {args.resolve}")
        return 1
    entries = get_default_log().unresolved_prior_intents()
    for entry in entries:
        print(f"{entry.idempotency_key}\t{entry.tool_name}\t{entry.recorded_at}")
    if not entries:
        print("no unresolved prior-process dispatches")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(_main())
