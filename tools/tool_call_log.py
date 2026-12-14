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


# ── Retention bounds (#573) ─────────────────────────────────────────────
#
# The ledger outlives any single turn: the default log is a process-wide
# singleton and the gateway process runs for days. Two slow costs follow from
# an unbounded log, neither visible in CI:
#
# - **growth** O(uptime) instead of O(cap) — ~950 recorded calls/day, no
#   eviction and no production clear path;
# - **retention of the payload text** — `record()` stores the arguments
#   verbatim, so a `write_file` body or a `terminal` command line that carries
#   a token inline sits in process memory for the life of the process.
#
# So the entry count is capped (oldest first) and every retained value is a
# bounded *preview*. Nothing that identifies the call is lost: the idempotency
# key is computed from the full arguments before truncation, and
# ``arguments_digest`` carries a digest of the full payload — so two calls that
# differ only beyond the preview remain distinguishable.
MAX_ENTRIES = 2048
MAX_FAILURES = 256
MAX_VALUE_CHARS = 512
MAX_PREVIEW_ITEMS = 8
MAX_PREVIEW_DEPTH = 3

# Resolved lazily by _resolve_redactor() — agent.redact is not imported at
# module load, so this module stays importable from anywhere in the tree.
_REDACT_FN: Any = None
_REDACT_RESOLVED = False


def _digest_payload(arguments: Optional[Dict[str, Any]]) -> str:
    """Digest of the FULL argument payload, taken before any truncation.

    Identity survives truncation because this is computed on the whole
    payload: two calls whose text differs only past ``MAX_VALUE_CHARS`` get
    different digests even though their previews match.
    """
    try:
        payload = json.dumps(arguments or {}, sort_keys=True, default=str)
    except (TypeError, ValueError):
        payload = repr(arguments)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _resolve_redactor() -> Any:
    """Resolve the project redactor once, without a module-load import cycle."""
    global _REDACT_FN, _REDACT_RESOLVED
    if not _REDACT_RESOLVED:
        _REDACT_RESOLVED = True
        try:
            from agent.redact import redact_sensitive_text as _fn

            _REDACT_FN = _fn
        except Exception:  # pragma: no cover — module broken or mid-import
            _REDACT_FN = None
    return _REDACT_FN


def _preview_text(text: str) -> str:
    """Redact known secret shapes, then bound the length.

    Redaction runs **before** truncation: cutting first can slice a token so
    that no pattern matches the remainder, leaving a usable prefix in memory —
    and a short command is under the limit anyway, so truncation alone would
    keep a short secret whole (which is how this was found).

    Fails closed. If the redactor cannot be resolved or raises, the text is
    dropped rather than retained raw: the ledger keeps the idempotency key and
    the payload digest, which are all anything reads it for.
    """
    redact = _resolve_redactor()
    if redact is None:
        return "<redactor-unavailable: value not retained>"
    try:
        text = redact(text, force=True)
    except Exception:
        return "<redaction-failed: value not retained>"
    if len(text) <= MAX_VALUE_CHARS:
        return text
    return text[:MAX_VALUE_CHARS] + f"…[+{len(text) - MAX_VALUE_CHARS} chars]"


def _preview(value: Any, depth: int = 0) -> Any:
    """Return a bounded, JSON-safe copy of ``value``.

    A cut value says how much was dropped (``…[+N chars]`` / ``+N more
    items``). That marker is the point: a preview that reads as the whole
    payload is exactly the failure this guards against.
    """
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        return _preview_text(value)
    if isinstance(value, (bytes, bytearray)):
        return _preview(bytes(value).decode("utf-8", "replace"), depth)
    if depth >= MAX_PREVIEW_DEPTH:
        return f"<{type(value).__name__} nested deeper than {MAX_PREVIEW_DEPTH}>"
    if isinstance(value, dict):
        items = list(value.items())
        out: Dict[str, Any] = {
            str(k): _preview(v, depth + 1) for k, v in items[:MAX_PREVIEW_ITEMS]
        }
        if len(items) > MAX_PREVIEW_ITEMS:
            marker = "__truncated__"
            while marker in out:
                marker = "_" + marker
            out[marker] = f"+{len(items) - MAX_PREVIEW_ITEMS} more items"
        return out
    if isinstance(value, (list, tuple, set, frozenset)):
        seq = list(value)
        out_list = [_preview(v, depth + 1) for v in seq[:MAX_PREVIEW_ITEMS]]
        if len(seq) > MAX_PREVIEW_ITEMS:
            out_list.append(f"…+{len(seq) - MAX_PREVIEW_ITEMS} more items")
        return out_list
    try:
        text = str(value)
    except Exception:  # a __str__ that raises must not break the ledger
        return f"<{type(value).__name__} unprintable>"
    return _preview(text, depth)


def _preview_arguments(arguments: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Bounded copy of an argument dict — never the full payload text."""
    return {str(k): _preview(v) for k, v in (arguments or {}).items()}


def _preview_classified(classified: ClassifiedFields) -> ClassifiedFields:
    return ClassifiedFields(
        semantic=_preview_arguments(classified.semantic),
        noise=_preview_arguments(classified.noise),
    )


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
    # #573 — digest of the full pre-truncation payload. ``arguments`` is a
    # bounded preview, so this is what still tells two look-alike calls apart.
    arguments_digest: Optional[str] = None


class ToolCallLog:
    """Thread-safe append-only *bounded* log of non-atomic tool calls.

    The log is keyed by idempotency key so a restore-time lookup can answer
    "has this exact intent already executed?" in O(1). Slice B consults this
    to replay-or-fork.

    Both stores are capped (``max_entries`` / ``max_failures``), evicting the
    oldest first, so the ledger's footprint is O(cap) rather than O(uptime)
    in a process that must stay up for days (#573).
    """

    def __init__(
        self,
        max_entries: int = MAX_ENTRIES,
        max_failures: int = MAX_FAILURES,
    ) -> None:
        if max_entries < 1:
            raise ValueError("max_entries must be >= 1")
        if max_failures < 1:
            raise ValueError("max_failures must be >= 1")
        self._lock = threading.Lock()
        self._entries: Dict[str, LoggedToolCall] = {}
        # #568 — a write that failed is itself a fact worth keeping. Kept apart
        # from _entries so a failure can never be mistaken for a recorded call.
        self._failures: List[Dict[str, Any]] = []
        self._max_entries = max_entries
        self._max_failures = max_failures
        self._evicted = 0

    def _trim_locked(self, store: Any, limit: int) -> None:
        """Evict the oldest items of ``store`` until it fits ``limit``."""
        overflow = len(store) - limit
        if overflow <= 0:
            return
        if isinstance(store, dict):
            for _ in range(overflow):
                del store[next(iter(store))]
        else:
            del store[:overflow]
        self._evicted += overflow

    @property
    def evicted_count(self) -> int:
        """Number of entries dropped to stay inside the cap (since start)."""
        with self._lock:
            return self._evicted

    @property
    def max_entries(self) -> int:
        return self._max_entries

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

        The stored ``arguments`` are a bounded preview (#573); the identity of
        the call still rests on the idempotency key and ``arguments_digest``,
        both computed from the full arguments.
        """
        if not is_non_atomic(tool_name):
            # Atomic tools are never logged — replay is harmless.
            raise ValueError(f"{tool_name!r} is not a non-atomic tool")

        classified = classify_fields(tool_name, arguments)
        key = infer_idempotency_key(tool_name, arguments)
        entry = LoggedToolCall(
            tool_name=tool_name,
            arguments=_preview_arguments(arguments),
            arguments_digest=_digest_payload(arguments),
            idempotency_key=key,
            classified=_preview_classified(classified),
            recorded_at=datetime.now(timezone.utc).isoformat(),
            result_digest=_digest_result(result),
        )
        with self._lock:
            existing = self._entries.get(key)
            if existing is not None:
                if result is not None:
                    existing.result_digest = entry.result_digest
                return existing
            self._entries[key] = entry
            self._trim_locked(self._entries, self._max_entries)
        return entry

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

        The retained ``arguments`` are a bounded preview and the list itself is
        capped (#573): a failure IN the recorder can repeat on every call, so
        an unbounded gap list would be the ledger's own leak.
        """
        failure = {
            "tool_name": tool_name,
            "arguments": _preview_arguments(arguments),
            "arguments_digest": _digest_payload(arguments),
            "error": _preview(f"{type(error).__name__}: {error}"),
            "recorded_at": datetime.now(timezone.utc).isoformat(),
        }
        with self._lock:
            self._failures.append(failure)
            self._trim_locked(self._failures, self._max_failures)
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

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._failures.clear()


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
    # A call that was recorded but never completed (digest None) is treated as
    # not-yet-succeeded and allowed to execute (fork).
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
