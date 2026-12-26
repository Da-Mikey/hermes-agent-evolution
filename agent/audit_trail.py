"""Tamper-evident append-only audit trail (issue #1719, issue #3065).

Hash-chained JSONL: each entry stores the SHA-256 of the previous entry's hash
plus its payload, so tampering is detectable via ``verify()``. Retention via
``security.audit.retention_days`` (default 90); ``prune()`` re-anchors the chain.

Issue #3065: structured event schema linking action -> artifact -> validation,
with flock-safe concurrent append, secret-redacted metadata, causal DAG reconstruction,
and query helpers for autonomous long-horizon runs.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import time
from typing import Any, Dict, List, Optional, Set
import uuid

from hermes_constants import get_hermes_home

logger = logging.getLogger(__name__)

DEFAULT_RETENTION_DAYS = 90
_GENESIS = "genesis"

#: Audit settings live under this config key; a failed read names it (#660).
_AUDIT_CONFIG_KEY = "security.audit"

#: Structured event vocabulary. The original four describe work that happened;
#: a provider-side safety refusal produced no tool call and no artifact, so it
#: needs its own type to be visible at all (#660).
EVENT_PROVIDER_SAFEGUARD_BLOCK = "provider_safeguard_block"
EVENT_TYPES = frozenset(
    {"action", "artifact", "validation", "delegation", EVENT_PROVIDER_SAFEGUARD_BLOCK}
)

#: Sticky per-process latch: True once a config read raised. Callers read it
#: back through ``config_load_failed()`` so a trail running on defaults is
#: distinguishable from a healthy one (#660).
_CONFIG_LOAD_FAILED = False


def _flock(fh, exclusive: bool) -> None:
    """Best-effort exclusive lock. fcntl does not exist on Windows."""
    if os.name == "nt":
        return
    import fcntl

    fcntl.flock(fh, fcntl.LOCK_EX if exclusive else fcntl.LOCK_UN)

WRITE_TOOLS = {
    "write_file",
    "write_to_file",
    "edit_file",
    "replace_file_content",
    "patch_file",
    "create_file",
    "append_to_file",
    "save_file",
    "write_code",
}

#: Tools that *consume* an artifact rather than produce one (#570).  They are
#: deliberately absent from :data:`WRITE_TOOLS` — a read leaves nothing behind,
#: so ``artifact_refs`` is empty for them and stays empty.  Without the separate
#: ``target`` field an ``inputs_digest`` is all the trail keeps, and a sha256
#: cannot be inverted: 18,110 ``read_file`` calls over 112 days are not
#: distinguishable from one another, so "which file did this read?" and "did we
#: read it twice?" are both unanswerable.
READ_LIKE_TOOLS = {
    "read_file",
    "search_files",
    "web_extract",
}

#: Namespaces whose tools are read-like regardless of the concrete tool name.
READ_LIKE_PREFIXES = ("mcp__firecrawl__",)


@dataclass
class AuditEvent:
    """Structured audit event for autonomous agent actions and subagents."""

    event_id: str
    event_type: str  # "action", "artifact", "validation", "delegation", EVENT_PROVIDER_SAFEGUARD_BLOCK
    session_id: str
    task_id: Optional[str] = None
    parent_event_id: Optional[str] = None
    tool_name: Optional[str] = None
    inputs_digest: Optional[str] = None
    #: The object a read-like call acted on (#570) — a file path, a URL, or a
    #: ``root:pattern`` search expression.  ``None`` for every other event, in
    #: which case the key is omitted from the record so existing payload shapes
    #: stay byte-identical.
    target: Optional[str] = None
    artifact_refs: List[str] = field(default_factory=list)
    validation_refs: List[str] = field(default_factory=list)
    status: str = "success"  # "success", "failure", "denied", "interrupted", "blocked"
    metadata: Dict[str, Any] = field(default_factory=dict)
    ts: int = field(default_factory=lambda: int(time.time()))

    def to_record(self) -> dict:
        rec = asdict(self)
        # Omit the key entirely when there is no target, so write/validation
        # events keep exactly the payload shape they had before #570 and no
        # consumer has to learn a new always-null field.
        if rec.get("target") is None:
            rec.pop("target", None)
        return rec

    @classmethod
    def from_record(cls, data: dict) -> AuditEvent:
        return cls(
            event_id=str(data.get("event_id") or uuid.uuid4().hex),
            event_type=str(data.get("event_type", "action")),
            session_id=str(data.get("session_id", "")),
            task_id=data.get("task_id"),
            parent_event_id=data.get("parent_event_id"),
            tool_name=data.get("tool_name"),
            inputs_digest=data.get("inputs_digest"),
            target=data.get("target"),
            artifact_refs=list(data.get("artifact_refs", [])),
            validation_refs=list(data.get("validation_refs", [])),
            status=str(data.get("status", "success")),
            metadata=dict(data.get("metadata", {})),
            ts=int(data.get("ts", time.time())),
        )

    @staticmethod
    def hash_inputs(inputs: Any) -> str:
        """Compute deterministic SHA-256 digest of input parameters."""
        if inputs is None:
            return ""
        if isinstance(inputs, (dict, list)):
            try:
                raw = json.dumps(inputs, sort_keys=True, default=str)
            except Exception:
                raw = str(inputs)
        else:
            raw = str(inputs)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _load_audit_config() -> Dict[str, Any]:
    """Read ``security.audit`` from config; fail open on a raising read, LOUDLY.

    A read that raises is not the same as an unset key: the defaults below would
    otherwise be indistinguishable from a healthy read (#660). The first failure
    emits ONE WARNING naming the key, and the sticky latch records it for callers.
    """
    global _CONFIG_LOAD_FAILED
    try:
        from hermes_cli.config import load_config_readonly

        return (load_config_readonly().get("security") or {}).get("audit") or {}
    except Exception as exc:
        if not _CONFIG_LOAD_FAILED:
            logger.warning(
                "Audit trail config key %s could not be read (%s: %s) — falling back to "
                "defaults (enabled=True, retention_days=%s). Emitted once per process; "
                "see audit_trail.config_load_failed().",
                _AUDIT_CONFIG_KEY,
                type(exc).__name__,
                exc,
                DEFAULT_RETENTION_DAYS,
            )
        _CONFIG_LOAD_FAILED = True
        return {}


def config_load_failed() -> bool:
    """True once a ``security.audit`` config read has raised in this process (#660)."""
    return _CONFIG_LOAD_FAILED


def retention_days() -> int:
    """Return the configured retention window in days (fail-open to default)."""
    cfg = _load_audit_config()
    try:
        val = int(cfg.get("retention_days", DEFAULT_RETENTION_DAYS))
    except (TypeError, ValueError):
        return DEFAULT_RETENTION_DAYS
    return val if val > 0 else DEFAULT_RETENTION_DAYS


def is_audit_enabled() -> bool:
    """Return whether the audit trail is enabled (default True)."""
    return bool(_load_audit_config().get("enabled", True))


def _audit_path() -> Path:
    return get_hermes_home() / "logs" / "audit-trail.jsonl"


def _hash(prev_hash: str, payload: str) -> str:
    return hashlib.sha256((prev_hash + payload).encode("utf-8")).hexdigest()


def sanitize_metadata(metadata: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Redact sensitive keys/tokens and truncate long output strings."""
    if not metadata:
        return {}
    cleaned: Dict[str, Any] = {}
    for k, v in metadata.items():
        if k in ("api_key", "token", "password", "secret", "authorization"):
            cleaned[k] = "[REDACTED]"
        elif isinstance(v, str):
            # Redact key/token patterns
            redacted = re.sub(
                r"(?i)\b(key|token|secret|password|bearer)(?:[:=\s]+)['\"]?([^\s'\"]+)",
                r"\1=[REDACTED]",
                v,
            )
            cleaned[k] = redacted[:500] + ("..." if len(redacted) > 500 else "")
        elif isinstance(v, (int, float, bool)):
            cleaned[k] = v
        elif isinstance(v, (list, dict)):
            try:
                s = json.dumps(v, default=str)
                cleaned[k] = s[:500]
            except Exception:
                cleaned[k] = str(v)[:500]
        else:
            cleaned[k] = str(v)[:500]
    return cleaned


def append(record: dict, *, path: Path | None = None) -> Optional[dict]:
    """Append a record to the chained log under flock and return with hash fields."""
    if not is_audit_enabled():
        return None

    path = path or _audit_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(record, sort_keys=True)

    with open(path, "a+", encoding="utf-8") as fh:
        _flock(fh, True)
        try:
            fh.seek(0)
            prev = _GENESIS
            for line in fh:
                line = line.strip()
                if line:
                    try:
                        prev = json.loads(line).get("hash", prev)
                    except Exception:
                        pass

            entry = {
                "ts": int(time.time()),
                "prev_hash": prev,
                "payload": payload,
                "hash": _hash(prev, payload),
            }
            fh.seek(0, 2)  # seek to end
            fh.write(json.dumps(entry, sort_keys=True) + "\n")
            fh.flush()
            return entry
        finally:
            _flock(fh, False)


def extract_artifact_refs(
    tool_name: str, args: Optional[Dict[str, Any]] = None, result: Any = None
) -> List[str]:
    """Extract artifact references (file://, git://, http://) from tool invocations."""
    refs: Set[str] = set()
    args = args or {}
    name = (tool_name or "").strip().lower()

    # File-modifying tools ONLY (read_file / search tools do not produce artifacts)
    if name in WRITE_TOOLS:
        for key in (
            "file",
            "path",
            "file_path",
            "target_file",
            "targetfile",
            "destination",
            "dest",
            "filename",
        ):
            val = args.get(key)
            if val and isinstance(val, str) and not val.startswith(("http://", "https://")):
                refs.add(f"file://{val.strip()}")

    # Git operations in terminal or git tools
    cmd = str(args.get("command") or args.get("cmd") or "").strip()
    if (name in ("terminal", "bash", "execute_command", "run_command") and "git commit" in cmd) or name == "git_commit":
        if isinstance(result, str):
            commit_match = re.search(
                r"\[[\w.\-/]+\s+([0-9a-f]{7,40})\]|\bcommit\s+([0-9a-f]{7,40})\b", result
            )
            if commit_match:
                commit_sha = commit_match.group(1) or commit_match.group(2)
                if commit_sha:
                    refs.add(f"git://{commit_sha}")

    # URL artifacts from web/export tools
    if name in ("browser_navigate", "web_fetch", "export", "download"):
        url = args.get("url") or args.get("uri")
        if url and isinstance(url, str) and url.startswith(("http://", "https://")):
            refs.add(url.strip())

    return sorted(list(refs))


#: Argument keys that name a file.  Mirrors the list in
#: :func:`extract_artifact_refs` so a reader and a writer of the same tool are
#: recognised on the same key.
_PATH_ARG_KEYS = (
    "path",
    "file",
    "file_path",
    "filepath",
    "target_file",
    "targetfile",
    "filename",
)

# ``urls`` (plural) is the shape ``web_extract``'s schema declares (#583).
_URL_ARG_KEYS = ("url", "uri", "urls")


def _is_read_like(name: str) -> bool:
    return name in READ_LIKE_TOOLS or name.startswith(READ_LIKE_PREFIXES)


def _target_value(val: Any) -> Optional[str]:
    """One target argument as a record string, or ``None`` if unusable.

    Accepts the two shapes the read-like tools actually emit (#583): a plain
    string, and a list/tuple of strings — ``web_extract.urls`` (up to 5) and a
    batched ``read_file.path`` (up to 10).  A list is joined with ``", "`` in
    the caller's order, so the record reads back the arguments as given and a
    repeat call with the same arguments compares equal character for character.
    """
    if isinstance(val, str):
        return val.strip() or None
    if isinstance(val, (list, tuple)):
        parts = [item.strip() for item in val if isinstance(item, str) and item.strip()]
        return ", ".join(parts) if parts else None
    return None


def extract_target(
    tool_name: str, args: Optional[Dict[str, Any]] = None
) -> Optional[str]:
    """Return the object a read-like call acted on (#570), else ``None``.

    This is *not* an artifact reference and must not be folded into
    ``artifact_refs``: a read produces nothing, and overloading that list would
    make "what did this session change" start answering with files the session
    only looked at.  ``target`` answers the different question "what did this
    call touch", which is the one a digest cannot.

    Shapes, by tool:

    * ``read_file`` / ``web_extract`` / ``mcp__firecrawl__*`` — the path or URL,
      verbatim (not ``file://``-prefixed, so it reads back as the caller wrote
      it and can be compared to a second call's argument directly);
    * ``web_extract`` — its schema takes ``urls`` (an array), not ``url``; a
      batch is joined with ``", "`` in the order given (#583);
    * a batched ``read_file`` — ``path`` may be an array of up to 10 paths
      (#583), joined the same way;
    * ``search_files`` — ``"<root>:<pattern>"``, mirroring grep's own
      ``path:pattern`` convention, since a search has two identifying halves
      and the pattern alone collides across roots.

    Returns ``None`` for write tools (they are described by ``artifact_refs``)
    and for any call carrying no usable argument.
    """
    args = args or {}
    name = (tool_name or "").strip().lower()
    if not name or not _is_read_like(name):
        return None

    if name == "search_files":
        pattern = str(args.get("pattern") or "").strip()
        root = str(args.get("root") or args.get("path") or ".").strip() or "."
        return f"{root}:{pattern}" if pattern else root

    for key in _URL_ARG_KEYS:
        target = _target_value(args.get(key))
        if target:
            return target

    for key in _PATH_ARG_KEYS:
        target = _target_value(args.get(key))
        if target:
            return target
    return None


def extract_validation_refs(
    tool_name: str, args: Optional[Dict[str, Any]] = None, result: Any = None
) -> List[str]:
    """Extract validation references (test://, lint://, check://) from executions."""
    refs: Set[str] = set()
    args = args or {}
    name = (tool_name or "").strip().lower()
    cmd = str(args.get("command") or args.get("cmd") or "").strip()
    result_text = str(result or "")

    if name in ("terminal", "bash", "execute_command", "run_command") and cmd:
        # Linter detection
        if any(
            linter in cmd
            for linter in ("ruff", "flake8", "mypy", "eslint", "golangci-lint", "black --check", "isort --check")
        ):
            failed = "error:" in result_text.lower() or "failed" in result_text.lower()
            status = "failed" if failed else "passed"
            refs.add(f"lint://{cmd[:60].strip()}:{status}")
        # Test runner detection
        elif any(
            runner in cmd
            for runner in ("pytest", "python -m unittest", "cargo test", "npm test", "go test", "ctest", "mvn test")
        ):
            # Accurate check: match 'N failed' where N > 0, or FAIL keyword
            failed_match = re.search(r"\b([1-9]\d*)\s+failed\b", result_text)
            passed_match = re.search(r"\b([1-9]\d*)\s+passed\b", result_text)
            has_fail = bool(failed_match) or ("FAIL" in result_text and "FAILED" in result_text)
            has_pass = bool(passed_match) or "SUCCESS" in result_text or "passed" in result_text
            status = "failed" if has_fail else ("passed" if has_pass else "completed")
            refs.add(f"test://{cmd[:60].strip()}:{status}")

    return sorted(list(refs))


def record_event(
    event_type: str,
    session_id: str,
    *,
    task_id: Optional[str] = None,
    parent_event_id: Optional[str] = None,
    tool_name: Optional[str] = None,
    inputs: Any = None,
    artifact_refs: Optional[List[str]] = None,
    validation_refs: Optional[List[str]] = None,
    status: str = "success",
    metadata: Optional[Dict[str, Any]] = None,
    path: Optional[Path] = None,
) -> Optional[dict]:
    """Construct a structured AuditEvent and append it to the tamper-evident log."""
    if not is_audit_enabled():
        return None

    # Auto-extract refs if not explicitly provided
    extracted_artifacts = list(artifact_refs or [])
    extracted_validations = list(validation_refs or [])
    target: Optional[str] = None

    if tool_name and isinstance(inputs, dict):
        # #570 — the one field that survives a digest: what the call acted on.
        target = extract_target(tool_name, inputs)
        if not artifact_refs:
            extracted_artifacts.extend(
                extract_artifact_refs(
                    tool_name, inputs, metadata.get("result") if metadata else None
                )
            )
        if not validation_refs:
            extracted_validations.extend(
                extract_validation_refs(
                    tool_name, inputs, metadata.get("result") if metadata else None
                )
            )

    cleaned_metadata = sanitize_metadata(metadata)

    event = AuditEvent(
        event_id=uuid.uuid4().hex,
        event_type=event_type,
        session_id=session_id,
        task_id=task_id,
        parent_event_id=parent_event_id,
        tool_name=tool_name,
        inputs_digest=AuditEvent.hash_inputs(inputs) if inputs is not None else None,
        target=target,
        artifact_refs=sorted(list(set(extracted_artifacts))),
        validation_refs=sorted(list(set(extracted_validations))),
        status=status,
        metadata=cleaned_metadata,
    )
    return append(event.to_record(), path=path)


def query_trail(
    *,
    session_id: Optional[str] = None,
    task_id: Optional[str] = None,
    event_type: Optional[str] = None,
    limit: Optional[int] = 500,
    newest_first: bool = True,
    path: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Query audit trail records with filtering and optional limit (newest first)."""
    path = path or _audit_path()
    if not path.exists():
        return []

    results: List[Dict[str, Any]] = []
    lines = path.read_text(encoding="utf-8").splitlines()
    iterable = reversed(lines) if newest_first else lines

    for line in iterable:
        if not line.strip():
            continue
        try:
            entry = json.loads(line)
            payload_raw = entry.get("payload", "{}")
            payload = json.loads(payload_raw) if isinstance(payload_raw, str) else payload_raw
            if not isinstance(payload, dict):
                continue
            if session_id and payload.get("session_id") != session_id:
                continue
            if task_id and payload.get("task_id") != task_id:
                continue
            if event_type and payload.get("event_type") != event_type:
                continue
            results.append({"entry": entry, "payload": payload})
            if limit is not None and len(results) >= limit:
                break
        except (json.JSONDecodeError, KeyError):
            continue
    return results


def reconstruct_run(session_id: str, *, path: Optional[Path] = None) -> Dict[str, Any]:
    """Reconstruct action -> artifact -> validation DAG and summary for a session."""
    # Query all events for this session in chronological order without truncation
    events = query_trail(session_id=session_id, limit=None, newest_first=False, path=path)
    chain_valid, _ = verify(path)

    actions: List[Dict[str, Any]] = []
    artifacts: Set[str] = set()
    validations: List[str] = []
    delegations: List[Dict[str, Any]] = []
    parent_map: Dict[str, List[str]] = {}

    successful_ops = 0
    failed_ops = 0
    denied_ops = 0
    blocked_ops = 0

    for e in events:
        p = e["payload"]
        etype = p.get("event_type", "action")
        status = p.get("status", "success")
        eid = p.get("event_id", "")
        peid = p.get("parent_event_id")

        if peid and eid:
            parent_map.setdefault(peid, []).append(eid)

        if p.get("artifact_refs"):
            artifacts.update(p["artifact_refs"])
        if p.get("validation_refs"):
            validations.extend(p["validation_refs"])

        if etype == "delegation":
            delegations.append(p)
        elif etype == "validation":
            # Distinct validation events
            if not p.get("validation_refs") and p.get("tool_name"):
                validations.append(f"{p.get('tool_name')}:{status}")
        else:
            actions.append(p)

        if status == "success":
            successful_ops += 1
        elif status in ("failure", "error", "interrupted"):
            failed_ops += 1
        elif status == "denied":
            denied_ops += 1
        elif status == "blocked":
            # #680 — a refused tool call (pre-dispatch guard, circuit breaker,
            # arg contract). Counted separately and NOT folded into total_ops,
            # so success_rate keeps its pre-#680 meaning.
            blocked_ops += 1

    total_ops = successful_ops + failed_ops + denied_ops
    success_rate = (successful_ops / total_ops) if total_ops > 0 else 1.0

    return {
        "session_id": session_id,
        "event_count": len(events),
        "valid_chain": chain_valid,
        "actions": actions,
        "artifacts": sorted(list(artifacts)),
        "validations": validations,
        "delegations": delegations,
        "causal_graph": parent_map,
        "summary": {
            "total_events": len(events),
            "actions_count": len(actions),
            "artifacts_count": len(artifacts),
            "validations_count": len(validations),
            "delegations_count": len(delegations),
            "successful_ops": successful_ops,
            "failed_ops": failed_ops,
            "denied_ops": denied_ops,
            "blocked_ops": blocked_ops,
            "success_rate": round(success_rate, 4),
        },
    }


def verify(path: Path | None = None) -> tuple[bool, int]:
    """Recompute the chain; return (valid, entry_count)."""
    path = path or _audit_path()
    if not path.exists():
        return True, 0
    prev, count = _GENESIS, 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            return False, count
        if entry.get("prev_hash") != prev or entry.get("hash") != _hash(
            prev, entry.get("payload", "")
        ):
            return False, count
        prev = entry["hash"]
        count += 1
    return True, count


def prune(
    *, days: Optional[int] = None, now: Optional[float] = None, path: Optional[Path] = None
) -> int:
    """Drop entries older than the retention window; re-anchor the chain atomically."""
    path = path or _audit_path()
    if not path.exists():
        return 0

    retention = days if days is not None and days > 0 else retention_days()
    cutoff = (now if now is not None else time.time()) - retention * 86400
    kept, removed = [], 0

    with open(path, "r+", encoding="utf-8") as fh:
        _flock(fh, True)
        try:
            fh.seek(0)
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    ts = json.loads(line)["ts"]
                except (json.JSONDecodeError, KeyError, TypeError):
                    kept.append(line)
                    continue
                if ts < cutoff:
                    removed += 1
                else:
                    kept.append(line)

            if not removed:
                return 0

            reanchored, prev = [], _GENESIS
            for line in kept:
                entry = json.loads(line)
                entry["prev_hash"] = prev
                entry["hash"] = _hash(prev, entry["payload"])
                reanchored.append(json.dumps(entry, sort_keys=True))
                prev = entry["hash"]

            out = "\n".join(reanchored) + ("\n" if reanchored else "")
            tmp_path = path.with_suffix(".tmp")
            tmp_path.write_text(out, encoding="utf-8")
            os.replace(tmp_path, path)
            return removed
        finally:
            _flock(fh, False)

