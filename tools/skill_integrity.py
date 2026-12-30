"""Load-time integrity for hub-installed skills (#643).

A hub install records ``content_hash`` (``tools.skills_guard.content_hash`` over the
bundle) next to the scan verdict in ``skills/.hub/lock.json``. Nothing compared that
digest again on the load path, so a post-install mutation left the attested verdict in
place while the instructions that actually loaded had changed.

``check_hub_skill_integrity`` runs that comparison on every skill load. It does NOT
refuse on drift by reflex: measured against a live install (2026-12-30), 14 of the 19
hub-installed bundles on disk had drifted from their install-time hash, every one of
them by ordinary local curation, and re-scanning them returned ``dangerous`` for one
skill that had been installed as ``dangerous`` in the first place. A blanket
refuse-on-mismatch would have locked out most of the household's hub skills. So drift
re-scans the bytes that are about to load and decides on the verdict:

* digest matches the lock row                           -> ``match``
* drift, re-scan verdict is not ``dangerous``, or the recorded verdict was already
  ``dangerous``                                          -> ``reattested`` (the lock row
                                                            moves to the scanned bytes,
                                                            audit-logged as REATTEST)
* drift, re-scan verdict is ``dangerous`` and the recorded verdict was not
                                                         -> ``mutated`` (refuse to load)
* no hub lock row for this directory                     -> ``unmanaged``
* the re-scan raised                                     -> ``unknown`` (load is allowed:
                                                            a scanner crash must not lock
                                                            out an installed skill)
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

logger = logging.getLogger(__name__)

_CACHE: dict = {}
_CACHE_LOCK = threading.Lock()
_CACHE_MAX = 512
_RESCAN_SOURCE = "hub-reattest"


@dataclass(frozen=True)
class HubIntegrity:
    """Outcome of one load-time check. ``blocked`` is the only refusal state."""

    status: str
    name: str = ""
    recorded_hash: str = ""
    actual_hash: str = ""
    recorded_verdict: str = ""
    verdict: str = ""

    @property
    def blocked(self) -> bool:
        return self.status == "mutated"


def _stat_signature(skill_dir: Path) -> Tuple[int, int, int]:
    """Cheap change detector for a bundle: file count, total bytes, newest mtime."""
    count = total = newest = 0
    for path in skill_dir.rglob("*"):
        try:
            if not path.is_file():
                continue
            st = path.stat()
        except OSError:
            continue
        count += 1
        total += st.st_size
        newest = max(newest, st.st_mtime_ns)
    return (count, total, newest)


def _lock_entry(skill_dir: Path) -> Optional[Tuple[str, dict, Path]]:
    """``(name, entry, skills_root)`` for the lock row whose install_path IS *skill_dir*."""
    from tools.skills_hub import HubLockFile, _skills_dir

    root = _skills_dir()
    try:
        resolved = skill_dir.resolve()
    except OSError:
        return None
    data = HubLockFile().load()
    for name, entry in (data.get("installed") or {}).items():
        rel = entry.get("install_path") if isinstance(entry, dict) else None
        if not rel:
            continue
        try:
            if (root / rel).resolve() == resolved:
                return name, entry, root
        except OSError:
            continue
    return None


def _reattest(name: str, actual_hash: str, verdict: str) -> None:
    """Move a drifted lock row to the hash of the re-scanned bytes (best effort)."""
    try:
        from datetime import datetime, timezone

        from tools.skills_hub import HubLockFile, append_audit_log

        lock = HubLockFile()
        data = lock.load()
        row = (data.get("installed") or {}).get(name)
        if not isinstance(row, dict) or row.get("content_hash") == actual_hash:
            return
        row["content_hash"] = actual_hash
        if verdict:
            row["scan_verdict"] = verdict
        row["reattested_at"] = datetime.now(timezone.utc).isoformat()
        lock.save(data)
        append_audit_log(
            "REATTEST", name, row.get("source", "hub"), row.get("trust_level", "unknown"),
            verdict or "unknown", actual_hash,
        )
    except Exception:
        logger.warning("Could not re-attest hub skill '%s' in the lock file", name, exc_info=True)


def _verify(name: str, entry: dict, skill_dir: Path) -> HubIntegrity:
    from tools.skills_guard import content_hash

    recorded_hash = entry.get("content_hash") or ""
    recorded_verdict = entry.get("scan_verdict") or ""
    actual = content_hash(skill_dir)
    if actual == recorded_hash:
        return HubIntegrity("match", name, recorded_hash, actual, recorded_verdict, recorded_verdict)

    # Drifted: re-scan the bytes that are about to load before deciding anything.
    try:
        from hermes_constants import get_hermes_home
        from tools.skills_guard import scan_skill_cached

        cache_dir = get_hermes_home() / "cache" / "hub_skill_scans"
        scan, _prov = scan_skill_cached(skill_dir, source=_RESCAN_SOURCE, cache_dir=cache_dir)
        verdict = getattr(scan, "verdict", "") or "unknown"
    except Exception:
        logger.warning(
            "Hub skill '%s' drifted (%s -> %s) and the re-scan failed — allowing the load",
            name, recorded_hash, actual, exc_info=True,
        )
        return HubIntegrity("unknown", name, recorded_hash, actual, recorded_verdict, "")

    if verdict == "dangerous" and recorded_verdict != "dangerous":
        logger.warning(
            "Hub skill '%s' refused: a post-install change turned it dangerous (%s -> %s)",
            name, recorded_hash, actual,
        )
        return HubIntegrity("mutated", name, recorded_hash, actual, recorded_verdict, verdict)

    logger.warning(
        "Hub skill '%s' changed after install (verdict %s -> %s) — re-attested",
        name, recorded_verdict or "unrecorded", verdict,
    )
    _reattest(name, actual, verdict)
    return HubIntegrity("reattested", name, recorded_hash, actual, recorded_verdict, verdict)


def check_hub_skill_integrity(skill_dir) -> HubIntegrity:
    """Compare *skill_dir* with its hub-lock digest; re-scan and re-attest on drift."""
    skill_dir = Path(skill_dir)
    try:
        signature = _stat_signature(skill_dir)
    except OSError:
        return HubIntegrity("unmanaged")
    found = _lock_entry(skill_dir)
    if found is None:
        return HubIntegrity("unmanaged")
    name, entry, _root = found

    key = (str(skill_dir), signature)
    with _CACHE_LOCK:
        cached = _CACHE.get(key)
    if cached is not None:
        return cached

    result = _verify(name, entry, skill_dir)
    with _CACHE_LOCK:
        if len(_CACHE) >= _CACHE_MAX:
            _CACHE.clear()
        _CACHE[key] = result
    return result
