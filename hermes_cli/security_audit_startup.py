"""Startup security posture audit (warn-on-load, never blocks).

Surfaces dangerous host / deployment posture at process start. Checks are advisory and
independently fail-safe: they return human-readable strings, any internal error yields no finding,
and nothing here ever raises or blocks startup.

Checks: running as root, sshd password authentication, container without a persistent data
volume, a network-accessible API server with no key, and ``.pth`` files in site-packages that
execute code at interpreter startup (#428). The last one exists because ``site.py`` runs any
``.pth`` line beginning with ``import`` in *every* Python process of the environment, so a
23-byte file is a complete delivery mechanism for a credential stealer — no dependency entry,
no install step, and nothing an import graph can show. Known-benign files (virtualenv,
setuptools' distutils shim, PEP 660 editable installs whose import matches their own name) are
allowlisted by name *and* content shape; anything else is reported with the path and the line.
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
from pathlib import Path
from typing import Optional

logger = logging.getLogger("hermes.security_audit")

# The audit runs once per process even if both the CLI and gateway startup paths call it.
_AUDIT_RAN = False


def _is_root() -> bool:
    """True when the process runs as POSIX uid 0. Always False on Windows."""
    getuid = getattr(os, "geteuid", None) or getattr(os, "getuid", None)
    try:
        return getuid is not None and getuid() == 0
    except Exception:
        return False


def _running_as_root() -> Optional[str]:
    return (
        None
        if not _is_root()
        else (
            "Running as ROOT. The agent's terminal/file tools execute with full root privileges — a single "
            "prompt-injection or exposed endpoint is a full host compromise. Run Hermes as an unprivileged user "
            "(or in a sandboxed terminal backend / container with a non-root user)."
        )
    )


def _iter_sshd_config_lines() -> list[str]:
    """Non-comment lines from sshd_config + its drop-in directory."""
    lines: list[str] = []
    paths: list[Path] = [Path("/etc/ssh/sshd_config")]
    try:
        paths.extend(sorted(Path("/etc/ssh/sshd_config.d").glob("*.conf")))
    except Exception:
        pass
    for p in paths:
        try:
            raw_lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
        except Exception:
            continue
        lines.extend(
            s for s in map(str.strip, raw_lines) if s and not s.startswith("#")
        )
    return lines


def _ssh_password_auth_enabled() -> Optional[str]:
    """Warn when sshd has password auth enabled — the classic brute-force surface, which pairs
    badly with a root-capable agent box. None when there is no sshd config to read.
    """
    lines = _iter_sshd_config_lines()
    if not lines:
        return None
    # Last directive wins in sshd_config. Default (no directive) is "yes".
    directives = [
        m.group(1).lower()
        for m in map(re.compile(r"(?i)^PasswordAuthentication\s+(\w+)").match, lines)
        if m
    ]
    if directives and directives[-1] == "no":
        return None
    qualifier = "" if directives else " (default — no explicit directive)"
    return (
        f"SSH password authentication is ENABLED{qualifier}. Password auth is brute-forceable and dangerous "
        "on an internet-facing box. Set 'PasswordAuthentication no' in sshd_config and use key-based auth."
    )


def _in_container() -> bool:
    """Best-effort container detection (Docker / Podman / generic OCI)."""
    if os.path.exists("/.dockerenv"):
        return True
    if os.environ.get("HERMES_DESKTOP_CHILD_PID"):
        return False  # desktop child, not a server container
    try:
        cgroup = Path("/proc/1/cgroup").read_text(encoding="utf-8", errors="replace")
    except Exception:
        return False
    return any(tok in cgroup for tok in ("docker", "containerd", "kubepods", "libpod"))


def _path_is_mounted(path: Path) -> bool:
    """True if *path* sits on a persistent mount per /proc/mounts, i.e. the most specific
    mountpoint at or above it is NOT the ephemeral container root overlay/tmpfs.
    """
    try:
        target = path.resolve()
    except Exception:
        target = path
    try:
        mounts = (
            Path("/proc/mounts")
            .read_text(encoding="utf-8", errors="replace")
            .splitlines()
        )
    except Exception:
        return True  # can't tell — fail safe (no warning)
    # (mountpoint, fstype) entries at or above target; the longest wins, first one on ties.
    covering = [
        (Path(parts[1]), parts[2])
        for parts in (line.split() for line in mounts)
        if len(parts) >= 3
        and (Path(parts[1]) == target or Path(parts[1]) in target.parents)
    ]
    if not covering:
        return True
    best_fstype = max(covering, key=lambda entry: len(str(entry[0])))[1]
    return best_fstype not in ("overlay", "tmpfs", "aufs")


def _container_no_volume_mount(hermes_home: Optional[Path]) -> Optional[str]:
    if not _in_container():
        return None
    if hermes_home is None:
        from hermes_constants import get_hermes_home

        hermes_home = get_hermes_home()
    if _path_is_mounted(
        hermes_home
    ):  # any error propagates to run_security_audit (= no finding)
        return None
    return (
        f"Running in a container but the data dir ({hermes_home}) is NOT on a persistent volume mount — "
        "sessions, memory, skills, and API keys are ephemeral and lost on container restart. Mount a host "
        "volume over the HERMES_HOME data directory."
    )


def _network_listener_without_auth(config: Optional[dict]) -> list[str]:
    """Warn about a network-accessible API server with no API_SERVER_KEY. Read-only against
    config + env; overlaps the hard fail-closed guards but surfaces the posture at startup.
    """
    # Any error (incl. an unimportable gateway package) propagates to run_security_audit.
    from gateway.platforms.base import is_network_accessible

    plats = (config or {}).get("platforms") or {}
    api = plats.get("api_server") if isinstance(plats, dict) else None
    if not (isinstance(api, dict) and api.get("enabled")):
        return []
    extra = api.get("extra") or {}
    host = extra.get("host") or os.environ.get("API_SERVER_HOST", "127.0.0.1")
    key = extra.get("key") or os.environ.get("API_SERVER_KEY", "")
    if not is_network_accessible(str(host)) or str(key).strip():
        return []
    return [
        f"OpenAI-compatible API server is network-accessible ({host}) with NO API_SERVER_KEY. It dispatches "
        "terminal-capable agent work — an unauthenticated network endpoint is remote code execution. "
        "Set a strong API_SERVER_KEY."
    ]


def _site_packages_dirs() -> list[Path]:
    """Directories this interpreter loads ``.pth`` files from (deduped, existing only)."""
    import sys
    import sysconfig

    raw: list[str] = []
    try:
        paths = sysconfig.get_paths()
        raw.extend(filter(None, (paths.get("purelib"), paths.get("platlib"))))
    except Exception:
        pass
    raw.extend(
        p
        for p in sys.path
        if p
        and p
        .replace("\\", "/")
        .rstrip("/")
        .endswith(("site-packages", "dist-packages"))
    )
    seen: set[str] = set()
    out: list[Path] = []
    for entry in raw:
        try:
            p = Path(entry)
        except Exception:
            continue
        key = str(p)
        if key in seen:
            continue
        seen.add(key)
        try:
            if p.is_dir():
                out.append(p)
        except OSError:
            continue
    return out


# Well-known ``.pth`` files whose import line is part of a normal install, mapped
# to the modules that line is allowed to touch. Keyed on CONTENT, not on the name
# alone (#485): a name-only allowlist accepts ANY file called ``_virtualenv.pth``,
# so overwriting a two-word benign file with a stealer produced no finding at all.
_PTH_BENIGN_MODULES: dict[str, frozenset[str]] = {
    "_virtualenv.pth": frozenset({"_virtualenv"}),
    # setuptools ships one shim line that reads an env var and imports the hack.
    "distutils-precedence.pth": frozenset({"_distutils_hack", "os"}),
}
# Tokens that mean a "benign" file is doing more than importing its own module.
_PTH_SHELLOUT_TOKENS = (
    "system(", "popen(", "exec(", "eval(", "subprocess", "socket",
    "urllib", "requests", "base64", "pty.", "os.fork", "compile(",
)
# Both spellings of an import, so one line cannot hide a second module behind
# ``import os; __import__('evil')``.
_PTH_IMPORT_DUNDER = re.compile(r"__import__\s*\(\s*['\"]([A-Za-z_][A-Za-z0-9_.]*)['\"]")
_PTH_IMPORT_NAMES = re.compile(
    r"(?:^|[;\s])import\s+([A-Za-z_][A-Za-z0-9_.]*(?:\s*,\s*[A-Za-z_][A-Za-z0-9_.]*)*)"
)
# PEP 660 editable installs: ``__editable__<dist>-<ver>.pth`` importing the finder of
# the same name. Legitimate, but only while the import matches the file's own name.
_PTH_EDITABLE_NAME = re.compile(r"^__editable__[A-Za-z0-9_.\-]+\.pth$")
_PTH_IMPORT_LINE = re.compile(r"^\s*import\b")
_PTH_IMPORT_MODULE = re.compile(r"^\s*import\s+([A-Za-z_][A-Za-z0-9_]*[0-9A-Za-z_.]*)")
_PTH_MAX_BYTES = 64 * 1024
_PTH_MAX_FILES = 400
_PTH_MAX_FINDINGS = 5


def _pth_import_lines(path: Path) -> list[str]:
    """Lines in a ``.pth`` file that ``site.py`` will execute (they start with ``import``)."""
    data = path.read_bytes()[:_PTH_MAX_BYTES]
    return [
        ln
        for ln in data.decode("utf-8", "replace").splitlines()
        if _PTH_IMPORT_LINE.match(ln)
    ]


def _pth_modules_on_line(line: str) -> set[str]:
    """Every module a single executed line imports, by either spelling.

    ``site.py`` runs the whole line, so ``import os; __import__('evil')`` is one
    statement to the interpreter — both imports have to be seen.
    """
    mods = set(_PTH_IMPORT_DUNDER.findall(line))
    for group in _PTH_IMPORT_NAMES.findall(line):
        for part in group.split(","):
            name = part.strip().split(".")[0]
            if name:
                mods.add(name)
    return mods


def _pth_is_benign(name: str, import_lines: list[str]) -> bool:
    """True when every executed line is explained by the file's own name."""
    allowed = _PTH_BENIGN_MODULES.get(name)
    if allowed is not None:
        # #485 — a known name is a starting point, not a permission slip. The
        # file must still import only what the real one imports: an overwritten
        # ``_virtualenv.pth`` that also pulls in ``os``, ``socket`` or
        # ``subprocess`` is the documented attack, and gets reported like any
        # other .pth that executes code. Hashing the known contents was the other
        # option; the editable branch below sets the house pattern (shape, not a
        # hash table) because fixed hashes false-positive on every rebuild.
        for line in import_lines:
            if any(tok in line for tok in _PTH_SHELLOUT_TOKENS):
                return False
            mods = _pth_modules_on_line(line)
            if not mods or not mods.issubset(allowed):
                return False
        return True
    if not _PTH_EDITABLE_NAME.match(name):
        return False
    for line in import_lines:
        m = _PTH_IMPORT_MODULE.match(line)
        if not m or not m.group(1).startswith("__editable__"):
            return False
    return True


def _pth_file_finding(path: Path, import_lines: list[str]) -> str:
    first = import_lines[0].strip()
    if len(first) > 120:
        first = first[:117] + "..."
    try:
        digest = hashlib.sha256(path.read_bytes()[:_PTH_MAX_BYTES]).hexdigest()
    except OSError:
        digest = "unreadable"
    return (
        f"{path} runs an import at interpreter startup ({first!r}, sha256 {digest}). "
        "A .pth file is executed by "
        "site.py for EVERY Python process in this environment, with no install step and no "
        "package import needed — the usual delivery mechanism for a credential stealer. If you "
        "did not install this distribution, treat the environment as compromised: read the file, "
        "remove it, then rotate every credential it could reach."
    )


def _site_packages_pth_execution(
    site_packages: Optional[list[Path]] = None,
) -> list[str]:
    """Warn about ``.pth`` files in site-packages that execute code at startup (#428).

    ``site.py`` executes any ``.pth`` line beginning with ``import``, so a 23-byte file is
    enough to run code in every Python process of the environment — no dependency entry,
    no install step, nothing for an import graph to show. Any error yields no finding.
    """
    dirs = site_packages if site_packages is not None else _site_packages_dirs()
    findings: list[str] = []
    for directory in dirs:
        try:
            if not Path(directory).is_dir():
                continue
            pths = sorted(Path(directory).glob("*.pth"))[:_PTH_MAX_FILES]
        except OSError:
            continue
        for pth in pths:
            try:
                lines = _pth_import_lines(pth)
            except OSError:
                continue
            if not lines or _pth_is_benign(pth.name, lines):
                continue
            findings.append(_pth_file_finding(pth, lines))
    if len(findings) > _PTH_MAX_FINDINGS:
        extra = len(findings) - _PTH_MAX_FINDINGS
        findings = findings[:_PTH_MAX_FINDINGS]
        findings.append(
            f"...and {extra} more .pth file(s) executing code at startup in site-packages."
        )
    return findings


def run_security_audit(
    *,
    hermes_home: Optional[Path] = None,
    config: Optional[dict] = None,
    site_packages: Optional[list[Path]] = None,
) -> list[str]:
    """Run all checks and return human-readable warning strings. Pure (no logging); a check that
    raises simply contributes no finding. ``site_packages`` overrides the auto-detected
    interpreter directories (tests use it to keep the scan off the real filesystem).
    """
    findings: list[str] = []
    for check in (
        _running_as_root,
        _ssh_password_auth_enabled,
        lambda: _container_no_volume_mount(hermes_home),
        lambda: _network_listener_without_auth(config),
        lambda: _site_packages_pth_execution(site_packages),
    ):
        try:
            r = check()
        except Exception:
            continue
        if isinstance(r, list):
            findings.extend(r)
        elif r:
            findings.append(r)
    return findings


def log_startup_security_warnings(
    *,
    hermes_home: Optional[Path] = None,
    config: Optional[dict] = None,
    force: bool = False,
) -> list[str]:
    """Run the audit once per process (``force=True`` re-runs) and log each finding as a warning."""
    global _AUDIT_RAN
    if _AUDIT_RAN and not force:
        return []
    _AUDIT_RAN = True
    findings = run_security_audit(hermes_home=hermes_home, config=config)
    if findings:
        logger.warning(
            "Security posture audit found %d issue(s) — review your deployment:",
            len(findings),
        )
        for i, f in enumerate(findings, 1):
            logger.warning("  [security %d/%d] %s", i, len(findings), f)
    return findings
