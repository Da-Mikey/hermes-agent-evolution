#!/usr/bin/env python3
"""CI failure auto-diagnosis for evolution PRs — issue #577 (rework).

Polls open PRs in ``Da-Mikey/hermes-agent-evolution`` via the GitHub REST
API, detects failed check runs using the supported check-runs endpoint, fetches
failure messages from the annotations API (with a ``gh run view --log-failed``
fallback), classifies failures as trivial vs complex, and creates focused
child issues for complex failures.

Usage:
    python scripts/evolution_ci_diagnosis.py [--dry-run]

Exit codes:
    0 — completed (even if failures were seen; this is a monitor)
    1 — setup/config error (missing GITHUB_TOKEN, etc.)
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from hermes_constants import get_hermes_home

# -----------------------------------------------------------------------------
# Constants
# -----------------------------------------------------------------------------

# The repo the evolution pipeline actually opens its PRs against. Polling the
# upstream Lexus2016 fork instead returned total_prs=0 on seven consecutive runs
# while 15 PRs were open here, so the whole diagnosis loop was blind (#390).
# Overridable for the same reason every other evolution script is: the repo has
# already moved once, and a hardcoded constant silently rots when it moves again.
_REPO = os.environ.get("GITHUB_EVOLUTION_REPO", "Da-Mikey/hermes-agent-evolution")
_GITHUB_API = "https://api.github.com"
_DEFAULT_LIMIT = 100

_ANNOTATION_LIMIT = 100
_RUN_LOG_MAX_LINES = 200
_SNIPPET_LINES = 30

_TRIVIAL_ERROR_CLASSES = {
    "unused-import",
    "undefined-name",
    "line-too-long",
    "trailing-whitespace",
    "missing-newline",
    "extra-blank-line",
    "blank-lines",
    "format",
    "lint",
    "mypy",
    "type-mismatch",
    "missing-return",
    "incompatible-return",
    "missing-attribute",
}

# Regex -> error_class heuristic.
_TRIVIAL_PATTERNS: List[Tuple[str, str]] = [
    (r"ruff.*\b(F401|F811|F841|E501|W291|W292|E302|E303|W391)\b", "lint"),
    (r"ruff format --check", "format"),
    (r"black --check", "format"),
    (r"`([^`]+)` imported but unused", "unused-import"),
    (r"\b(\w+)\s+imported but unused", "unused-import"),
    (r"`([^`]+)` is not defined", "undefined-name"),
    (r"line too long \(\d+ > \d+\)", "line-too-long"),
    (r"trailing whitespace", "trailing-whitespace"),
    (r"no newline at end of file", "missing-newline"),
    (r"blank line at end of file", "extra-blank-line"),
    (r"expected 2 blank lines", "blank-lines"),
    (r"Argument .* to .* has incompatible type", "type-mismatch"),
    (r"Missing return statement", "missing-return"),
    (r"Incompatible return value type", "incompatible-return"),
    (r"Module .* has no attribute", "missing-attribute"),
    (r"mypy.*failed", "mypy"),
    (r"\b(E[0-9]{3}|W[0-9]{3}|F[0-9]{3}|C[0-9]{3})\b", "lint"),
    (r"\berror:\s*\[[a-z][a-z0-9-]*\]", "lint"),
]

_COMPLEX_PATTERNS: List[Tuple[str, str]] = [
    (r"FAILED\s+(tests/\S+)::\S+\s+-\s+(\w+Error):", "pytest-error"),
    (r"FAILED\s+(tests/\S+)::\S+", "test-failure"),
    (r"ERROR\s+(tests/\S+)::\S+", "test-error"),
    (r"SyntaxError:", "syntax-error"),
    (r"IndentationError:", "indentation-error"),
    (r"TypeError:", "type-error"),
    (r"ValueError:", "value-error"),
    (r"KeyError:\s*['\"]?([^'\"\n]+)", "key-error"),
    (r"IndexError:", "index-error"),
    (r"AttributeError:\s*(.*)", "attribute-error"),
    (r"ImportError:", "import-error"),
    (r"ModuleNotFoundError:\s*([^\n]+)", "module-not-found"),
    (r"RecursionError:", "recursion-error"),
    (r"TimeoutError:", "timeout"),
    (r"ConnectionError:", "connection-error"),
    (r"PermissionError:", "permission-error"),
    (r"subprocess\.CalledProcessError", "subprocess-error"),
    (r"AssertionError", "assertion-error"),
    (r"^E\s+assert\b", "assertion-error"),
    (
        r"(?:Process completed with|Exited with|Command exited with) exit code \d+",
        "exit-code",
    ),
    (r"exit code \d+", "exit-code"),
    (r"exit status \d+", "exit-code"),
    (r"\btimed out\b|Operation timed out|Timeout expired", "timeout"),
    (r"Permission denied|EACCES|Operation not permitted", "permission-error"),
    (r"No module named ['\"]?[^'\"]+", "module-not-found"),
]

# -----------------------------------------------------------------------------
# MAST failure taxonomy (arXiv:2503.13657) — adopted as the tagging rubric (#2523)
# -----------------------------------------------------------------------------
# 14 failure modes in 3 categories. Each diagnosed failure is tagged with one
# mode (in addition to its free-form narrative) so recurrence is measurable by
# mode ("incorrect-verification dropped N%") instead of by narrative.

MAST_CATEGORIES: Dict[str, str] = {
    "1": "system-design",
    "2": "inter-agent-misalignment",
    "3": "task-verification",
}

MAST_FAILURE_MODES: Dict[str, str] = {
    "1.1": "Disobey Task Specification",
    "1.2": "Disobey Role Specification",
    "1.3": "Step Repetition",
    "1.4": "Loss of Conversation History",
    "1.5": "Unaware of Termination",
    "2.1": "Conversation Reset",
    "2.2": "Fail to Ask for Clarification",
    "2.3": "Task Derailment",
    "2.4": "Information Withholding",
    "2.5": "Ignored Other Agent's Input",
    "2.6": "Reasoning-Action Mismatch",
    "3.1": "Premature Termination",
    "3.2": "No or Incomplete Verification",
    "3.3": "Incorrect Verification",
}

# Deterministic error_class -> MAST mode. The error_class names a failure
# family the existing patterns already classify; this maps each to its most
# likely mode.
_ERROR_CLASS_TO_MAST: Dict[str, str] = {
    "assertion-error": "3.3",
    "test-failure": "3.3",
    "test-error": "3.3",
    "pytest-error": "3.3",
    "timeout": "3.1",
    "exit-code": "3.1",
    "recursion-error": "1.3",
    "syntax-error": "2.6",
    "indentation-error": "2.6",
    "type-error": "2.6",
    "value-error": "2.6",
    "key-error": "2.6",
    "index-error": "2.6",
    "attribute-error": "2.6",
    "subprocess-error": "2.6",
    "import-error": "1.1",
    "module-not-found": "1.1",
    "permission-error": "1.1",
    "connection-error": "1.4",
}

# High-signal message keywords that override the coarse error_class map.
_MAST_MESSAGE_HINTS: Tuple[Tuple[str, str], ...] = (
    ("timeout", "3.1"),
    ("terminat", "3.1"),
    ("premature", "3.1"),
    ("assert", "3.3"),
    ("verif", "3.3"),
    ("repetit", "1.3"),
    ("conversation history", "1.4"),
    ("no module named", "1.1"),
)


def mast_mode_label(mode: str) -> str:
    """Return a MAST mode as ``id Name`` (e.g. ``1.1 Disobey Task Specification``)."""
    name = MAST_FAILURE_MODES.get(mode)
    return f"{mode} {name}" if name else mode


def classify_mast_mode(error_class: str, message: str = "") -> str:
    """Map a diagnosed failure to a MAST mode id, deterministically.

    Message keywords win over the error_class map (they are more specific);
    unknown error classes fall back to 2.6 (reasoning-action mismatch), the
    most common failure family. Always returns one of the 14 mode ids.
    """
    text = (message or "").lower()
    for keyword, mode in _MAST_MESSAGE_HINTS:
        if keyword in text:
            return mode
    return _ERROR_CLASS_TO_MAST.get(error_class, "2.6")


# -----------------------------------------------------------------------------
# Types
# -----------------------------------------------------------------------------


@dataclass
class PRInfo:
    number: int
    title: str
    head_sha: str
    head_branch: str
    html_url: str


@dataclass
class FailedCheck:
    check_run_id: int
    name: str
    conclusion: str
    details_url: str
    head_sha: str
    annotations: List[Dict[str, Any]]


@dataclass
class FailureDetails:
    error_class: str
    classification: str  # "trivial" or "complex"
    message: str
    snippet: str
    source: str  # "annotations" or "gh-run-log"
    mast_mode: str = ""  # MAST failure-mode id (e.g. "3.3") — #2523


Client = Callable[
    [str, str, Optional[str]], Tuple[int, str]
]  # method, url, body -> (status, body)


# -----------------------------------------------------------------------------
# API client
# -----------------------------------------------------------------------------


_REQUEST_ATTEMPTS = 3
_RETRY_BACKOFF_SECONDS = 2.0


def _make_request(
    url: str, token: str, method: str = "GET", body: Optional[str] = None
) -> Tuple[int, str]:
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "hermes-evolution-ci-diagnosis",
    }
    data = body.encode("utf-8") if body else None
    if method != "GET":
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(url, data=data, headers=headers, method=method)
    # A transient connection drop (RemoteDisconnected / ConnectionResetError /
    # TimeoutError) used to escape as an unhandled exception and fail the whole
    # cron run with exit 1. Ride the blip out with a bounded retry, then treat
    # the request as failed (status 0) exactly like an unreachable host.
    for attempt in range(1, _REQUEST_ATTEMPTS + 1):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                return response.status, response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            body_text = exc.read().decode("utf-8", errors="ignore") if exc else ""
            if exc.code >= 500 and attempt < _REQUEST_ATTEMPTS:
                print(
                    f"[ci-diagnosis] HTTP {exc.code} (attempt {attempt}/{_REQUEST_ATTEMPTS})",
                    file=sys.stderr,
                )
                time.sleep(_RETRY_BACKOFF_SECONDS * attempt)
                continue
            return exc.code, body_text
        except (urllib.error.URLError, http.client.HTTPException, OSError) as exc:
            reason = getattr(exc, "reason", exc)
            print(
                f"[ci-diagnosis] network error (attempt {attempt}/{_REQUEST_ATTEMPTS}): {reason}",
                file=sys.stderr,
            )
            if attempt < _REQUEST_ATTEMPTS:
                time.sleep(_RETRY_BACKOFF_SECONDS * attempt)
    return 0, ""


def _resolve_github_token() -> str:
    """Resolve a GitHub token for the raw REST calls below.

    Prefers the ``GITHUB_TOKEN`` env var, then falls back to the gh CLI's
    file-based credential (``gh auth token``). The cron scheduler's
    anti-exfiltration env sanitizer (``_ALWAYS_STRIP_KEYS`` in
    ``tools/environments/local.py``) strips ``GITHUB_TOKEN``/``GH_TOKEN`` from
    every no_agent subprocess environment, so this no_agent cron never receives
    the env var even when it is set in ``~/.hermes/.env``. The gh CLI reads
    ``~/.config/gh`` (not the env), so it survives the sanitizer and is the
    evolution pipeline's documented primary auth mechanism.
    """
    token = os.environ.get("GITHUB_TOKEN", "").strip()
    if token:
        return token
    try:
        result = subprocess.run(
            ["gh", "auth", "token"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except Exception:
        pass
    return ""


def default_client(
    method: str, url: str, body: Optional[str] = None
) -> Tuple[int, str]:
    token = _resolve_github_token()
    if not token:
        print(
            "[ci-diagnosis] no GitHub token (set GITHUB_TOKEN or run `gh auth login`)",
            file=sys.stderr,
        )
        return 1, ""
    return _make_request(url, token, method, body)


def _get(client: Client, url: str) -> Optional[Any]:
    status, body = client("GET", url)
    if status != 200 or not body:
        return None
    try:
        return json.loads(body)
    except json.JSONDecodeError:
        return None


# -----------------------------------------------------------------------------
# State / deduplication
# -----------------------------------------------------------------------------


def _state_dir() -> Path:
    return get_hermes_home() / "evolution" / "ci_diagnosis"


def _recorded_issues_path() -> Path:
    path = _state_dir() / "recorded_issues.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _load_recorded() -> Dict[str, str]:
    path = _recorded_issues_path()
    if not path.is_file():
        return {}
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        if isinstance(data, dict):
            return {str(k): str(v) for k, v in data.items()}
    except (json.JSONDecodeError, OSError):
        pass
    return {}


def _record_issue(key: str, issue_url: str, state_path: Optional[Path] = None) -> None:
    path = state_path or _recorded_issues_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    recorded = {}
    if path.is_file():
        try:
            with open(path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            if isinstance(data, dict):
                recorded = {str(k): str(v) for k, v in data.items()}
        except (json.JSONDecodeError, OSError):
            pass
    recorded[key] = issue_url
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(recorded, fh, indent=2, sort_keys=True)
    tmp.replace(path)


# -----------------------------------------------------------------------------
# PR / check-run fetching
# -----------------------------------------------------------------------------


def fetch_open_prs(
    client: Client,
    repo: str = _REPO,
    limit: int = _DEFAULT_LIMIT,
) -> List[PRInfo]:
    url = f"{_GITHUB_API}/repos/{repo}/pulls?state=open&per_page={limit}"
    data = _get(client, url)
    if not isinstance(data, list):
        print(
            "[ci-diagnosis] could not list open PRs (API error or unreachable)",
            file=sys.stderr,
        )
        return []
    prs: List[PRInfo] = []
    for item in data:
        head = item.get("head") or {}
        sha = (head.get("sha") or "").strip()
        branch = (head.get("ref") or "").strip()
        if not sha:
            continue
        prs.append(
            PRInfo(
                number=int(item.get("number", 0)),
                title=(item.get("title") or "").strip(),
                head_sha=sha,
                head_branch=branch,
                html_url=(item.get("html_url") or "").strip(),
            )
        )
    return prs


def fetch_failed_check_runs(
    client: Client,
    head_sha: str,
    repo: str = _REPO,
) -> List[FailedCheck]:
    url = f"{_GITHUB_API}/repos/{repo}/commits/{head_sha}/check-runs?per_page={_ANNOTATION_LIMIT}"
    data = _get(client, url)
    if not isinstance(data, dict):
        return []
    checks = data.get("check_runs", [])
    failed: List[FailedCheck] = []
    for cr in checks:
        conclusion = cr.get("conclusion")
        if conclusion != "failure":
            continue
        check_run_id = cr.get("id", 0)
        annotations = fetch_check_run_annotations(client, check_run_id, repo)
        failed.append(
            FailedCheck(
                check_run_id=check_run_id,
                name=cr.get("name", "unknown"),
                conclusion=conclusion,
                details_url=cr.get("details_url", ""),
                head_sha=head_sha,
                annotations=annotations,
            )
        )
    return failed


def fetch_check_run_annotations(
    client: Client,
    check_run_id: int,
    repo: str = _REPO,
) -> List[Dict[str, Any]]:
    url = f"{_GITHUB_API}/repos/{repo}/check-runs/{check_run_id}/annotations?per_page={_ANNOTATION_LIMIT}"
    data = _get(client, url)
    if not isinstance(data, list):
        return []
    return data


def extract_run_id_from_details_url(details_url: str) -> Optional[int]:
    match = re.search(r"/runs/(\d+)/", details_url)
    if match:
        return int(match.group(1))
    match = re.search(r"/runs/(\d+)$", details_url)
    if match:
        return int(match.group(1))
    return None


def fetch_actions_run_log(
    run_id: int,
    repo: str = _REPO,
) -> Optional[str]:
    if not shutil.which("gh"):
        return None
    try:
        proc = subprocess.run(
            ["gh", "run", "view", str(run_id), "--repo", repo, "--log-failed"],
            capture_output=True,
            text=True,
            check=False,
            timeout=120,
        )
        if proc.returncode == 0 and proc.stdout:
            return proc.stdout
        proc = subprocess.run(
            ["gh", "run", "view", str(run_id), "--repo", repo, "--log"],
            capture_output=True,
            text=True,
            check=False,
            timeout=120,
        )
        if proc.returncode == 0 and proc.stdout:
            return proc.stdout
    except subprocess.TimeoutExpired:
        print("[ci-diagnosis] gh run view timed out", file=sys.stderr)
    return None


# -----------------------------------------------------------------------------
# Failure extraction and classification
# -----------------------------------------------------------------------------


def _extract_snippet(
    text: str, offset: int, context_lines: int = _SNIPPET_LINES
) -> str:
    lines = text.splitlines()
    line_index = max(0, text[:offset].count("\n"))
    start = max(0, line_index - context_lines)
    end = min(len(lines), line_index + context_lines + 1)
    return "\n".join(lines[start:end])


def _raw_tail(text: str, max_lines: int = _SNIPPET_LINES) -> str:
    """Return the tail of a log/annotation blob as a raw diagnostic excerpt.

    Used when no failure pattern matches, so an unrecognised failure still
    surfaces actionable context (the actual log lines) in the issue body instead
    of a bare "Unrecognized failure pattern" with nothing to diagnose (#2467).
    """
    if not text:
        return ""
    lines = text.splitlines()
    return "\n".join(lines[-max_lines:])


def _format_annotations(annotations: List[Dict[str, Any]]) -> str:
    parts: List[str] = []
    for ann in annotations:
        path = ann.get("path", "")
        line = ann.get("start_line", ann.get("line"))
        message = ann.get("message", "").strip()
        title = ann.get("title", "").strip()
        level = ann.get("annotation_level", "")
        if not message and not title:
            continue
        loc = f"{path}:{line}" if path and line else path or ""
        header = f"{level} at {loc}".strip()
        if title and title != message:
            parts.append(f"{header}\n{title}: {message}")
        else:
            parts.append(f"{header}\n{message}")
    return "\n\n".join(parts)


def classify_failure(error_class: str) -> str:
    if error_class in _TRIVIAL_ERROR_CLASSES:
        return "trivial"
    return "complex"


def extract_failure(
    check: FailedCheck,
    runner: Optional[Callable[..., Tuple[int, str, str]]] = None,
) -> FailureDetails:
    # 1. Try annotations first (no zip, no gh CLI dependency).
    if check.annotations:
        annotations_text = _format_annotations(check.annotations)
        error_class, message = _extract_from_text(annotations_text)
        if error_class == "unknown":
            snippet = _raw_tail(annotations_text)
        else:
            offset = annotations_text.find(message)
            snippet = (
                _extract_snippet(annotations_text, offset)
                if offset >= 0
                else _raw_tail(annotations_text)
            )
        return FailureDetails(
            error_class=error_class,
            classification=classify_failure(error_class),
            message=message,
            snippet=snippet,
            source="annotations",
            mast_mode=classify_mast_mode(error_class, message),
        )

    # 2. Fallback to gh run view --log-failed.
    run_id = extract_run_id_from_details_url(check.details_url)
    log_text: Optional[str] = None
    if run_id is not None:
        log_text = fetch_actions_run_log(run_id)
    if not log_text:
        return FailureDetails(
            error_class="unknown",
            classification="complex",
            message="Could not retrieve failure details (no annotations and no gh log).",
            snippet="",
            source="none",
            mast_mode=classify_mast_mode("unknown", ""),
        )

    error_class, message = _extract_from_text(log_text)
    offset = log_text.find(message) if message else 0
    if offset < 0:
        snippet = _raw_tail(log_text, max_lines=_RUN_LOG_MAX_LINES)
    else:
        snippet = (
            "\n".join(log_text.splitlines()[:_RUN_LOG_MAX_LINES])
            if offset == 0
            else _extract_snippet(log_text, offset)
        )
    return FailureDetails(
        error_class=error_class,
        classification=classify_failure(error_class),
        message=message,
        snippet=snippet,
        source="gh-run-log",
        mast_mode=classify_mast_mode(error_class, message),
    )


def _extract_from_text(text: str) -> Tuple[str, str]:
    for pattern, error_class in _TRIVIAL_PATTERNS:
        match = re.search(pattern, text, re.MULTILINE | re.IGNORECASE)
        if match:
            return error_class, match.group(0).strip()
    for pattern, error_class in _COMPLEX_PATTERNS:
        match = re.search(pattern, text, re.MULTILINE | re.IGNORECASE)
        if match:
            return error_class, match.group(0).strip()
    return "unknown", "Unrecognized failure pattern"


# -----------------------------------------------------------------------------
# Child issue creation
# -----------------------------------------------------------------------------


def _issue_key(pr_number: int, error_class: str) -> str:
    """One dedup key per (PR, root-cause signature)."""
    return f"{_REPO}#{pr_number}:{error_class}"


def _find_existing_issue(
    client: Client,
    pr_number: int,
    error_class: str,
    repo: str = _REPO,
) -> Optional[str]:
    recorded = _load_recorded()
    key = _issue_key(pr_number, error_class)
    if key in recorded:
        return recorded[key]
    # Search open issues referencing the PR number AND error_class in the title.
    query = (
        f'is:issue is:open repo:{repo} "CI failure on PR #{pr_number}" "{error_class}"'
    )
    encoded = urllib.parse.quote(query)
    url = f"{_GITHUB_API}/search/issues?q={encoded}"
    data = _get(client, url)
    if isinstance(data, dict) and data.get("total_count", 0) > 0:
        items = data.get("items", [])
        if items:
            url = str(items[0].get("html_url", ""))
            if url:
                _record_issue(key, url)
                return url
    return None


def _check_ids(failures: List[Tuple[FailedCheck, FailureDetails]]) -> List[str]:
    """Sorted unique check-run ids for one failure set (#231)."""
    return sorted(
        {
            str(check.check_run_id)
            for check, _ in failures
            if getattr(check, "check_run_id", None) is not None
        }
    )


def _coverage_path(state_path: Optional[Path]) -> Optional[Path]:
    """Where the coverage ledger lives: BESIDE the issue-state file, never inside it.

    The issue-state file maps ``repo#pr:error_class`` to an issue URL (strings). Sharing
    one file would let a coverage write drop those entries on the floor — the coverage
    loader only understands list values (#231).
    """
    if state_path is None:
        return None
    p = Path(state_path)
    return p.with_name(f"{p.stem}-coverage.json")


def _load_coverage(state_path: Optional[Path]) -> Dict[str, List[str]]:
    """Load the per-PR coverage ledger. Missing or corrupt reads as "nothing covered"."""
    path = _coverage_path(state_path)
    if path is None:
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        # Both failures resolve in the SAFE direction: forgetting coverage may re-report a
        # check, never suppress one (#231).
        return {}
    if not isinstance(raw, dict):
        return {}
    out: Dict[str, List[str]] = {}
    for key, value in raw.items():
        if isinstance(value, list):
            out[str(key)] = [str(v) for v in value]
    return out


def _record_covered(
    pr_number: int,
    check_ids: List[str],
    state_path: Optional[Path],
) -> None:
    """Remember that these check runs were ACTUALLY reported for this PR (#231).

    Only call this once the report durably landed. Recording a check whose comment never
    posted makes every later run print "0 new issues" and never retry — the failure is
    lost with no trace, which is the class of bug this issue exists to kill.
    """
    path = _coverage_path(state_path)
    if path is None or not check_ids:
        return
    coverage = _load_coverage(state_path)
    coverage[str(pr_number)] = sorted(
        set(coverage.get(str(pr_number), [])) | set(check_ids)
    )
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(coverage, indent=2, sort_keys=True), encoding="utf-8"
        )
    except OSError as exc:
        # Not fatal: the next run re-reports rather than silently suppressing.
        print(f"[ci-diagnosis] could not save coverage state: {exc}", file=sys.stderr)


def _all_checks_covered(
    pr_number: int,
    check_ids: List[str],
    state_path: Optional[Path],
) -> bool:
    """True only when EVERY check run in question was already reported for this PR."""
    if state_path is None or not check_ids:
        return False
    covered = set(_load_coverage(state_path).get(str(pr_number), []))
    return set(check_ids) <= covered


def _comment_on_existing(
    client: Client,
    existing_url: str,
    pr: PRInfo,
    failures: List[Tuple[FailedCheck, FailureDetails]],
    error_class: str,
) -> bool:
    """Attach additional failing check runs to an existing issue if not already recorded.

    Returns True only when the failures are now DURABLY reported — already present on the
    issue, or the comment just landed. False means nothing was written (the parent issue is
    closed, or the POST failed), and the caller must NOT mark these checks covered: a
    recorded-but-unreported check is silenced on every later run (#231).
    """
    match = re.search(r"/issues/(\d+)$", existing_url)
    if not match:
        return False
    issue_number = match.group(1)

    # 1. Check if the issue is open and if the body already covers this HEAD SHA
    issue_data = _get(client, f"{_GITHUB_API}/repos/{_REPO}/issues/{issue_number}")
    if isinstance(issue_data, dict):
        if issue_data.get("state") != "open":
            print(
                f"[ci-diagnosis] issue #{issue_number} is closed — skipping comment",
                file=sys.stderr,
            )
            return False
        body = str(issue_data.get("body", ""))
        if pr.head_sha and pr.head_sha in body:
            return True

    # 2. Check existing comments to prevent duplicate comments across runs/nodes
    comments_data = _get(
        client, f"{_GITHUB_API}/repos/{_REPO}/issues/{issue_number}/comments"
    )
    if isinstance(comments_data, list):
        for comment in comments_data:
            if isinstance(comment, dict):
                c_body = str(comment.get("body", ""))
                if pr.head_sha and pr.head_sha in c_body:
                    return True
                if failures and all(
                    check.details_url in c_body
                    for check, _ in failures
                    if check.details_url
                ):
                    return True

    lines = [
        f"Additional failing check run(s) for `{error_class}` on PR "
        f"#{pr.number} (HEAD `{pr.head_sha}`):",
        "",
    ]
    for check, failure in failures:
        lines.append(f"- {check.name}: {check.details_url}")
    url = f"{_GITHUB_API}/repos/{_REPO}/issues/{issue_number}/comments"
    status, response = client("POST", url, json.dumps({"body": "\n".join(lines)}))
    if status not in {201, 200}:
        print(
            f"[ci-diagnosis] failed to comment on existing issue: {status} {response}",
            file=sys.stderr,
        )
        return False
    return True


def create_child_issue(
    client: Client,
    pr: PRInfo,
    failures: List[Tuple[FailedCheck, FailureDetails]],
    error_class: str,
    dry_run: bool = False,
    recorded_state_path: Optional[Path] = None,
) -> Optional[str]:
    """Create ONE focused issue for a single root cause on a PR.

    Dedups by (PR, error_class): if an open CI-failure issue for the same
    root cause already exists, no new issue is created — the extra failing
    check runs are attached as a comment instead. Returns None when nothing
    actionable is present.
    """
    # Complex failures with a recognised root cause.
    classified = [
        (check, failure)
        for check, failure in failures
        if failure.classification == "complex" and failure.error_class != "unknown"
    ]
    # Complex failures with no recognised pattern — surface their raw excerpt.
    unclassified = [
        (check, failure)
        for check, failure in failures
        if failure.error_class == "unknown"
    ]
    if not classified and not unclassified:
        print(
            f"[ci-diagnosis] PR #{pr.number}: no classifiable failures (all trivial) — skipping"
        )
        return None

    key = _issue_key(pr.number, error_class)
    existing = _find_existing_issue(client, pr.number, error_class)
    if existing:
        print(
            f"[ci-diagnosis] issue already exists for PR #{pr.number} "
            f"({error_class}): {existing}"
        )
        if not dry_run:
            reported = _comment_on_existing(client, existing, pr, failures, error_class)
            if reported:
                _record_covered(pr.number, _check_ids(failures), recorded_state_path)
            else:
                print(
                    f"[ci-diagnosis] PR #{pr.number}: {error_class} was NOT reported — "
                    "leaving those checks uncovered so the next run retries",
                    file=sys.stderr,
                )
        return existing

    # Aggregate error classes for the title
    error_classes = sorted({f.error_class for _, f in classified})
    if not error_classes:
        error_classes = [error_class or "unrecognized"]
    title = f"CI failure on PR #{pr.number}: {', '.join(error_classes)}"

    # Build body with all failed checks
    body_lines = [
        "## Auto-detected CI failure",
        "",
        f"**PR**: #{pr.number} — {pr.title}",
        f"**PR URL**: {pr.html_url}",
        f"**Head SHA**: `{pr.head_sha}`",
        f"**Failed checks**: {len(classified) + len(unclassified)} (of {len(failures)} total)",
        "",
    ]

    for check, failure in classified:
        body_lines.extend([
            f"### {check.name}",
            "",
            f"- **Error class**: `{failure.error_class}`",
            f"- **Classification**: `{failure.classification}`",
            f"- **MAST mode**: `{mast_mode_label(failure.mast_mode)}`",
            f"- **Source**: `{failure.source}`",
            f"- **Check run URL**: {check.details_url}",
            "",
            f"**Error message:**",
            f"```\\n{failure.message}\\n```",
            "",
            f"**Log/annotation excerpt:**",
            f"```\\n{failure.snippet[:1000]}\\n```",
            "",
        ])

    for check, failure in unclassified:
        body_lines.extend([
            f"### {check.name}",
            "",
            f"- **Error class**: `{failure.error_class}` (unrecognized pattern)",
            f"- **Classification**: `{failure.classification}`",
            f"- **Source**: `{failure.source}`",
            f"- **Check run URL**: {check.details_url}",
            "",
            "**Raw log/annotation excerpt (no pattern matched):**",
            f"```\n{failure.snippet[:1000] or failure.message}\n```",
            "",
        ])

    # Trivial (lint/format) failures are auto-fixable and omitted on purpose.
    trivial_count = len(failures) - len(classified) - len(unclassified)
    if trivial_count:
        body_lines.extend([
            f"### Trivial failures ({trivial_count})",
            "",
            f"{trivial_count} lint/format check(s) were trivial and omitted (auto-fixable).",
            "",
        ])

    body_lines.extend([
        "---",
        "_Generated by evolution-ci-diagnosis (issue #577)_",
    ])
    body = "\n".join(body_lines)

    if dry_run:
        print(f"[ci-diagnosis] dry-run: would create issue '{title}'")
        return "dry-run-issue-url"

    url = f"{_GITHUB_API}/repos/{_REPO}/issues"
    payload = json.dumps({"title": title, "body": body, "labels": ["fix"]})
    status, response = client("POST", url, payload)
    if status not in {201, 200}:
        print(
            f"[ci-diagnosis] failed to create issue: {status} {response}",
            file=sys.stderr,
        )
        return None
    try:
        issue_url = json.loads(response).get("html_url", "")
    except json.JSONDecodeError:
        issue_url = ""
    if issue_url:
        _record_issue(key, issue_url, recorded_state_path)
        _record_covered(pr.number, _check_ids(failures), recorded_state_path)
    return issue_url


# -----------------------------------------------------------------------------
# Reporting
# -----------------------------------------------------------------------------


def _report_dir() -> Path:
    return get_hermes_home() / "evolution" / "ci-diagnosis"


def _cleanup_old_reports(max_days: int = 7) -> int:
    """Delete diagnosis reports older than max_days. Returns count deleted."""
    report_dir = _report_dir()
    if not report_dir.is_dir():
        return 0
    cutoff = datetime.now(timezone.utc) - timedelta(days=max_days)
    deleted = 0
    for entry in report_dir.glob("diagnosis-*.json"):
        try:
            # Parse date from filename: diagnosis-2026-08-09T181258Z.json
            stem = entry.stem  # diagnosis-2026-08-09T181258Z
            date_str = stem.replace("diagnosis-", "").replace("Z", "")
            file_date = datetime.strptime(date_str, "%Y-%m-%dT%H%M%S")
            file_date = file_date.replace(tzinfo=timezone.utc)
            if file_date < cutoff:
                entry.unlink(missing_ok=True)
                deleted += 1
        except (ValueError, OSError):
            continue
    if deleted:
        print(f"[ci-diagnosis] cleaned up {deleted} old report(s)")
    return deleted


def summarize_results(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Summarise a diagnosis run, counting each level from its own rows (#397).

    Two levels, never conflated (#231 defect 2): a clean PR contributes no check
    rows, so counting ``len(results)`` reported 10 clean PRs + 13 failing checks
    as 23 of one thing.

    #397 extends that rule to *every* key. Until this fix ``success``,
    ``failed``, ``in_progress``, ``trivial`` and ``complex`` were still summed
    over ``results`` wholesale, so PR-level rows (which carry no
    ``check_run_id``) counted as check results: the 05:12 run of 2026-11-15
    published ``{"success": 13, "failed": 0, "total_checks": 0}`` — thirteen
    successes from a run that measured no checks at all. ``failed: 0`` is the
    field the morning reader trusts, and it could not tell a clean CI from an
    empty measurement.

    A ratio with a zero denominator serializes as ``None``, never as a zero
    numerator (#249): 0/0 is not "nothing failing".
    """
    check_rows = [r for r in results if r.get("check_run_id") is not None]
    pr_numbers = {r.get("pr_number") for r in results if r.get("pr_number") is not None}
    # #397 (second defect, found while fixing the first): this set used to collect
    # EVERY check row for a PR — green and pending included — while being called
    # `failed_pr_numbers`, so `prs_failed` counted PRs that merely *have* checks and
    # `prs_success` silently dropped them. Invisible while every check row was a
    # failure; wrong the moment a PR had a green or pending check row.
    failed_pr_numbers = {
        r.get("pr_number")
        for r in check_rows
        if r.get("pr_number") is not None and r.get("conclusion") == "failure"
    }
    pending_pr_numbers = {
        r.get("pr_number")
        for r in check_rows
        if r.get("pr_number") is not None
        and r.get("conclusion") in {None, "in_progress"}
    } - failed_pr_numbers

    # Check level — measured only from rows that name a check run.
    checks_success = sum(1 for r in check_rows if r.get("conclusion") == "success")
    checks_failed = sum(1 for r in check_rows if r.get("conclusion") == "failure")
    checks_in_progress = sum(
        1 for r in check_rows if r.get("conclusion") in {None, "in_progress"}
    )
    total_checks = len(check_rows)

    # PR level — a PR is failed when one of its checks failed, pending when one is
    # still running (and none failed), clean otherwise. Never weighted by how many
    # rows that PR contributed.
    total_prs = len(pr_numbers)
    prs_failed = len(failed_pr_numbers)
    prs_in_progress = len(pending_pr_numbers)
    prs_success = total_prs - prs_failed - prs_in_progress

    checks_measured = total_checks > 0
    return {
        "total_prs": total_prs,
        "prs_failed": prs_failed,
        "prs_success": prs_success,
        "prs_in_progress": prs_in_progress,
        "total_checks": total_checks,
        "checks_success": checks_success,
        "checks_failed": checks_failed,
        "checks_in_progress": checks_in_progress,
        # Aliases kept for existing readers, now carrying the check-level number.
        "success": checks_success,
        "failed": checks_failed,
        "in_progress": checks_in_progress,
        "trivial": sum(1 for r in check_rows if r.get("classification") == "trivial"),
        "complex": sum(1 for r in check_rows if r.get("classification") == "complex"),
        # A count of issues created, not a rate: rows of either level may carry one.
        "child_issues_created": sum(1 for r in results if r.get("child_issue_url")),
        # #397 — so a consumer can tell "no checks measured" from "all checks green".
        "checks_measured": checks_measured,
        "status": "ok" if checks_measured else "unmeasured",
        "check_pass_rate": (
            round(checks_success / total_checks, 4) if total_checks else None
        ),
        "pr_pass_rate": round(prs_success / total_prs, 4) if total_prs else None,
    }


def save_diagnosis_report(
    results: List[Dict[str, Any]],
    report_dir: Optional[Path] = None,
) -> Path:
    target = report_dir or _report_dir()
    target.mkdir(parents=True, exist_ok=True)
    date_str = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H%M%SZ")
    report_path = target / f"diagnosis-{date_str}.json"
    summary = summarize_results(results)
    data = {
        "run_time": datetime.now(timezone.utc).isoformat(),
        "summary": summary,
        "results": results,
    }
    report_path.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
    print(f"[ci-diagnosis] report saved: {report_path}")
    # Loud on stderr, so a cron log carries the distinction the old summary hid.
    # Deliberately NOT a non-zero exit: PR-level rows exist precisely when no check
    # run was fetched, and a healthy all-green day produces the same zero check
    # rows until the collector fetches them — exiting non-zero would alarm daily.
    if not summary["checks_measured"]:
        print(
            "[ci-diagnosis] WARNING: no check-level measurements this run "
            f"({summary['total_prs']} PR row(s)); published rates are unmeasured, "
            "not clean",
            file=sys.stderr,
        )
    return report_path


# -----------------------------------------------------------------------------
# Main diagnose loop
# -----------------------------------------------------------------------------


def diagnose_prs(
    dry_run: bool = False,
    client: Optional[Client] = None,
    recorded_state_path: Optional[Path] = None,
    report_dir: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    if _resolve_github_token() == "":
        print(
            "[ci-diagnosis] no GitHub token available "
            "(set GITHUB_TOKEN or authenticate the gh CLI with `gh auth login`)",
            file=sys.stderr,
        )
        raise SystemExit(1)

    api = client or default_client

    # The ledger must live somewhere the daily cron run actually writes, or the gate below
    # is dead code (#231).
    state_path = recorded_state_path or (
        get_hermes_home() / "evolution" / "ci-diagnosis" / "coverage.json"
    )

    prs = fetch_open_prs(api)
    print(f"[ci-diagnosis] found {len(prs)} open PR(s)")

    results: List[Dict[str, Any]] = []
    for pr in prs:
        failed_checks = fetch_failed_check_runs(api, pr.head_sha)
        if not failed_checks:
            results.append({
                "pr_number": pr.number,
                "pr_title": pr.title,
                "pr_url": pr.html_url,
                "head_sha": pr.head_sha,
                "conclusion": "success",
                "classification": None,
                "error_class": None,
                "message": None,
                "child_issue_url": None,
            })
            print(f"  PR #{pr.number}: no failed checks")
            continue

        # Collect all failures for this PR, then create ONE issue per root cause.
        all_failures: List[Tuple[FailedCheck, FailureDetails]] = []
        for check in failed_checks:
            failure = extract_failure(check)
            all_failures.append((check, failure))
            print(
                f"  PR #{pr.number} check '{check.name}': {failure.classification} ({failure.error_class})"
            )

        # Group complex failures by root-cause signature; each group becomes
        # one focused issue, deduped by (PR, error_class).
        groups: Dict[str, List[Tuple[FailedCheck, FailureDetails]]] = {}
        for check, failure in all_failures:
            if failure.classification == "complex":
                groups.setdefault(failure.error_class, []).append((check, failure))
        issue_by_error: Dict[str, Optional[str]] = {}
        check_ids = _check_ids(all_failures)
        already_covered = _all_checks_covered(pr.number, check_ids, state_path)
        if already_covered:
            print(
                f"  PR #{pr.number}: checks {check_ids} already reported — 0 new issues"
            )
        for error_class, group in sorted(groups.items()):
            if already_covered:
                issue_by_error[error_class] = None
                continue
            issue_by_error[error_class] = create_child_issue(
                api,
                pr,
                group,
                error_class,
                dry_run=dry_run,
                recorded_state_path=state_path,
            )

        for check, failure in all_failures:
            results.append({
                "pr_number": pr.number,
                "pr_title": pr.title,
                "pr_url": pr.html_url,
                "head_sha": pr.head_sha,
                "check_name": check.name,
                "check_run_id": check.check_run_id,
                "conclusion": "failure",
                "classification": failure.classification,
                "error_class": failure.error_class,
                "mast_mode": failure.mast_mode,
                "message": failure.message,
                "child_issue_url": issue_by_error.get(failure.error_class),
            })

    save_diagnosis_report(results, report_dir=report_dir)
    _cleanup_old_reports()
    return results


def main(argv: List[str]) -> int:
    parser = argparse.ArgumentParser(
        description="CI failure auto-diagnosis for evolution PRs (#577)"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Report only; do not create issues"
    )
    parser.add_argument(
        "--limit", type=int, default=_DEFAULT_LIMIT, help="Maximum PRs to scan"
    )
    args = parser.parse_args(argv[1:])

    try:
        diagnose_prs(dry_run=args.dry_run)
    except SystemExit as exc:
        return exc.code if isinstance(exc.code, int) else 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
