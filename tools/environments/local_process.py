"""Owned POSIX command handle with separate workload and supervisor lifetimes."""

import contextlib
from datetime import datetime, timezone
import json
import logging
import math
import os
from pathlib import Path
import socket
import subprocess
import sys
import threading
import time

logger = logging.getLogger(__name__)


def spawn_owned_process(args, **kwargs):
    """Construction boundary shared by real dispatch and generic spawn fixtures."""
    return LocalProcessHandle(args, **kwargs)


# #347 — the lifetime owner can die before it reports READY (fork/exec
# pressure, fd exhaustion, a transient vfork failure). Nothing has been
# dispatched at that point, so the spawn is safe to replay exactly once; the
# payload of the tool call has not run and cannot run twice.
_OWNER_STARTUP_ATTEMPTS = 2
_OWNER_STARTUP_RETRY_DELAY = 0.05

# #417 — a supervisor that dies inside the handshake window leaves nothing behind: the
# exception carries the short message the failure classifier keys on (deliberately — see the
# rework brief on #417), the supervisor's stderr sits on a pipe nobody drains, and the gateway
# log rotates away. So an occurrence could not be diagnosed after the fact. Every failed
# attempt now appends one JSON record: attempt index, exit status, stderr tail, interpreter,
# cwd and handshake duration. The file doubles as the supervisor restart timeline, both within
# a spawn (attempt 1 → attempt 2) and across runs.
_OWNER_FAILURE_LOG_NAME = "local-process-owner-failures.jsonl"
_OWNER_FAILURE_LOG_MAX_BYTES = 1024 * 1024
_OWNER_STDERR_TAIL_LIMIT = 320


def _hermes_home_dir() -> Path:
    """Stable shared directory for control processes (``$HERMES_HOME``)."""
    try:
        from hermes_constants import get_hermes_home

        return Path(get_hermes_home())
    except Exception:
        return Path(os.environ.get("HERMES_HOME") or (Path.home() / ".hermes"))


def _owner_script_path() -> str:
    """Absolute path to the supervisor script, resolved without a cwd (#556).

    ``Popen`` chdirs to ``cwd`` before exec, so a script path that is relative — even to
    a momentarily unreadable directory — is looked up in the wrong tree. CPython then
    exits 2 ("can't open file ...") before it can emit one handshake byte, which is
    precisely the signature the failure capture records: ``rc=2``, empty stderr, ~40 ms.
    """
    try:
        return str(Path(__file__).resolve().with_name("local_process_owner.py"))
    except OSError:
        return os.path.join(os.path.dirname(__file__), "local_process_owner.py")


def _owner_spawn_cwd(requested) -> tuple[str | None, str | None]:
    """Resolve the cwd handed to the lifetime owner: ``(cwd, note)``.

    #556 — the owner is a *control* process; it gains nothing from inheriting the
    session's cwd and inherits a hard failure mode when that directory is pruned while
    the session is still alive (measured: 123 events in 5 nights, every one inside the
    22:2x window, every one ``rc=2`` before READY). A dead directory is therefore
    replaced by a directory that exists, and the substitution is reported rather than
    concealed.

    ``None`` is returned only when the requested directory is unusable *and* no stable
    fallback can be created — in that case the caller keeps Popen's inherit behaviour.
    """
    if requested:
        with contextlib.suppress(OSError, ValueError):
            if os.path.isdir(requested) and os.access(requested, os.X_OK):
                return os.path.abspath(requested), None
    fallback = _hermes_home_dir()
    try:
        fallback.mkdir(parents=True, exist_ok=True)
    except OSError:
        return (
            None,
            f"requested cwd {requested!r} unusable; no stable fallback available",
        )
    return str(
        fallback
    ), f"requested cwd {requested!r} unusable; owner spawned in {fallback}"


def owner_failure_log_path() -> Path:
    """Durable location of the owner-failure records (``$HERMES_HOME/state/``)."""
    try:
        from hermes_constants import get_hermes_home

        home = Path(get_hermes_home())
    except Exception:
        home = Path(os.environ.get("HERMES_HOME") or (Path.home() / ".hermes"))
    return home / "state" / _OWNER_FAILURE_LOG_NAME


def _append_owner_failure(record: dict) -> None:
    """Append one JSON line, rotating a file that has grown too large. Never raises."""
    try:
        path = owner_failure_log_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        with contextlib.suppress(OSError):
            if path.stat().st_size > _OWNER_FAILURE_LOG_MAX_BYTES:
                path.replace(path.with_name(path.name + ".1"))
        line = json.dumps(record, sort_keys=True, default=str)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
    except Exception:  # diagnostics must never break a spawn
        logger.debug("owner-failure record could not be written", exc_info=True)


class _OwnerStartupRace(RuntimeError):
    """The lifetime owner died before READY — the workload never dispatched.

    Subclasses :class:`RuntimeError`, so ``str()`` keeps the historical message
    and any existing ``except RuntimeError`` caller behaves exactly as before.
    """


class LocalProcessHandle:
    """Popen-like workload status backed by a private, live process-group owner.

    ``wait`` reaps the workload through its supervisor but intentionally retains
    ownership. The foreground waiter or background registry must call ``release``
    after draining a completed command, or ``terminate_owned`` on cancellation.
    """

    def __init__(self, args, **kwargs):
        self._lock = threading.RLock()
        self._buffer = b""
        self._returncode = None
        self._closed = False
        self._state = "owned"
        self._owner_failed = False
        self._cleanup_pending = False
        self._cleanup_incomplete = False
        self._open_with_retry(args, kwargs)

    def _open_with_retry(self, args, kwargs):
        """Spawn the lifetime owner, replaying ONCE if it dies before READY."""
        for attempt in range(1, _OWNER_STARTUP_ATTEMPTS + 1):
            started_at = time.monotonic()
            # #556 — resolve the owner's cwd once per attempt. A replayed spawn must not
            # inherit the directory that killed its predecessor: that is why the measured
            # 1.89 attempts per event added attempts without adding a single success.
            owner_cwd, cwd_note = _owner_spawn_cwd(kwargs.get("cwd"))
            self._owner_cwd = owner_cwd
            self._owner_cwd_note = cwd_note
            if cwd_note:
                logger.warning("Local process owner cwd: %s", cwd_note)
            attempt_kwargs = dict(kwargs)
            if owner_cwd is not None:
                # Never conceal the substitution, and never drop a requested cwd when
                # no fallback exists — the failure should stay honest.
                attempt_kwargs["cwd"] = owner_cwd
            try:
                self._open_once(args, attempt_kwargs)
                return
            except _OwnerStartupRace as exc:
                # #417 — capture durably BEFORE deciding to replay, and leave the exception
                # text exactly as it is: the classifier keys on that message, and appending a
                # stderr tail to it can reclassify a startup race as a permission error.
                self._record_owner_failure(
                    attempt=attempt, exc=exc, started_at=started_at
                )
                if attempt >= _OWNER_STARTUP_ATTEMPTS:
                    raise
                logger.warning(
                    "Local process owner did not start (%s); replaying the spawn once",
                    exc,
                )
                time.sleep(_OWNER_STARTUP_RETRY_DELAY)

    def _owner_stderr_tail(self, limit: int = _OWNER_STDERR_TAIL_LIMIT) -> str:
        """Best-effort tail of the dead supervisor's stderr; ``""`` when unavailable.

        Read only after the owner has exited: the pipe is then at EOF with its bytes already
        buffered, so ``os.read`` cannot block on a live writer. A live owner is left alone —
        draining its stderr would steal the workload's output.
        """
        owner = self._owner
        if owner is None or owner.stderr is None or owner.poll() is None:
            return ""
        try:
            fd = owner.stderr.fileno()
        except (OSError, ValueError):
            return ""
        chunks: list[bytes] = []
        total = 0
        while total < limit:
            try:
                chunk = os.read(fd, limit - total)
            except OSError:
                break
            if not chunk:
                break
            chunks.append(chunk)
            total += len(chunk)
        text = b"".join(chunks).decode("utf-8", "replace")
        return " ".join(text.split())[:limit]

    def _owner_failure_record(
        self, *, attempt: int, exc: BaseException, started_at: float
    ) -> dict:
        """One JSON-serialisable record describing a handshake that lost its supervisor."""
        owner = self._owner
        record: dict = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "event": "owner_startup_race",
            "attempt": attempt,
            "max_attempts": _OWNER_STARTUP_ATTEMPTS,
            "message": str(exc),
            "handshake_ms": round((time.monotonic() - started_at) * 1000, 1),
            "supervisor_pid": None,
            "supervisor_returncode": None,
            "supervisor_stderr_tail": "",
            "python": sys.executable,
            "cwd": None,
        }
        if owner is not None:
            record["supervisor_pid"] = owner.pid
            with contextlib.suppress(Exception):
                record["supervisor_returncode"] = owner.poll()
            with contextlib.suppress(Exception):
                record["supervisor_stderr_tail"] = self._owner_stderr_tail()
        # #556 — the owner's own error text, sent over the control socket before it
        # exits. The owner's stderr is the workload's stderr pipe, so a traceback there
        # is captured by nothing; this channel belongs to the handshake alone.
        record["supervisor_diagnostic"] = getattr(self, "_owner_diagnostic", None)
        try:
            record["cwd"] = os.getcwd()
            with contextlib.suppress(OSError):
                stat = os.stat(record["cwd"])
                record["cwd_dev_ino"] = f"{stat.st_dev}:{stat.st_ino}"
        except OSError as exc:
            # Its own field: a missing cwd IS the measured signature (#556), and an
            # empty value here must read as "unresolvable", never as "not recorded".
            record["cwd_error"] = f"{type(exc).__name__}: {exc.strerror or exc}"
        record["owner_cwd"] = getattr(self, "_owner_cwd", None)
        record["owner_cwd_note"] = getattr(self, "_owner_cwd_note", None)
        return record

    def _record_owner_failure(
        self, *, attempt: int, exc: BaseException, started_at: float
    ) -> None:
        """Persist the failure diagnostics. Diagnostics never break a spawn."""
        try:
            _append_owner_failure(
                self._owner_failure_record(
                    attempt=attempt, exc=exc, started_at=started_at
                )
            )
        except Exception:
            logger.debug("owner-failure record could not be built", exc_info=True)

    def _open_once(self, args, kwargs):
        """Spawn the owner and complete the READY/STARTED handshake."""
        self._buffer = b""  # a failed attempt leaves partial bytes behind
        self._owner_diagnostic = None  # #556 — one diagnostic line per attempt
        parent, child = socket.socketpair()
        self._control = parent
        self._owner = None
        try:
            self._owner = subprocess.Popen(
                [
                    sys.executable,
                    "-I",
                    _owner_script_path(),
                    str(child.fileno()),
                    *args,
                ],
                pass_fds=(child.fileno(),),
                close_fds=True,
                start_new_session=False,
                **kwargs,
            )
            child.close()
            self.pid = self._owner.pid
            self.stdin, self.stdout, self.stderr = (
                self._owner.stdin,
                self._owner.stdout,
                self._owner.stderr,
            )
            parent.settimeout(5)
            if self._startup_line(retryable=True) != b"READY":
                raise _OwnerStartupRace("Local process owner failed to initialize")
            if os.getpgid(self.pid) != self.pid or self.pid == os.getpgrp():
                raise RuntimeError("Local process owner lacks a private process group")
            parent.sendall(b"S")
            started = self._startup_line().split()
            if len(started) != 2 or started[0] != b"STARTED":
                raise RuntimeError("Local process owner failed to dispatch command")
            self.command_pid = int(started[1])
            parent.setblocking(False)
        except BaseException:
            parent.close()  # EOF asks an already-started owner to clean up
            if self._owner is not None:
                with contextlib.suppress(subprocess.TimeoutExpired):
                    self._owner.wait(timeout=3)
            raise
        finally:
            child.close()

    def _startup_line(self, *, retryable=False):
        """Read the next handshake line from the owner.

        ``retryable`` marks the pre-dispatch window: a control socket that
        closes there proves the spawn never reached the workload, so the caller
        may replay it (#347). Once ``S`` has been written the workload may
        already be running and a second attempt would execute it twice, so that
        path stays a plain :class:`RuntimeError` — and it says
        ``exited during dispatch`` rather than ``during startup`` so the
        text-based :mod:`tools.tool_failure_classifier` can tell the two
        windows apart.
        """
        while b"\n" not in self._buffer:
            chunk = self._control.recv(256)
            if not chunk:
                if retryable:
                    raise _OwnerStartupRace("Local process owner exited during startup")
                raise RuntimeError("Local process owner exited during dispatch")
            self._buffer += chunk
        line, self._buffer = self._buffer.split(b"\n", 1)
        if retryable and line.startswith(b"ERROR "):
            # #556 — the supervisor named its own startup failure before exiting. Keep
            # the exception text byte-identical (the failure classifier keys on it) and
            # carry the detail in the record instead.
            self._owner_diagnostic = line[6:].decode("utf-8", "replace")
            raise _OwnerStartupRace("Local process owner failed to initialize")
        return line

    @property
    def returncode(self):
        return self.poll()

    def poll(self):
        with self._lock:
            if not self._closed:
                while True:
                    try:
                        chunk = self._control.recv(256)
                    except (BlockingIOError, OSError):
                        break
                    if not chunk:
                        break
                    self._buffer += chunk
            while b"\n" in self._buffer:
                line, self._buffer = self._buffer.split(b"\n", 1)
                if line.startswith(b"EXIT "):
                    self._returncode = int(line[5:])
                elif line == b"INCOMPLETE":
                    self._cleanup_incomplete = True
                elif line == b"CLEANED":
                    self._cleanup_pending = False
            owner_code = self._owner.poll()
            if owner_code is not None:
                self._cleanup_pending = False
                if self._returncode is None:
                    self._returncode = owner_code or 127
                if self._state == "owned" and not self._owner_failed:
                    self._owner_failed = True
                    logger.warning(
                        "Local process cleanup incomplete: lifetime owner exited unexpectedly"
                    )
            # An adopted parent's exit is not completed cancellation while its
            # owned children remain. Keep the registry reader/list/kill handle.
            return None if self._cleanup_pending else self._returncode

    def wait(self, timeout=None):
        deadline = None if timeout is None else time.monotonic() + timeout
        while (code := self.poll()) is None:
            if deadline is not None and time.monotonic() >= deadline:
                raise subprocess.TimeoutExpired(self._owner.args, timeout)
            time.sleep(0.01)
        return code

    def _send(self, command):
        with self._lock:
            if self._closed:
                return False
            try:
                return self._control.send(command) == len(
                    command
                )  # bounded nonblocking frame
            except OSError:
                logger.warning(
                    "Local process cleanup incomplete: lifetime owner unavailable"
                )
                return False

    def terminate_owned(self, *, force=False, wait=True, term_grace=None):
        if term_grace is not None:
            term_grace = float(term_grace)
            if not math.isfinite(term_grace) or term_grace < 0:
                term_grace = 2.0
        with self._lock:
            # Cancellation and normal completion have one linearization point.
            # Once RELEASE wins, ownership has intentionally ended; a late
            # cancellation must not try to reacquire the former process group.
            if self._state == "released":
                return True
            self.poll()
            if self._owner_failed:
                logger.warning(
                    "Local process cleanup incomplete: lifetime owner unavailable"
                )
                return False
            self._state = "cancelled"
            if term_grace is not None and not force:
                self._cleanup_pending = True
                self._cleanup_incomplete = False
                command = f"G {term_grace}\n".encode()
            else:
                command = b"K\n" if force else b"T\n"
            if not self._send(command):
                return self._owner.poll() is not None and not self._owner_failed
        if wait:
            deadline = time.monotonic() + (
                2 * term_grace + 3 if term_grace is not None else 3
            )
            while self._owner.poll() is None:
                self.poll()
                if term_grace == 0 and self._cleanup_incomplete:
                    return False  # no escalation: keep the owner/channel/session alive
                if time.monotonic() >= deadline:
                    # Registry grace=0 must never turn a timeout into EOF KILL.
                    # An explicit force request or real controller death remains
                    # the separate hard-cleanup contract.
                    if term_grace is None:
                        self._close_control()
                    logger.warning(
                        "Local process cleanup incomplete: lifetime owner did not finish"
                    )
                    return False
                time.sleep(0.01)
            self.poll()
        return True

    def kill(self):
        self.terminate_owned(force=True, wait=False)

    def release(self):
        with self._lock:
            if self._closed or self.poll() is None:
                return  # premature finalization cannot detach an active command
            if self._state == "cancelled" and self._owner.poll() is None:
                return  # a reader must not truncate either registry grace phase
            if self._state == "owned":
                self._state = "released"
                self._send(b"R\n")
            # A cancellation that won the lock must finish cleanup; never send
            # RELEASE after it and accidentally detach its surviving children.
        try:
            self._owner.wait(timeout=1)
        except subprocess.TimeoutExpired:
            logger.warning(
                "Local process cleanup incomplete: lifetime owner did not release"
            )
        finally:
            self._close_control()

    def _close_control(self):
        with self._lock:
            if not self._closed:
                self._closed = True
                self._control.close()

    def __del__(self):
        # Do not block GC. An abandoned controller socket must not leave a live
        # supervisor/workload behind; process exit closes it by the same route.
        control = getattr(self, "_control", None)
        if control is not None:
            control.close()
