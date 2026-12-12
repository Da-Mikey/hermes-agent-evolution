"""#556 — the owner must never inherit a working directory that no longer exists.

Measured fault (5 consecutive nights, 123 events, every one inside the 22:2x window):
the lifetime owner was spawned from a session whose cwd had been pruned under it,
exited ``rc=2`` about 40 ms in — before READY, with an empty stderr — and the replayed
attempt inherited the same dead directory, so 1.89 attempts per event produced no
success. Every record carried ``cwd: null``, which is ``os.getcwd()`` raising in the
parent, not a missing field.

Contracts pinned here:

* an unusable requested cwd is replaced by a stable one before the spawn, and the
  substitution is reported;
* the supervisor script is resolved absolutely, so ``Popen(cwd=...)`` cannot make the
  interpreter open a path that does not exist there;
* the cwd is re-probed per attempt, so a replay never re-uses its predecessor's;
* a supervisor that dies before READY can still name its cause, on the control socket,
  without the exception text the failure classifier keys on changing; and
* the failure record distinguishes "cwd unresolvable" from "cwd not recorded".
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys

import pytest

from tools.environments import local_process


def _bare_handle():
    handle = local_process.LocalProcessHandle.__new__(local_process.LocalProcessHandle)
    handle._buffer = b""
    return handle


class TestOwnerCwdResolution:
    def test_a_usable_cwd_is_passed_through_unchanged(self, tmp_path):
        cwd, note = local_process._owner_spawn_cwd(str(tmp_path))
        assert cwd == str(tmp_path)
        assert note is None

    def test_a_deleted_cwd_is_replaced_by_the_stable_fallback(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.setattr(
            local_process, "_hermes_home_dir", lambda: tmp_path / "home"
        )
        gone = tmp_path / "pruned-snapshot"
        gone.mkdir()
        gone.rmdir()

        cwd, note = local_process._owner_spawn_cwd(str(gone))

        assert cwd == str(tmp_path / "home")
        assert os.path.isdir(cwd)
        assert note and "unusable" in note  # reported, never concealed

    def test_no_cwd_at_all_still_resolves_to_something_that_exists(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.setattr(
            local_process, "_hermes_home_dir", lambda: tmp_path / "home"
        )
        cwd, note = local_process._owner_spawn_cwd(None)
        assert cwd and os.path.isdir(cwd)
        assert note is not None

    def test_the_supervisor_script_is_resolved_absolutely(self):
        script = local_process._owner_script_path()
        assert os.path.isabs(script)
        assert script.endswith("local_process_owner.py")


class TestSpawnFromADeletedCwd:
    """The regression #417 asked for and did not get."""

    def test_the_owner_starts_after_its_cwd_was_deleted(self, tmp_path, monkeypatch):
        monkeypatch.setattr(
            local_process, "_hermes_home_dir", lambda: tmp_path / "home"
        )
        dead = tmp_path / "session"
        dead.mkdir()
        dead.rmdir()

        handle = local_process.LocalProcessHandle(
            ["sh", "-c", "echo alive"],
            cwd=str(dead),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        try:
            assert handle.wait(timeout=30) == 0
            assert handle.stdout.read().strip() == "alive"
        finally:
            handle.release()

    def test_the_cwd_is_reprobed_for_a_replayed_attempt(self, tmp_path, monkeypatch):
        probes = []

        def probe(requested):
            probes.append(requested)
            return str(tmp_path), ("fallback used" if len(probes) == 1 else None)

        monkeypatch.setattr(local_process, "_owner_spawn_cwd", probe)
        monkeypatch.setattr(local_process, "_OWNER_STARTUP_RETRY_DELAY", 0)

        handle = _bare_handle()
        attempts = []

        def fails_once(args, kwargs):
            attempts.append(kwargs["cwd"])
            if len(attempts) == 1:
                raise local_process._OwnerStartupRace(
                    "Local process owner exited during startup"
                )

        handle._open_once = fails_once
        handle._open_with_retry(["true"], {"cwd": str(tmp_path / "dead")})

        assert len(attempts) == 2 and len(probes) == 2  # probed per attempt


class TestStartupDiagnostic:
    def test_an_error_line_names_the_cause_and_keeps_the_classifier_text(self):
        handle = _bare_handle()
        parent, child = socket.socketpair()
        handle._control = parent
        try:
            child.sendall(b"ERROR RuntimeError: private process group unavailable\n")
            child.close()

            with pytest.raises(local_process._OwnerStartupRace) as excinfo:
                handle._startup_line(retryable=True)

            # The classifier keys on this text — it must not gain a suffix.
            assert str(excinfo.value) == "Local process owner failed to initialize"
            assert (
                handle._owner_diagnostic
                == "RuntimeError: private process group unavailable"
            )
        finally:
            parent.close()

    def test_the_owner_reports_a_real_startup_failure_on_the_socket(self):
        """End to end: the supervisor's own traceback reaches the parent."""
        parent, child = socket.socketpair()
        try:
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-I",
                    local_process._owner_script_path(),
                    str(child.fileno()),
                    "true",
                ],
                pass_fds=(child.fileno(),),
                close_fds=True,
                # Already a session leader: a group cannot be claimed here, so main()
                # fails before READY and must say so on the socket.
                start_new_session=True,
            )
            child.close()
            parent.settimeout(30)
            line = parent.makefile("rb").readline()
            proc.wait(timeout=30)
        finally:
            parent.close()

        assert line.startswith(b"ERROR "), line
        assert proc.returncode != 0


class TestFailureRecord:
    def test_unresolvable_cwd_is_recorded_as_such(self, tmp_path, monkeypatch):
        handle = _bare_handle()
        handle._owner = None
        handle._owner_cwd = str(tmp_path)
        handle._owner_cwd_note = "requested cwd '/nope' unusable"
        handle._owner_diagnostic = "RuntimeError: boom"

        def unusable():
            raise FileNotFoundError(2, "No such file or directory")

        monkeypatch.setattr(local_process.os, "getcwd", unusable)
        record = handle._owner_failure_record(
            attempt=1,
            exc=local_process._OwnerStartupRace(
                "Local process owner exited during startup"
            ),
            started_at=0.0,
        )

        assert "No such file or directory" in record["cwd_error"]
        assert record["cwd"] is None
        assert record["owner_cwd"] == str(tmp_path)
        assert record["owner_cwd_note"]
        assert record["supervisor_diagnostic"] == "RuntimeError: boom"

    def test_a_live_cwd_records_its_identity(self):
        handle = _bare_handle()
        handle._owner = None
        record = handle._owner_failure_record(
            attempt=1,
            exc=local_process._OwnerStartupRace(
                "Local process owner exited during startup"
            ),
            started_at=0.0,
        )
        assert record["cwd"]
        assert ":" in record["cwd_dev_ino"]
