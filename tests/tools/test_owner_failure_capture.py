"""#417 part 1 — an owner-exit cause must survive the session that hit it.

The defect behind #417 is not the message, it is that nothing outlives the failure: the
supervisor's stderr sits on a pipe nobody drains, the exception carries only the short
message the failure classifier keys on, and the gateway log rotates. Eleven sessions in
seven days therefore each start from zero.

Contracts pinned here:

* every failed handshake appends one JSON record — attempt index, exit status, stderr
  tail, interpreter, cwd — so the file is the supervisor restart timeline;
* the message handed to the classifier stays **byte-identical** (enriching it is what got
  the previous PR bounced: a stderr tail can reclassify a race as a permission error);
* capture is fail-safe — an unwritable log never changes control flow; and
* a supervisor that died is named by pid and exit status, so the next occurrence is
  diagnosable without a live session.
"""

from __future__ import annotations

import json
import subprocess
import sys

import pytest

from tools.environments import local_process

RACE_MESSAGE = "Local process owner exited during startup"


@pytest.fixture(autouse=True)
def _fast_retry(monkeypatch, tmp_path):
    """No real retry sleep, and the log lands in the test's own temp tree."""
    monkeypatch.setattr(local_process, "_OWNER_STARTUP_RETRY_DELAY", 0)
    log_path = tmp_path / "state" / local_process._OWNER_FAILURE_LOG_NAME
    monkeypatch.setattr(local_process, "owner_failure_log_path", lambda: log_path)
    return log_path


def _handle():
    """A handle with no supervisor, built without spawning one."""
    handle = local_process.LocalProcessHandle.__new__(local_process.LocalProcessHandle)
    handle._owner = None
    return handle


def _records(path):
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def test_each_failed_attempt_is_recorded_with_its_index(_fast_retry):
    handle = _handle()
    attempts = []

    def always_fails(args, kwargs):
        attempts.append(1)
        raise local_process._OwnerStartupRace(RACE_MESSAGE)

    handle._open_once = always_fails
    with pytest.raises(local_process._OwnerStartupRace) as excinfo:
        handle._open_with_retry(["sleep", "0"], {})

    assert len(attempts) == 2  # the bounded replay still happens
    # Byte-identical: the classifier keys on this text.
    assert str(excinfo.value) == RACE_MESSAGE
    records = _records(_fast_retry)
    assert [r["attempt"] for r in records] == [1, 2]
    assert [r["max_attempts"] for r in records] == [2, 2]
    assert all(r["event"] == "owner_startup_race" for r in records)
    assert all(r["message"] == RACE_MESSAGE for r in records)


def test_a_dead_supervisor_is_named_by_pid_exit_status_and_stderr(_fast_retry):
    """The case that matters: the supervisor exited, and it said why on stderr."""
    proc = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import sys; sys.stderr.write('boom: cannot import scripts\\n'); sys.exit(3)",
        ],
        stderr=subprocess.PIPE,
    )
    proc.wait(timeout=30)
    handle = _handle()
    handle._owner = proc

    record = handle._owner_failure_record(
        attempt=2, exc=local_process._OwnerStartupRace(RACE_MESSAGE), started_at=0.0
    )
    assert record["supervisor_pid"] == proc.pid
    assert record["supervisor_returncode"] == 3
    assert "cannot import scripts" in record["supervisor_stderr_tail"]
    assert record["python"] == sys.executable
    assert record["cwd"]
    assert record["handshake_ms"] >= 0


def test_live_supervisor_stderr_is_left_alone(_fast_retry):
    """Draining a live owner's stderr would steal the workload's output."""
    proc = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"], stderr=subprocess.PIPE
    )
    try:
        handle = _handle()
        handle._owner = proc
        assert handle._owner_stderr_tail() == ""
    finally:
        proc.kill()
        proc.wait(timeout=30)


def test_capture_failure_does_not_change_control_flow(monkeypatch, tmp_path):
    """An unwritable log must leave the spawn behaviour exactly as it was."""
    monkeypatch.setattr(local_process, "_OWNER_STARTUP_RETRY_DELAY", 0)
    blocker = tmp_path / "state"
    blocker.write_text("not a directory")  # mkdir(parents=True) now fails
    monkeypatch.setattr(
        local_process, "owner_failure_log_path", lambda: blocker / "x.jsonl"
    )
    handle = _handle()
    handle._open_once = lambda args, kwargs: (_ for _ in ()).throw(
        local_process._OwnerStartupRace(RACE_MESSAGE)
    )

    with pytest.raises(local_process._OwnerStartupRace) as excinfo:
        handle._open_with_retry(["sleep", "0"], {})
    assert str(excinfo.value) == RACE_MESSAGE


def test_log_path_lives_under_hermes_home(monkeypatch, tmp_path):
    """The record has to be durable — i.e. on disk, under $HERMES_HOME/state."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    path = local_process.owner_failure_log_path()
    assert path.parent.name == "state"
    assert str(tmp_path) in str(path)


def test_oversized_log_rotates(_fast_retry, monkeypatch):
    """A looping failure must not grow the file without bound."""
    monkeypatch.setattr(local_process, "_OWNER_FAILURE_LOG_MAX_BYTES", 10)
    local_process._append_owner_failure({"event": "first"})
    local_process._append_owner_failure({"event": "second"})
    rotated = _fast_retry.with_name(_fast_retry.name + ".1")
    assert rotated.exists()
    assert '"event": "first"' in rotated.read_text(encoding="utf-8")
    assert [r["event"] for r in _records(_fast_retry)] == ["second"]
