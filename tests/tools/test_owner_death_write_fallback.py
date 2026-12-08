"""#171a53383f - the artifact still lands when the owner dies in the dispatch window.

On 2026-10-19 two cron runs lost finished work: the lifetime owner died inside the
READY->STARTED handshake, local_process raised RuntimeError("Local process owner
exited during startup" or "...during dispatch"), and every spawn-based tool refused -
terminal, delegate_task and finally write_file. One run's finished audit was never
written; the other's fully pushed branch sat unfiled because the report file could
not be created.

The window after the S dispatch byte is deliberately non-retryable inside
local_process: the workload may already be running, so replaying it could execute a
mutating command twice (#347). An ATOMIC FILE WRITE is the one command that rule need
not protect - its script stages a .hermes-tmp.XXXXXX file and mv -f's it into place,
so a replay lands the same bytes and leaves nothing else behind. The replay therefore
lives at the file layer: the only layer that knows the command is idempotent.

Contracts pinned here:

* a write whose owner dies in the dispatch window is replayed exactly once with a
  fresh owner, the file lands, and one WARNING names the fallback;
* the replay is bounded - a persistently dead owner still fails, after two spawns,
  and writes nothing;
* nothing else is replayed: a plain command hitting the same window runs ZERO extra
  times, because it may already have had its effect.
"""

from __future__ import annotations

import importlib.util
import logging
from pathlib import Path
from unittest.mock import patch

import pytest

from tools.environments import local, local_process
from tools.file_operations import ShellFileOperations

DISPATCH_DEATH = "Local process owner exited during dispatch"

# An owner that completes READY, takes the dispatch byte, then dies without starting
# the workload - exactly the window #347 leaves non-retryable. Built from the real
# prologue in tools/environments/local_process_owner.py: the handle refuses an owner
# that is not a private process-group leader.
FAKE_OWNER = """import os
import socket
import sys

control = socket.socket(fileno=int(sys.argv[1]))
os.setsid()
control.sendall(b"READY\\n")
control.recv(256)          # the S dispatch byte: the workload WOULD have run
sys.exit(70)               # dead inside the dispatch window
"""


class DyingOwner:
    """A real spawn whose owner dies in the dispatch window, over real sockets.

    The probe is a copy of local_process.py placed next to the fake owner script, so
    Path(__file__).with_name("local_process_owner.py") resolves to it. Nothing about
    the handshake is mocked: real subprocess, real socketpair, real READY/STARTED
    bytes.
    """

    def __init__(self, tmp_path: Path, *, always: bool = False):
        self.always = always
        self.deaths = 0
        self.attempts: list[list[str]] = []
        probe_dir = tmp_path / "owner-probe"
        probe_dir.mkdir(exist_ok=True)
        original = Path(local_process.__file__)
        copied = probe_dir / original.name
        copied.write_text(original.read_text(encoding="utf-8"), encoding="utf-8")
        (probe_dir / "local_process_owner.py").write_text(FAKE_OWNER, encoding="utf-8")
        spec = importlib.util.spec_from_file_location(
            "owner_death_probe_" + str(abs(hash(str(tmp_path)))), copied)
        self.probe = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.probe)

    def __call__(self, args, **kwargs):
        self.attempts.append(list(args))
        if self.always or len(self.attempts) == 1:
            try:
                return self.probe.spawn_owned_process(args, **kwargs)
            except RuntimeError:
                self.deaths += 1
                raise
        return local_process.spawn_owned_process(args, **kwargs)


@pytest.fixture
def env(tmp_path):
    with patch.object(local.LocalEnvironment, "init_session", autospec=True,
                      return_value=None):
        return local.LocalEnvironment(cwd=str(tmp_path), timeout=30)


def _ops(env, tmp_path):
    return ShellFileOperations(env, cwd=str(tmp_path))


def test_write_file_lands_when_the_owner_dies_after_dispatch(tmp_path, env, caplog):
    """The 19 Oct loss: the write must survive a dead owner, not refuse."""
    owner = DyingOwner(tmp_path)
    target = tmp_path / "audit-2026-10-19.md"
    ops = _ops(env, tmp_path)

    with patch("tools.environments.local.spawn_owned_process", side_effect=owner), \
            caplog.at_level(logging.WARNING):
        result = ops.write_file(str(target), "finished audit\n")

    assert not result.error, result.error
    # The artifact is at the requested path - no fallback outside the workspace.
    assert target.read_text(encoding="utf-8") == "finished audit\n"
    # Exactly one replay: the owner died once, and a fresh one served the replay.
    assert owner.deaths == 1
    assert len(owner.attempts) >= 2
    warnings = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
    assert any("replay" in m.lower() for m in warnings), warnings


def test_the_replay_is_bounded_and_writes_nothing(tmp_path, env, caplog):
    """A persistently dead owner still fails - after two spawns, with no file."""
    owner = DyingOwner(tmp_path, always=True)
    target = tmp_path / "never-written.md"
    ops = _ops(env, tmp_path)

    with patch("tools.environments.local.spawn_owned_process", side_effect=owner), \
            caplog.at_level(logging.WARNING), \
            pytest.raises(RuntimeError, match="during dispatch"):
        ops.write_file(str(target), "content that must not matter\n")

    assert len(owner.attempts) == 2
    assert not target.exists()


def test_a_non_idempotent_command_is_never_replayed(tmp_path, env):
    """The rule the fix must not break: terminal may already have had its effect."""
    owner = DyingOwner(tmp_path, always=True)

    with patch("tools.environments.local.spawn_owned_process", side_effect=owner), \
            pytest.raises(RuntimeError, match="during dispatch"):
        env.execute("touch should-not-exist")

    assert len(owner.attempts) == 1
    assert not (tmp_path / "should-not-exist").exists()
