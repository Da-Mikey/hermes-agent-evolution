"""A lone surrogate in a tool result must not wedge the file-transport RPC poll loop.

Backport of upstream efc26e7a5e5, adapted: our poll loop pipes base64 through `echo` instead of
upstream's `_remote_write`. Before the fix `tool_result.encode("utf-8")` raised, the request file
stayed in place and the tool call was replayed on every poll cycle.
"""

import base64
import json
import re
import threading

import tools.code_execution_rpc as rpc

TOKEN = "test-rpc-token"


class _FakeEnv:
    def __init__(self):
        self.commands = []
        self.stop = None
        self.loop_thread = None

    def execute(self, cmd, cwd="/", timeout=None, **kwargs):
        self.commands.append(cmd)
        if cmd.startswith("ls -1"):
            return {"output": "/rpc/req_000001\n"}
        if cmd.startswith("cat "):
            return {"output": json.dumps(
                {"token": TOKEN, "tool": "terminal", "args": {}, "seq": 1})}
        if "base64 -d" in cmd:
            # The loop is finished with the response; let the poll loop exit.
            self.stop.set()
        return {"output": ""}


def test_poll_loop_escapes_a_lone_surrogate(monkeypatch):
    monkeypatch.setattr(rpc, "_default_dispatch", lambda task_id: (
        lambda tool_name, tool_args: "before \ud800 after"))

    env = _FakeEnv()
    stop = threading.Event()
    env.stop = stop
    thread = threading.Thread(
        target=rpc._rpc_poll_loop,
        args=(env, "/rpc", "task-1", [], [0], 10, frozenset({"terminal"}), stop, TOKEN),
        daemon=True,
    )
    thread.start()
    thread.join(timeout=10)
    assert not thread.is_alive(), "poll loop did not finish"

    writes = [c for c in env.commands if "base64 -d" in c]
    assert len(writes) == 1, env.commands
    payload = re.search(r"echo '([A-Za-z0-9+/=]+)'", writes[0]).group(1)
    decoded = base64.b64decode(payload).decode("utf-8")
    assert "before" in decoded and "after" in decoded
    assert "\\ud800" in decoded
    # and the request is removed, not replayed
    assert any(c.startswith("rm -f ") for c in env.commands)
