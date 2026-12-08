"""A login shell must not let its logout file decide the command status.
 
Ubuntu ships, in ~/.bash_logout:
 
    [ "$SHLVL" = 1 ] && /usr/bin/clear_console -q
 
bash reads that file when a LOGIN shell exits, and its last command sets the
status the caller sees. With no controlling terminal clear_console exits 1, so
every command run through bash -l reported exit 1 with empty output - after it
had already done its work. That is how the #171a53383f write fallback appeared
to fail: the atomic write landed every time and the logout file lied about it.
 
The environment falls back to bash -l whenever the env snapshot is not ready,
so the two checks here are the contract: a failing logout file cannot invent a
failure, and it cannot swallow a real one.
"""

from __future__ import annotations

from unittest.mock import patch

from tools.environments import local


def _env_with_failing_logout(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    (home / ".bash_logout").write_text("exit 1\n", encoding="utf-8")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("SHLVL", raising=False)
    with patch.object(local.LocalEnvironment, "init_session", autospec=True,
                      return_value=None):
        return local.LocalEnvironment(cwd=str(tmp_path), timeout=30)


def test_a_failing_logout_file_cannot_invent_a_failure(tmp_path, monkeypatch):
    env = _env_with_failing_logout(tmp_path, monkeypatch)
    assert env.execute("true")["returncode"] == 0


def test_a_failing_logout_file_cannot_swallow_a_real_failure(tmp_path, monkeypatch):
    env = _env_with_failing_logout(tmp_path, monkeypatch)
    result = env.execute("echo boom >&2; exit 7")
    assert result["returncode"] == 7
    assert "boom" in result["output"]
