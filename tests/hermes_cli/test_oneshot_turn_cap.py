"""#549 — ``hermes -z`` must carry the operator's ``agent.max_turns`` cap.

The one-shot path has neither a wall clock nor a human watching, and until #549 it was the only
production ``AIAgent`` construction that never resolved ``agent.max_turns`` — it silently ran on
the constructor default (``sys.maxsize``). These tests pin both halves:

* behaviour — ``_run_agent`` passes the resolved cap through, and ``max_turns: none`` stays an
  explicit opt-out;
* structure — a static sweep of the production packages fails when a *new* construction site
  omits ``max_iterations``, so the regression cannot come back through another door.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import pytest

_CFG = {
    "model": {"default": "gpt-5.4", "provider": "openai-codex"},
    "agent": {"max_turns": 90},
}

_REPO_ROOT = Path(__file__).resolve().parents[2]

# Runtime packages that build an AIAgent on a live path. Deliberately excludes ``evals/``
# (throwaway probes) and every test tree: including them would turn this guard into a
# 50-entry allowlist nobody reads, which is worse than no guard at all.
_PRODUCTION_ROOTS = (
    "acp_adapter",
    "agent",
    "cron",
    "gateway",
    "hermes_cli",
    "plugins",
    "tools",
    "tui_gateway",
)
_PRODUCTION_FILES = ("cli.py", "run_agent.py")

# ``hermes_cli/prompt_size.py`` builds an agent only to measure a prompt offline; it never runs a
# turn, so an iteration cap would be meaningless there. Every other exemption must carry a reason.
_ALLOWLIST: dict[str, str] = {
    "hermes_cli/prompt_size.py": "offline prompt-size probe — constructs an agent, never runs a turn",
}


def _bare_aiagent_calls(root: Path) -> list[str]:
    """Return ``relpath:lineno`` for production ``AIAgent(...)`` calls with no turn cap.

    A call is exempt when it passes ``max_iterations=`` explicitly or spreads ``**kwargs`` (the
    builder dict carries the cap; the explicit-omission class is what this guard targets).
    """
    found: list[str] = []
    for rel_root in _PRODUCTION_ROOTS:
        base = root / rel_root
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*.py")):
            rel = path.relative_to(root).as_posix()
            if rel in _ALLOWLIST or "__pycache__" in rel:
                continue
            found.extend(_scan_one(path, rel))
    for rel in _PRODUCTION_FILES:
        path = root / rel
        if path.is_file() and rel not in _ALLOWLIST:
            found.extend(_scan_one(path, rel))
    return found


def _scan_one(path: Path, rel: str) -> list[str]:
    try:
        tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
    except SyntaxError:  # pragma: no cover - a broken file fails its own lint/test
        return []
    hits: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", None)
        if name != "AIAgent":
            continue
        kwargs = {kw.arg for kw in node.keywords}
        if "max_iterations" in kwargs or None in kwargs:  # None => **spread
            continue
        hits.append(f"{rel}:{node.lineno}")
    return hits


class _FakeAgent:
    """Minimal stand-in capturing the kwargs ``_run_agent`` constructs with."""

    calls: list[dict] = []

    def __init__(self, **_kwargs):
        type(self).calls.append(dict(_kwargs))

    def __setattr__(self, _name, _value):
        pass

    def run_conversation(self, _prompt, conversation_history=None):
        return {"final_response": "pong", "session_id": "s"}

    def close(self):
        pass


def _run_with_cfg(monkeypatch, cfg: dict) -> dict:
    import hermes_cli.oneshot as oneshot_mod
    from hermes_cli.auth import AuthError

    _FakeAgent.calls = []

    def fake_resolve(**kw):
        # The stub provider answers, so no fallback ladder walk is needed here.
        if kw.get("requested") == "fallback-provider":
            raise AuthError("nope")
        return {
            "api_key": "k",
            "base_url": None,
            "provider": kw.get("requested") or "openai-codex",
            "api_mode": "chat",
        }

    monkeypatch.setattr(oneshot_mod, "_create_session_db_for_oneshot", lambda: None)
    monkeypatch.setattr("hermes_cli.config.load_config", lambda: cfg)
    monkeypatch.setattr("hermes_cli.runtime_provider.resolve_runtime_provider", fake_resolve)
    monkeypatch.setattr("hermes_cli.tools_config._get_platform_tools", lambda _cfg, _p: [])
    monkeypatch.setattr(
        "hermes_cli.mcp_startup.ensure_mcp_discovery_before_agent_build", lambda **_kw: None
    )
    monkeypatch.setattr("run_agent.AIAgent", _FakeAgent)

    text, _ = oneshot_mod._run_agent("Health check: reply pong.")
    assert text == "pong"
    assert _FakeAgent.calls, "AIAgent was never constructed"
    return _FakeAgent.calls[-1]


def test_oneshot_applies_configured_max_turns(monkeypatch):
    """``agent.max_turns: 90`` reaches the constructor as ``max_iterations=90`` (#549)."""
    monkeypatch.delenv("HERMES_MAX_ITERATIONS", raising=False)
    kwargs = _run_with_cfg(monkeypatch, dict(_CFG))
    assert kwargs["max_iterations"] == 90


def test_oneshot_explicit_optout_stays_unlimited(monkeypatch):
    """``max_turns: none`` is the loud opt-out and still resolves to ``sys.maxsize``."""
    monkeypatch.delenv("HERMES_MAX_ITERATIONS", raising=False)
    cfg = {**_CFG, "agent": {"max_turns": "none"}}
    kwargs = _run_with_cfg(monkeypatch, cfg)
    assert kwargs["max_iterations"] == sys.maxsize


def test_oneshot_root_level_max_turns_is_honoured(monkeypatch):
    """The legacy root-level ``max_turns`` key resolves too, matching cli.py's precedence."""
    monkeypatch.delenv("HERMES_MAX_ITERATIONS", raising=False)
    cfg = {k: v for k, v in _CFG.items() if k != "agent"}
    cfg["max_turns"] = 7
    kwargs = _run_with_cfg(monkeypatch, cfg)
    assert kwargs["max_iterations"] == 7


def test_static_guard_reports_a_bare_call(tmp_path):
    """The guard must FAIL on a known-bad input — otherwise its green means nothing."""
    pkg = tmp_path / "gateway"
    pkg.mkdir()
    (pkg / "bad.py").write_text(
        "from run_agent import AIAgent\n\n\ndef build():\n    return AIAgent(model='m')\n",
        encoding="utf-8",
    )
    assert _bare_aiagent_calls(tmp_path) == ["gateway/bad.py:5"]


def test_static_guard_accepts_capped_and_spread_calls(tmp_path):
    pkg = tmp_path / "gateway"
    pkg.mkdir()
    (pkg / "good.py").write_text(
        "from run_agent import AIAgent\n\n\n"
        "def build(**kw):\n"
        "    a = AIAgent(model='m', max_iterations=5)\n"
        "    b = AIAgent(**kw)\n"
        "    return a, b\n",
        encoding="utf-8",
    )
    assert _bare_aiagent_calls(tmp_path) == []


def test_every_production_aiagent_call_carries_a_turn_cap():
    """No production ``AIAgent(...)`` may omit ``max_iterations`` outside the allowlist."""
    violations = _bare_aiagent_calls(_REPO_ROOT)
    assert not violations, (
        "AIAgent constructed without max_iterations in production code: "
        + ", ".join(violations)
        + " — resolve the operator's agent.max_turns (see hermes_cli/oneshot.py) or add the site "
        "to _ALLOWLIST with a stated reason."
    )


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(pytest.main([__file__, "-q"]))
