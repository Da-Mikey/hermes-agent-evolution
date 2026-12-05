"""Tests for the null-agent floor-test gate (#1809)."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = REPO_ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from evolution_merge_gate import (  # noqa: E402
    FLOOR_SCORES_UNREADABLE,
    check_floor_gate,
    check_merge_policy_with_quality,
    main,
)
import evolution_merge_gate as merge_gate  # noqa: E402

_FILES = [{"path": "README.md", "additions": 3, "deletions": 2}]


def test_blocks_when_metric_at_floor() -> None:
    """Metric == floor means the null agent achieved it → block."""
    v = check_floor_gate(
        floor_scores={"mean_total": 0.0, "mean_tool_score": 0.0},
        pr_metrics={"mean_total": 0.0, "mean_tool_score": 0.5},
    )
    assert any("FLOOR_GATE_BLOCK" in s and "mean_total" in s for s in v)


def test_passes_when_metrics_above_floor() -> None:
    """All metrics strictly above floor → no violations."""
    floor = {"mean_total": 0.15, "mean_tool_score": 0.1, "mean_result_score": 0.05}
    pr = {"mean_total": 0.30, "mean_tool_score": 0.25, "mean_result_score": 0.20}
    assert check_floor_gate(floor_scores=floor, pr_metrics=pr) == []


def test_skipped_when_no_floor_scores() -> None:
    """No floor-scores sidecar → gate skipped (opt-in)."""
    assert check_floor_gate(floor_scores=None, pr_metrics={"mean_total": 0.0}) == []


def test_fails_closed_when_pr_metrics_missing() -> None:
    """Floor scores exist but PR metrics not provided → fail closed."""
    v = check_floor_gate(floor_scores={"mean_total": 0.0}, pr_metrics=None)
    assert len(v) == 1
    assert "FLOOR_GATE_NO_PR_METRICS" in v[0]


def test_wired_into_quality_check_blocks() -> None:
    """Floor gate violation surfaces through check_merge_policy_with_quality."""
    v = check_merge_policy_with_quality(
        _FILES,
        floor_scores={"mean_total": 0.0},
        pr_metrics={"mean_total": 0.0},
    )
    assert any("FLOOR_GATE_BLOCK" in s for s in v)


def test_wired_skipped_without_floor_scores() -> None:
    """No floor_scores → gate skipped, no FLOOR_GATE violations."""
    v = check_merge_policy_with_quality(_FILES, floor_scores=None, pr_metrics=None)
    assert not any("FLOOR_GATE" in s for s in v)


# ---------------------------------------------------------------------------
# #520 — an unreadable sidecar must fail CLOSED, not disarm the gate
# ---------------------------------------------------------------------------


def test_unreadable_sidecar_fails_closed() -> None:
    """Sidecar exists but will not parse → block, never silently skip (#520)."""
    v = check_floor_gate(
        floor_scores=FLOOR_SCORES_UNREADABLE,
        pr_metrics={"accuracy": 0.50},
    )
    assert len(v) == 1
    assert "FLOOR_GATE_NO_DATA" in v[0]

    # And it stays closed even when PR metrics are missing: two reasons to
    # refuse, never a pass.
    assert check_floor_gate(floor_scores=FLOOR_SCORES_UNREADABLE, pr_metrics=None)


def test_unreadable_sidecar_wired_into_quality_check() -> None:
    """The unreadable marker reaches the policy check through the real wiring."""
    v = check_merge_policy_with_quality(
        _FILES,
        floor_scores=FLOOR_SCORES_UNREADABLE,
        pr_metrics={"accuracy": 0.50},
    )
    assert any("FLOOR_GATE_NO_DATA" in s for s in v)


def test_non_numeric_floor_blocks() -> None:
    """A typo'd floor value must not quietly drop the metric from the check."""
    v = check_floor_gate(
        floor_scores={"accuracy": "high"},
        pr_metrics={"accuracy": 0.99},
    )
    assert len(v) == 1
    assert "FLOOR_GATE_BAD_FLOOR" in v[0]
    assert "accuracy" in v[0]


def _stub_snapshot(monkeypatch) -> None:
    """Make main() skip every gh call and report one unchanged PR."""
    monkeypatch.setattr(
        merge_gate,
        "_pr_snapshot",
        lambda pr, repo, runner: (
            [{"path": "docs/README.md", "additions": 1, "deletions": 0}],
            "deadbeefdeadbeef",
            "some-branch",
        ),
    )


def _run_main(capsys, floor_path: Path) -> tuple[int, str]:
    rc = main([
        "evolution_merge_gate.py",
        "--pr",
        "1",
        "--repo",
        "o/r",
        "--floor-scores",
        str(floor_path),
    ])
    return rc, capsys.readouterr().out


def test_main_loads_corrupt_sidecar_as_fail_closed(tmp_path: Path, monkeypatch, capsys):
    """The main() load path must distinguish 'missing' from 'unreadable' (#520)."""
    _stub_snapshot(monkeypatch)
    corrupt = tmp_path / "floor_scores.json"
    corrupt.write_text('{"accuracy": 0.91,,}', encoding="utf-8")

    rc, out = _run_main(capsys, corrupt)

    assert rc == 1, out
    assert "FLOOR_GATE_NO_DATA" in out


def test_main_missing_sidecar_stays_opt_in(tmp_path: Path, monkeypatch, capsys):
    """A genuinely missing sidecar is still the opt-out — no FLOOR_GATE block."""
    _stub_snapshot(monkeypatch)
    absent = tmp_path / "floor_scores.json"

    _rc, out = _run_main(capsys, absent)

    assert "FLOOR_GATE" not in out


def test_main_valid_sidecar_still_blocks_below_floor(
    tmp_path: Path, monkeypatch, capsys
):
    """Control: a parseable sidecar blocks a below-floor PR through main()."""
    _stub_snapshot(monkeypatch)
    valid = tmp_path / "floor_scores.json"
    valid.write_text('{"accuracy": 0.91}', encoding="utf-8")
    metrics = tmp_path / "pr_metrics.json"
    metrics.write_text('{"accuracy": 0.50}', encoding="utf-8")

    rc = main([
        "evolution_merge_gate.py",
        "--pr",
        "1",
        "--repo",
        "o/r",
        "--floor-scores",
        str(valid),
        "--pr-metrics",
        str(metrics),
    ])
    out = capsys.readouterr().out

    assert rc == 1, out
    assert "FLOOR_GATE_BLOCK" in out
