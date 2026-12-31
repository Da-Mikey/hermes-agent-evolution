"""Ticker liveness stamps are written without forcing a disk sync; job state keeps its sync.

Backport of upstream ``e5f282aeb2`` ("perf(cron): stop forcing the disk for every idle ticker
stamp"). The stamps are rewritten every tick for every served profile, jobs or not, so an fsync
on each one is a forced disk sync per profile per minute for nothing: a power loss that drops a
stamp also ended the ticker it vouched for, and the next tick rewrites it.
"""

import cron.jobs as jobs


def test_ticker_stamps_are_written_without_fsync_and_the_error_note_keeps_it(tmp_path, monkeypatch):
    calls = []

    def fake_atomic_write_text(path, content, **kwargs):
        calls.append((str(path), kwargs.get("fsync", True)))

    monkeypatch.setattr(jobs, "atomic_write_text", fake_atomic_write_text)
    monkeypatch.setattr(jobs, "ensure_dirs", lambda: None)

    jobs.record_ticker_heartbeat(success=True)
    assert [fsync for _, fsync in calls] == [False, False], calls
    assert {name.rsplit("/", 1)[-1] for name, _ in calls} == {"ticker_heartbeat", "ticker_last_success"}

    calls.clear()
    jobs.record_ticker_error("tick failed")
    assert [fsync for _, fsync in calls] == [True], calls
    assert calls[0][0].endswith("ticker_last_error")
