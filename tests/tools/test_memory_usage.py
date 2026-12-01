"""Usage evidence: survivals, reaffirmation, and the eviction ledger.

``tools/memory_usage`` supplies the two dimensions the §-format cannot carry —
an entry's real first-seen time and how many store rewrites it has survived —
plus a ledger of what the policy actually evicted.

The integration test at the bottom is the load-bearing one: it proves that
survival history, not age, decides who goes. The same sequence run with the
flag OFF evicts the OLDEST entry; run with the flag ON it must evict the entry
with no history, even though that entry is newer. Known-bad input, both ways.
"""

import json

import pytest

from tools.memory_tool import MemoryStore
from tools.memory_usage import (
    REAFFIRM_BONUS,
    digest,
    load_usage,
    note_reaffirmation,
    note_write,
    record_evictions,
    save_usage,
    usage_path,
    eviction_log_path,
)

A = "alpha fact " + "a" * 45
B = "bravo fact " + "b" * 45
C = "charlie fact " + "c" * 45
E = "echo fact " + "e" * 45
F = "foxtrot fact " + "f" * 45


@pytest.fixture()
def memdir(tmp_path, monkeypatch):
    monkeypatch.setattr("tools.memory_tool.get_memory_dir", lambda: tmp_path)
    return tmp_path


class TestUsageSidecar:
    def test_first_write_records_entry_with_no_history(self, memdir):
        note_write([], [A, B], now=1000.0)
        usage = load_usage()
        assert usage[digest(A)]["first_seen"] == 1000.0
        assert usage[digest(A)]["survivals"] == 0

    def test_surviving_a_write_increments_survivals(self, memdir):
        note_write([], [A, B], now=1000.0)
        note_write([A, B], [A, B], now=2000.0)
        note_write([A, B], [A, B], now=3000.0)
        usage = load_usage()
        assert usage[digest(A)]["survivals"] == 2
        assert usage[digest(A)]["first_seen"] == 1000.0
        assert usage[digest(A)]["last_seen"] == 3000.0

    def test_removed_entry_leaves_the_sidecar(self, memdir):
        note_write([], [A, B], now=1000.0)
        note_write([A, B], [A], now=2000.0)
        usage = load_usage()
        assert digest(A) in usage
        assert digest(B) not in usage

    def test_reaffirmation_is_worth_several_survivals(self, memdir):
        note_write([], [A], now=1000.0)
        note_reaffirmation(A, now=2000.0)
        assert load_usage()[digest(A)]["survivals"] == REAFFIRM_BONUS

    def test_corrupt_sidecar_reads_empty_and_never_raises(self, memdir):
        usage_path().write_text("{not json", encoding="utf-8")
        assert load_usage() == {}
        note_write([], [A], now=1000.0)  # must not raise
        assert digest(A) in load_usage()


class TestEvictionLedger:
    def test_ledger_records_reason_score_and_text(self, memdir):
        record_evictions(
            "memory",
            [A],
            reason="ranked",
            scores={digest(A): 0.123},
            trust_tiers={digest(A): "trusted"},
            now=5000.0,
        )
        lines = eviction_log_path().read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 1
        record = json.loads(lines[0])
        assert record["reason"] == "ranked"
        assert record["score"] == pytest.approx(0.123)
        assert record["trust"] == "trusted"
        assert record["text"].startswith("alpha fact")
        assert record["ts"] == 5000.0

    def test_ledger_failure_never_raises(self, memdir, monkeypatch):
        monkeypatch.setattr(
            "tools.memory_usage.eviction_log_path",
            lambda: (_ for _ in ()).throw(OSError("nope")),
        )
        assert record_evictions("memory", [A]) is False


class TestSurvivalBeatsAge:
    """The whole point: history decides, not position."""

    SEQUENCE = (A, B, C, E)

    def _seed(self, store):
        for entry in self.SEQUENCE:
            assert store.add("memory", entry)["success"] is True
        return store

    def test_veteran_outsurvives_a_newcomer(self, memdir):
        store = MemoryStore(memory_char_limit=250, user_char_limit=250, auto_evict_ranked=True)
        store.load_from_disk()
        self._seed(store)
        # E was written last, so it has survived no rewrite; A has survived three.
        usage = load_usage()
        assert usage[digest(A)]["survivals"] > usage[digest(E)]["survivals"]

        result = store.add("memory", F)
        assert result["success"] is True
        # FIFO would take the oldest (A). Survival history takes the newcomer.
        assert result["evicted"] == [E]
        joined = "\n§\n".join(store._entries_for("memory"))
        assert A in joined and E not in joined

    def test_fifo_takes_the_oldest_on_the_same_sequence(self, memdir):
        """The known-bad baseline: with the flag off, age alone decides."""
        store = MemoryStore(memory_char_limit=250, user_char_limit=250)
        store.load_from_disk()
        self._seed(store)
        result = store.add("memory", F)
        assert result["evicted"] == [A]

    def test_eviction_is_written_to_the_ledger(self, memdir):
        store = MemoryStore(memory_char_limit=250, user_char_limit=250, auto_evict_ranked=True)
        store.load_from_disk()
        self._seed(store)
        store.add("memory", F)
        lines = eviction_log_path().read_text(encoding="utf-8").strip().splitlines()
        record = json.loads(lines[-1])
        assert record["reason"] == "ranked"
        assert record["text"].startswith("echo fact")
        assert isinstance(record["score"], float)
