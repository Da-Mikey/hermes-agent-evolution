"""Ranked memory eviction — ``auto_evict_ranked`` wiring on the real store.

The store used to evict purely by INSERTION ORDER (#1283/#129), so the entry
that went was whichever happened to be written first — never the one with the
least value behind it. ``agent.memory_eviction`` ranks recency x access x
provenance and was built default-off with no caller; these tests pin the
caller.

What is proven here, in order:

* the pre-change behaviour is still the DEFAULT (flag off = oldest-first), so
  the wiring cannot change anybody's store without an explicit opt-in;
* with the flag on, a TRUSTED oldest entry survives while a NEWER, untagged
  entry is evicted — the baseline test directly above it shows the FIFO path
  killing the trusted one, so the assertion is known to be able to fail;
* the add path commits the SURVIVING list, not "as many entries as were
  evicted off the front" — under the ranked policy those differ, and the old
  prefix-delete would silently drop the wrong entry;
* a superseded (already retired) entry is evicted before live ones;
* with no provenance anywhere the ranked order collapses back to oldest-first,
  so a flat legacy store behaves exactly as before;
* the replace path honours the same policy and never evicts the replacement.

Stored sizes (measured, not assumed): a plain 57-char entry, 57; the same text
with a ``trusted`` trailer, 88; a superseded 39-char entry, 39; each entry also
costs a 3-char ``\\n§\\n`` delimiter. Budgets below are chosen so the SEED fits
and the extra add is what overflows.
"""

import json
from typing import Any, Dict

import pytest

from tools.memory_tool import MemoryStore


TRUSTED = "oldest fact " + "a" * 45
PLAIN_OLD = "middle fact " + "b" * 45
PLAIN_NEW = "recent fact " + "c" * 45
ADDED = "brand new fact " + "d" * 45


def _store(tmp_path, monkeypatch, **kw) -> MemoryStore:
    monkeypatch.setattr("tools.memory_tool.get_memory_dir", lambda: tmp_path)
    defaults: Dict[str, Any] = dict(memory_char_limit=250, user_char_limit=250)
    defaults.update(kw)
    store = MemoryStore(**defaults)
    store.load_from_disk()
    return store


def _seeded(store: MemoryStore) -> MemoryStore:
    """Three entries (88 + 57 + 57 + delimiters = 208 of a 250 budget).

    The OLDEST is the trusted one; the two newer ones carry no provenance.
    """
    store.add("memory", TRUSTED, source_class="user_input", trust_tier="trusted")
    store.add("memory", PLAIN_OLD)
    store.add("memory", PLAIN_NEW)
    return store


class TestRankedEvictionDefaults:
    def test_ranked_is_off_by_default(self, tmp_path, monkeypatch):
        """Opt-in contract: an untouched store keeps the pre-existing order."""
        store = _store(tmp_path, monkeypatch)
        assert store.auto_evict_ranked is False

    def test_fifo_still_evicts_the_oldest_when_flag_is_off(self, tmp_path, monkeypatch):
        """The known-bad baseline: FIFO throws away the TRUSTED oldest fact."""
        store = _seeded(_store(tmp_path, monkeypatch))
        result = store.add("memory", ADDED)
        assert result["success"] is True
        assert result["evicted"] == [TRUSTED]
        joined = "\n§\n".join(store._entries_for("memory"))
        assert TRUSTED not in joined  # value was never a factor
        assert "oldest" in json.dumps(result)


class TestRankedEviction:
    def test_trusted_oldest_survives_a_newer_plain_entry(self, tmp_path, monkeypatch):
        store = _seeded(_store(tmp_path, monkeypatch, auto_evict_ranked=True))
        result = store.add("memory", ADDED)
        assert result["success"] is True
        # The older entry carrying real provenance outranks a newer untagged one.
        assert result["evicted"] == [PLAIN_OLD]
        assert "least-valuable" in json.dumps(result)

    def test_surviving_list_is_committed_not_a_prefix_delete(self, tmp_path, monkeypatch):
        """The victim is in the MIDDLE: a prefix delete would drop the wrong entry.

        This is the regression the old ``del working[:len(evicted)]`` caller
        would have caused — the response would name ``PLAIN_OLD`` as evicted
        while the store silently lost ``TRUSTED``.
        """
        store = _seeded(_store(tmp_path, monkeypatch, auto_evict_ranked=True))
        result = store.add("memory", ADDED)
        assert result["evicted"] == [PLAIN_OLD]
        entries = store._entries_for("memory")
        joined = "\n§\n".join(entries)
        # Exactly what the response says: named victim gone, others present.
        assert PLAIN_OLD not in joined
        assert TRUSTED in joined
        assert PLAIN_NEW in joined
        assert ADDED in joined
        assert len(entries) == 3

    def test_superseded_entry_is_evicted_first(self, tmp_path, monkeypatch):
        """A retired entry is dead weight even when it is the newest."""
        store = _store(tmp_path, monkeypatch, auto_evict_ranked=True, memory_char_limit=200)
        store.add("memory", PLAIN_OLD)
        store.add("memory", PLAIN_NEW)
        retired = "retired fact ⟦sup:2026-08-15T11:23:00Z⟧"
        store.add("memory", retired)
        result = store.add("memory", ADDED)
        assert result["success"] is True
        assert "retired fact" in result["evicted"][0]

    def test_flat_store_without_provenance_matches_fifo(self, tmp_path, monkeypatch):
        """No provenance on disk -> the ranking collapses to oldest-first."""
        seed = (PLAIN_OLD, PLAIN_NEW, "third fact " + "c" * 45)

        monkeypatch.setattr("tools.memory_tool.get_memory_dir", lambda: tmp_path / "fifo")
        fifo = MemoryStore(memory_char_limit=200, user_char_limit=200)
        fifo.load_from_disk()
        for entry in seed:
            fifo.add("memory", entry)
        fifo_result = fifo.add("memory", ADDED)

        monkeypatch.setattr(
            "tools.memory_tool.get_memory_dir", lambda: tmp_path / "ranked"
        )
        ranked = MemoryStore(
            memory_char_limit=200, user_char_limit=200, auto_evict_ranked=True
        )
        ranked.load_from_disk()
        for entry in seed:
            ranked.add("memory", entry)
        ranked_result = ranked.add("memory", ADDED)

        assert fifo_result["evicted"] == [PLAIN_OLD]
        assert ranked_result["evicted"] == fifo_result["evicted"]

    def test_replace_path_never_evicts_the_replacement(self, tmp_path, monkeypatch):
        """Ranked policy applies to replace-overflow and still spares new_text."""
        store = _store(
            tmp_path,
            monkeypatch,
            memory_char_limit=80,
            user_char_limit=80,
            auto_evict_ranked=True,
        )
        for entry in ("a", "b", "c"):
            store.add("memory", entry)
        replacement = "x" * 75
        result = store.replace("memory", "c", replacement)
        assert result["success"] is True
        assert "least-valuable" in json.dumps(result)
        assert replacement in store._entries_for("memory")

    def test_keep_min_floor_still_holds(self, tmp_path, monkeypatch):
        store = _store(tmp_path, monkeypatch, auto_evict_ranked=True)
        store.add("memory", "keep me A", source_class="user_input", trust_tier="trusted")
        store.add("memory", "keep me B")
        result = store.add("memory", "x" * 500)
        assert result["success"] is False
        assert "evicted" not in result
        assert len(store._entries_for("memory")) == 2

    def test_user_target_never_auto_evicts(self, tmp_path, monkeypatch):
        store = _store(
            tmp_path,
            monkeypatch,
            memory_char_limit=50,
            user_char_limit=50,
            auto_evict_ranked=True,
        )
        store.add("user", "name: Alice")
        result = store.add("user", "a long preference entry that overflows this budget")
        assert result["success"] is False
        assert "evicted" not in result
