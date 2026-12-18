"""BUG-015 regression test: RetrievalMemory.add must not be O(N^2).

The old _cosine_all() np.stack()ed ALL stored vectors on EVERY add, so bulk
index builds copied O(N^2) memory — a 6k-chunk AEGIS knowledge build took
20+ minutes and looked hung. The fix adds an incremental matrix buffer
(amortized O(1) append) with invalidation on pop/clear/load.
"""
import time

import numpy as np
import pytest

from qai.memory import RetrievalMemory


def _embed(text: str) -> np.ndarray:
    """Deterministic toy embedder: bag-of-words hash, L2-normalized."""
    rng = np.random.default_rng(abs(hash(text)) % (2**32))
    v = rng.random(128).astype(np.float32)
    return v / np.linalg.norm(v)


def test_add_and_search_correct():
    mem = RetrievalMemory(embed_fn=_embed, embed_dim=128)
    id1, c1 = mem.add("the sky is blue", metadata={"source": "a"})
    id2, c2 = mem.add("grass is green", metadata={"source": "b"})
    assert id1 == 0 and id2 == 1
    # distinct toy vectors -> no conflicts at 0.95
    assert c1 == [] and c2 == []
    hits = mem.search("the sky is blue", k=1)
    assert hits and hits[0].id == id1


def test_duplicate_conflict_detected():
    mem = RetrievalMemory(embed_fn=_embed, embed_dim=128, conflict_threshold=0.95)
    mem.add("fact one", metadata={"source": "a", "fact": "one"})
    text = "fact one"
    _, conflicts = mem.add(text, metadata={"source": "a", "fact": "one"})
    # identical text hits the same toy vector => similarity 1.0 > 0.95
    assert len(conflicts) == 1
    assert conflicts[0]["type"] == "duplicate"


def test_bulk_add_is_fast():
    """6,000 adds must complete in seconds, not minutes (was 20+ min)."""
    mem = RetrievalMemory(embed_fn=_embed, embed_dim=128)
    t0 = time.time()
    for i in range(6000):
        mem.add(f"chunk number {i} about topic {i % 50}")
    dt = time.time() - t0
    assert dt < 30, f"bulk add took {dt:.1f}s — still O(N^2)?"


def test_remove_then_search_and_add():
    mem = RetrievalMemory(embed_fn=_embed, embed_dim=128)
    id1, _ = mem.add("alpha document")
    id2, _ = mem.add("beta document")
    assert mem.remove(id1) is True
    assert mem.remove(id1) is False
    # buffer invalidated -> slow path rebuilds -> search still correct
    hits = mem.search("beta document", k=2)
    assert hits[0].id == id2
    id3, _ = mem.add("gamma document")  # append after invalidation works
    assert id3 == 2
    hits = mem.search("gamma document", k=1)
    assert hits[0].id == id3


def test_clear_then_reuse():
    mem = RetrievalMemory(embed_fn=_embed, embed_dim=128)
    for i in range(10):
        mem.add(f"item {i}")
    mem.clear()
    idn, _ = mem.add("fresh item")
    assert idn == 10
    hits = mem.search("fresh item", k=1)
    assert hits and hits[0].id == idn


def test_save_load_roundtrip():
    mem = RetrievalMemory(embed_fn=_embed, embed_dim=128)
    for i in range(5):
        mem.add(f"doc {i}", metadata={"k": i})
    state = mem.to_state() if hasattr(mem, "to_state") else None
    if state is None:
        pytest.skip("no to_state API")
    mem2 = RetrievalMemory.from_state(state)
    assert len(mem2._vectors) == 5
    hits = mem2.search("doc 3", k=1)
    assert hits
