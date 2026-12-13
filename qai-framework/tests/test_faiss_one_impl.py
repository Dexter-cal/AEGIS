"""Tests for the ONE FAISS implementation (v1.8.13 defrag).

qai.integrations.FAISSIndex is the single implementation (real faiss when
installed, numpy brute-force fallback otherwise, save/load, flat/ivf).
qai.integrations_real.RealFAISSIndex keeps its historical name but is now
a pure delegate -- zero search code of its own.

This sandbox has no faiss installed, so the real-faiss branch is
contract-tested (fake faiss module reproducing the documented
IndexFlatIP / write_index / read_index API); the numpy fallback is tested
for real.
"""
import sys
import types

import numpy as np
import pytest

import qai
from qai.integrations import FAISSIndex
from qai.integrations_real import RealFAISSIndex


def _faiss_installed():
    try:
        import faiss  # noqa: F401
        return True
    except ImportError:
        return False


# =====================================================================
# 1. The numpy fallback is real and correct (no faiss needed)
# =====================================================================

def _vectors(n=6, dim=4, seed=0):
    """Unit-normalised vectors so exact match ranks first under the inner
    product (faiss IndexFlatIP semantics -- no cosine normalisation)."""
    rng = np.random.default_rng(seed)
    v = rng.normal(size=(n, dim)).astype(np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def test_numpy_fallback_search_finds_exact_match():
    idx = FAISSIndex(dim=4)
    vecs = _vectors()
    idx.add([f"v{i}" for i in range(len(vecs))], vecs)
    hits = idx.search(vecs[2], top_k=1)
    assert hits == [("v2", pytest.approx(1.0, abs=1e-5))]


def test_numpy_fallback_top_k_ordering():
    idx = FAISSIndex(dim=4)
    vecs = np.eye(4, dtype=np.float32)
    idx.add(["a", "b", "c", "d"], vecs)
    hits = idx.search(np.array([0.9, 0.1, 0.0, 0.0], dtype=np.float32),
                      top_k=2)
    assert [h[0] for h in hits] == ["a", "b"]
    assert hits[0][1] >= hits[1][1]


def test_numpy_fallback_empty_search():
    idx = FAISSIndex(dim=4)
    assert idx.search(np.zeros(4, dtype=np.float32)) == []


def test_is_available_false_without_faiss():
    if _faiss_installed():
        pytest.skip("faiss is installed")
    idx = FAISSIndex(dim=4)
    assert idx.is_available() is False


def test_save_load_roundtrip_numpy(tmp_path):
    idx = FAISSIndex(dim=4)
    vecs = _vectors()
    idx.add(["a", "b", "c", "d", "e", "f"], vecs)
    p = str(tmp_path / "idx")
    idx.save(p)
    # Load from the same path used for saving. When faiss is installed
    # the file is at `p`; when it isn't, np.savez created `p.npz` and
    # load() resolves it automatically.
    fresh = FAISSIndex(dim=4).load(p)
    hits = fresh.search(vecs[0], top_k=1)
    assert hits[0][0] == "a"


# =====================================================================
# 2. RealFAISSIndex is a pure delegate
# =====================================================================

def test_delegate_holds_the_one_implementation():
    r = RealFAISSIndex(dim=4)
    assert isinstance(r._idx, FAISSIndex)


def test_delegate_search_matches_direct():
    vecs = _vectors()
    direct = FAISSIndex(dim=4)
    direct.add([f"v{i}" for i in range(len(vecs))], vecs)
    dele = RealFAISSIndex(dim=4)
    dele.add([f"v{i}" for i in range(len(vecs))], vecs)
    q = vecs[3]
    assert dele.search(q, top_k=3) == direct.search(q, top_k=3)


def test_delegate_ivf_flag_accepted():
    r = RealFAISSIndex(dim=4, index_type="ivf")
    assert r.index_type == "ivf"
    vecs = _vectors()
    r.add(["a", "b", "c", "d"], vecs)
    assert r.search(vecs[1], top_k=1)[0][0] == "b"


def test_delegate_build_honest_without_faiss():
    if _faiss_installed():
        pytest.skip("faiss is installed")
    r = RealFAISSIndex(dim=4)
    with pytest.raises(ImportError, match="faiss"):
        r.build()
    # ...but search still works through the numpy fallback delegate.
    vecs = _vectors()
    r.add(["a", "b"], vecs[:2])
    assert r.search(vecs[0], top_k=1)[0][0] == "a"


def test_delegate_save_load(tmp_path):
    r = RealFAISSIndex(dim=4)
    vecs = _vectors()
    r.add(["x", "y"], vecs[:2])
    p = str(tmp_path / "d")
    r.save(p)
    # Load from the same path used for saving (works for both faiss and
    # numpy backends; load() resolves .npz automatically when needed).
    fresh = RealFAISSIndex(dim=4).load(p)
    assert fresh.search(vecs[0], top_k=1)[0][0] == "x"


# =====================================================================
# 3. Real-faiss branch contract (fake module, documented API)
# =====================================================================

def test_real_faiss_branch_uses_indexflatip(monkeypatch):
    calls = []

    class _FakeFlatIndex:
        def __init__(self, dim):
            calls.append(("IndexFlatIP", dim))
            self.vectors = None

        def add(self, vectors):
            self.vectors = np.asarray(vectors)

        def search(self, query, top_k):
            sims = self.vectors @ query.flatten()
            order = np.argsort(sims)[-top_k:][::-1]
            return (sims[order].reshape(1, -1),
                    order.reshape(1, -1).astype(np.int64))

    faiss = types.ModuleType("faiss")
    faiss.IndexFlatIP = _FakeFlatIndex
    monkeypatch.setitem(sys.modules, "faiss", faiss)

    idx = FAISSIndex(dim=4)
    assert idx.is_available() is True
    vecs = _vectors()
    idx.add(["a", "b", "c"], vecs[:3])
    assert calls == [("IndexFlatIP", 4)]
    hits = idx.search(vecs[1], top_k=1)
    assert hits[0][0] == "b"


def test_ivf_train_on_first_add_with_real_faiss(monkeypatch):
    trained = []

    class _FakeIVFIndex:
        def __init__(self, q, dim, nlist):
            trained.append(("made", nlist))

        def train(self, vectors):
            trained.append(("train", len(vectors)))

        def add(self, vectors):
            trained.append(("add", len(vectors)))

        def search(self, query, top_k):
            return (np.ones((1, top_k)), np.zeros((1, top_k), np.int64))

    faiss = types.ModuleType("faiss")
    faiss.IndexFlatIP = lambda dim: object()
    faiss.IndexIVFFlat = _FakeIVFIndex
    monkeypatch.setitem(sys.modules, "faiss", faiss)

    idx = FAISSIndex(dim=4, index_type="ivf")
    idx.add(["a", "b"], _vectors()[:2])
    # Documented IVF contract: train once on the first batch, then add.
    assert ("train", 2) in trained
    assert trained.index(("train", 2)) < trained.index(("add", 2))


# =====================================================================
# 4. One-implementation source checks
# =====================================================================

def test_real_module_has_no_search_code_of_its_own():
    import inspect
    body = inspect.getsource(RealFAISSIndex)
    for banned in ("IndexFlatIP", "IndexIVFFlat", "np.vstack",
                   "argsort", "@ query"):
        assert banned not in body, (
            f"RealFAISSIndex regrew FAISS search code ({banned!r}); "
            "it must stay a pure delegate")


def test_vector_store_registry_uses_the_one_impl():
    from qai import integrations
    reg = integrations.VectorStoreRegistry(backend="faiss", dim=4)
    assert isinstance(reg._store, FAISSIndex)


if __name__ == "__main__":
    import unittest
    unittest.main()
