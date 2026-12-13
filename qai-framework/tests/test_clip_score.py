"""Tests for the real-CLIP hinge in clip_score (focus-list item 10, v1.8.13).

clip_score now has ONE entry point with an engine priority: user model >
lazy-loaded HF CLIP (when transformers is installed) > approximate numpy
fallback. Tests here verify, with the documented methodology:

- the approximate fallback's real behaviour (numpy-only, no torch needed),
  including the fixed nan-on-equal-word-count bug;
- the honest ImportError when strict=True and transformers is missing;
- the lazy-load priority and the x100 CLIP convention via a fake
  transformers module + fake torch (reproducing the documented
  CLIPModel/CLIPProcessor/torch.no_grad contracts) -- this sandbox has
  neither installed;
- the CHW->HWC / uint8 image normalisation helper;
- the in-process model cache.
"""
import sys
import types

import numpy as np
import pytest

import qai
from qai import advanced_metrics as am


def _transformers_installed():
    try:
        import transformers  # noqa: F401
        return True
    except ImportError:
        return False


# =====================================================================
# 1. Approximate fallback (real behaviour, numpy-only)
# =====================================================================

def _images(n=4, seed=0):
    rng = np.random.default_rng(seed)
    return rng.uniform(0, 1, size=(n, 3, 8, 8)).astype(np.float32)


def test_fallback_returns_float_in_range(monkeypatch):
    # Force the approximate fallback even when transformers is installed
    # (these tests verify the fallback's real behaviour, not the real CLIP engine).
    monkeypatch.setattr(am, "_transformers_available", lambda: False)
    s = qai.clip_score(_images(), ["red cat", "two black dogs running",
                                   "a bright blue sky above water",
                                   "green grass field with many flowers"])
    assert isinstance(s, float) and 0.0 <= s <= 1.0


def test_fallback_engine_recorded(monkeypatch):
    monkeypatch.setattr(am, "_transformers_available", lambda: False)
    qai.clip_score(_images(), ["some text", "more text words here",
                               "even more words in this line", "a"])
    assert am.clip_score.last_engine == "approximate-fallback"


def test_fallback_nan_bug_fixed(monkeypatch):
    monkeypatch.setattr(am, "_transformers_available", lambda: False)
    # Pre-v1.8.13: equal-word-count texts made text_vecs.sum(1) constant
    # -> np.corrcoef -> nan.
    s = qai.clip_score(_images(), ["a cat", "a dog", "a bird", "a fish"])
    assert s == 0.0


def test_fallback_constant_images_no_nan(monkeypatch):
    monkeypatch.setattr(am, "_transformers_available", lambda: False)
    # All-identical images -> zero variance on the image side -> 0.0, not nan.
    imgs = np.zeros((3, 3, 8, 8), dtype=np.float32)
    s = qai.clip_score(imgs, ["one word", "two words here",
                              "several more words in this text"])
    assert s == 0.0


def test_length_mismatch_raises():
    with pytest.raises(ValueError, match="same length"):
        qai.clip_score(_images(3), ["a", "b"])


@pytest.mark.skipif(_transformers_installed(),
                    reason="transformers is installed")
def test_strict_raises_honest_import_error():
    with pytest.raises(ImportError, match=r"(?s)WHAT.*WHY.*FIX.*transformers"):
        qai.clip_score(_images(), ["a cat", "a dog", "a bird", "a fish"],
                       strict=True)


@pytest.mark.skipif(_transformers_installed(),
                    reason="transformers is installed")
def test_load_clip_import_error_mentions_hub_download():
    with pytest.raises(ImportError, match="transformers"):
        am._load_clip("openai/clip-vit-base-patch32")


def test_transformers_available_returns_bool():
    assert isinstance(am._transformers_available(), bool)


# =====================================================================
# 2. Real-CLIP branch via documented-contract fakes
# =====================================================================

class _FakeFeat:
    """Minimal stand-in for a torch tensor carrying features (N, D)."""

    def __init__(self, arr):
        self.arr = np.asarray(arr, dtype=np.float64)

    def norm(self, dim=-1, keepdim=True):
        # torch semantics: .norm() returns the norm VALUES (N,1) with
        # keepdim -- NOT the normalized tensor.
        return _FakeFeat(np.linalg.norm(self.arr, axis=dim,
                                        keepdims=keepdim))

    def __mul__(self, other):
        return _FakeFeat(self.arr * other.arr)

    def __truediv__(self, other):
        return _FakeFeat(self.arr / other.arr)

    def sum(self, dim=-1):
        return _FakeFeat(self.arr.sum(axis=dim))

    def mean(self):
        return _FakeFeat(self.arr.mean())

    def item(self):
        return float(self.arr)


class _FakeCLIPModel:
    def __init__(self, image_feat, text_feat):
        self.image_feat, self.text_feat = image_feat, text_feat
        self.calls = []

    def get_image_features(self, pixel_values=None):
        self.calls.append(("image", pixel_values))
        return _FakeFeat(self.image_feat)

    def get_text_features(self, input_ids=None, attention_mask=None):
        self.calls.append(("text", input_ids, attention_mask))
        return _FakeFeat(self.text_feat)


class _FakeCLIPProcessor:
    def __init__(self):
        self.calls = []

    def __call__(self, text=None, images=None, return_tensors=None,
                 padding=None):
        self.calls.append({"text": list(text), "images": list(images),
                           "return_tensors": return_tensors})
        n = len(images)
        # Identity-ish features: image i and text i are aligned vectors.
        img_feats = np.eye(4, dtype=np.float64)[:n]
        txt_feats = np.eye(4, dtype=np.float64)[:n]
        return {"pixel_values": img_feats,
                "input_ids": np.arange(n * 3).reshape(n, 3),
                "attention_mask": np.ones((n, 3))}


def _install_fake_torch(monkeypatch):
    torch = types.ModuleType("torch")

    class _NoGrad:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    torch.no_grad = _NoGrad
    monkeypatch.setitem(sys.modules, "torch", torch)


def test_real_clip_branch_priority_and_scaling(monkeypatch):
    _install_fake_torch(monkeypatch)
    model = _FakeCLIPModel(np.eye(4), np.eye(4))
    processor = _FakeCLIPProcessor()
    monkeypatch.setattr(am, "_transformers_available", lambda: True)
    monkeypatch.setattr(am, "_load_clip",
                        lambda name: (model, processor))

    imgs = _images(3, seed=1)
    texts = ["a cat", "a dog", "a bird"]
    s = qai.clip_score(imgs, texts, model_name="fake/clip")

    # Perfectly aligned unit features -> cosine 1.0 -> x100 convention.
    assert s == pytest.approx(100.0)
    assert am.clip_score.last_engine == "transformers:fake/clip"
    # The processor saw the texts and HWC-converted images.
    assert processor.calls[0]["text"] == texts
    assert len(processor.calls[0]["images"]) == 3
    for original, sent in zip(imgs, processor.calls[0]["images"]):
        assert sent.shape == (8, 8, 3)      # CHW -> HWC
        assert sent.dtype == np.uint8       # floats -> uint8


def test_real_clip_user_model_path(monkeypatch):
    _install_fake_torch(monkeypatch)
    model = _FakeCLIPModel(np.eye(4), np.eye(4))
    processor = _FakeCLIPProcessor()
    monkeypatch.setattr(am, "_transformers_available", lambda: False)
    monkeypatch.setattr(am, "_load_clip",
                        lambda name: (model, processor))

    s = qai.clip_score(_images(3), ["a", "b", "c"], clip_model=model)
    assert s == pytest.approx(100.0)
    assert am.clip_score.last_engine == "user-model"


def test_misaligned_features_score_below_100(monkeypatch):
    _install_fake_torch(monkeypatch)
    # Image features orthogonal to text features -> cosine 0.
    model = _FakeCLIPModel(np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]]),
                           np.array([[0.0, 1.0], [1.0, 0.0], [0.0, 1.0]]))
    processor = _FakeCLIPProcessor()
    monkeypatch.setattr(am, "_transformers_available", lambda: True)
    monkeypatch.setattr(am, "_load_clip",
                        lambda name: (model, processor))
    s = qai.clip_score(_images(3), ["a", "b", "c"])
    assert s == pytest.approx(0.0)


# =====================================================================
# 3. _as_hwc helper + cache
# =====================================================================

def test_as_hwc_transposes_chw():
    chw = np.zeros((3, 8, 8), dtype=np.uint8)
    assert am._as_hwc(chw).shape == (8, 8, 3)


def test_as_hwc_leaves_hwc_alone():
    hwc = np.zeros((8, 8, 3), dtype=np.uint8)
    assert am._as_hwc(hwc).shape == (8, 8, 3)


def test_as_hwc_scales_unit_floats():
    img = np.ones((3, 4, 4), dtype=np.float32)  # CHW, all 1.0
    out = am._as_hwc(img)
    assert out.dtype == np.uint8 and out.shape == (4, 4, 3)
    assert out.max() == 255


def test_as_hwc_grayscale_passthrough():
    gray = np.full((8, 8), 128, dtype=np.uint8)  # HW, single channel
    out = am._as_hwc(gray)
    assert out.shape == (8, 8) and out.dtype == np.uint8


def test_clip_cache_roundtrip(monkeypatch):
    """_load_clip caches (model, processor) per model_name."""
    fake_model, fake_processor = object(), object()

    class _FakeHF:
        CLIPModel = types.SimpleNamespace(
            from_pretrained=lambda name: fake_model)
        CLIPProcessor = types.SimpleNamespace(
            from_pretrained=lambda name: fake_processor)

    monkeypatch.setitem(sys.modules, "transformers", _FakeHF)
    am._CLIP_CACHE.clear()
    m1, p1 = am._load_clip("fake/model")
    m2, p2 = am._load_clip("fake/model")
    assert m1 is m2 and p1 is p2
    assert m1 is fake_model and p1 is fake_processor
    am._CLIP_CACHE.clear()


# =====================================================================
# 4. One-implementation discipline
# =====================================================================

def test_single_clip_score_entry_point():
    src = open(am.__file__).read()
    assert src.count("def clip_score(") == 1
    # The placeholder comment is gone.
    assert "placeholder; real CLIP uses learned embeddings" not in src


if __name__ == "__main__":
    import unittest
    unittest.main()
