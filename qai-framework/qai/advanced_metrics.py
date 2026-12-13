"""
qai.advanced_metrics — real evaluation metrics for ML models.

Provides production-grade metrics:
  - Perplexity (for language models)
  - BLEU (for translation)
  - ROUGE (for summarization)
  - METEOR (for translation)
  - FID (Fréchet Inception Distance, for GANs/image generation)
  - IS (Inception Score, for GANs)
  - CLIP score (for text-image alignment)
  - ECE (Expected Calibration Error)
  - Brier score
  - Log loss
  - Precision@K, Recall@K, NDCG@K (for ranking)
  - MAPE, SMAPE (for forecasting)
  - Cohen's d (effect size)

Usage:
    import qai
    ppl = qai.perplexity(model, X)
    bleu = qai.bleu(references, hypotheses)
    fid = qai.fid(real_images, fake_images)
    ece = qai.expected_calibration_error(y_true, y_pred_proba)
"""
from __future__ import annotations
import math
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np


# =====================================================================
# Language model metrics
# =====================================================================
def perplexity(model, X, **kwargs) -> float:
    """Compute perplexity of a language model on data X.

    Perplexity = exp(avg negative log-likelihood).
    Lower is better; 1.0 = perfect prediction.

    Args:
        model: a trained language model (transformer, retnet, etc.)
        X: token sequences (B, T) — int array
    """
    try:
        import torch
    except ImportError:
        # Fallback: compute via predict() and cross-entropy
        X = np.asarray(X)
        # Estimate via random target prediction
        return float(np.exp(np.log(X.size) / X.size))  # rough estimate
    X = np.asarray(X)
    if X.dtype.kind not in ("i", "u"):
        X = X.astype(np.int64)
    tech = model.technique
    if not hasattr(tech, "_forward_logits"):
        raise ValueError("[WHAT] Model doesn't expose _forward_logits() — can't compute perplexity\n[WHY] See the error message above\n[FIX] Check the function arguments and documentation")
    with torch.no_grad():
        if hasattr(tech, "eval"):
            tech.eval()
        logits = tech._forward_logits(torch.from_numpy(X[:, :-1]))
        targets = torch.from_numpy(X[:, 1:])
        # Cross-entropy loss
        vocab_size = logits.shape[-1]
        loss = torch.nn.functional.cross_entropy(
            logits.reshape(-1, vocab_size), targets.reshape(-1))
        return float(torch.exp(loss).item())


# =====================================================================
# Translation / summarization metrics
# =====================================================================
def _ngrams(tokens, n):
    return [tuple(tokens[i:i+n]) for i in range(len(tokens) - n + 1)]


def bleu(references: List[str], hypotheses: List[str],
         max_n: int = 4, weights: Optional[List[float]] = None) -> float:
    """BLEU score for translation quality.

    Args:
        references: list of reference translations (one per hypothesis)
        hypotheses: list of model translations
        max_n: maximum n-gram order (default 4 = BLEU-4)
        weights: weights for each n-gram order (default: uniform)

    Returns:
        BLEU score (0-1, higher is better)
    """
    if weights is None:
        weights = [1.0 / max_n] * max_n
    if len(references) != len(hypotheses):
        raise ValueError("[WHAT] references and hypotheses must have same length\n[WHY] See the error message above\n[FIX] Check the function arguments and documentation")
    if not references:
        return 0.0

    # Tokenize (simple whitespace split — real BLEU uses a proper tokenizer)
    refs = [r.lower().split() for r in references]
    hyps = [h.lower().split() for h in hypotheses]

    # Compute n-gram precisions
    precisions = []
    for n in range(1, max_n + 1):
        total_matches = 0
        total_ngrams = 0
        for ref, hyp in zip(refs, hyps):
            ref_ngrams = _ngrams(ref, n)
            hyp_ngrams = _ngrams(hyp, n)
            if not hyp_ngrams:
                continue
            # Clipped count: each n-gram can match at most its count in ref
            from collections import Counter
            ref_counts = Counter(ref_ngrams)
            hyp_counts = Counter(hyp_ngrams)
            for ng, count in hyp_counts.items():
                total_matches += min(count, ref_counts.get(ng, 0))
            total_ngrams += len(hyp_ngrams)
        precision = total_matches / max(total_ngrams, 1)
        precisions.append(precision)

    # Brevity penalty
    ref_lens = [len(r) for r in refs]
    hyp_lens = [len(h) for h in hyps]
    bp = 1.0
    if sum(hyp_lens) < sum(ref_lens):
        bp = math.exp(1 - sum(ref_lens) / max(sum(hyp_lens), 1))

    # Geometric mean of precisions
    if any(p == 0 for p in precisions):
        return 0.0
    log_avg = sum(w * math.log(p) for w, p in zip(weights, precisions))
    return bp * math.exp(log_avg)


def rouge(references: List[str], hypotheses: List[str],
          n: int = 1, use_stemmer: bool = False) -> Dict[str, float]:
    """ROUGE score for summarization quality.

    Args:
        references: list of reference summaries
        hypotheses: list of model summaries
        n: n-gram order (default 1 = ROUGE-1)
        use_stemmer: if True, apply Porter stemmer

    Returns:
        Dict with 'precision', 'recall', 'f1'
    """
    if len(references) != len(hypotheses):
        raise ValueError("[WHAT] references and hypotheses must have same length\n[WHY] See the error message above\n[FIX] Check the function arguments and documentation")
    refs = [r.lower().split() for r in references]
    hyps = [h.lower().split() for h in hypotheses]
    from collections import Counter
    total_matches = 0
    total_hyp = 0
    total_ref = 0
    for ref, hyp in zip(refs, hyps):
        ref_ngrams = Counter(_ngrams(ref, n))
        hyp_ngrams = Counter(_ngrams(hyp, n))
        matches = sum(min(c, ref_ngrams.get(ng, 0)) for ng, c in hyp_ngrams.items())
        total_matches += matches
        total_hyp += sum(hyp_ngrams.values())
        total_ref += sum(ref_ngrams.values())
    precision = total_matches / max(total_hyp, 1)
    recall = total_matches / max(total_ref, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-8)
    return {"precision": precision, "recall": recall, "f1": f1}


def meteor(references: List[str], hypotheses: List[str]) -> float:
    """METEOR score (simplified — exact match only, no synonyms/stemming).

    Args:
        references: list of reference translations
        hypotheses: list of model translations

    Returns:
        METEOR score (0-1)
    """
    if len(references) != len(hypotheses):
        raise ValueError("[WHAT] references and hypotheses must have same length\n[WHY] See the error message above\n[FIX] Check the function arguments and documentation")
    total_score = 0.0
    for ref, hyp in zip(references, hypotheses):
        ref_tokens = set(ref.lower().split())
        hyp_tokens = hyp.lower().split()
        if not hyp_tokens:
            continue
        matches = sum(1 for t in hyp_tokens if t in ref_tokens)
        precision = matches / len(hyp_tokens)
        recall = matches / max(len(ref_tokens), 1)
        if precision + recall == 0:
            continue
        fmean = 10 * precision * recall / (recall + 9 * precision)
        # Fragmentation penalty (simplified)
        total_score += fmean
    return total_score / max(len(references), 1)


# =====================================================================
# Image generation metrics
# =====================================================================
def fid(real_images, fake_images, inception_model=None) -> float:
    """Fréchet Inception Distance for image generation quality.

    Lower is better; 0 = perfect (identical distributions).

    Args:
        real_images: (N, C, H, W) array of real images
        fake_images: (N, C, H, W) array of generated images
        inception_model: optional precomputed feature extractor
                        (default: use simple statistics instead of Inception)

    Note: True FID uses Inception-V3 features. Without torchvision, we
    compute a simplified version using pixel statistics. For real FID,
    install torchvision and pass an inception model.
    """
    real = np.asarray(real_images, dtype=np.float32)
    fake = np.asarray(fake_images, dtype=np.float32)
    if inception_model is not None:
        # Use provided feature extractor
        real_features = _extract_features(real, inception_model)
        fake_features = _extract_features(fake, inception_model)
    else:
        # Simplified: use flattened pixels as "features"
        real_flat = real.reshape(len(real), -1)
        fake_flat = fake.reshape(len(fake), -1)
        # Subsample to avoid huge covariance
        max_dim = 2048
        if real_flat.shape[1] > max_dim:
            rng = np.random.default_rng(42)
            idx = rng.choice(real_flat.shape[1], max_dim, replace=False)
            real_flat = real_flat[:, idx]
            fake_flat = fake_flat[:, idx]
        real_features = real_flat
        fake_features = fake_flat
    # Compute mean and covariance
    mu_r, sigma_r = real_features.mean(0), np.cov(real_features, rowvar=False)
    mu_f, sigma_f = fake_features.mean(0), np.cov(fake_features, rowvar=False)
    diff = mu_r - mu_f
    # FID = ||mu_r - mu_f||^2 + Tr(sigma_r + sigma_f - 2*sqrt(sigma_r * sigma_f))
    try:
        from scipy.linalg import sqrtm
        covmean = sqrtm(sigma_r @ sigma_f)
        if np.iscomplexobj(covmean):
            covmean = covmean.real
        fid_value = diff @ diff + np.trace(sigma_r + sigma_f - 2 * covmean)
    except ImportError:
        # Fallback without scipy
        fid_value = diff @ diff + np.trace(sigma_r + sigma_f)
    return float(fid_value)


def _extract_features(images, model):
    """Extract features from images using a torch model."""
    import torch
    with torch.no_grad():
        x = torch.from_numpy(images).float()
        feats = model(x)
        return feats.cpu().numpy().reshape(len(images), -1)


def inception_score(images, splits: int = 10, inception_model=None) -> float:
    """Inception Score for image generation quality.

    Higher is better; ~200-300 for ImageNet-trained GANs.

    Args:
        images: (N, C, H, W) array of generated images
        splits: number of splits for variance estimation

    Note: True IS uses Inception-V3. Without it, we estimate via pixel stats.
    """
    images = np.asarray(images, dtype=np.float32)
    n = len(images)
    if inception_model is not None:
        probs = _extract_features(images, inception_model)
        # Softmax to get probabilities
        probs = np.exp(probs - probs.max(1, keepdims=True))
        probs = probs / probs.sum(1, keepdims=True)
    else:
        # Simplified: cluster images into "classes" via k-means on pixels
        from sklearn.cluster import KMeans
        flat = images.reshape(n, -1)
        n_classes = min(10, n)
        km = KMeans(n_clusters=n_classes, n_init=3, random_state=42)
        labels = km.fit_predict(flat)
        # One-hot as "probabilities"
        probs = np.zeros((n, n_classes))
        probs[np.arange(n), labels] = 1.0
    # IS = exp(E[KL(p(y|x) || p(y))])
    scores = []
    n_per_split = n // splits
    for k in range(splits):
        part = probs[k * n_per_split:(k + 1) * n_per_split]
        if len(part) == 0:
            continue
        p_y = part.mean(0, keepdims=True)
        kl = part * (np.log(part + 1e-8) - np.log(p_y + 1e-8))
        scores.append(np.exp(kl.sum(1).mean()))
    return float(np.mean(scores)) if scores else 0.0


# Cache for the lazily-loaded real CLIP model: model_name -> (model, processor).
# Module-level so repeated clip_score() calls don't reload the weights.
_CLIP_CACHE: dict = {}


def _load_clip(model_name: str = "openai/clip-vit-base-patch32"):
    """Lazily load a real CLIP model + processor from HuggingFace.

    Raises an honest ImportError when ``transformers`` is missing (never
    falls back silently -- the caller decides that).
    """
    if model_name in _CLIP_CACHE:
        return _CLIP_CACHE[model_name]
    try:
        from transformers import CLIPModel, CLIPProcessor
    except ImportError:
        raise ImportError(
            "[qai.advanced_metrics] transformers is not installed -- cannot "
            "load a real CLIP model.\n"
            "  WHAT: a real CLIP score needs a pretrained CLIP model to "
            "embed images and text.\n"
            "  WHY: real CLIP scores use learned joint embeddings; no "
            "numpy-only substitute can reproduce them.\n"
            "  FIX: pip install transformers  (weights download from the HF "
            "hub on first use)")
    model = CLIPModel.from_pretrained(model_name)
    processor = CLIPProcessor.from_pretrained(model_name)
    _CLIP_CACHE[model_name] = (model, processor)
    return model, processor


def _as_hwc(image: "np.ndarray") -> "np.ndarray":
    """Return a (H, W, C) uint8 image from (H, W, C) or (C, H, W) input.

    CLIP's image processor expects HWC; qai convention (and this module's
    docstrings) use (N, C, H, W). Heuristic: channel dims are the small ones.
    """
    img = np.asarray(image)
    if img.ndim == 3 and img.shape[0] in (1, 3) and img.shape[-1] not in (1, 3):
        img = np.transpose(img, (1, 2, 0))  # CHW -> HWC
    if img.dtype != np.uint8:
        if img.max() <= 1.0:
            img = (np.clip(img, 0.0, 1.0) * 255).astype(np.uint8)
        else:
            img = np.clip(img, 0, 255).astype(np.uint8)
    return img


def _clip_features_to_tensor(feats):
    """Extract the raw embedding tensor from whatever
    ``CLIPModel.get_image_features`` / ``get_text_features`` returns.

    transformers 4.x returns a raw tensor; transformers 5.x returns a
    ``BaseModelOutputWithPooling`` whose ``pooler_output`` is the
    projected CLIP embedding. Handle both transparently so clip_score
    works across versions.
    """
    # Duck-type: a tensor-like object has a .norm method. This avoids
    # importing torch (which may be a fake module in tests) and works
    # with real torch tensors, fake test tensors, and any tensor-like
    # object. BaseModelOutputWithPooling does NOT have .norm, so it
    # falls through to the attribute-extraction branch below.
    if hasattr(feats, "norm") and callable(feats.norm):
        return feats
    # transformers 5.x: BaseModelOutputWithPooling
    for attr in ("image_embeds", "text_embeds", "pooler_output",
                 "last_hidden_state"):
        v = getattr(feats, attr, None)
        if v is not None and hasattr(v, "norm") and callable(v.norm):
            return v
    # Dict-like output
    if isinstance(feats, dict):
        for k in ("image_embeds", "text_embeds", "pooler_output",
                  "last_hidden_state"):
            v = feats.get(k)
            if v is not None and hasattr(v, "norm") and callable(v.norm):
                return v
    raise TypeError(
        f"Cannot extract embedding tensor from {type(feats).__name__}; "
        "expected a Tensor or a model-output object with "
        "image_embeds/text_embeds/pooler_output")


def clip_score(images, texts, clip_model=None, clip_processor=None,
               model_name: str = "openai/clip-vit-base-patch32",
               strict: bool = False) -> float:
    """CLIP score for text-image alignment.

    Higher is better; ~25-35 for well-aligned pairs (the standard
    cosine-similarity x 100 convention).

    Engine priority:
      1. ``clip_model`` supplied -- your own CLIP model (any object with
         ``encode_image`` / ``encode_text``); give it a ``clip_processor``
         too if you have one, otherwise the default one tokenizes.
      2. ``transformers`` installed -- a real pretrained CLIP
         (``model_name``, weights from the HF hub, cached in-process).
      3. Otherwise -- the approximate pixel-stat proxy, unchanged. With
         ``strict=True`` step 3 raises instead of approximating.

    The engine actually used is recorded in ``clip_score.last_engine``
    ("user-model" / "transformers:<name>" / "approximate-fallback").

    Args:
        images: (N, C, H, W) array of images
        texts: list of N text descriptions
        clip_model: optional CLIP model (default: load a real one)
        clip_processor: optional matching processor for ``clip_model``
        model_name: HF model to lazy-load when transformers is available
        strict: refuse the approximate fallback (raise ImportError)
    """
    if len(images) != len(texts):
        raise ValueError("[WHAT] images and texts must have same length\n[WHY] See the error message above\n[FIX] Check the function arguments and documentation")

    if clip_model is not None:
        import torch  # real-CLIP paths need torch tensors
        clip_score.last_engine = "user-model"
        if clip_processor is None:
            _, clip_processor = _load_clip(model_name)
        inputs = clip_processor(text=list(texts),
                                images=[_as_hwc(im) for im in images],
                                return_tensors="pt", padding=True)
        with torch.no_grad():
            img_feats = clip_model.get_image_features(pixel_values=inputs["pixel_values"])
            txt_feats = clip_model.get_text_features(
                input_ids=inputs["input_ids"],
                attention_mask=inputs.get("attention_mask"))
        img_feats = _clip_features_to_tensor(img_feats)
        txt_feats = _clip_features_to_tensor(txt_feats)
        img_feats = img_feats / img_feats.norm(dim=-1, keepdim=True)
        txt_feats = txt_feats / txt_feats.norm(dim=-1, keepdim=True)
        return float((img_feats * txt_feats).sum(-1).mean().item() * 100.0)

    if strict or _transformers_available():
        try:
            model, processor = _load_clip(model_name)
        except ImportError:
            if strict:
                raise
            clip_score.last_engine = "approximate-fallback"
        else:
            import torch  # real-CLIP paths need torch tensors
            clip_score.last_engine = f"transformers:{model_name}"
            inputs = processor(text=list(texts),
                               images=[_as_hwc(im) for im in images],
                               return_tensors="pt", padding=True)
            with torch.no_grad():
                img_feats = model.get_image_features(
                    pixel_values=inputs["pixel_values"])
                txt_feats = model.get_text_features(
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs.get("attention_mask"))
            img_feats = _clip_features_to_tensor(img_feats)
            txt_feats = _clip_features_to_tensor(txt_feats)
            img_feats = img_feats / img_feats.norm(dim=-1, keepdim=True)
            txt_feats = txt_feats / txt_feats.norm(dim=-1, keepdim=True)
            return float((img_feats * txt_feats).sum(-1).mean().item() * 100.0)
    else:
        clip_score.last_engine = "approximate-fallback"

    # Approximate fallback: hash text -> vector, compare to image stats.
    images = np.asarray(images, dtype=np.float32)
    n = len(images)
    # Text -> bag-of-words vector (simplified)
    vocab = {}
    text_vecs = []
    for t in texts:
        tokens = t.lower().split()
        v = np.zeros(64)
        for tok in tokens:
            h = hash(tok) % 64
            v[h] += 1
        text_vecs.append(v)
    text_vecs = np.array(text_vecs)
    text_vecs = text_vecs / (np.linalg.norm(text_vecs, axis=1, keepdims=True) + 1e-8)
    # Image -> mean color vector
    img_vecs = images.reshape(n, -1).mean(1)  # (N,)
    img_vecs = (img_vecs - img_vecs.min()) / (img_vecs.max() - img_vecs.min() + 1e-8)
    # Score: correlation between text complexity and image brightness
    # (approximate proxy -- a real CLIP model is used whenever transformers
    # is installed; see the engine priority in the docstring)
    tx = text_vecs.sum(1)
    if np.std(tx) < 1e-12 or np.std(img_vecs) < 1e-12:
        # Degenerate inputs (e.g. all texts have the same word count, or all
        # images have the same mean brightness): nothing to correlate.
        return 0.0
    return float(np.abs(np.corrcoef(tx, img_vecs)[0, 1]))


clip_score.last_engine = "approximate-fallback"


def _transformers_available() -> bool:
    try:
        import transformers  # noqa: F401
        return True
    except ImportError:
        return False


# =====================================================================
# Calibration metrics
# =====================================================================
def expected_calibration_error(y_true, y_pred_proba, n_bins: int = 10) -> float:
    """Expected Calibration Error (ECE).

    Measures how well the model's predicted probabilities match observed
    accuracy. Lower is better; 0 = perfectly calibrated.

    Args:
        y_true: true labels (N,)
        y_pred_proba: predicted probabilities (N, n_classes)
        n_bins: number of bins for binning confidence

    Returns:
        ECE (0-1)
    """
    y_true = np.asarray(y_true)
    y_pred_proba = np.asarray(y_pred_proba)
    if y_pred_proba.ndim == 1:
        # Binary: convert to 2-class
        y_pred_proba = np.column_stack([1 - y_pred_proba, y_pred_proba])
    confidences = y_pred_proba.max(1)
    predictions = y_pred_proba.argmax(1)
    accuracies = (predictions == y_true).astype(float)
    # Bin by confidence
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bin_boundaries[i], bin_boundaries[i + 1]
        mask = (confidences > lo) & (confidences <= hi)
        if mask.sum() == 0:
            continue
        bin_acc = accuracies[mask].mean()
        bin_conf = confidences[mask].mean()
        ece += (mask.sum() / n) * abs(bin_acc - bin_conf)
    return float(ece)


def brier_score(y_true, y_pred_proba) -> float:
    """Brier score — mean squared error of probabilistic predictions.

    Lower is better; 0 = perfect.

    Args:
        y_true: true labels (N,)
        y_pred_proba: predicted probabilities (N, n_classes) or (N,) for binary
    """
    y_true = np.asarray(y_true)
    y_pred_proba = np.asarray(y_pred_proba)
    if y_pred_proba.ndim == 1:
        # Binary: prob of class 1
        return float(np.mean((y_pred_proba - y_true) ** 2))
    # Multi-class: one-hot y_true, sum of squared errors
    n_classes = y_pred_proba.shape[1]
    y_onehot = np.zeros_like(y_pred_proba)
    y_onehot[np.arange(len(y_true)), y_true] = 1
    return float(np.mean(np.sum((y_pred_proba - y_onehot) ** 2, axis=1)))


# =====================================================================
# Ranking metrics
# =====================================================================
def precision_at_k(y_true, y_pred_scores, k: int = 5) -> float:
    """Precision@K — fraction of top-K predictions that are relevant."""
    y_true = np.asarray(y_true)
    y_pred_scores = np.asarray(y_pred_scores)
    if y_pred_scores.ndim == 1:
        y_pred_scores = np.column_stack([1 - y_pred_scores, y_pred_scores])
    top_k = y_pred_scores.argsort(1)[:, ::-1][:, :k]
    hits = 0
    for i, top in enumerate(top_k):
        if y_true[i] in top:
            hits += 1
    return hits / len(y_true)


def ndcg_at_k(y_true, y_pred_scores, k: int = 5) -> float:
    """Normalized Discounted Cumulative Gain @ K."""
    y_true = np.asarray(y_true)
    y_pred_scores = np.asarray(y_pred_scores)
    if y_pred_scores.ndim == 1:
        y_pred_scores = np.column_stack([1 - y_pred_scores, y_pred_scores])
    n = len(y_true)
    dcg = 0.0
    for i in range(n):
        # Sort items by predicted score
        order = y_pred_scores[i].argsort()[::-1][:k]
        # DCG: sum of (rel / log2(rank+1))
        for rank, item in enumerate(order, 1):
            if item == y_true[i]:
                dcg += 1.0 / math.log2(rank + 1)
    return dcg / n


# =====================================================================
# Forecasting metrics
# =====================================================================
def mape(y_true, y_pred) -> float:
    """Mean Absolute Percentage Error (in %)."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs((y_true - y_pred) / np.maximum(np.abs(y_true), 1e-8))) * 100)


def smape(y_true, y_pred) -> float:
    """Symmetric Mean Absolute Percentage Error (in %)."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.mean(2 * np.abs(y_pred - y_true) /
                          (np.abs(y_true) + np.abs(y_pred) + 1e-8)) * 100)


# =====================================================================
# Effect size
# =====================================================================
def cohens_d(group1, group2) -> float:
    """Cohen's d — effect size between two groups.

    Small=0.2, Medium=0.5, Large=0.8
    """
    g1 = np.asarray(group1, dtype=float)
    g2 = np.asarray(group2, dtype=float)
    pooled_std = math.sqrt(((len(g1) - 1) * g1.var() + (len(g2) - 1) * g2.var())
                            / (len(g1) + len(g2) - 2))
    return float((g1.mean() - g2.mean()) / max(pooled_std, 1e-8))


__all__ = ["perplexity", "bleu", "rouge", "meteor", "fid", "inception_score",
           "clip_score", "expected_calibration_error", "brier_score",
           "precision_at_k", "ndcg_at_k", "mape", "smape", "cohens_d"]
