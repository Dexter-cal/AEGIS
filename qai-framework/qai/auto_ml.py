"""
qai.auto_ml — automatic model selection and hyperparameter optimization.

Tries multiple techniques on your data, evaluates each via cross-validation,
and returns the best model + a comparison report.

Features:
  - auto_train() — one-call auto-ML: try N techniques, pick best
  - compare_techniques() — evaluate multiple techniques side-by-side
  - unsupervised_score() — the ONE numpy clustering scorer (silhouette /
    Davies–Bouldin) behind both runners when y is None
  - suggest_technique() — recommend which technique to try based on data

(The configurable AutoML pipeline with budget/ensemble steps lives in
`qai.automl`, a different module.)

Usage:
    import qai

    # One-call auto-ML
    result = qai.auto_train(X, y, task="classification", time_budget_s=60)
    print(result.best_technique, result.best_score)
    result.best_model.predict(X_new)

    # Detailed comparison
    results = qai.compare_techniques(X, y, techniques=["classifier", "svm", "random_forest"])
    for r in results:
        print(f"{r['technique']:20s} accuracy={r['accuracy']:.3f} time={r['time_s']:.1f}s")
"""
from __future__ import annotations
import os, time, math, copy, warnings
from typing import Any, Dict, List, Optional, Tuple, Union, Callable
from dataclasses import dataclass, field
import numpy as np


# =====================================================================
# Technique suggestions based on data characteristics
# =====================================================================
def suggest_technique(n_samples: int, n_features: int, task: str = "classification",
                       n_classes: int = 2, has_gpu: bool = False) -> List[Dict[str, Any]]:
    """Suggest which techniques to try based on data characteristics.

    Uses ML rules of thumb:
      - Small data (<1000): classical ML (RF, SVM, GB)
      - Medium data (1K-100K): boosted trees + neural nets
      - Large data (>100K): deep learning + boosted trees
      - Text data: transformer
      - Image data: CNN
      - Tabular: gradient boosting (usually wins)

    Returns:
        List of {technique, reason, expected_accuracy, expected_time_s}
    """
    suggestions = []

    if task == "classification":
        # Rule of thumb: for tabular data, gradient boosting usually wins
        if n_samples < 1000:
            suggestions.append({"technique": "random_forest", "reason": "Small data — RF is robust and fast",
                                 "expected_accuracy": "high", "expected_time_s": 1})
            suggestions.append({"technique": "svm", "reason": "Small data — SVM works well with little data",
                                 "expected_accuracy": "high", "expected_time_s": 1})
            suggestions.append({"technique": "gradient_boosting", "reason": "Small data — GB often beats RF",
                                 "expected_accuracy": "high", "expected_time_s": 2})
            suggestions.append({"technique": "classifier", "reason": "Baseline — logistic regression",
                                 "expected_accuracy": "medium", "expected_time_s": 0.1})
        elif n_samples < 100000:
            suggestions.append({"technique": "gradient_boosting", "reason": "Medium data — GB is SOTA for tabular",
                                 "expected_accuracy": "high", "expected_time_s": 5})
            suggestions.append({"technique": "xgboost", "reason": "Medium data — XGBoost is fast and strong",
                                 "expected_accuracy": "high", "expected_time_s": 3})
            suggestions.append({"technique": "random_forest", "reason": "Medium data — RF is a strong baseline",
                                 "expected_accuracy": "high", "expected_time_s": 2})
            if has_gpu:
                suggestions.append({"technique": "neural_network", "reason": "Medium data + GPU — NN can learn complex patterns",
                                     "expected_accuracy": "medium-high", "expected_time_s": 30})
        else:
            suggestions.append({"technique": "xgboost", "reason": "Large data — XGBoost scales well",
                                 "expected_accuracy": "high", "expected_time_s": 30})
            suggestions.append({"technique": "lightgbm", "reason": "Large data — LightGBM is fastest for large data",
                                 "expected_accuracy": "high", "expected_time_s": 10})
            if has_gpu:
                suggestions.append({"technique": "neural_network", "reason": "Large data + GPU — deep learning shines",
                                     "expected_accuracy": "high", "expected_time_s": 300})

    elif task == "regression":
        if n_samples < 1000:
            suggestions.append({"technique": "regression", "reason": "Small data — linear baseline",
                                 "expected_accuracy": "medium", "expected_time_s": 0.1})
            suggestions.append({"technique": "random_forest", "reason": "Small data — RF for regression",
                                 "expected_accuracy": "high", "expected_time_s": 1})
        else:
            suggestions.append({"technique": "gradient_boosting", "reason": "Tabular regression — GB is SOTA",
                                 "expected_accuracy": "high", "expected_time_s": 5})
            suggestions.append({"technique": "xgboost", "reason": "Fast and strong for regression",
                                 "expected_accuracy": "high", "expected_time_s": 3})

    elif task == "clustering":
        suggestions.append({"technique": "kmeans", "reason": "Default clustering — fast and simple",
                             "expected_accuracy": "medium", "expected_time_s": 1})
        suggestions.append({"technique": "gmm", "reason": "Probabilistic clustering — handles overlapping clusters",
                             "expected_accuracy": "medium-high", "expected_time_s": 2})
        suggestions.append({"technique": "dbscan", "reason": "Density-based — finds arbitrary shapes",
                             "expected_accuracy": "medium", "expected_time_s": 2})

    return suggestions


# =====================================================================
# Compare techniques
# =====================================================================
@dataclass
class TechniqueResult:
    """Result of evaluating a single technique."""
    technique: str
    accuracy: float
    time_s: float
    params: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None
    predictions: Optional[List] = None
    metric: Optional[str] = None
    """Which metric produced `accuracy` — e.g. "accuracy",
    "1 - mean_abs_error/std", "silhouette". None only for failed runs."""


# =====================================================================
# Canonical unsupervised scorer (focus-list item 8, v1.8.11)
# =====================================================================
def _pairwise_dist(X: np.ndarray) -> np.ndarray:
    """Euclidean distance matrix via the ||a-b||^2 = |a|^2+|b|^2-2a.b
    identity — one n x n matrix instead of an n x n x d broadcast."""
    sq = (X * X).sum(axis=1)
    D2 = sq[:, None] + sq[None, :] - 2.0 * (X @ X.T)
    np.maximum(D2, 0.0, out=D2)  # kill tiny negatives from float roundoff
    return np.sqrt(D2)


def _silhouette_score(X: np.ndarray, labels: np.ndarray,
                      uniq: np.ndarray) -> float:
    """Mean silhouette coefficient, numpy-only (sklearn-compatible).

    s(i) = (b(i) - a(i)) / max(a(i), b(i)); singleton clusters get 0
    (same convention as sklearn).
    """
    D = _pairwise_dist(X)
    s = np.zeros(len(X))
    for c in uniq:
        idx = np.flatnonzero(labels == c)
        if len(idx) == 1:
            s[idx[0]] = 0.0
            continue
        # a(i): mean distance to the other points of the same cluster
        a = D[np.ix_(idx, idx)].sum(axis=1) / (len(idx) - 1)
        # b(i): smallest mean distance to any other cluster
        b = np.full(len(idx), np.inf)
        for c2 in uniq:
            if c2 == c:
                continue
            jdx = np.flatnonzero(labels == c2)
            np.minimum(b, D[np.ix_(idx, jdx)].mean(axis=1), out=b)
        denom = np.maximum(a, b)
        s[idx] = np.divide(b - a, denom, out=np.zeros_like(a),
                           where=denom > 0)
    return float(s.mean())


def _davies_bouldin(X: np.ndarray, labels: np.ndarray,
                    uniq: np.ndarray) -> float:
    """Davies–Bouldin index, numpy-only. Lower = better separation."""
    members = [np.flatnonzero(labels == c) for c in uniq]
    centroids = np.array([X[m].mean(axis=0) for m in members])
    # S_i: mean distance from cluster points to their centroid
    S = np.array([
        np.sqrt(((X[m] - centroids[i]) ** 2).sum(axis=1)).mean()
        if len(m) else 0.0
        for i, m in enumerate(members)
    ])
    M = _pairwise_dist(centroids)  # inter-centroid distances
    k = len(uniq)
    R = np.zeros((k, k))
    for i in range(k):
        for j in range(k):
            if i == j:
                continue
            R[i, j] = (S[i] + S[j]) / M[i, j] if M[i, j] > 0 else np.inf
    return float(np.mean(np.max(R, axis=1)))


def unsupervised_score(X, labels, max_samples: int = 1000) -> Tuple[float, str]:
    """Score a clustering with the most informative numpy metric available.

    THE canonical unsupervised scorer: the single implementation behind
    `compare_techniques(..., y=None)` and `auto_train(..., y=None)` —
    and directly callable for your own cluster evaluations.

    Metric selection (the name is recorded in `TechniqueResult.metric`):
      - "silhouette" — 2 <= n_clusters <= n_samples - 1. Range [-1, 1],
        higher = better separated. The standard general-purpose choice.
      - "1/(1+davies_bouldin)" — n_clusters == n_samples (every point its
        own cluster, where silhouette is undefined). Higher = better.
      - "none (single cluster)" — everything got the same label; no
        separation information exists. Returns 0.0.

    Noise labels (e.g. DBSCAN's -1) are treated as their own cluster.
    Pairwise-distance metrics are O(n^2): inputs larger than `max_samples`
    are deterministically subsampled with an even stride.

    Args:
        X: data the labels were produced from.
        labels: predicted cluster label per sample.
        max_samples: cap for the O(n^2) computation.

    Returns:
        (score, metric_name) — score is always "higher is better".
    """
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    labels = np.asarray(labels)
    if len(X) > max_samples:
        idx = np.linspace(0, len(X) - 1, max_samples).astype(int)
        X, labels = X[idx], labels[idx]
    uniq = np.unique(labels)
    n, k = len(X), len(uniq)
    if k < 2:
        return 0.0, "none (single cluster)"
    if k >= n:  # every point its own cluster: silhouette undefined
        return 1.0 / (1.0 + _davies_bouldin(X, labels, uniq)), \
            "1/(1+davies_bouldin)"
    return _silhouette_score(X, labels, uniq), "silhouette"


def compare_techniques(X, y=None, techniques: Optional[List[str]] = None,
                       task: str = "classification",
                       test_size: float = 0.2,
                       verbose: bool = True) -> List[TechniqueResult]:
    """Evaluate multiple techniques on the same data and compare.

    Args:
        X: input data
        y: labels (None for unsupervised)
        techniques: list of technique names to try (None = auto-select)
        task: "classification" or "regression"
        test_size: fraction of data for testing
        verbose: if True, print progress

    Returns:
        List of TechniqueResult sorted by accuracy (descending)

    Example:
        >>> results = qai.compare_techniques(X, y, techniques=["classifier", "svm", "random_forest"])
        >>> for r in results:
        ...     print(f"{r.technique:20s} acc={r.accuracy:.3f} time={r.time_s:.1f}s")
    """
    import qai
    X = np.asarray(X)
    if y is not None:
        y = np.asarray(y)

    # Auto-select techniques if not specified
    if techniques is None:
        has_gpu = False
        try:
            from .cuda_kernels import get_hardware_detector
            has_gpu = any(d.device_type == "cuda" for d in get_hardware_detector().get_all_devices())
        except Exception:
            pass
        suggestions = suggest_technique(len(X), X.shape[1] if X.ndim > 1 else 1,
                                          task, has_gpu=has_gpu)
        techniques = [s["technique"] for s in suggestions]

    # Split data
    n = len(X)
    split = int(n * (1 - test_size))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = (y[:split], y[split:]) if y is not None else (None, None)

    results = []
    for tech_name in techniques:
        if verbose:
            print(f"  trying {tech_name}...", end=" ", flush=True)
        t0 = time.time()
        try:
            # Build and train
            kwargs = {}
            if tech_name in ("random_forest", "extra_trees"):
                kwargs["n_estimators"] = 20  # fast for comparison
            elif tech_name in ("gradient_boosting", "adaboost"):
                kwargs["n_estimators"] = 20
            elif tech_name == "neural_network":
                kwargs["hidden_dim"] = 16
                kwargs["epochs"] = 5

            m = qai.build(technique=tech_name, **kwargs)

            if y_train is not None:
                m.train(X_train, y_train, verbose=False)
            else:
                m.train(X_train, verbose=False)

            # Evaluate
            metric = ("accuracy" if task == "classification"
                      else "1 - mean_abs_error/std")
            if y_test is not None:
                preds = [m.predict(X_test[i]) for i in range(len(X_test))]
                if task == "classification":
                    accuracy = sum(1 for p, t in zip(preds, y_test) if p == t) / max(len(y_test), 1)
                else:
                    accuracy = 1.0 - np.mean(np.abs(np.array(preds) - y_test)) / max(np.std(y_test), 1e-8)
            else:
                # Unsupervised — real numpy clustering score (v1.8.11),
                # no longer a 0.0 placeholder. Clustering metrics are
                # intrinsic, so score the labels over the FULL dataset:
                # the sequential split may contain only one cluster.
                preds = [m.predict(X[i]) for i in range(len(X))]
                accuracy, metric = unsupervised_score(X, preds)

            elapsed = time.time() - t0
            result = TechniqueResult(
                technique=tech_name, accuracy=float(accuracy),
                time_s=elapsed, params=kwargs,
                predictions=preds, metric=metric,
            )
            if verbose:
                print(f"accuracy={accuracy:.3f} time={elapsed:.1f}s")
        except Exception as e:
            elapsed = time.time() - t0
            result = TechniqueResult(
                technique=tech_name, accuracy=0.0,
                time_s=elapsed, error=str(e)[:100],
            )
            if verbose:
                print(f"FAIL: {str(e)[:50]}")
        results.append(result)

    # Sort by accuracy (descending)
    results.sort(key=lambda r: -r.accuracy)
    return results


# =====================================================================
# Auto-ML
# =====================================================================
@dataclass
class AutoMLResult:
    """Result of an auto-ML run."""
    best_model: Any
    best_technique: str
    best_score: float
    all_results: List[TechniqueResult] = field(default_factory=list)
    total_time_s: float = 0.0
    n_techniques_tried: int = 0
    n_samples: int = 0
    n_features: int = 0
    task: str = ""

    def summary(self) -> str:
        """Generate a human-readable summary.

        The score column is named after the metric the run actually used
        (all results agreeing), so unsupervised runs say "Silhouette"
        instead of a dishonest "Accuracy".
        """
        _pretty = {
            "accuracy": "Accuracy",
            "1 - mean_abs_error/std": "1-MAE/Std",
            "silhouette": "Silhouette",
            "1/(1+davies_bouldin)": "1/(1+Davies-Bouldin)",
            "none (single cluster)": "No-Separation",
        }
        metrics = {r.metric for r in self.all_results if r.metric}
        col = _pretty.get(metrics.pop(), "Accuracy") if len(metrics) == 1 \
            else "Accuracy"
        lines = [
            "=" * 60,
            "Auto-ML Results",
            "=" * 60,
            f"Data: {self.n_samples} samples, {self.n_features} features",
            f"Task: {self.task}",
            f"Techniques tried: {self.n_techniques_tried}",
            f"Total time: {self.total_time_s:.1f}s",
            "",
            f"{'Technique':<25} {col:>10} {'Time':>8}",
            "-" * 45,
        ]
        for r in self.all_results:
            err = f" (error: {r.error[:30]})" if r.error else ""
            lines.append(f"{r.technique:<25} {r.accuracy:>10.3f} {r.time_s:>7.1f}s{err}")
        lines.append("-" * 45)
        lines.append(f"\nWinner: {self.best_technique} ({col.lower()}={self.best_score:.3f})")
        lines.append("=" * 60)
        return "\n".join(lines)


def auto_train(X, y=None, task: str = "classification",
               techniques: Optional[List[str]] = None,
               time_budget_s: float = 60,
               test_size: float = 0.2,
               verbose: bool = True) -> AutoMLResult:
    """Automatically try multiple techniques and return the best model.

    This is the one-call auto-ML: give it data, get back the best model.

    Args:
        X: input data
        y: labels (None for unsupervised)
        task: "classification", "regression", or "clustering"
        techniques: list of techniques to try (None = auto-select)
        time_budget_s: max time to spend (default 60s)
        test_size: fraction of data for testing
        verbose: if True, print progress

    Returns:
        AutoMLResult with best_model, best_technique, best_score, and all results

    Example:
        >>> result = qai.auto_train(X, y, task="classification")
        >>> print(result.summary())
        >>> result.best_model.predict(X_new)
    """
    import qai
    X = np.asarray(X)
    if y is not None:
        y = np.asarray(y)

    # Auto-select techniques
    if techniques is None:
        has_gpu = False
        try:
            from .cuda_kernels import get_hardware_detector
            has_gpu = any(d.device_type == "cuda" for d in get_hardware_detector().get_all_devices())
        except Exception:
            pass
        suggestions = suggest_technique(
            len(X), X.shape[1] if X.ndim > 1 else 1, task, has_gpu=has_gpu)
        techniques = [s["technique"] for s in suggestions]

    if verbose:
        print(f"[qai.auto_train] trying {len(techniques)} techniques: {techniques}")
        print(f"  data: {len(X)} samples, {X.shape[1] if X.ndim > 1 else 1} features")
        print(f"  time budget: {time_budget_s}s")

    t_start = time.time()
    results = []
    best_model = None
    best_score = -1
    best_tech = ""

    for tech_name in techniques:
        if time.time() - t_start > time_budget_s:
            if verbose:
                print(f"  time budget exceeded, stopping")
            break

        if verbose:
            print(f"  trying {tech_name}...", end=" ", flush=True)
        t0 = time.time()
        try:
            kwargs = {}
            if tech_name in ("random_forest", "extra_trees"):
                kwargs["n_estimators"] = 20
            elif tech_name in ("gradient_boosting", "adaboost"):
                kwargs["n_estimators"] = 20
            elif tech_name == "neural_network":
                kwargs["hidden_dim"] = 16
                kwargs["epochs"] = 5

            m = qai.build(technique=tech_name, **kwargs)

            # Split data
            n = len(X)
            split = int(n * (1 - test_size))
            X_train, X_test = X[:split], X[split:]
            y_train, y_test = (y[:split], y[split:]) if y is not None else (None, None)

            if y_train is not None:
                m.train(X_train, y_train, verbose=False)
            else:
                m.train(X_train, verbose=False)

            # Evaluate
            metric = ("accuracy" if task == "classification"
                      else "1 - mean_abs_error/std")
            if y_test is not None:
                preds = [m.predict(X_test[i]) for i in range(len(X_test))]
                if task == "classification":
                    score = sum(1 for p, t in zip(preds, y_test) if p == t) / max(len(y_test), 1)
                else:
                    score = 1.0 - np.mean(np.abs(np.array(preds) - y_test)) / max(np.std(y_test), 1e-8)
            else:
                # Unsupervised — real numpy clustering score (v1.8.11),
                # no longer a flat 0.0. Clustering metrics are intrinsic:
                # score the labels over the FULL dataset, not the split
                # (which may contain only one cluster).
                preds = [m.predict(X[i]) for i in range(len(X))]
                score, metric = unsupervised_score(X, preds)

            elapsed = time.time() - t0
            result = TechniqueResult(technique=tech_name, accuracy=float(score),
                                       time_s=elapsed, params=kwargs,
                                       metric=metric)
            results.append(result)

            if score > best_score:
                best_score = score
                best_model = m
                best_tech = tech_name

            if verbose:
                print(f"accuracy={score:.3f} time={elapsed:.1f}s")
        except Exception as e:
            elapsed = time.time() - t0
            result = TechniqueResult(technique=tech_name, accuracy=0.0,
                                       time_s=elapsed, error=str(e)[:100])
            results.append(result)
            if verbose:
                print(f"FAIL: {str(e)[:50]}")

    total_time = time.time() - t_start
    if verbose and best_model:
        print(f"\n[qai.auto_train] best: {best_tech} (accuracy={best_score:.3f})")

    return AutoMLResult(
        best_model=best_model,
        best_technique=best_tech,
        best_score=best_score,
        all_results=results,
        total_time_s=total_time,
        n_techniques_tried=len(results),
        n_samples=len(X),
        n_features=X.shape[1] if X.ndim > 1 else 1,
        task=task,
    )


__all__ = ["suggest_technique", "compare_techniques", "auto_train",
           "unsupervised_score", "AutoMLResult", "TechniqueResult"]
