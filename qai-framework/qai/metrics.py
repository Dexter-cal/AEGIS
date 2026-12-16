"""
qai.metrics -- the public metrics facade documented in the User Manual (Section 11).

BUG-014: the manual documents `qai.metrics` as the metrics entry point, but no
such module existed — `import qai.metrics` raised ModuleNotFoundError, and the
most basic functions (`accuracy`, `precision`, `recall`, `f1_score`,
`mean_squared_error`) were only reachable via `classification_report()` or as a
Model method. This module provides the documented entry point:

- Re-exports every metric from `qai.core.metrics` (single source of truth).
- Adds the missing basic metrics in the same lazy-sklearn style.

Usage:
    import qai.metrics as M
    M.accuracy(y_true, y_pred)
    M.f1_score(y_true, y_pred, average="macro")
    M.roc_auc_score(y_true, y_score)          # forwarded from qai.core.metrics
"""
from __future__ import annotations

from typing import Any

import numpy as np

# Re-export the entire core metric surface so `qai.metrics` is the one-stop facade.
from .core.metrics import (  # noqa: F401
    adjusted_rand_score,
    brier_score,
    brier_score_loss,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    coverage_error,
    davies_bouldin_score,
    det_curve,
    explained_variance_score,
    expected_calibration_error,
    hamming_loss,
    jaccard_score,
    label_ranking_average_precision_score,
    log_loss,
    matthews_corrcoef,
    max_error,
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_log_error,
    median_absolute_error,
    multilabel_confusion_matrix,
    normalized_mutual_info_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
    r2_score,
    silhouette_score,
    zero_one_loss,
)

__all__ = [
    # re-exports from qai.core.metrics
    "adjusted_rand_score", "brier_score", "brier_score_loss", "classification_report",
    "cohen_kappa_score", "confusion_matrix", "coverage_error", "davies_bouldin_score",
    "det_curve", "explained_variance_score", "expected_calibration_error",
    "hamming_loss", "jaccard_score", "label_ranking_average_precision_score",
    "log_loss", "matthews_corrcoef", "max_error", "mean_absolute_error",
    "mean_absolute_percentage_error", "mean_squared_log_error", "median_absolute_error",
    "multilabel_confusion_matrix", "normalized_mutual_info_score",
    "precision_recall_curve", "roc_auc_score", "roc_curve", "r2_score",
    "silhouette_score", "zero_one_loss",
    # new basic metrics (BUG-014)
    "accuracy", "precision", "recall", "f1_score", "f_beta_score",
    "mean_squared_error", "root_mean_squared_error",
]


def _check_lengths(y_true: Any, y_pred: Any) -> tuple:
    y_t = np.asarray(y_true)
    y_p = np.asarray(y_pred)
    if y_t.shape != y_p.shape:
        raise ValueError(
            f"Shape mismatch between y_true {y_t.shape} and y_pred {y_p.shape}"
        )
    return y_t, y_p


def accuracy(y_true: Any, y_pred: Any) -> float:
    """Fraction of exact matches between predictions and ground truth."""
    from sklearn.metrics import accuracy_score as sk_accuracy
    y_t, y_p = _check_lengths(y_true, y_pred)
    return float(sk_accuracy(y_t, y_p))


def precision(y_true: Any, y_pred: Any, average: str = "binary") -> float:
    """Precision: TP / (TP + FP). `average` forwards to sklearn
    (binary|macro|micro|weighted|samples)."""
    from sklearn.metrics import precision_score as sk_precision
    y_t, y_p = _check_lengths(y_true, y_pred)
    return float(sk_precision(y_t, y_p, average=average, zero_division=0))


def recall(y_true: Any, y_pred: Any, average: str = "binary") -> float:
    """Recall: TP / (TP + FN). `average` forwards to sklearn."""
    from sklearn.metrics import recall_score as sk_recall
    y_t, y_p = _check_lengths(y_true, y_pred)
    return float(sk_recall(y_t, y_p, average=average, zero_division=0))


def f1_score(y_true: Any, y_pred: Any, average: str = "binary") -> float:
    """Harmonic mean of precision and recall. `average` forwards to sklearn."""
    from sklearn.metrics import f1_score as sk_f1
    y_t, y_p = _check_lengths(y_true, y_pred)
    return float(sk_f1(y_t, y_p, average=average, zero_division=0))


def f_beta_score(y_true: Any, y_pred: Any, beta: float = 1.0,
                 average: str = "binary") -> float:
    """Weighted F-beta score: beta > 1 weights recall, beta < 1 weights precision."""
    from sklearn.metrics import fbeta_score as sk_fbeta
    y_t, y_p = _check_lengths(y_true, y_pred)
    return float(sk_fbeta(y_t, y_p, beta=beta, average=average, zero_division=0))


def mean_squared_error(y_true: Any, y_pred: Any) -> float:
    """Mean squared error for regression targets.

    NOTE: this function was promised in the `qai.core.metrics` module docstring
    but was never implemented there (BUG-014); it lives in this facade."""
    from sklearn.metrics import mean_squared_error as sk_mse
    return float(sk_mse(y_true, y_pred))


def root_mean_squared_error(y_true: Any, y_pred: Any) -> float:
    """Root mean squared error (sqrt of mean_squared_error)."""
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))
