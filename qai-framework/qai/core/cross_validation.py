"""
qai.core.cross_validation -- Section 99/112: cross-validation as a real
defense against "did I just get a lucky train/test split." Genuinely
re-trains a fresh model per fold (not the same model re-evaluated), since
reusing one already-trained model across folds would silently leak
information between folds -- a real, easy-to-get-wrong detail.
"""
from __future__ import annotations
import numpy as np


def k_fold_split(n_samples: int, k: int, seed: int = 42):
    """Returns k (train_indices, test_indices) pairs, genuinely
    non-overlapping and covering every sample exactly once as test data."""
    rng = np.random.RandomState(seed)
    indices = rng.permutation(n_samples)
    fold_sizes = np.full(k, n_samples // k, dtype=int)
    fold_sizes[: n_samples % k] += 1  # distribute the remainder fairly

    folds = []
    current = 0
    for size in fold_sizes:
        folds.append(indices[current: current + size])
        current += size

    splits = []
    for i in range(k):
        test_idx = folds[i]
        train_idx = np.concatenate([folds[j] for j in range(k) if j != i])
        splits.append((train_idx, test_idx))
    return splits


def cross_validate(build_fn, X, y, k=5, seed=42, verbose=True):
    """build_fn: a zero-arg function returning a FRESH, untrained model
    each call -- critical, since reusing one trained model across folds
    would defeat the entire point of cross-validation.

    Auto-detects regression vs. classification:
      - If y is integer-valued (all `float(y) == int(y)`), uses accuracy.
      - Otherwise (continuous regression target), uses R^2 and reports
        both `fold_r2` and `fold_accuracies` (the latter is 0 for every
        fold under regression, kept for backward compatibility but no
        longer the headline metric).

    The previous implementation always used
    ``accuracy = mean(preds == y[test])``, which for a regression target
    is essentially always 0.0 (floating-point predictions rarely exactly
    equal the true value) — even for a perfect fit. That made
    cross_validate silently useless for regression.
    """
    X = np.asarray(X)
    # Handle string labels: convert to integer-encoded labels for
    # classification. The previous implementation did np.asarray(y,
    # dtype=float) which crashed on string labels like "Iris-setosa".
    y = np.asarray(y)
    if y.dtype.kind in ("U", "S", "O"):
        # String labels — encode as integers for cross-validation
        _classes = np.unique(y)
        _label_map = {c: i for i, c in enumerate(_classes)}
        y = np.array([_label_map[v] for v in y], dtype=np.int64)
    else:
        y = y.astype(float)
    splits = k_fold_split(len(X), k, seed=seed)
    fold_accuracies = []
    fold_r2 = []

    # Detect regression vs. classification. Three signals, in order:
    #   1. If the model's technique name is 'regression' (or starts with
    #      'regression'), it's a regression task. If it's 'classifier' or
    #      similar, it's classification.
    #   2. Otherwise, if y has a non-integer value, it's regression.
    #   3. Otherwise, if y has <= 20 unique values, treat as classification;
    #      if more, treat as regression (regression on integer targets like
    #      "number of items sold" is common).
    # The previous implementation always used accuracy, which for a
    # regression target is essentially always 0.0 — even for a perfect fit.
    _REGRESSION_NAMES = frozenset({
        "regression", "linear_regression", "ridge", "lasso", "polynomial",
        "time_series", "svr", "decision_tree_regressor",
        "random_forest_regressor",
    })

    def _is_regression_task(model, y):
        if hasattr(model, "technique"):
            tname = (getattr(model.technique, "name", "") or "").lower()
            if tname in _REGRESSION_NAMES or "regress" in tname:
                return True
            if "classif" in tname:
                return False
        if not np.all(np.equal(np.mod(y, 1), 0)):
            return True  # non-integer values → regression
        return len(np.unique(y)) > 20

    # Probe the first model to decide task type.
    probe_model = build_fn()
    is_regression = _is_regression_task(probe_model, y)

    for fold_num, (train_idx, test_idx) in enumerate(splits):
        model = build_fn()  # a genuinely fresh model, not the same one reused
        model.train(X[train_idx], y[train_idx], verbose=False)
        preds = model.predict(X[test_idx])
        preds = np.asarray(preds, dtype=float)

        if is_regression:
            # R^2 = 1 - SS_res / SS_tot. 1.0 is a perfect fit, 0.0 is
            # "predict the mean", negative is worse than the mean.
            ss_res = float(np.sum((y[test_idx] - preds) ** 2))
            ss_tot = float(np.sum((y[test_idx] - np.mean(y[test_idx])) ** 2))
            r2 = 1.0 - (ss_res / max(ss_tot, 1e-12))
            fold_r2.append(r2)
            fold_accuracies.append(0.0)  # backward-compat field
            if verbose:
                print(f"[qai] fold {fold_num + 1}/{k}: {len(train_idx)} train, "
                      f"{len(test_idx)} test, r2={r2:.4f}")
        else:
            accuracy = float(np.mean(preds == y[test_idx]))
            fold_accuracies.append(accuracy)
            fold_r2.append(0.0)
            if verbose:
                print(f"[qai] fold {fold_num + 1}/{k}: {len(train_idx)} train, "
                      f"{len(test_idx)} test, accuracy={accuracy:.4f}")

    result = {
        "fold_accuracies": fold_accuracies,
        "mean_accuracy": float(np.mean(fold_accuracies)),
        "std_accuracy": float(np.std(fold_accuracies)),
    }
    if is_regression:
        result["fold_r2"] = fold_r2
        result["mean_r2"] = float(np.mean(fold_r2))
        result["std_r2"] = float(np.std(fold_r2))
        result["task_type"] = "regression"
    else:
        result["task_type"] = "classification"
    return result
