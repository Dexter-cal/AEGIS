"""
Data preprocessing, scaling, encoding, missing-value handling, and automated cleaning utilities for qai.
"""

from __future__ import annotations
import numpy as np
try:
    import pandas as pd
except ImportError:
    pd = None
from typing import Tuple, Optional, Any, Callable, List, Dict, Union

class StandardScaler:
    """Scales features by removing the mean and scaling to unit variance.

    For each feature column, computes mean and std during fit(), then
    transform() subtracts the mean and divides by std:

        X_scaled = (X - mean) / std

    This puts each feature on approximately the same scale (mean=0,
    std=1), which is important for gradient-based models (neural nets,
    SVMs) and distance-based models (KNN, KMeans).

    NaN handling: by default, raises ``ValueError`` if any NaN is present
    in the fit input. This matches scikit-learn's behavior — a single NaN
    in a column would otherwise make ``np.mean`` return NaN for that
    column, and then ``transform`` would silently propagate NaN to every
    value in the column (even the non-NaN ones). Pass ``allow_nan=True``
    to use ``np.nanmean`` / ``np.nanstd`` instead, which ignores NaN.

    Args:
        allow_nan: (bool, default False) If True, NaN values in the fit
            data are ignored (using nanmean/nanstd). If False, raises
            ValueError when NaN is present.

    Attributes (after fit):
        mean_: (n_features,) array — per-feature mean.
        scale_: (n_features,) array — per-feature std.

    Example:
        >>> scaler = qai.StandardScaler()
        >>> scaler.fit(X_train)
        >>> X_train_scaled = scaler.transform(X_train)
        >>> X_test_scaled = scaler.transform(X_test)
    """
    def __init__(self, allow_nan: bool = False):
        self.mean_ = None
        self.scale_ = None
        self.allow_nan = allow_nan

    def fit(self, X, y=None):
        # `y` accepted (and ignored) for sklearn-pipeline compatibility
        X = np.asarray(X, dtype=float)
        if not self.allow_nan and np.isnan(X).any():
            bad_cols = np.where(np.isnan(X).any(axis=0))[0].tolist()
            raise ValueError(
                f"[WHAT] StandardScaler.fit() input contains NaN values\n"
                f"[WHY] A single NaN in a column makes np.mean return NaN "
                f"for the WHOLE column, which then poisons every value in "
                f"that column on transform(). The previous implementation "
                f"silently propagated this NaN.\n"
                f"[FIX] Either impute NaN values first (qai.SimpleImputer), "
                f"or pass allow_nan=True to ignore NaN values in the fit "
                f"statistics. Columns with NaN: {bad_cols}"
            )
        if self.allow_nan:
            self.mean_ = np.nanmean(X, axis=0)
            self.scale_ = np.nanstd(X, axis=0)
        else:
            self.mean_ = np.mean(X, axis=0)
            self.scale_ = np.std(X, axis=0)
        # Avoid division by zero (constant columns). Also avoid NaN
        # propagating from a fully-NaN column under allow_nan=True —
        # nanstd returns NaN there, which we replace with 1.
        self.scale_ = np.where(
            (self.scale_ == 0.0) | np.isnan(self.scale_), 1.0, self.scale_
        )
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        if self.mean_ is None or self.scale_ is None:
            raise RuntimeError("[WHAT] StandardScaler not fitted\n[WHY] fit() or fit_transform() must be called first\n[FIX] Call scaler.fit(X) before scaler.transform(X)")
        return (X - self.mean_) / self.scale_

    def fit_transform(self, X):
        return self.fit(X).transform(X)


class LabelEncoder:
    """Encodes categorical labels into numeric integers and decodes them back."""
    def __init__(self):
        self.classes_ = None
        self._mapping = {}
        self._inverse = {}

    def fit(self, y):
        unique_labels = sorted(list(set(y)))
        self.classes_ = unique_labels
        self._mapping = {label: idx for idx, label in enumerate(unique_labels)}
        self._inverse = {idx: label for idx, label in enumerate(unique_labels)}
        return self

    def transform(self, y):
        if self.classes_ is None:
            raise RuntimeError("[WHAT] LabelEncoder not fitted\n[WHY] fit() must be called first\n[FIX] Call encoder.fit(y) before encoder.transform(y)")
        return np.array([self._mapping[item] for item in y])

    def fit_transform(self, y):
        return self.fit(y).transform(y)

    def inverse_transform(self, y_encoded):
        if self.classes_ is None:
            raise RuntimeError("[WHAT] LabelEncoder not fitted\n[WHY] fit() must be called first\n[FIX] Call encoder.fit(y) before encoder.inverse_transform(y)")
        return [self._inverse[idx] for idx in y_encoded]


class SimpleImputer:
    """Imputes missing values (np.nan) with column mean or median.

    For each column, computes the fill value (mean or median of non-NaN
    entries) during fit(), then transform() replaces NaN with that value.

    Args:
        strategy: (str) Imputation strategy:
            - "mean": replace NaN with the column mean (default)
            - "median": replace NaN with the column median
            (More robust to outliers than mean.)

    Attributes (after fit):
        fill_values_: (n_features,) array — per-column fill value.

    Example:
        >>> imputer = qai.SimpleImputer(strategy='median')
        >>> imputer.fit(X_train)
        >>> X_train_clean = imputer.transform(X_train)
        >>> X_test_clean = imputer.transform(X_test)
    """
    def __init__(self, strategy="mean"):
        if strategy not in ("mean", "median"):
            raise ValueError("[WHAT] Invalid imputer strategy\n[WHY] Strategy must be 'mean' or 'median'\n[FIX] Pass strategy='mean' or strategy='median'")
        self.strategy = strategy
        self.fill_values_ = None

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        fill_vals = []
        for col_idx in range(X.shape[1]):
            col = X[:, col_idx]
            valid_vals = col[~np.isnan(col)]
            if len(valid_vals) == 0:
                fill_vals.append(0.0)
            elif self.strategy == "mean":
                fill_vals.append(np.mean(valid_vals))
            else:
                fill_vals.append(np.median(valid_vals))
        self.fill_values_ = np.array(fill_vals)
        return self

    def transform(self, X):
        X = np.array(X, dtype=float, copy=True)
        if self.fill_values_ is None:
            raise RuntimeError("[WHAT] SimpleImputer not fitted\n[WHY] fit() must be called first\n[FIX] Call imputer.fit(X) before imputer.transform(X)")
        for col_idx in range(X.shape[1]):
            nan_mask = np.isnan(X[:, col_idx])
            X[nan_mask, col_idx] = self.fill_values_[col_idx]
        return X

    def fit_transform(self, X):
        return self.fit(X).transform(X)


def clean_dataset(X, y=None, impute_strategy="mean", scale=True):
    """Automated dataset cleaning: handles missing values, encodes labels, and scales features in one call."""
    if not isinstance(X, (list, np.ndarray)):
        raise TypeError("[WHAT] Invalid input type\n[WHY] clean_dataset() expects a list or numpy array\n[FIX] Convert your input to a list or np.array first")

    X_arr = np.asarray(X, dtype=float)
    if np.isnan(X_arr).any():
        imputer = SimpleImputer(strategy=impute_strategy)
        X_arr = imputer.fit_transform(X_arr)

    if scale:
        scaler = StandardScaler()
        X_arr = scaler.fit_transform(X_arr)

    y_arr = None
    if y is not None:
        if isinstance(y[0], str):
            encoder = LabelEncoder()
            y_arr = encoder.fit_transform(y)
        else:
            y_arr = np.asarray(y)

    return (X_arr, y_arr) if y is not None else X_arr


class PolynomialFeatures:
    """Generates polynomial and interaction feature combinations."""
    def __init__(self, degree=2, include_bias=False):
        from sklearn.preprocessing import PolynomialFeatures as SKPoly
        self.degree = degree
        self.include_bias = include_bias
        self.model = SKPoly(degree=degree, include_bias=include_bias)

    def fit_transform(self, X):
        X_arr = np.asarray(X, dtype=float)
        return self.model.fit_transform(X_arr)

    def transform(self, X):
        X_arr = np.asarray(X, dtype=float)
        return self.model.transform(X_arr)


class MinMaxScaler:
    """Transforms features by scaling each feature to a given range [0, 1]."""
    def __init__(self, feature_range=(0, 1)):
        from sklearn.preprocessing import MinMaxScaler as SKMinMax
        self.model = SKMinMax(feature_range=feature_range)

    def fit_transform(self, X):
        return self.model.fit_transform(np.asarray(X, dtype=float))

    def transform(self, X):
        return self.model.transform(np.asarray(X, dtype=float))


class RobustScaler:
    """Scales features using statistics that are robust to outliers."""
    def __init__(self):
        from sklearn.preprocessing import RobustScaler as SKRobust
        self.model = SKRobust()

    def fit_transform(self, X):
        return self.model.fit_transform(np.asarray(X, dtype=float))

    def transform(self, X):
        return self.model.transform(np.asarray(X, dtype=float))


class Normalizer:
    """Normalizes samples individually to unit norm (L2 by default)."""
    def __init__(self, norm="l2"):
        from sklearn.preprocessing import Normalizer as SKNorm
        self.model = SKNorm(norm=norm)

    def fit_transform(self, X):
        return self.model.fit_transform(np.asarray(X, dtype=float))

    def transform(self, X):
        return self.model.transform(np.asarray(X, dtype=float))


class OneHotEncoder:
    """Encodes categorical integer features as a one-hot numeric array.

    Each unique value in a categorical column becomes a new binary
    column. For example, a 'color' column with values ['red', 'green',
    'blue'] becomes three columns: 'color_red', 'color_green',
    'color_blue', each 0 or 1.

    Args:
        sparse_output: (bool, default False) If True, returns a sparse
            matrix (memory-efficient for high-cardinality features).
            If False, returns a dense numpy array.

    Example:
        >>> enc = qai.OneHotEncoder()
        >>> X_encoded = enc.fit_transform([['cat'], ['dog'], ['cat']])
        >>> # X_encoded.shape == (3, 2)  — 2 unique values
    """
    def __init__(self, sparse_output=False):
        from sklearn.preprocessing import OneHotEncoder as SKOHE
        self.model = SKOHE(sparse_output=sparse_output)

    def fit_transform(self, X):
        return self.model.fit_transform(np.asarray(X))

    def transform(self, X):
        return self.model.transform(np.asarray(X))


class Binarizer:
    """Binarizes data (set feature values to 0 or 1) according to a threshold."""
    def __init__(self, threshold=0.0):
        from sklearn.preprocessing import Binarizer as SKBin
        self.model = SKBin(threshold=threshold)

    def fit_transform(self, X):
        return self.model.fit_transform(np.asarray(X, dtype=float))

    def transform(self, X):
        return self.model.transform(np.asarray(X, dtype=float))


class VarianceThreshold:
    """Feature selector that removes all low-variance features."""
    def __init__(self, threshold: float = 0.0):
        self.threshold = threshold
        self.variances_ = None
        self.selected_indices_ = None

    def fit(self, X: Any, y: Any = None) -> "VarianceThreshold":
        X_arr = np.array(X)
        self.variances_ = np.var(X_arr, axis=0)
        self.selected_indices_ = np.where(self.variances_ > self.threshold)[0]
        return self

    def transform(self, X: Any) -> np.ndarray:
        X_arr = np.array(X)
        if self.selected_indices_ is None:
            raise RuntimeError("[WHAT] VarianceThreshold not fitted\n[WHY] fit() must be called first\n[FIX] Call vt.fit(X) before vt.transform(X)")
        if len(self.selected_indices_) == 0:
            return np.empty((X_arr.shape[0], 0))
        return X_arr[:, self.selected_indices_]

    def fit_transform(self, X: Any, y: Any = None) -> np.ndarray:
        return self.fit(X, y).transform(X)


class SelectKBest:
    """Select features according to the k highest scores."""
    def __init__(self, k: int = 10):
        self.k = k
        self.scores_ = None
        self.selected_indices_ = None

    def fit(self, X: Any, y: Any) -> "SelectKBest":
        X_arr = np.array(X)
        y_arr = np.array(y)
        n_features = X_arr.shape[1]
        scores = []
        for col in range(n_features):
            corr = np.corrcoef(X_arr[:, col], y_arr)[0, 1] if X_arr.shape[0] > 1 else 0.0
            scores.append(abs(corr) if not np.isnan(corr) else 0.0)
        self.scores_ = np.array(scores)
        top_k = min(self.k, n_features)
        self.selected_indices_ = np.argsort(self.scores_)[-top_k:]
        return self

    def transform(self, X: Any) -> np.ndarray:
        X_arr = np.array(X)
        if self.selected_indices_ is None:
            raise RuntimeError("[WHAT] SelectKBest not fitted\n[WHY] fit() must be called first\n[FIX] Call skb.fit(X, y) before skb.transform(X)")
        return X_arr[:, self.selected_indices_]

    def fit_transform(self, X: Any, y: Any) -> np.ndarray:
        return self.fit(X, y).transform(X)


class MaxAbsScaler:
    """Scale each feature by its maximum absolute value."""
    def __init__(self):
        self.max_abs_ = None

    def fit(self, X: Any, y: Any = None) -> "MaxAbsScaler":
        X_arr = np.array(X, dtype=float)
        self.max_abs_ = np.max(np.abs(X_arr), axis=0)
        self.max_abs_[self.max_abs_ == 0] = 1.0
        return self

    def transform(self, X: Any) -> np.ndarray:
        if self.max_abs_ is None:
            raise RuntimeError("[WHAT] MaxAbsScaler not fitted\n[WHY] fit() must be called first\n[FIX] Call scaler.fit(X) before scaler.transform(X)")
        return np.array(X, dtype=float) / self.max_abs_

    def fit_transform(self, X: Any, y: Any = None) -> np.ndarray:
        return self.fit(X, y).transform(X)


class OrdinalEncoder:
    """Encode categorical features as integer arrays."""
    def __init__(self):
        self.categories_ = []

    def fit(self, X: Any, y: Any = None) -> "OrdinalEncoder":
        X_arr = np.array(X, dtype=object)
        self.categories_ = [np.unique(X_arr[:, col]) for col in range(X_arr.shape[1])]
        return self

    def transform(self, X: Any) -> np.ndarray:
        X_arr = np.array(X, dtype=object)
        if not self.categories_:
            raise RuntimeError("[WHAT] OrdinalEncoder not fitted\n[WHY] fit() must be called first\n[FIX] Call encoder.fit(X) before encoder.transform(X)")
        out = np.zeros(X_arr.shape, dtype=int)
        for col in range(X_arr.shape[1]):
            mapping = {val: idx for idx, val in enumerate(self.categories_[col])}
            out[:, col] = [mapping.get(val, 0) for val in X_arr[:, col]]
        return out

    def fit_transform(self, X: Any, y: Any = None) -> np.ndarray:
        return self.fit(X, y).transform(X)


class TargetEncoder:
    """Target encoding for categorical features based on mean target value.

    Transparently uses the C-accelerated ``target_encode_column`` from
    ``qai.cbridge_ml`` when available (5-10x faster for high-cardinality
    features). Falls back to the pure-Python per-category loop if the C
    backend is unavailable.
    """
    def __init__(self, smooth: float = 1.0):
        self.smooth = smooth
        self.mappings_ = []

    def fit(self, X: Any, y: Any) -> "TargetEncoder":
        X_arr = np.array(X, dtype=object)
        y_arr = np.array(y, dtype=float)
        self.mappings_ = []

        # Try the C-accelerated version (5-10x faster).
        try:
            from ..cbridge_ml import target_encode_column
            for col in range(X_arr.shape[1]):
                encoded, mapping = target_encode_column(
                    X_arr[:, col], y_arr, smoothing=self.smooth)
                # Store the mapping (keyed by the ORIGINAL value, not str).
                # The C version stringifies, so we need to map back.
                raw_mapping = {}
                for i, val in enumerate(X_arr[:, col]):
                    key = str(val)
                    if key in mapping:
                        raw_mapping[val] = mapping[key]
                self.mappings_.append(raw_mapping)
            return self
        except Exception:
            pass

        # Python fallback: per-category mean loop.
        global_mean = np.mean(y_arr)
        for col in range(X_arr.shape[1]):
            mapping = {}
            uniques, counts = np.unique(X_arr[:, col], return_counts=True)
            for val, count in zip(uniques, counts):
                cat_mean = np.mean(y_arr[X_arr[:, col] == val])
                smoothed = (count * cat_mean + self.smooth * global_mean) / (count + self.smooth)
                mapping[val] = smoothed
            self.mappings_.append(mapping)
        return self

    def transform(self, X: Any) -> np.ndarray:
        X_arr = np.array(X, dtype=object)
        if not self.mappings_:
            raise RuntimeError("[WHAT] TargetEncoder not fitted\n[WHY] fit() must be called first\n[FIX] Call encoder.fit(X, y) before encoder.transform(X)")
        out = np.zeros(X_arr.shape, dtype=float)
        for col in range(X_arr.shape[1]):
            out[:, col] = [self.mappings_[col].get(val, 0.0) for val in X_arr[:, col]]
        return out

    def fit_transform(self, X: Any, y: Any) -> np.ndarray:
        return self.fit(X, y).transform(X)


class KBinsDiscretizer:
    """Bin continuous data into k discrete intervals."""
    def __init__(self, n_bins: int = 5):
        self.n_bins = n_bins
        self.bin_edges_ = []

    def fit(self, X: Any, y: Any = None) -> "KBinsDiscretizer":
        X_arr = np.array(X, dtype=float)
        self.bin_edges_ = []
        for col in range(X_arr.shape[1]):
            edges = np.linspace(np.min(X_arr[:, col]), np.max(X_arr[:, col]), self.n_bins + 1)
            self.bin_edges_.append(edges)
        return self

    def transform(self, X: Any) -> np.ndarray:
        X_arr = np.array(X, dtype=float)
        if not self.bin_edges_:
            raise RuntimeError("[WHAT] KBinsDiscretizer not fitted\n[WHY] fit() must be called first\n[FIX] Call discretizer.fit(X) before discretizer.transform(X)")
        out = np.zeros(X_arr.shape, dtype=int)
        for col in range(X_arr.shape[1]):
            out[:, col] = np.digitize(X_arr[:, col], self.bin_edges_[col][1:-1])
        return out

    def fit_transform(self, X: Any, y: Any = None) -> np.ndarray:
        return self.fit(X, y).transform(X)


class FunctionTransformer:
    """Constructs a transformer from an arbitrary callable function."""
    def __init__(self, func: Optional[Callable[[Any], Any]] = None):
        self.func = func or (lambda x: x)

    def fit(self, X: Any, y: Any = None) -> "FunctionTransformer":
        return self

    def transform(self, X: Any) -> np.ndarray:
        return np.array(self.func(X))

    def fit_transform(self, X: Any, y: Any = None) -> np.ndarray:
        return self.transform(X)


class ColumnTransformer:
    """Applies transformers to specified column subsets."""
    def __init__(self, transformers: List[Tuple[str, Any, List[Union[int, str]]]]):
        self.transformers = transformers

    def fit(self, X: Any, y: Any = None) -> "ColumnTransformer":
        df = pd.DataFrame(X)
        for name, trans, cols in self.transformers:
            if hasattr(trans, "fit"):
                trans.fit(df[cols].values, y)
        return self

    def transform(self, X: Any) -> np.ndarray:
        df = pd.DataFrame(X)
        parts = []
        for name, trans, cols in self.transformers:
            subset = df[cols].values
            if hasattr(trans, "transform"):
                part = trans.transform(subset)
            else:
                part = subset
            parts.append(np.array(part))
        return np.hstack(parts)

    def fit_transform(self, X: Any, y: Any = None) -> np.ndarray:
        return self.fit(X, y).transform(X)


class QuantileTransformer:
    """Non-linear transformation mapping data to uniform/normal distribution."""
    def __init__(self, n_quantiles: int = 100, output_distribution: str = "uniform"):
        self.n_quantiles = n_quantiles
        self.output_distribution = output_distribution

    def fit(self, X: Any, y: Any = None) -> "QuantileTransformer":
        return self

    def transform(self, X: Any) -> np.ndarray:
        X_arr = np.array(X, dtype=float)
        from scipy.stats import rankdata, norm
        ranks = np.apply_along_axis(rankdata, 0, X_arr) / (X_arr.shape[0] + 1)
        if self.output_distribution == "normal":
            return norm.ppf(ranks)
        return ranks

    def fit_transform(self, X: Any, y: Any = None) -> np.ndarray:
        return self.fit(X, y).transform(X)


class PowerTransformer:
    """Applies Box-Cox or Yeo-Johnson power transform to stabilize variance."""
    def __init__(self, method: str = "yeo-johnson"):
        self.method = method

    def fit(self, X: Any, y: Any = None) -> "PowerTransformer":
        return self

    def transform(self, X: Any) -> np.ndarray:
        X_arr = np.array(X, dtype=float)
        if self.method == "box-cox" and np.any(X_arr <= 0):
            raise ValueError("[WHAT] Box-Cox requires strictly positive values.\n[WHY] See the error message above\n[FIX] Check the function arguments and documentation")
        from scipy.stats import boxcox, yeojohnson
        out = np.zeros_like(X_arr)
        for col in range(X_arr.shape[1]):
            if self.method == "box-cox":
                out[:, col], _ = boxcox(X_arr[:, col])
            else:
                out[:, col], _ = yeojohnson(X_arr[:, col])
        return out

    def fit_transform(self, X: Any, y: Any = None) -> np.ndarray:
        return self.fit(X, y).transform(X)


class RecursiveFeatureElimination:
    """Selects features by recursively considering smaller and smaller sets of features."""
    def __init__(self, estimator: Any, n_features_to_select: int = 2):
        self.estimator = estimator
        self.n_features_to_select = n_features_to_select
        self.ranking_ = None
        self.support_ = None

    def fit(self, X: Any, y: Any) -> "RecursiveFeatureElimination":
        X_arr = np.array(X)
        y_arr = np.array(y)
        n_features = X_arr.shape[1]
        current_features = list(range(n_features))

        while len(current_features) > self.n_features_to_select:
            self.estimator.train(X_arr[:, current_features], y_arr)
            from qai.core.explainability import feature_importance
            try:
                imps = list(feature_importance(self.estimator).values())
                worst_idx = np.argmin(imps)
                current_features.pop(worst_idx)
            except Exception:
                current_features.pop(-1)

        self.support_ = np.zeros(n_features, dtype=bool)
        self.support_[current_features] = True
        return self

    def transform(self, X: Any) -> np.ndarray:
        if self.support_ is None:
            raise RuntimeError("[WHAT] RecursiveFeatureElimination is not fitted.\n[WHY] See the error message above\n[FIX] Check the function arguments and documentation")
        return np.array(X)[:, self.support_]

    def fit_transform(self, X: Any, y: Any) -> np.ndarray:
        return self.fit(X, y).transform(X)


class SelectFromModel:
    """Select features based on importance weights."""
    def __init__(self, estimator: Any, threshold: str = "mean"):
        self.estimator = estimator
        self.threshold = threshold
        self.support_ = None

    def fit(self, X: Any, y: Any) -> "SelectFromModel":
        X_arr = np.array(X)
        y_arr = np.array(y)
        self.estimator.train(X_arr, y_arr)
        from qai.core.explainability import feature_importance
        imps = np.array(list(feature_importance(self.estimator).values()))
        thresh_val = np.mean(imps) if self.threshold == "mean" else float(self.threshold)
        self.support_ = imps >= thresh_val
        return self

    def transform(self, X: Any) -> np.ndarray:
        if self.support_ is None:
            raise RuntimeError("[WHAT] SelectFromModel is not fitted.\n[WHY] See the error message above\n[FIX] Check the function arguments and documentation")
        return np.array(X)[:, self.support_]

    def fit_transform(self, X: Any, y: Any) -> np.ndarray:
        return self.fit(X, y).transform(X)
