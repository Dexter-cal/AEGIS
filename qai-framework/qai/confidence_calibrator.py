"""
qai.confidence_calibrator — calibrate prediction confidence.

Production models often have poorly calibrated probabilities (overconfident
or underconfident). This module applies Platt scaling (logistic) or
isotonic regression to fix the calibration.

Usage:
    import qai
    m = qai.build(technique="random_forest", n_estimators=50)
    m.train(X_train, y_train)

    calibrator = qai.ConfidenceCalibrator(method="isotonic")
    calibrator.fit(m, X_cal, y_cal)  # use a calibration set

    # Now get calibrated probabilities
    probs = calibrator.predict_proba(m, X_test)
    print(probs)  # well-calibrated probabilities

    # Check calibration quality
    score = calibrator.score(X_test, y_test)
    print(f"Brier score: {score['brier']:.4f}, ECE: {score['ece']:.4f}")
"""
from __future__ import annotations
from typing import Any, Dict, Optional, Tuple
import numpy as np


class ConfidenceCalibrator:
    """Calibrate model prediction confidence.

    Production models often produce poorly calibrated probabilities —
    a model might say "90% confident" but only be right 70% of the time.
    This calibrator fixes that by learning a mapping from raw model
    probabilities to calibrated probabilities using a held-out
    calibration set.

    Two methods:
    - **Platt scaling** (method="platt"): fits a logistic regression
      on the raw probabilities. Works well when the miscalibration is
      monotonic. Fast (one parameter to learn).
    - **Isotonic regression** (method="isotonic"): fits a non-parametric
      monotonic mapping. More flexible than Platt, but needs more
      calibration data (~1000+ samples). Default.

    Args:
        method: (str) Calibration method:
            - "platt": logistic regression (1 parameter, good for
              small calibration sets)
            - "isotonic": isotonic regression (non-parametric, needs
              more data but more flexible). Default.

    Example:
        >>> cal = qai.ConfidenceCalibrator(method='isotonic')
        >>> cal.fit(model, X_cal, y_cal)  # use a SEPARATE calibration set
        >>> probs = cal.predict_proba(model, X_test)
        >>> scores = cal.score(model, X_test, y_test)
        >>> print(f"Brier: {scores['brier']:.4f}, ECE: {scores['ece']:.4f}")
    """
    def __init__(self, method: str = "isotonic"):
        if method not in ("platt", "isotonic"):
            raise ValueError("[WHAT] method must be 'platt' or 'isotonic'")
        self.method = method
        self._calibrator = None
        self._fitted = False

    def fit(self, model, X_cal, y_cal) -> "ConfidenceCalibrator":
        """Fit the calibrator on a calibration set.

        Args:
            model: a trained qai classifier with predict_proba.
            X_cal: calibration inputs.
            y_cal: calibration labels (binary 0/1, or multi-class integer
                labels). For multi-class, the calibrator learns to predict
                P(model is correct) — i.e. it calibrates the maximum
                probability against whether the argmax prediction matched
                the true label.

        Returns:
            self (for chaining).
        """
        from sklearn.linear_model import LogisticRegression
        from sklearn.isotonic import IsotonicRegression

        probs = self._get_probs(model, X_cal)
        y_cal = np.asarray(y_cal)

        if probs.ndim > 1 and probs.shape[1] > 2:
            # Multi-class (3+ classes): calibrate P(model is correct).
            # BUG FIX (v1.8.21): the previous implementation reassigned
            # `probs = probs.max(axis=1)` and then tried to call
            # `probs.argmax(axis=1)` on the now-1-D array (which either
            # crashed or silently returned the wrong index). It also
            # OVERWROTE y_cal with the model's own predictions, corrupting
            # the calibration target.
            #
            # Correct behavior: capture the predicted class and the max
            # probability BEFORE collapsing, then build the binary
            # "model was correct" target from the TRUE labels.
            predicted_class = probs.argmax(axis=1)
            max_probs = probs.max(axis=1)
            # Binary target: 1 if the model's prediction was correct, 0 otherwise.
            y_cal_binary = (y_cal == predicted_class).astype(int)
            # Edge case: if the model got every calibration sample right
            # (or every one wrong), y_cal_binary has only one class and
            # the calibrator can't fit. In that case, skip calibration
            # (the model is either perfect or broken — nothing to learn).
            if len(np.unique(y_cal_binary)) < 2:
                # Fall back to identity calibration: return max_probs as-is.
                from sklearn.isotonic import IsotonicRegression
                self._calibrator = IsotonicRegression(out_of_bounds="clip")
                # Fit on a degenerate 2-point dataset so predict() works.
                self._calibrator.fit([0.0, 1.0], [0.0, 1.0])
            else:
                probs = max_probs
                y_cal = y_cal_binary
        elif probs.ndim > 1 and probs.shape[1] == 2:
            # Binary classification: use P(class=1) (the second column).
            # This is the standard Platt/isotonic path — y_cal stays as
            # the true binary labels.
            probs = probs[:, 1]
        # else: probs is already 1-D (binary classifier returning P(class=1)).

        if self.method == "platt":
            self._calibrator = LogisticRegression()
            self._calibrator.fit(probs.reshape(-1, 1), y_cal)
        else:
            self._calibrator = IsotonicRegression(out_of_bounds="clip")
            self._calibrator.fit(probs, y_cal)

        self._fitted = True
        return self

    def predict_proba(self, model, X) -> np.ndarray:
        """Get calibrated probabilities.

        Args:
            model: the trained model.
            X: inputs.

        Returns:
            Calibrated probability array (n_samples,) for binary,
            or (n_samples, n_classes) for multi-class.
        """
        if not self._fitted:
            raise RuntimeError("[WHAT] Call fit() first\n[WHY] See the error message above\n[FIX] Check the function arguments and documentation")
        probs = self._get_probs(model, X)
        if probs.ndim > 1 and probs.shape[1] > 1:
            # Multi-class: calibrate the max probability, redistribute
            max_probs = probs.max(axis=1)
            if self.method == "platt":
                calibrated = self._calibrator.predict_proba(max_probs.reshape(-1, 1))[:, 1]
            else:
                calibrated = self._calibrator.predict(max_probs)
            # Rescale all probabilities
            scale = calibrated / np.clip(max_probs, 1e-8, 1.0)
            return probs * scale[:, np.newaxis]
        else:
            if self.method == "platt":
                return self._calibrator.predict_proba(probs.reshape(-1, 1))[:, 1]
            return self._calibrator.predict(probs)

    def score(self, model, X, y) -> Dict[str, float]:
        """Evaluate calibration quality.

        Returns:
            Dict with: brier (Brier score, lower=better), ece (Expected Calibration Error, lower=better).
        """
        y = np.asarray(y)
        probs = self.predict_proba(model, X)

        if probs.ndim > 1:
            # Multi-class: use max prob
            preds = probs.argmax(axis=1)
            confidences = probs.max(axis=1)
        else:
            preds = (probs > 0.5).astype(int)
            confidences = probs

        # Brier score
        if probs.ndim > 1:
            onehot = np.zeros_like(probs)
            y_int = np.asarray(y, dtype=int)
            onehot[np.arange(len(y_int)), y_int] = 1
            brier = float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))
        else:
            brier = float(np.mean((probs - y) ** 2))

        # Expected Calibration Error (10 bins) — C-accelerated when available.
        n_bins = 10
        if probs.ndim > 1:
            # Multi-class: use the C-accelerated ECE.
            try:
                from .cbridge_ml import ece_compute
                ece = ece_compute(probs.astype(np.float64),
                                  np.asarray(y, dtype=np.int32), n_bins)
            except Exception:
                # Python fallback.
                bin_boundaries = np.linspace(0, 1, n_bins + 1)
                ece = 0.0
                for i in range(n_bins):
                    mask = (confidences >= bin_boundaries[i]) & (confidences < bin_boundaries[i + 1])
                    if mask.sum() > 0:
                        bin_acc = float(np.mean(preds[mask] == y[mask]))
                        bin_conf = float(np.mean(confidences[mask]))
                        ece += abs(bin_acc - bin_conf) * mask.sum() / len(y)
        else:
            # Binary: use the Python loop (probs is 1-D).
            bin_boundaries = np.linspace(0, 1, n_bins + 1)
            ece = 0.0
            for i in range(n_bins):
                mask = (confidences >= bin_boundaries[i]) & (confidences < bin_boundaries[i + 1])
                if mask.sum() > 0:
                    bin_acc = float(np.mean(preds[mask] == y[mask]))
                    bin_conf = float(np.mean(confidences[mask]))
                    ece += abs(bin_acc - bin_conf) * mask.sum() / len(y)

        return {"brier": brier, "ece": ece}

    @staticmethod
    def _get_probs(model, X) -> np.ndarray:
        """Get raw probabilities from the model."""
        tech = getattr(model, "technique", None)
        if tech is not None and hasattr(tech, "model") and hasattr(tech.model, "predict_proba"):
            return tech.model.predict_proba(X)
        if hasattr(model, "predict_proba"):
            return model.predict_proba(X)
        # Fallback: convert predictions to pseudo-probabilities
        preds = np.asarray(model.predict(X))
        probs = np.zeros((len(preds), 2))
        probs[np.arange(len(preds)), preds.astype(int)] = 0.9
        probs[probs == 0] = 0.1
        return probs


__all__ = ["ConfidenceCalibrator"]
