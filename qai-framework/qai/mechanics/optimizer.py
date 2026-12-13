"""
qai.mechanics.optimizer -- Section 56's real claim under test: a Type's
`structure` (what makes it "Regression") should be separable from HOW its
weights actually get found. Two genuinely different optimizers here,
proving they're swappable without changing what the model IS.
"""
from __future__ import annotations
import numpy as np


class Optimizer:
    name = "optimizer"

    def solve(self, X_aug: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Returns the learned coefficient vector (weights + bias combined,
        bias as the last element, matching Regression's X_aug convention)."""
        raise NotImplementedError


class ClosedForm(Optimizer):
    """What Regression has used all along -- exact, one-shot, via
    np.linalg.lstsq. The ORIGINAL mechanism, now formalized as one
    swappable option instead of hardcoded inside Regression itself."""
    name = "closed_form"

    def solve(self, X_aug, y):
        # Guard: np.linalg.lstsq HANGS (an infinite LAPACK loop, the
        # repeated "On entry to DLASCL parameter number 4 had an illegal
        # value" warnings) when the inputs contain +/-inf. sklearn's own
        # LinearRegression refuses non-finite input with a clean ValueError
        # first; raw numpy does not. Fuzzed in scripts/fuzz_qai_round2.py
        # (train() with all-inf X used to hang forever).
        X_arr = np.asarray(X_aug)
        y_arr = np.asarray(y)
        if not (np.isfinite(X_arr).all() and np.isfinite(y_arr).all()):
            bad = "X" if not np.isfinite(X_arr).all() else "y"
            raise np.linalg.LinAlgError(
                f"[WHAT] Training data contains non-finite values (inf/-inf/NaN)\n"
                f"[WHY] np.linalg.lstsq cannot solve with non-finite {bad}; "
                f"it would hang inside LAPACK\n"
                f"[FIX] Clean your data first: replace/remove inf and NaN rows "
                f"(e.g. X[~np.isfinite(X).all(axis=1)]) before training"
            )
        coef, *_ = np.linalg.lstsq(X_arr, y_arr, rcond=None)
        return coef


class GradientDescent(Optimizer):
    """A REAL, from-scratch gradient descent implementation -- not a
    library call. Now fully decomposed per Section 56: objective (how
    wrongness is measured) and training_loop (when to stop) are BOTH
    swappable, separable from the optimizer mechanism itself."""
    name = "gradient_descent"

    def __init__(self, learning_rate=0.01, objective=None, training_loop=None):
        from .objective import MSE
        from .training_loop import FixedEpochs
        self.learning_rate = learning_rate
        self.objective = objective or MSE()               # default preserves original behavior
        self.training_loop = training_loop or FixedEpochs(1000)  # default preserves original behavior
        self.loss_history = []

    def solve(self, X_aug, y):
        n_samples, n_features = X_aug.shape
        coef = np.zeros(n_features)
        self.loss_history = []
        epoch = 0

        while self.training_loop.should_continue(epoch, self.loss_history):
            predictions = X_aug @ coef
            loss = self.objective.compute(predictions, y)
            self.loss_history.append(loss)

            grad_wrt_predictions = self.objective.gradient(predictions, y)
            gradient = X_aug.T @ grad_wrt_predictions  # chain rule: d(loss)/d(coef) via d(loss)/d(pred)
            coef = coef - self.learning_rate * gradient
            epoch += 1

        return coef
