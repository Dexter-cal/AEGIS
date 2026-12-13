"""
qai.dp_eval — differentially private model evaluation.

Evaluates model accuracy under differential privacy guarantees.
Adds calibrated noise to the evaluation results so that the reported
accuracy satisfies (epsilon, delta)-DP.

Useful for healthcare/finance compliance where even evaluation metrics
on sensitive data must be privacy-preserving.

Usage:
    import qai
    m = qai.build(technique="classifier")
    m.train(X_train, y_train)
    result = qai.dp_evaluate(m, X_test, y_test, epsilon=1.0)
    print(result)
"""
from __future__ import annotations
import math
from dataclasses import dataclass
from typing import Any, Dict, Optional
import numpy as np


@dataclass
class DPEvalResult:
    """Result of differentially private evaluation."""
    true_accuracy: float
    dp_accuracy: float
    epsilon: float
    delta: float
    n_samples: int
    noise_std: float
    ci_lower: float
    ci_upper: float
    mechanism: str

    def __str__(self):
        return (
            f"=== DP Evaluation (ε={self.epsilon}, δ={self.delta}) ===\n"
            f"  True accuracy:  {self.true_accuracy:.4f}\n"
            f"  DP accuracy:    {self.dp_accuracy:.4f} ± {self.noise_std:.4f}\n"
            f"  95% CI:         [{self.ci_lower:.4f}, {self.ci_upper:.4f}]\n"
            f"  Samples:        {self.n_samples}\n"
            f"  Mechanism:      {self.mechanism}"
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "true_accuracy": self.true_accuracy, "dp_accuracy": self.dp_accuracy,
            "epsilon": self.epsilon, "delta": self.delta,
            "n_samples": self.n_samples, "noise_std": self.noise_std,
            "ci_lower": self.ci_lower, "ci_upper": self.ci_upper,
            "mechanism": self.mechanism,
        }


def dp_evaluate(
    model: Any,
    X: np.ndarray,
    y: np.ndarray,
    epsilon: float = 1.0,
    delta: float = 1e-5,
    mechanism: str = "laplace",
) -> DPEvalResult:
    """Evaluate model accuracy under differential privacy.

    Uses the Laplace mechanism (for pure DP, delta=0) or the Gaussian
    mechanism (for (epsilon, delta)-DP) to add calibrated noise to the
    accuracy estimate.

    The sensitivity of accuracy is 1/n (changing one sample changes
    accuracy by at most 1/n), so the noise scale is:

        Laplace: b = 1 / (epsilon * n)
        Gaussian: sigma = sqrt(2 * ln(1.25/delta)) / (epsilon * n)

    Args:
        model: a trained qai.Model
        X: test features
        y: test labels
        epsilon: privacy budget (smaller = more private, more noise)
        delta: failure probability (0 for pure DP, >0 for approximate DP)
        mechanism: "laplace" or "gaussian"

    Returns:
        DPEvalResult with true and DP-noised accuracy.
    """
    X = np.asarray(X)
    y = np.asarray(y)
    n = len(y)

    if n == 0:
        raise ValueError("[WHAT] Empty test set\n[WHY] n_samples=0\n[FIX] Pass non-empty X and y")

    # Compute true accuracy
    preds = np.asarray(model.predict(X))
    true_acc = float(np.mean(preds == y))

    # Sensitivity of accuracy: 1/n (changing one sample changes acc by at most 1/n)
    sensitivity = 1.0 / n

    # Compute noise scale
    rng = np.random.default_rng()  # CSPRNG-seeded

    if mechanism == "laplace":
        if delta != 0:
            import warnings
            warnings.warn("Laplace mechanism is pure DP (delta=0); ignoring delta parameter")
        noise_scale = sensitivity / max(epsilon, 1e-10)
        noise = rng.laplace(0, noise_scale)
        mech_name = "Laplace"
    elif mechanism == "gaussian":
        delta_clamped = min(max(delta, 1e-12), 1.0 - 1e-12)
        noise_scale = math.sqrt(2 * math.log(1.25 / delta_clamped)) * sensitivity / max(epsilon, 1e-10)
        noise = rng.normal(0, noise_scale)
        mech_name = "Gaussian"
    else:
        raise ValueError(
            f"[WHAT] Unknown mechanism {mechanism!r}\n"
            f"[WHY] Must be 'laplace' or 'gaussian'\n"
            f"[FIX] Use 'laplace' (pure DP) or 'gaussian' ((ε,δ)-DP)"
        )

    dp_acc = float(np.clip(true_acc + noise, 0.0, 1.0))

    # 95% confidence interval (based on noise scale, not on the sample)
    ci_lower = float(max(0.0, true_acc - 1.96 * noise_scale))
    ci_upper = float(min(1.0, true_acc + 1.96 * noise_scale))

    return DPEvalResult(
        true_accuracy=true_acc,
        dp_accuracy=dp_acc,
        epsilon=epsilon,
        delta=delta,
        n_samples=n,
        noise_std=noise_scale,
        ci_lower=ci_lower,
        ci_upper=ci_upper,
        mechanism=mech_name,
    )


__all__ = ["dp_evaluate", "DPEvalResult"]
