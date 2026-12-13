"""
qai.model_card_generator — auto-generate model cards from training data.

A model card is a standardized document that describes what a model does,
how it was trained, its performance characteristics, and its limitations.
Required for EU AI Act compliance and increasingly expected by enterprise
users.

Usage:
    import qai
    m = qai.build(technique="classifier")
    m.train(X, y)
    card = qai.generate_model_card(m, X, y)
    print(card.to_markdown())
    card.save("model_card.md")
"""
from __future__ import annotations
import time, json, os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union
import numpy as np


@dataclass
class ModelCard:
    """A structured model card following the Mitchell et al. (2019) format."""
    # Model details
    model_name: str = ""
    technique: str = ""
    version: str = "1.0.0"
    created_at: str = ""
    # Intended use
    intended_use: str = ""
    intended_users: str = ""
    out_of_scope: str = ""
    # Training data
    training_data_description: str = ""
    n_training_samples: int = 0
    n_features: int = 0
    feature_names: List[str] = field(default_factory=list)
    # Evaluation
    metrics: Dict[str, float] = field(default_factory=dict)
    evaluation_data_description: str = ""
    n_eval_samples: int = 0
    # Fairness
    fairness_metrics: Dict[str, Any] = field(default_factory=dict)
    # Limitations
    limitations: List[str] = field(default_factory=list)
    ethical_considerations: List[str] = field(default_factory=list)
    # Technical
    model_params: Dict[str, Any] = field(default_factory=dict)
    hyperparameters: Dict[str, Any] = field(default_factory=dict)
    total_params: int = 0
    model_size_mb: float = 0.0
    # Quantization / deployment
    quantization: str = "none"
    deployment_format: str = "qai_native"

    def to_markdown(self) -> str:
        """Render the model card as Markdown."""
        lines = [
            f"# Model Card: {self.model_name}",
            f"",
            f"**Version:** {self.version}  ",
            f"**Created:** {self.created_at}  ",
            f"**Technique:** {self.technique}",
            f"",
            f"## Intended Use",
            f"- **Primary use:** {self.intended_use}",
            f"- **Intended users:** {self.intended_users}",
            f"- **Out of scope:** {self.out_of_scope}",
            f"",
            f"## Training Data",
            f"- **Description:** {self.training_data_description}",
            f"- **Samples:** {self.n_training_samples:,}",
            f"- **Features:** {self.n_features}",
            f"- **Feature names:** {', '.join(self.feature_names[:10])}{'...' if len(self.feature_names) > 10 else ''}",
            f"",
            f"## Evaluation",
        ]
        for metric_name, value in self.metrics.items():
            lines.append(f"- **{metric_name}:** {value:.4f}" if isinstance(value, float) else f"- **{metric_name}:** {value}")
        lines.append(f"- **Eval samples:** {self.n_eval_samples:,}")
        lines.append(f"")
        if self.fairness_metrics:
            lines.append(f"## Fairness")
            for name, value in self.fairness_metrics.items():
                lines.append(f"- **{name}:** {value}")
            lines.append(f"")
        lines.append(f"## Limitations")
        for lim in self.limitations:
            lines.append(f"- {lim}")
        lines.append(f"")
        lines.append(f"## Ethical Considerations")
        for eth in self.ethical_considerations:
            lines.append(f"- {eth}")
        lines.append(f"")
        lines.append(f"## Technical Details")
        lines.append(f"- **Total parameters:** {self.total_params:,}")
        lines.append(f"- **Model size:** {self.model_size_mb:.2f} MB")
        lines.append(f"- **Quantization:** {self.quantization}")
        lines.append(f"- **Deployment format:** {self.deployment_format}")
        if self.hyperparameters:
            lines.append(f"- **Hyperparameters:**")
            for k, v in self.hyperparameters.items():
                lines.append(f"  - `{k}`: {v}")
        return "\n".join(lines)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model_name": self.model_name, "technique": self.technique,
            "version": self.version, "created_at": self.created_at,
            "intended_use": self.intended_use,
            "intended_users": self.intended_users,
            "out_of_scope": self.out_of_scope,
            "training_data_description": self.training_data_description,
            "n_training_samples": self.n_training_samples,
            "n_features": self.n_features,
            "feature_names": self.feature_names,
            "metrics": self.metrics,
            "n_eval_samples": self.n_eval_samples,
            "fairness_metrics": self.fairness_metrics,
            "limitations": self.limitations,
            "ethical_considerations": self.ethical_considerations,
            "total_params": self.total_params,
            "model_size_mb": self.model_size_mb,
            "hyperparameters": self.hyperparameters,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, default=str)

    def save(self, path: str) -> str:
        """Save the model card as Markdown (or JSON if path ends with .json)."""
        if path.endswith(".json"):
            with open(path, "w") as f:
                f.write(self.to_json())
        else:
            with open(path, "w") as f:
                f.write(self.to_markdown())
        return path


def generate_model_card(
    model: Any,
    X: Any,
    y: Any = None,
    X_eval: Any = None,
    y_eval: Any = None,
    sensitive_features: Any = None,
    intended_use: str = "",
    intended_users: str = "ML engineers and data scientists",
    out_of_scope: str = "Not intended for autonomous decision-making without human review",
    extra_limitations: Optional[List[str]] = None,
) -> ModelCard:
    """Auto-generate a model card from a trained model + data.

    Args:
        model: a trained qai.Model
        X: training features
        y: training labels
        X_eval: optional evaluation features (defaults to X)
        y_eval: optional evaluation labels (defaults to y)
        sensitive_features: optional sensitive attributes for fairness audit
        intended_use: description of what the model is for
        intended_users: who should use the model
        out_of_scope: what the model should NOT be used for
        extra_limitations: additional limitations to list

    Returns:
        ModelCard populated with metrics, fairness, and technical details.
    """
    X = np.asarray(X)
    if y is not None:
        y = np.asarray(y)
    if X_eval is None:
        X_eval, y_eval = X, y
    else:
        X_eval = np.asarray(X_eval)
        if y_eval is not None:
            y_eval = np.asarray(y_eval)

    tech = getattr(model, "technique", None)
    technique_name = getattr(tech, "name", "unknown") if tech else "unknown"

    # Compute metrics
    metrics: Dict[str, float] = {}
    if y_eval is not None and tech and tech.is_trained():
        try:
            preds = model.predict(X_eval)
            preds = np.asarray(preds)
            y_eval_arr = np.asarray(y_eval)
            if preds.shape == y_eval_arr.shape:
                acc = float(np.mean(preds == y_eval_arr))
                metrics["accuracy"] = acc
        except Exception:
            pass

    # Fairness audit
    fairness_metrics: Dict[str, Any] = {}
    if sensitive_features is not None and y_eval is not None:
        try:
            from qai.governance import fairness_audit
            preds = np.asarray(model.predict(X_eval))
            fairness_metrics = fairness_audit(y_eval, preds, sensitive_features)
        except Exception:
            pass

    # Technical details
    total_params = 0
    model_size_mb = 0.0
    try:
        if hasattr(tech, "net"):
            import torch
            total_params = sum(p.numel() for p in tech.net.parameters())
            model_size_mb = sum(p.nelement() * p.element_size() for p in tech.net.parameters()) / 1024 / 1024
        elif hasattr(tech, "w") and tech.w is not None:
            total_params = int(np.asarray(tech.w).size)
            model_size_mb = total_params * 8 / 1024 / 1024  # float64
    except Exception:
        pass

    # Hyperparameters
    hyperparams = {}
    if hasattr(tech, "params"):
        hyperparams = {k: str(v) for k, v in tech.params.items()}

    # Limitations
    limitations = [
        "Model performance may degrade on data significantly different from the training distribution.",
        "The model should be periodically re-evaluated for drift.",
        "Predictions should not be used as the sole basis for high-stakes decisions.",
    ]
    if extra_limitations:
        limitations.extend(extra_limitations)

    # Ethical considerations
    ethical = [
        "Ensure compliance with applicable data protection regulations (GDPR, CCPA).",
        "Review predictions for bias against protected groups before deployment.",
        "Provide human oversight for high-impact decisions.",
    ]

    return ModelCard(
        model_name=f"{technique_name}_model",
        technique=technique_name,
        version=getattr(model, "_version", "1.0.0") if hasattr(model, "_version") else "1.0.0",
        created_at=time.strftime("%Y-%m-%d %H:%M:%S"),
        intended_use=intended_use or f"Classification/regression using {technique_name}",
        intended_users=intended_users,
        out_of_scope=out_of_scope,
        training_data_description=f"Training set with {len(X)} samples and {X.shape[1] if X.ndim > 1 else 1} features",
        n_training_samples=len(X),
        n_features=X.shape[1] if X.ndim > 1 else 1,
        feature_names=getattr(tech, "feature_names_", []) if tech else [],
        metrics=metrics,
        n_eval_samples=len(X_eval),
        fairness_metrics=fairness_metrics,
        limitations=limitations,
        ethical_considerations=ethical,
        total_params=total_params,
        model_size_mb=model_size_mb,
        hyperparameters=hyperparams,
    )


__all__ = ["ModelCard", "generate_model_card"]
