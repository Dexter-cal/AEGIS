"""
qai.onnx_inference — load and run ONNX models via onnxruntime.

Allows deploying qai-trained models (exported to ONNX) without Python
or qai installed — just onnxruntime.

Usage:
    import qai
    m = qai.build(technique="neural_network", epochs=3)
    m.train(X, y)

    # Export to ONNX
    qai.export(m, "model.onnx", format="onnx")

    # Load and run via onnxruntime (no qai needed)
    session = qai.load_onnx("model.onnx")
    preds = session.predict(X_test)
"""
from __future__ import annotations
from typing import Any, Dict, List, Optional, Union
import numpy as np


class ONNXSession:
    """Wrapper around onnxruntime.InferenceSession with a qai-style API."""

    def __init__(self, path: str):
        try:
            import onnxruntime as ort
        except ImportError:
            raise ImportError(
                "[WHAT] onnxruntime is not installed\n"
                "[WHY] qai.load_onnx() requires onnxruntime to run ONNX models\n"
                "[FIX] pip install onnxruntime"
            )
        self.session = ort.InferenceSession(path)
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        self.input_shape = self.session.get_inputs()[0].shape
        self.output_shape = self.session.get_outputs()[0].shape

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Run inference on X and return predictions."""
        X = np.asarray(X, dtype=np.float32)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        outputs = self.session.run([self.output_name], {self.input_name: X})
        result = outputs[0]
        # For classification, return argmax
        if result.ndim == 2 and result.shape[1] > 1:
            return np.argmax(result, axis=1)
        return result

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return raw output probabilities/logits."""
        X = np.asarray(X, dtype=np.float32)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        outputs = self.session.run([self.output_name], {self.input_name: X})
        return outputs[0]

    def __repr__(self):
        return f"<ONNXSession input={self.input_shape} output={self.output_shape}>"


def load_onnx(path: str) -> ONNXSession:
    """Load an ONNX model for inference via onnxruntime.

    Args:
        path: path to an .onnx file (created by qai.export(model, path, format="onnx"))

    Returns:
        ONNXSession with predict() and predict_proba() methods.
    """
    return ONNXSession(path)


__all__ = ["load_onnx", "ONNXSession"]
