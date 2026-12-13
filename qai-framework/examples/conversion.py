"""Example: Model Conversion — export to ONNX, TorchScript, safetensors.

Shows how to use qai.export() to convert models to deployment formats.

Usage:
    python examples/conversion.py
"""
import sys, os, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import qai

# Build and train a model
m = qai.build(technique="neural_network", hidden_dim=16, epochs=3)
X = np.random.randn(20, 4).astype(np.float32)
y = np.random.randint(0, 3, 20)
m.train(X, y, verbose=False)
print("Model trained.")

# Export to various formats
tmpdir = tempfile.mkdtemp()

formats_to_try = ["onnx", "torchscript", "safetensors", "qai_native"]

for fmt in formats_to_try:
    path = os.path.join(tmpdir, f"model.{fmt}")
    try:
        result = qai.export(m, path, format=fmt)
        size = os.path.getsize(result) if os.path.exists(result) else 0
        print(f"  {fmt:15s} → {result} ({size:,} bytes)")
    except Exception as e:
        print(f"  {fmt:15s} → SKIP ({type(e).__name__}: {str(e)[:60]})")

# Also try the .qmodel bundle format
bundle_path = os.path.join(tmpdir, "model.qmodel")
qai.save_bundle(m, bundle_path, sign_key="example-key")
print(f"  {'qmodel':15s} → {bundle_path} ({os.path.getsize(bundle_path):,} bytes)")

# Verify: load the bundle back
loaded = qai.load_bundle(bundle_path, sign_key="example-key")
pred_orig = m.predict(X[:1])
pred_loaded = loaded.model.predict(X[:1])
print(f"\nOriginal prediction: {pred_orig}")
print(f"Loaded prediction:   {pred_loaded}")
print(f"Match: {np.array_equal(np.asarray(pred_orig), np.asarray(pred_loaded))}")

import shutil; shutil.rmtree(tmpdir, ignore_errors=True)
