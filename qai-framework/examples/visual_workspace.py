"""Example: Visual Workspace — launch the model microscope.

Usage:
    python examples/visual_workspace.py
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import qai

m = qai.build(technique="neural_network", hidden_dim=32, n_layers=3, epochs=5)
X = np.random.randn(50, 4).astype(np.float32)
y = np.random.randint(0, 3, 50)
m.train(X, y, verbose=True)

print("\nLaunching visual workspace...")
try:
    qai.workspace(m)
except Exception as e:
    print(f"Visual workspace requires a display: {e}")
    print("Use qai.visualize(m) for a static image instead.")
