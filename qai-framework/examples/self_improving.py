"""Example: Self-Improving Models — continuous learning end-to-end.

Shows how to use ContinuousLearner, AutoRetrainer, and SelfEvaluator
to build a model that improves itself over time.

Usage:
    python examples/self_improving.py
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import qai

# 1. Build and train an initial model
m = qai.build(technique="classifier")
X_initial = np.random.randn(30, 4)
y_initial = np.random.randint(0, 3, 30)
m.train(X_initial, y_initial, verbose=False)
print(f"Initial model trained on {len(X_initial)} samples")

# 2. Set up continuous learning
from qai.self_improving import ContinuousLearner, SelfEvaluator

learner = ContinuousLearner(m, retrain_threshold=10, min_confidence=0.7)
evaluator = SelfEvaluator(m)

# 3. Simulate a stream of new data
print("\nProcessing data stream...")
for i in range(50):
    x_new = np.random.randn(1, 4)
    pred = m.predict(x_new)

    # Feed to continuous learner
    learner.observe(x_new[0], pred)

    # Every 10 samples, evaluate
    if (i + 1) % 10 == 0:
        stats = learner.stats()
        eval_result = evaluator.evaluate(X_initial, y_initial)
        print(f"  Step {i+1}: collected={stats['n_collected']}, "
              f"retrains={stats['n_retrains']}, "
              f"accuracy={eval_result.get('accuracy', 'N/A')}")

print("\nDone. Model has been continuously updated.")
