import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import qai
from qai.chainable_output import ModelOutput


print("=" * 60)
print("TEST: model.input() / model.output() expose real prediction state")
print("=" * 60)

model = qai.build(type="regression")
model.train(np.array([[0.0], [1.0], [2.0]]), np.array([1.0, 3.0, 5.0]))

# A fresh model has no recorded input or output. model.input() returns
# None; model.output() returns a ModelOutput wrapping None (the
# chainable API still works on a fresh model — e.g. .summary() — but
# the underlying value is None until the first predict()).
assert model.input() is None
out_fresh = model.output()
assert isinstance(out_fresh, ModelOutput)
assert out_fresh.value is None
print("Fresh model correctly reports no prediction state")

sample = np.array([4.0])
prediction = model.predict(sample)

recorded_input = model.input()
recorded_output = model.output()
assert np.array_equal(recorded_input, sample)
# ModelOutput wraps the prediction; .value exposes it untouched by any
# chainable transform.
assert isinstance(recorded_output, ModelOutput)
assert recorded_output.value == prediction
print("Accessors return the exact latest prediction input and output")

recorded_input[0] = 999.0
assert model.input()[0] == 4.0
print("Input accessor returns a defensive copy of mutable array state")

batch = np.array([[3.0], [5.0]])
batch_prediction = model.predict(batch)
recorded_batch_output = model.output()
assert np.array_equal(model.input(), batch)
assert isinstance(recorded_batch_output, ModelOutput)
assert np.array_equal(recorded_batch_output.value, batch_prediction)

# Mutating the wrapped snapshot must not corrupt the next output() call.
recorded_batch_output.value[0] = -999.0
assert model.output().value[0] != -999.0
print("Output accessor returns a defensive copy of mutable array state")

# Chainable API still works on a real prediction: the formatted rendering
# contains the prediction value.
formatted = str(model.output().format("text"))
assert "7" in formatted and "11" in formatted
print("Chainable .format('text') renders the wrapped prediction")

print("ALL model.input() / model.output() TESTS PASSED")
