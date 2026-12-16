"""BUG-014 regression test: `qai.metrics` facade must exist and behave.

The User Manual (Section 11) documents `qai.metrics` as the metrics module.
Before this fix, `import qai.metrics` raised ModuleNotFoundError and the basic
metrics (`accuracy`, `precision`, `recall`, `f1_score`, `mean_squared_error`)
did not exist anywhere in the package despite being documented.
"""
import numpy as np
import pytest

import qai.metrics as M


def test_metrics_module_importable():
    import qai.metrics  # noqa: F401 — must not raise


def test_basic_classification_metrics():
    y_t = [0, 1, 1, 0, 1]
    y_p = [0, 1, 0, 0, 1]
    assert M.accuracy(y_t, y_p) == pytest.approx(0.8)
    assert M.precision(y_t, y_p) == pytest.approx(1.0)
    assert M.recall(y_t, y_p) == pytest.approx(2 / 3)
    assert M.f1_score(y_t, y_p, average="macro") == pytest.approx(0.8)
    assert 0.0 <= M.f_beta_score(y_t, y_p, beta=2.0) <= 1.0


def test_regression_metrics():
    r_t = [1.0, 2.0, 3.0]
    r_p = [1.0, 2.0, 3.0]
    assert M.mean_squared_error(r_t, r_p) == pytest.approx(0.0)
    assert M.root_mean_squared_error(r_t, r_p) == pytest.approx(0.0)
    assert M.mean_squared_error([1.0], [2.0]) == pytest.approx(1.0)


def test_core_metrics_forwarded_through_facade():
    y_t = [0, 1, 1, 0]
    y_s = [0.1, 0.9, 0.4, 0.2]
    assert 0.0 <= M.roc_auc_score(y_t, y_s) <= 1.0
    cm = M.confusion_matrix([0, 1, 1], [0, 1, 0])
    assert cm.sum() == 3
    report = M.classification_report([0, 1, 1, 0], [0, 1, 1, 0])
    assert isinstance(report, dict)


def test_length_mismatch_raises():
    with pytest.raises(ValueError):
        M.accuracy([0, 1], [0])


def test_documented_manual_pattern():
    """The exact pattern a manual reader would write end-to-end."""
    import qai
    X = np.random.RandomState(0).rand(60, 3)
    y = (X.sum(1) > 1.5).astype(int)
    model = qai.build(type="perceptron")
    model.train(X, y)
    score = qai.metrics.accuracy(y, model.predict(X))
    assert 0.0 <= score <= 1.0
