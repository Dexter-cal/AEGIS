"""Tests for the canonical unsupervised scorer (focus-list item 8, v1.8.11).

`qai.auto_ml.unsupervised_score()` is the ONE numpy clustering scorer
behind `compare_techniques(..., y=None)` and `auto_train(..., y=None)` —
the old paths returned a flat `accuracy = 0.0  # placeholder`. These tests
check metric math (parity against sklearn where available), the metric
selection rules, and that both runners really delegate to the canonical
implementation.
"""
import io
import contextlib
import sys
import os
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import qai
import qai.auto_ml as aml
from qai.auto_ml import unsupervised_score, TechniqueResult


def _blobs(seed=0, n_per=60):
    rng = np.random.RandomState(seed)
    return np.vstack([rng.randn(n_per, 2) * 0.3 + [0, 0],
                      rng.randn(n_per, 2) * 0.3 + [6, 6]])


def _labels_two(n_per=60):
    return np.array([0] * n_per + [1] * n_per)


class TestScorerMath(unittest.TestCase):
    def test_silhouette_matches_sklearn(self):
        try:
            from sklearn.metrics import silhouette_score
        except ImportError:
            self.skipTest("sklearn not available")
        X, labels = _blobs(), _labels_two()
        mine, metric = unsupervised_score(X, labels)
        self.assertEqual(metric, "silhouette")
        self.assertAlmostEqual(mine, silhouette_score(X, labels), places=6)

    def test_separated_beats_shuffled(self):
        X = _blobs()
        labels = _labels_two()
        good, _ = unsupervised_score(X, labels)
        rng = np.random.RandomState(3)
        bad_labels = labels.copy()
        rng.shuffle(bad_labels)
        bad, _ = unsupervised_score(X, bad_labels)
        self.assertGreater(good, 0.8)
        self.assertLess(bad, good)

    def test_single_cluster_returns_zero(self):
        X = _blobs()
        score, metric = unsupervised_score(X, np.zeros(len(X)))
        self.assertEqual(score, 0.0)
        self.assertEqual(metric, "none (single cluster)")

    def test_every_point_own_cluster_uses_davies_bouldin(self):
        X = _blobs()[:10]
        score, metric = unsupervised_score(X, np.arange(10))
        self.assertEqual(metric, "1/(1+davies_bouldin)")
        # singleton clusters are perfectly separated: DB = 0 -> score 1.0
        self.assertAlmostEqual(score, 1.0, places=9)

    def test_noise_labels_treated_as_own_cluster(self):
        X = _blobs()
        labels = _labels_two()
        labels[:5] = -1  # DBSCAN-style noise
        score, metric = unsupervised_score(X, labels)
        self.assertEqual(metric, "silhouette")
        self.assertTrue(-1.0 <= score <= 1.0)

    def test_1d_input_works(self):
        x = np.concatenate([np.full(30, 0.0), np.full(30, 100.0)])
        labels = np.array([0] * 30 + [1] * 30)
        score, metric = unsupervised_score(x, labels)
        self.assertEqual(metric, "silhouette")
        self.assertAlmostEqual(score, 1.0, places=9)

    def test_subsample_is_deterministic(self):
        rng = np.random.RandomState(7)
        X = np.vstack([rng.randn(300, 3), rng.randn(300, 3) + [10, 10, 10]])
        labels = np.array([0] * 300 + [1] * 300)
        s1, _ = unsupervised_score(X, labels, max_samples=100)
        s2, _ = unsupervised_score(X, labels, max_samples=100)
        self.assertEqual(s1, s2)

    def test_identical_points_denominator_guard(self):
        # all points identical: a == b == 0 -> must not divide by zero
        X = np.zeros((20, 2))
        labels = np.array([0] * 10 + [1] * 10)
        score, metric = unsupervised_score(X, labels)
        self.assertEqual(metric, "silhouette")
        self.assertEqual(score, 0.0)


class TestRunnerWiring(unittest.TestCase):
    def setUp(self):
        self.X = _blobs(seed=1, n_per=80)
        self._quiet = contextlib.redirect_stdout(io.StringIO())

    def test_techniqueresult_metric_defaults_none(self):
        r = TechniqueResult(technique="x", accuracy=1.0, time_s=0.0)
        self.assertIsNone(r.metric)

    def test_compare_techniques_unsupervised_real_score(self):
        with self._quiet:
            res = qai.compare_techniques(
                self.X, y=None, task="clustering", techniques=["kmeans"],
                verbose=False)
        r = res[0]
        self.assertIsNone(r.error)
        self.assertEqual(r.metric, "silhouette")
        self.assertGreater(r.accuracy, 0.1)
        self.assertIsNotNone(r.predictions)

    def test_auto_train_unsupervised_real_score_and_model(self):
        with self._quiet:
            at = qai.auto_train(self.X, y=None, task="clustering",
                                techniques=["kmeans"], verbose=False)
        self.assertEqual(at.all_results[0].metric, "silhouette")
        self.assertGreater(at.best_score, 0.1)
        self.assertIsNotNone(at.best_model)

    def test_summary_column_names_the_metric(self):
        with self._quiet:
            at = qai.auto_train(self.X, y=None, task="clustering",
                                techniques=["kmeans"], verbose=False)
        s = at.summary()
        self.assertIn("Silhouette", s)
        self.assertNotIn("Accuracy", s)

    def test_supervised_paths_record_metric_name(self):
        rng = np.random.RandomState(5)
        X = rng.randn(100, 3)
        y = (X[:, 0] > 0).astype(int)
        with self._quiet:
            res = qai.compare_techniques(X, y, techniques=["classifier"],
                                         verbose=False)
        self.assertEqual(res[0].metric, "accuracy")

        yr = X[:, 0] * 3.0 + 1.0
        with self._quiet:
            res2 = qai.compare_techniques(X, yr, task="regression",
                                          techniques=["regression"],
                                          verbose=False)
        self.assertEqual(res2[0].metric, "1 - mean_abs_error/std")

    def test_both_runners_delegate_to_one_engine(self):
        """Spy proof: compare_techniques AND auto_train call the same
        canonical unsupervised_score — no private second implementation."""
        calls = []
        real = aml.unsupervised_score

        def spy(X, labels, **kw):
            calls.append(len(np.asarray(X)))
            return real(X, labels, **kw)

        aml.unsupervised_score = spy
        try:
            with self._quiet:
                qai.compare_techniques(self.X, y=None, task="clustering",
                                       techniques=["kmeans"], verbose=False)
                qai.auto_train(self.X, y=None, task="clustering",
                               techniques=["kmeans"], verbose=False)
        finally:
            aml.unsupervised_score = real
        self.assertGreaterEqual(len(calls), 2)


if __name__ == "__main__":
    unittest.main()
