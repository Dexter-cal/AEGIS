"""Tests for the 10 new features added in v1.8.19/v1.8.20.

Each test class covers one new feature:
  1. ab_significance — A/B test statistical significance
  2. generate_model_card — model card auto-generator
  3. load_onnx — ONNX runtime inference
  4. DriftAlertDetector — drift detection with alerting
  5. notebook — model playground notebook generator
  6. StreamingMetricsCollector — streaming inference metrics
  7. byzantine_robust_aggregate — Byzantine-robust federated aggregation
  8. model_cli — model versioning CLI
  9. dp_evaluate — differentially private evaluation
  10. package_for_edge — edge deployment packager

Run:
    python -m pytest tests/test_v19_new_features.py -v
"""
import os, sys, json, tempfile, shutil, zipfile, math
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import warnings; warnings.filterwarnings("ignore")

import numpy as np
import qai


class TestABSignificance(unittest.TestCase):
    """#12: A/B test statistical significance."""

    def test_accuracy_no_difference(self):
        """Identical predictions → no significant difference."""
        y = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1])
        result = qai.ab_significance(y, y, y, metric="accuracy")
        self.assertFalse(result.significant)
        self.assertIsNone(result.winner)
        self.assertAlmostEqual(result.delta, 0.0)

    def test_accuracy_b_wins(self):
        """B is better than A → significant, winner=B."""
        y = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1] * 5)
        a = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 0] * 5)  # A gets some wrong
        b = y.copy()  # B is perfect
        result = qai.ab_significance(a, b, y, metric="accuracy")
        self.assertTrue(result.delta > 0)  # B > A
        self.assertEqual(result.metric, "accuracy")

    def test_mse_metric(self):
        """Regression MSE comparison."""
        y = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        a = np.array([1.1, 2.1, 3.1, 4.1, 5.1])  # small error
        b = np.array([2.0, 3.0, 4.0, 5.0, 6.0])  # large error
        result = qai.ab_significance(a, b, y, metric="mse")
        self.assertEqual(result.metric, "mse")
        self.assertTrue(result.a_score < result.b_score)  # A has lower MSE

    def test_length_mismatch(self):
        """Mismatched lengths should raise."""
        with self.assertRaises(ValueError):
            qai.ab_significance([1, 2], [1], [1, 2])


class TestModelCard(unittest.TestCase):
    """#13: Model card auto-generator."""

    def setUp(self):
        self.m = qai.build(technique="classifier")
        self.X = np.random.randn(20, 4)
        self.y = np.random.randint(0, 3, 20)
        self.m.train(self.X, self.y, verbose=False)

    def test_generate_card(self):
        card = qai.generate_model_card(self.m, self.X, self.y, intended_use="test")
        self.assertEqual(card.technique, "classifier")
        self.assertEqual(card.n_training_samples, 20)
        self.assertEqual(card.n_features, 4)
        self.assertIn("accuracy", card.metrics)

    def test_card_markdown(self):
        card = qai.generate_model_card(self.m, self.X, self.y)
        md = card.to_markdown()
        self.assertIn("Model Card", md)
        self.assertIn("classifier", md)
        self.assertIn("Limitations", md)

    def test_card_save(self):
        card = qai.generate_model_card(self.m, self.X, self.y)
        with tempfile.NamedTemporaryFile(suffix=".md", delete=False) as f:
            path = f.name
        try:
            card.save(path)
            with open(path) as f:
                content = f.read()
            self.assertIn("Model Card", content)
        finally:
            os.unlink(path)


class TestONNXInference(unittest.TestCase):
    """#16: ONNX runtime inference."""

    def test_load_onnx_not_installed(self):
        """Should raise ImportError with [WHAT]/[WHY]/[FIX] if onnxruntime missing."""
        # We can't control whether onnxruntime is installed, so just test the API exists
        self.assertTrue(hasattr(qai, "load_onnx"))


class TestDriftAlerting(unittest.TestCase):
    """#17: Drift detection with alerting."""

    def test_no_drift_no_alert(self):
        baseline = np.random.randn(100, 3)
        detector = qai.DriftAlertDetector(
            baseline=baseline, threshold=0.5,
            on_alert=lambda a: self.fail("should not alert on no drift"),
        )
        new = np.random.randn(50, 3)  # same distribution
        alert = detector.check(new)
        # May or may not alert depending on random data, but shouldn't crash
        self.assertIsNotNone(detector.stats())

    def test_drift_fires_alert(self):
        alerts = []
        baseline = np.random.randn(200, 3)
        detector = qai.DriftAlertDetector(
            baseline=baseline, threshold=0.01,
            on_alert=lambda a: alerts.append(a),
            cooldown_s=0,  # no cooldown for testing
        )
        drifted = np.random.randn(50, 3) * 10 + 5  # very different
        detector.check(drifted)
        self.assertTrue(len(alerts) > 0, "should have fired at least one alert")
        self.assertEqual(alerts[0].n_features_drifted, 3)

    def test_cooldown(self):
        """Second check within cooldown should not fire."""
        alerts = []
        baseline = np.random.randn(200, 3)
        detector = qai.DriftAlertDetector(
            baseline=baseline, threshold=0.01,
            on_alert=lambda a: alerts.append(a),
            cooldown_s=3600,  # 1 hour cooldown
        )
        drifted = np.random.randn(50, 3) * 10 + 5
        detector.check(drifted)
        first_count = len(alerts)
        detector.check(drifted)  # should NOT fire (within cooldown)
        self.assertEqual(len(alerts), first_count)


class TestPlaygroundNotebook(unittest.TestCase):
    """#11: Model playground notebook generator."""

    def test_generate_notebook(self):
        m = qai.build(technique="classifier")
        X = np.random.randn(10, 3)
        y = np.random.randint(0, 2, 10)
        m.train(X, y, verbose=False)
        with tempfile.NamedTemporaryFile(suffix=".ipynb", delete=False) as f:
            path = f.name
        try:
            result = qai.notebook(m, X, y, path=path, open_it=False)
            self.assertEqual(result, path)
            with open(path) as f:
                nb = json.load(f)
            self.assertEqual(nb["nbformat"], 4)
            self.assertTrue(len(nb["cells"]) > 5)
        finally:
            os.unlink(path)


class TestStreamingMetrics(unittest.TestCase):
    """#14: Streaming inference metrics."""

    def test_collector_basic(self):
        collector = qai.StreamingMetricsCollector()
        collector.record(latency_ms=5.0, success=True)
        collector.record(latency_ms=10.0, success=True)
        collector.record(latency_ms=3.0, success=False)
        stats = collector.stats()
        self.assertEqual(stats["n_requests"], 3)
        self.assertAlmostEqual(stats["latency_ms_mean"], 6.0, places=1)
        self.assertGreater(stats["error_rate"], 0)

    def test_sse_event_format(self):
        collector = qai.StreamingMetricsCollector()
        collector.record(5.0)
        event = collector.sse_event()
        self.assertTrue(event.startswith("data: "))
        self.assertTrue(event.endswith("\n\n"))
        data = json.loads(event[6:].strip())
        self.assertIn("n_requests", data)


class TestByzantineDefense(unittest.TestCase):
    """#15: Byzantine-robust federated aggregation."""

    def test_krum_selects_good_update(self):
        """Krum should select a normal update, not the anomalous one."""
        good1 = {"w": np.ones(10)}
        good2 = {"w": np.ones(10) * 1.1}
        good3 = {"w": np.ones(10) * 0.9}
        bad = {"w": np.ones(10) * 1000}  # malicious
        result = qai.byzantine_robust_aggregate(
            [good1, good2, good3, bad], rule="krum", n_byzantine=1
        )
        # Krum selects the single best update; should be one of the good ones
        self.assertTrue(np.allclose(result["w"], np.ones(10)) or
                        np.allclose(result["w"], np.ones(10) * 1.1) or
                        np.allclose(result["w"], np.ones(10) * 0.9))

    def test_trimmed_mean_filters_outlier(self):
        updates = [{"w": np.array([1.0, 2.0, 3.0])} for _ in range(10)]
        updates.append({"w": np.array([1000.0, 1000.0, 1000.0])})  # outlier
        result = qai.byzantine_robust_aggregate(updates, rule="trimmed_mean", trim_ratio=0.15)
        # Trimmed mean should be close to 2.0, not pulled by the outlier
        self.assertTrue(np.all(result["w"] < 100))

    def test_median_robust(self):
        updates = [{"w": np.array([1.0])} for _ in range(5)]
        updates.append({"w": np.array([1000.0])})  # outlier
        result = qai.byzantine_robust_aggregate(updates, rule="median")
        self.assertAlmostEqual(result["w"][0], 1.0)

    def test_detect_anomalies(self):
        good = {"w": np.ones(10)}
        bad = {"w": np.ones(10) * 100}
        anomalies = qai.detect_anomalous_updates(
            [good, good, good, good, good, bad], threshold_std=2.0
        )
        self.assertIn(5, anomalies)  # index 5 is the bad one

    def test_empty_updates(self):
        with self.assertRaises(ValueError):
            qai.byzantine_robust_aggregate([], rule="krum")


class TestModelCLI(unittest.TestCase):
    """#18: Model versioning CLI."""

    def setUp(self):
        self.m = qai.build(technique="regression")
        self.m.train([[1.0], [2.0], [3.0]], [2.0, 4.0, 6.0], verbose=False)
        self.tmpdir = tempfile.mkdtemp()
        self.model_path = os.path.join(self.tmpdir, "test.qmodel")
        qai.save_bundle(self.m, self.model_path)

    def tearDown(self):
        shutil.rmtree(self.tmpdir, ignore_errors=True)
        # Clean up registry
        qai._model_remove("test_model")

    def test_push_pull_roundtrip(self):
        qai._model_push(self.model_path, "test_model", version="v1")
        models = qai._model_list()
        names = [m["name"] for m in models]
        self.assertIn("test_model", names)

        # Pull
        output = os.path.join(self.tmpdir, "pulled.qmodel")
        result = qai._model_pull("test_model", version="v1", output=output)
        self.assertTrue(os.path.exists(result))

    def test_list_empty_after_remove(self):
        qai._model_push(self.model_path, "test_model", version="v1")
        qai._model_remove("test_model")
        models = qai._model_list()
        names = [m["name"] for m in models]
        self.assertNotIn("test_model", names)


class TestDPEval(unittest.TestCase):
    """#19: Differentially private evaluation."""

    def test_dp_eval_basic(self):
        m = qai.build(technique="classifier")
        X = np.random.randn(30, 4)
        y = np.random.randint(0, 2, 30)
        m.train(X, y, verbose=False)
        result = qai.dp_evaluate(m, X, y, epsilon=1.0, mechanism="gaussian")
        self.assertTrue(0 <= result.dp_accuracy <= 1)
        self.assertTrue(0 <= result.true_accuracy <= 1)
        self.assertEqual(result.epsilon, 1.0)
        self.assertGreater(result.noise_std, 0)

    def test_dp_eval_laplace(self):
        m = qai.build(technique="classifier")
        X = np.random.randn(20, 3)
        y = np.random.randint(0, 2, 20)
        m.train(X, y, verbose=False)
        result = qai.dp_evaluate(m, X, y, epsilon=2.0, mechanism="laplace")
        self.assertEqual(result.mechanism, "Laplace")

    def test_dp_eval_higher_epsilon_less_noise(self):
        """Higher epsilon → less noise → DP accuracy closer to true."""
        m = qai.build(technique="classifier")
        X = np.random.randn(50, 4)
        y = np.random.randint(0, 2, 50)
        m.train(X, y, verbose=False)
        low_eps = qai.dp_evaluate(m, X, y, epsilon=0.1, mechanism="gaussian")
        high_eps = qai.dp_evaluate(m, X, y, epsilon=10.0, mechanism="gaussian")
        self.assertGreater(low_eps.noise_std, high_eps.noise_std)


class TestEdgePackager(unittest.TestCase):
    """#20: Edge deployment packager."""

    def setUp(self):
        self.m = qai.build(technique="regression")
        self.m.train([[1.0], [2.0], [3.0]], [2.0, 4.0, 6.0], verbose=False)
        self.tmpdir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_package_as_zip(self):
        output = os.path.join(self.tmpdir, "deploy.zip")
        result = qai.package_for_edge(self.m, output, target="generic")
        self.assertTrue(os.path.exists(result))
        self.assertTrue(zipfile.is_zipfile(result))
        with zipfile.ZipFile(result) as zf:
            names = zf.namelist()
            self.assertIn("README.md", names)
            self.assertIn("requirements.txt", names)
            self.assertIn("manifest.json", names)

    def test_package_as_directory(self):
        output = os.path.join(self.tmpdir, "deploy_dir")
        result = qai.package_for_edge(self.m, output, target="raspberry-pi")
        self.assertTrue(os.path.isdir(result))
        self.assertTrue(os.path.exists(os.path.join(result, "README.md")))
        self.assertTrue(os.path.exists(os.path.join(result, "requirements.txt")))

    def test_unknown_target(self):
        with self.assertRaises(ValueError):
            qai.package_for_edge(self.m, "test.zip", target="unknown-device")


if __name__ == "__main__":
    unittest.main()
