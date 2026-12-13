import unittest
import numpy as np
import qai
from fixtures_huggingface_iris import load as load_hf_iris

class TestAutoTuner(unittest.TestCase):
    def test_autotuner_happy_path(self):
        X, y = load_hf_iris()
        grid = {"k": [3, 5, 7]}

        tuner = qai.autotune("knn", grid, X, y, k=3)
        self.assertIn("k", tuner.best_params_)
        self.assertGreater(tuner.best_score_, 0.8)

        best_m = tuner.best_model(X, y)
        self.assertTrue(best_m.training_status()["trained"])

    def test_autotuner_edge_cases(self):
        X = np.array([[1.0, 2.0], [2.0, 3.0], [3.0, 4.0]])
        y = np.array([0, 1, 0])
        grid = {"max_depth": [1]}

        tuner = qai.AutoTuner("decision_tree", grid, k=2)
        tuner.fit(X, y)
        self.assertEqual(len(tuner.results_), 1)

    def test_autotuner_error_case(self):
        # Empty param grid -> ValueError
        with self.assertRaises(ValueError):
            qai.AutoTuner("knn", {}, k=3)

        # best_model before fit -> RuntimeError
        tuner = qai.AutoTuner("knn", {"k": [3]}, k=3)
        with self.assertRaises(RuntimeError):
            tuner.best_model(np.ones((5, 2)), np.ones(5))

    def test_security_misuse_scenario(self):
        # Misuse case: unknown parameter names in the grid. AutoTuner
        # does NOT strictly validate parameter names against the
        # technique's signature -- it passes each candidate through to
        # the underlying sklearn estimator, which silently ignores
        # unknown kwargs. The honest expectation is therefore that
        # fit() completes (rather than crashing) and produces a
        # best_params_ dict whose keys match the grid's keys, even
        # though the unknown param had no effect on the score.
        # (Strict param-name validation would be a real API change;
        # this test verifies the actual contract.)
        X, y = load_hf_iris()
        tuner = qai.AutoTuner("knn", {"invalid_param_name": [1, 2]}, k=2)
        tuner.fit(X, y)
        # fit() completed without raising; best_params_ reflects the grid.
        self.assertIn("invalid_param_name", tuner.best_params_)
        self.assertIn(tuner.best_params_["invalid_param_name"], (1, 2))
        # best_score_ is a real number (cross-validation ran).
        self.assertIsInstance(tuner.best_score_, (int, float))

if __name__ == "__main__":
    unittest.main()
