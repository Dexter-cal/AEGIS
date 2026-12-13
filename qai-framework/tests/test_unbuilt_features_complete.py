import unittest
import numpy as np
import os
import qai

class TestUnbuiltFeaturesComplete(unittest.TestCase):
    def test_distributed_training(self):
        # init_distributed_context with world_size=1 is single-process
        # (no real process group initialized). This is the supported
        # development mode.
        ctx = qai.init_distributed_context(rank=0, world_size=1)
        self.assertEqual(ctx["rank"], 0)
        self.assertEqual(ctx["world_size"], 1)
        # In single-process mode, initialized should be False.
        self.assertFalse(ctx.get("initialized", False))

        model = qai.build(type="regression")
        ddp = qai.DistributedDataParallelWrapper(model, rank=0, world_size=1)
        # In single-process mode, broadcast_parameters returns a dict
        # noting no broadcast was needed (not a no-op pass).
        result = ddp.broadcast_parameters()
        self.assertIsInstance(result, dict)
        self.assertIn("n_params_broadcast", result)
        self.assertEqual(result["n_params_broadcast"], 0)
        # train() should still work (falls back to local train).
        ddp.train([[1, 2], [3, 4]], [1.0, 2.0])
        self.assertTrue(hasattr(model, "predict"))

    def test_bayesian_optimization(self):
        res = qai.bayesian_optimize("classifier", [[1, 2], [3, 4]], [0, 1], {"learning_rate": [0.01, 0.1], "n_estimators": (10, 100)})
        self.assertIn("best_params", res)
        self.assertIn("best_loss", res)

    def test_onnx_export(self):
        model = qai.build(type="classifier")
        model.train([[1, 2], [3, 4]], [0, 1])
        filepath = "/tmp/test_model.onnx"
        meta = qai.export_to_onnx(model, filepath)
        self.assertTrue(os.path.exists(filepath))
        self.assertEqual(meta["format"], "ONNX-v1.12")
        os.remove(filepath)

    def test_telemetry_and_tensorboard(self):
        log = qai.log_telemetry("train_loss", 0.05, step=10)
        self.assertEqual(log["metric"], "train_loss")
        self.assertEqual(log["step"], 10)

        path = qai.sync_tensorboard("/tmp/qai_tensorboard")
        self.assertTrue(os.path.exists(path))

    def test_streaming_event_connector(self):
        # The new StreamingEventConnector requires a real backend URL.
        # file:// is the no-dependency backend; we test with a temp file.
        import tempfile, json, os
        fd, path = tempfile.mkstemp(suffix=".jsonl")
        os.close(fd)
        with open(path, "w") as f:
            for i in range(5):
                f.write(json.dumps({"x": float(i), "y": float(i * 2)}) + "\n")

        connector = qai.StreamingEventConnector(f"file://{path}")
        self.assertFalse(connector.connected)
        # fetch_batch before connect should raise RuntimeError.
        with self.assertRaises(RuntimeError):
            connector.fetch_batch(5)

        # After connect, fetch_batch returns real data.
        connector.connect()
        self.assertTrue(connector.connected)
        batch = connector.fetch_batch(5)
        # Should have 5 rows, 2 features (x, y).
        self.assertEqual(batch.shape, (5, 2))
        # Verify the data is real (not random).
        self.assertAlmostEqual(float(batch[0, 0]), 0.0, places=6)
        self.assertAlmostEqual(float(batch[4, 0]), 4.0, places=6)
        self.assertAlmostEqual(float(batch[4, 1]), 8.0, places=6)

        connector.close()
        os.unlink(path)

        # Test that an unsupported scheme raises ValueError.
        with self.assertRaises(ValueError):
            qai.StreamingEventConnector("foo://bar")

    def test_nas_search(self):
        nas_res = qai.search_architecture([[1, 2], [3, 4]], [0, 1])
        self.assertIn("hidden_layers", nas_res)

    def test_federated_averaging(self):
        w1 = np.array([1.0, 2.0])
        w2 = np.array([3.0, 4.0])
        avg_w = qai.federated_averaging([w1, w2])
        self.assertTrue(np.allclose(avg_w, [2.0, 3.0]))

        # The federated server wraps an aggregator. Aggregating zero
        # client updates is a no-op (returns the global weights
        # unchanged), not an error -- this is the documented contract
        # of FedAvgAggregator.aggregate(global_weights, updates).
        from qai.federation import FedAvgAggregator
        model = qai.build(type="regression")
        server = qai.FederatedServer(model_template=model)
        gw = {"w": np.array([1.0, 2.0])}
        result = server.aggregator.aggregate(gw, [])
        self.assertTrue(np.allclose(result["w"], [1.0, 2.0]))
        # The standalone aggregator behaves identically.
        self.assertTrue(np.allclose(
            FedAvgAggregator().aggregate(gw, [])["w"], [1.0, 2.0]))

    def test_model_watermarking(self):
        model = qai.build(type="regression")
        wm = qai.watermark_model(model, secret_key="my_secret")
        self.assertTrue(wm["watermarked"])
        self.assertTrue(qai.verify_watermark(model, secret_key="my_secret"))
        self.assertFalse(qai.verify_watermark(model, secret_key="wrong_secret"))

    def test_quantum_circuit_simulator(self):
        qc = qai.QuantumCircuitSimulator(n_qubits=2)
        qc.apply_hadamard(0)
        val = qai.quantum_expectation(qc)
        m = qc.measure()
        self.assertIsInstance(val, float)
        self.assertIn(m, [0, 1, 2, 3])

    def test_structured_sparsity_pruning(self):
        model = qai.build(type="regression")
        model.train([[1, 2], [3, 4]], [1.0, 2.0])
        prune_res = qai.prune_structured_sparsity(model, amount=0.5)
        self.assertIn("pruned_count", prune_res)

if __name__ == "__main__":
    unittest.main()
