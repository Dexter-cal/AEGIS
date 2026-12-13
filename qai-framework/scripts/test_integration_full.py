#!/usr/bin/env python3
"""Comprehensive integration test: build→train→predict→save→load→bundle→serve.

Exercises the full qai lifecycle for multiple techniques to catch
cross-module integration bugs that unit tests miss.

Run:
    python scripts/test_integration_full.py
"""
import os, sys, tempfile, json, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import warnings; warnings.filterwarnings("ignore")
import numpy as np
import qai

passed = 0
failed = 0
failures = []

def test(name, fn):
    global passed, failed
    try:
        fn()
        print(f"  PASS  {name}")
        passed += 1
    except Exception as e:
        print(f"  FAIL  {name}: {type(e).__name__}: {str(e)[:100]}")
        failed += 1
        failures.append((name, f"{type(e).__name__}: {e}"))

# =====================================================================
# Section 1: Classical ML lifecycle (regression, classifier, knn)
# =====================================================================
print("\n=== Section 1: Classical ML lifecycle ===")

def test_regression_lifecycle():
    """build → train → predict → save_model → load_model → predict again"""
    m = qai.build(technique="regression")
    X = [[1.0], [2.0], [3.0], [4.0], [5.0]]
    y = [2.0, 4.0, 6.0, 8.0, 10.0]
    m.train(X, y, verbose=False)
    pred1 = m.predict([[6.0]])
    # Save + load
    with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as f:
        path = f.name
    try:
        qai.save_model(m, path)
        m2 = qai.load_model(path)
        pred2 = m2.predict([[6.0]])
        assert abs(float(pred1[0]) - float(pred2[0])) < 0.01, \
            f"loaded model predicts differently: {pred1} vs {pred2}"
    finally:
        os.unlink(path)
test("regression build→train→predict→save→load→predict", test_regression_lifecycle)

def test_classifier_lifecycle():
    m = qai.build(technique="classifier")
    X = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [1.5, 2.5], [4.5, 5.5]]
    y = [0, 1, 1, 0, 1]
    m.train(X, y, verbose=False)
    pred = m.predict([[2.0, 3.0]])
    assert pred is not None
test("classifier build→train→predict", test_classifier_lifecycle)

def test_knn_lifecycle():
    m = qai.build(technique="knn", k=3)
    X = [[0.0, 0.0], [1.0, 1.0], [0.1, 0.1], [0.9, 0.9], [0.5, 0.5]]
    y = [0, 1, 0, 1, 0]
    m.train(X, y, verbose=False)
    pred = m.predict([[0.05, 0.05]])
    assert pred is not None
test("knn build→train→predict", test_knn_lifecycle)

# =====================================================================
# Section 2: Bundle lifecycle (save→verify→load→predict)
# =====================================================================
print("\n=== Section 2: Bundle lifecycle ===")

def test_bundle_lifecycle():
    """save_bundle → verify_bundle → load_bundle → predict"""
    m = qai.build(technique="regression")
    m.train([[1.0], [2.0], [3.0]], [2.0, 4.0, 6.0], verbose=False)
    
    tmpdir = tempfile.mkdtemp()
    path = os.path.join(tmpdir, "model.qmodel")
    key = "test-key-12345"
    try:
        qai.save_bundle(m, path, sign_key=key)
        assert qai.verify_bundle(path, sign_key=key)
        bundle = qai.load_bundle(path, sign_key=key)
        pred = bundle.model.predict([[4.0]])
        assert abs(float(pred[0]) - 8.0) < 0.1, f"bundle predict wrong: {pred}"
    finally:
        import shutil; shutil.rmtree(tmpdir, ignore_errors=True)
test("bundle save→verify→load→predict", test_bundle_lifecycle)

def test_bundle_with_logic():
    """save_bundle with logic → load → call logic function"""
    @qai.logic
    def decision(x):
        return 1 if x > 5 else 0
    
    m = qai.build(technique="classifier")
    X = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    y = np.array([0, 1, 0])
    m.train(X, y, verbose=False)
    
    tmpdir = tempfile.mkdtemp()
    path = os.path.join(tmpdir, "model.qmodel")
    key = "logic-key"
    try:
        qai.save_bundle(m, path, logic_fns=[decision], sign_key=key)
        bundle = qai.load_bundle(path, sign_key=key)
        fn = next(iter(bundle.logic_fns.values()))
        assert fn(10) == 1
        assert fn(3) == 0
    finally:
        import shutil; shutil.rmtree(tmpdir, ignore_errors=True)
test("bundle with logic save→load→call", test_bundle_with_logic)

# =====================================================================
# Section 3: Torch technique lifecycle
# =====================================================================
print("\n=== Section 3: Torch technique lifecycle ===")

def test_neural_network_lifecycle():
    m = qai.build(technique="neural_network", hidden_dim=16, epochs=3)
    X = np.random.randn(20, 4).astype(np.float32)
    y = np.random.randint(0, 3, 20)
    m.train(X, y, verbose=False)
    pred = m.predict(X[:5])
    assert pred is not None
    # predict_proba
    proba = m.predict_proba(X[:5])
    assert proba is not None
test("neural_network build→train→predict→predict_proba", test_neural_network_lifecycle)

def test_autoencoder_lifecycle():
    m = qai.build(technique="autoencoder", input_dim=16, latent_dim=4, epochs=2)
    X = np.random.randn(20, 16).astype(np.float32)
    m.train(X, verbose=False)
    recon = m.predict(X[:5])
    assert recon is not None
test("autoencoder build→train→predict", test_autoencoder_lifecycle)

def test_vae_lifecycle():
    m = qai.build(technique="vae", input_dim=16, latent_dim=4, epochs=2)
    X = np.random.randn(20, 16).astype(np.float32)
    m.train(X, verbose=False)
    # VAE can predict with input (reconstruct) or without (generate)
    recon = m.predict(X[:3])
    sample = m.predict()  # generate from random noise
    assert recon is not None
    assert sample is not None
test("vae build→train→reconstruct→generate", test_vae_lifecycle)

# =====================================================================
# Section 4: Cross-validation + explain
# =====================================================================
print("\n=== Section 4: Cross-validation + explain ===")

def test_cross_validate():
    from qai.core.cross_validation import cross_validate
    X = np.array([[float(i)] for i in range(1, 21)])
    y = 2.0 * X.ravel() + 1.0
    result = cross_validate(lambda: qai.build(technique="regression"), X, y, k=5, verbose=False)
    assert result["task_type"] == "regression"
    assert result["mean_r2"] > 0.9
test("cross_validate regression", test_cross_validate)

def test_explain():
    m = qai.build(technique="regression")
    X = [[1.0, 2.0], [2.0, 3.0], [3.0, 4.0], [4.0, 5.0]]
    y = [3.0, 5.0, 7.0, 9.0]
    m.train(X, y, verbose=False)
    result = m.explain([2.5, 3.5])
    assert result is not None
test("model.explain()", test_explain)

# =====================================================================
# Section 5: Federation lifecycle
# =====================================================================
print("\n=== Section 5: Federation lifecycle ===")

def test_federation_lifecycle():
    from qai.federation import FederatedServer, FederationConfig, Client
    clients_data = [
        (np.random.randn(15, 1) + i, 2.0 * (np.random.randn(15, 1) + i).ravel() + 1.0)
        for i in range(3)
    ]
    model_template = qai.build(technique="regression")
    config = FederationConfig(n_rounds=3, clients_per_round=3, dp_enabled=False)
    server = FederatedServer(model_template, config=config)
    for i, (X, y) in enumerate(clients_data):
        server.register_client(Client(f"c{i}", X, y, model_template))
    rounds = server.run()
    assert len(rounds) == 3
    # Model should have learned (weight_delta > 0 on first round)
    assert rounds[0].weight_delta > 0, f"first round delta should be > 0: {rounds[0].weight_delta}"
test("federation 3-round lifecycle", test_federation_lifecycle)

# =====================================================================
# Section 6: MCP tools
# =====================================================================
print("\n=== Section 6: MCP tools ===")

def test_calculator():
    from qai.mcp import CalculatorTool
    tool = CalculatorTool()
    result = tool.run("2 + 3 * 4")
    assert result["value"] == 14
test("calculator 2 + 3 * 4 = 14", test_calculator)

def test_filesystem_tool():
    from qai.mcp import FilesystemTool
    tmpdir = tempfile.mkdtemp()
    tool = FilesystemTool(allowed_dirs=[tmpdir])
    # Write
    tool.run("write", os.path.join(tmpdir, "test.txt"), content="hello")
    # Read
    content = tool.run("read", os.path.join(tmpdir, "test.txt"))
    assert content == "hello"
    import shutil; shutil.rmtree(tmpdir, ignore_errors=True)
test("filesystem write→read", test_filesystem_tool)

# =====================================================================
# Section 7: Drift detection
# =====================================================================
print("\n=== Section 7: Drift detection ===")

def test_drift_detection():
    baseline = np.random.randn(200, 3)
    detector = qai.DriftDetector(baseline=baseline, method="ks")
    # No drift
    new_batch = np.random.randn(100, 3)
    report = detector.detect(new_batch)
    assert isinstance(report, qai.DriftReport)
    # With drift (different distribution)
    drifted_batch = np.random.randn(100, 3) * 3.0 + 2.0
    report2 = detector.detect(drifted_batch)
    assert report2.drifted, "should detect drift with shifted distribution"
test("drift detection ks method", test_drift_detection)

# =====================================================================
# Section 8: Workflow execution
# =====================================================================
print("\n=== Section 8: Workflow execution ===")

def test_workflow_classification():
    from qai.workflow import execute
    result = execute("classification")
    assert isinstance(result, dict)
    assert len(result) > 0
test("workflow classification template", test_workflow_classification)

def test_workflow_regression():
    from qai.workflow import execute
    result = execute("regression")
    assert isinstance(result, dict)
test("workflow regression template", test_workflow_regression)

# =====================================================================
# Summary
# =====================================================================
print(f"\n{'='*60}")
print(f"Results: {passed} passed, {failed} failed (of {passed+failed})")
if failures:
    print("Failures:")
    for name, detail in failures:
        print(f"  - {name}: {detail}")
print(f"{'='*60}")
sys.exit(1 if failed > 0 else 0)
