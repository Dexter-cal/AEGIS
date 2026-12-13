#!/usr/bin/env python3
"""Fuzz torch-backed techniques with real PyTorch.

The reviewer tested with a fake torch, so all torch-dependent code was
untested. Real torch is installed (since v1.8.15) but CNN/Transformer/
RNN/GAN/VAE/Diffusion/MoE/GNN/Mamba haven't been fuzzed with real tensor
operations. This script throws malformed and edge-case inputs at each
torch-backed technique to find shape mismatches, dtype errors, and
device-transfer bugs.

Run:
    python scripts/fuzz_torch_techniques.py
"""
from __future__ import annotations
import os
import sys
import time
import traceback

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import warnings
warnings.filterwarnings("ignore")

import numpy as np

# Verify torch is real (not a stub)
try:
    import torch
    import torch.nn as nn
    REAL_TORCH = True
    print(f"PyTorch {torch.__version__} detected (real torch)")
except ImportError:
    print("PyTorch not installed — cannot fuzz torch techniques")
    sys.exit(0)

import qai


def _try(label, fn, expect_error=False):
    """Run fn() and return (status, detail)."""
    t0 = time.time()
    try:
        result = fn()
        elapsed = time.time() - t0
        if expect_error:
            return ("FAIL", f"expected error but got: {str(result)[:80]}", elapsed)
        return ("PASS", "OK", elapsed)
    except Exception as e:
        elapsed = time.time() - t0
        if expect_error:
            return ("PASS", f"correctly raised {type(e).__name__}", elapsed)
        # Check if it's a "real" error (not just a shape mismatch we expected)
        return ("ERROR", f"{type(e).__name__}: {str(e)[:100]}", elapsed)


def _run_section(title, tests):
    print(f"\n{'='*60}\n{title}\n{'='*60}")
    total = len(tests)
    n_pass = n_fail = n_error = 0
    for i, (name, fn, *rest) in enumerate(tests, 1):
        expect_error = rest[0] if rest else False
        status, detail, elapsed = _try(name, fn, expect_error=expect_error)
        marker = {"PASS": ".", "FAIL": "X", "ERROR": "?"}[status]
        print(f"  {marker} [{i:2d}/{total}] {name:55s} {elapsed:5.2f}s  {detail[:50]}")
        if status == "PASS":
            n_pass += 1
        elif status == "FAIL":
            n_fail += 1
        else:
            n_error += 1
    print(f"\n  Summary: {n_pass} PASS, {n_fail} FAIL, {n_error} ERROR (of {total})")
    return n_fail + n_error


# =====================================================================
# Section 1: NeuralNetwork (MLP)
# =====================================================================
def fuzz_neural_network():
    tests = []

    # Normal path — epochs is a technique param, set at build time
    def normal():
        m = qai.build(technique="neural_network", hidden_dim=16, n_layers=2, epochs=2)
        X = np.random.randn(20, 4).astype(np.float32)
        y = np.random.randint(0, 3, 20)
        m.train(X, y, verbose=False)
        pred = m.predict(X[:5])
        return "trained+predicted"
    tests.append(("normal train+predict", normal))

    # Wrong input dim
    def wrong_dim():
        m = qai.build(technique="neural_network", hidden_dim=16, epochs=1)
        X = np.random.randn(10, 4).astype(np.float32)
        y = np.random.randint(0, 3, 10)
        m.train(X, y, verbose=False)
        m.predict(np.random.randn(5, 8).astype(np.float32))  # wrong dim
    tests.append(("predict with wrong input dim", wrong_dim, True))

    # Empty input
    def empty():
        m = qai.build(technique="neural_network", hidden_dim=16, epochs=1)
        m.train(np.array([]).reshape(0, 4), np.array([]), verbose=False)
    tests.append(("train on empty data", empty, True))

    # NaN input
    def nan_input():
        m = qai.build(technique="neural_network", hidden_dim=16, epochs=1)
        X = np.array([[1.0, 2.0, 3.0, 4.0], [float("nan"), 2.0, 3.0, 4.0]],
                     dtype=np.float32)
        y = np.array([0, 1])
        m.train(X, y, verbose=False)
        return "trained with NaN"
    tests.append(("train with NaN input", nan_input))

    # Inf input
    def inf_input():
        m = qai.build(technique="neural_network", hidden_dim=16, epochs=1)
        X = np.array([[1.0, 2.0, 3.0, 4.0], [float("inf"), 2.0, 3.0, 4.0]],
                     dtype=np.float32)
        y = np.array([0, 1])
        m.train(X, y, verbose=False)
        return "trained with inf"
    tests.append(("train with inf input", inf_input))

    # Single sample
    def single_sample():
        m = qai.build(technique="neural_network", hidden_dim=16, epochs=1)
        X = np.random.randn(1, 4).astype(np.float32)
        y = np.array([0])
        m.train(X, y, verbose=False)
        return m.predict(X)
    tests.append(("train on single sample", single_sample))

    # predict_proba
    def predict_proba():
        m = qai.build(technique="neural_network", hidden_dim=16, epochs=2)
        X = np.random.randn(20, 4).astype(np.float32)
        y = np.random.randint(0, 3, 20)
        m.train(X, y, verbose=False)
        proba = m.predict_proba(X[:5])
        return f"proba shape={np.asarray(proba).shape}"
    tests.append(("predict_proba", predict_proba))

    # predict before train
    def predict_before_train():
        m = qai.build(technique="neural_network", hidden_dim=16)
        m.predict(np.random.randn(5, 4).astype(np.float32))
    tests.append(("predict before train", predict_before_train, True))

    return _run_section("Section 1: NeuralNetwork (MLP)", tests)


# =====================================================================
# Section 2: CNN
# =====================================================================
def fuzz_cnn():
    tests = []

    def normal():
        m = qai.build(technique="cnn", n_classes=3, epochs=2)
        X = np.random.randn(10, 1, 8, 8).astype(np.float32)
        y = np.random.randint(0, 3, 10)
        m.train(X, y, verbose=False)
        pred = m.predict(X[:3])
        return "trained+predicted"
    tests.append(("normal train+predict (1x8x8)", normal))

    def wrong_channels():
        m = qai.build(technique="cnn", n_classes=3, epochs=1)
        X = np.random.randn(10, 3, 8, 8).astype(np.float32)  # 3 channels
        y = np.random.randint(0, 3, 10)
        m.train(X, y, verbose=False)
        # Predict with 1 channel
        m.predict(np.random.randn(3, 1, 8, 8).astype(np.float32))
    tests.append(("predict with wrong channel count", wrong_channels, True))

    def wrong_spatial():
        m = qai.build(technique="cnn", n_classes=3, epochs=1)
        X = np.random.randn(10, 1, 8, 8).astype(np.float32)
        y = np.random.randint(0, 3, 10)
        m.train(X, y, verbose=False)
        # Predict with different spatial size
        m.predict(np.random.randn(3, 1, 16, 16).astype(np.float32))
    tests.append(("predict with wrong spatial size", wrong_spatial))

    def flat_input():
        m = qai.build(technique="cnn", n_classes=3, epochs=1)
        X = np.random.randn(10, 1, 8, 8).astype(np.float32)
        y = np.random.randint(0, 3, 10)
        m.train(X, y, verbose=False)
        m.predict(np.random.randn(5, 64).astype(np.float32))  # 2D not 4D
    tests.append(("predict with 2D input (expected 4D)", flat_input, True))

    return _run_section("Section 2: CNN", tests)


# =====================================================================
# Section 3: Transformer
# =====================================================================
def fuzz_transformer():
    tests = []

    def normal():
        m = qai.build(technique="transformer", vocab_size=100, n_classes=3, epochs=2,
                       d_model=32, nhead=2, num_layers=1)
        X = np.random.randint(0, 100, (10, 8))  # 10 samples, seq_len=8
        y = np.random.randint(0, 3, 10)
        m.train(X, y, verbose=False)
        pred = m.predict(X[:3])
        return "trained+predicted"
    tests.append(("normal train+predict (seq=8)", normal))

    def long_seq():
        m = qai.build(technique="transformer", vocab_size=100, n_classes=3, epochs=2,
                       d_model=32, nhead=2, num_layers=1)
        X = np.random.randint(0, 100, (10, 8))
        y = np.random.randint(0, 3, 10)
        m.train(X, y, verbose=False)
        m.predict(np.random.randint(0, 100, (3, 64)))  # longer seq
    tests.append(("predict with longer sequence", long_seq))

    def oob_vocab():
        m = qai.build(technique="transformer", vocab_size=100, n_classes=3, epochs=2,
                       d_model=32, nhead=2, num_layers=1)
        X = np.random.randint(0, 100, (10, 8))
        y = np.random.randint(0, 3, 10)
        m.train(X, y, verbose=False)
        m.predict(np.array([[200, 50, 30]]))  # token 200 > vocab_size
    tests.append(("predict with out-of-vocab token", oob_vocab))

    return _run_section("Section 3: Transformer", tests)


# =====================================================================
# Section 4: RNN (LSTM/GRU)
# =====================================================================
def fuzz_rnn():
    tests = []

    # RNN expects token ID sequences (1-D int arrays), not float features
    def normal():
        m = qai.build(technique="rnn", rnn_type="lstm", hidden_dim=16, n_classes=3, epochs=2,
                       vocab_size=100)
        X = np.random.randint(0, 100, (10, 8))  # token IDs
        y = np.random.randint(0, 3, 10)
        m.train(X, y, verbose=False)
        pred = m.predict(X[:3])
        return "trained+predicted"
    tests.append(("LSTM normal train+predict (token IDs)", normal))

    def gru():
        m = qai.build(technique="rnn", rnn_type="gru", hidden_dim=16, n_classes=3, epochs=2,
                       vocab_size=100)
        X = np.random.randint(0, 100, (10, 8))
        y = np.random.randint(0, 3, 10)
        m.train(X, y, verbose=False)
        return m.predict(X[:3])
    tests.append(("GRU normal train+predict", gru))

    def variable_seq():
        m = qai.build(technique="rnn", rnn_type="lstm", hidden_dim=16, n_classes=3, epochs=2,
                       vocab_size=100)
        X = np.random.randint(0, 100, (10, 8))
        y = np.random.randint(0, 3, 10)
        m.train(X, y, verbose=False)
        m.predict(np.random.randint(0, 100, (3, 12)))  # different seq len
    tests.append(("predict with different seq length", variable_seq))

    return _run_section("Section 4: RNN (LSTM/GRU)", tests)


# =====================================================================
# Section 5: Autoencoder / VAE
# =====================================================================
def fuzz_autoencoder():
    tests = []

    def autoencoder():
        m = qai.build(technique="autoencoder", input_dim=16, latent_dim=4, epochs=2)
        X = np.random.randn(20, 16).astype(np.float32)
        m.train(X, verbose=False)
        recon = m.predict(X[:5])
        return f"recon shape={np.asarray(recon).shape}"
    tests.append(("autoencoder train+reconstruct", autoencoder))

    def vae():
        m = qai.build(technique="vae", input_dim=16, latent_dim=4, epochs=2)
        X = np.random.randn(20, 16).astype(np.float32)
        m.train(X, verbose=False)
        recon = m.predict(X[:5])
        return f"recon shape={np.asarray(recon).shape}"
    tests.append(("VAE train+reconstruct", vae))

    return _run_section("Section 5: Autoencoder / VAE", tests)


# =====================================================================
# Section 6: GAN
# =====================================================================
def fuzz_gan():
    tests = []

    def gan():
        m = qai.build(technique="gan", input_dim=16, latent_dim=4, epochs=2)
        X = np.random.randn(20, 16).astype(np.float32)
        m.train(X, verbose=False)
        # GAN.predict() now accepts no args (generates from random noise)
        samples = m.predict()
        return f"samples shape={np.asarray(samples).shape}"
    tests.append(("GAN train+generate (no args)", gan))

    def gan_sample():
        m = qai.build(technique="gan", input_dim=16, latent_dim=4, epochs=2)
        X = np.random.randn(20, 16).astype(np.float32)
        m.train(X, verbose=False)
        samples = m.technique.sample(n=5)
        return f"samples shape={np.asarray(samples).shape}"
    tests.append(("GAN sample(n=5)", gan_sample))

    return _run_section("Section 6: GAN", tests)


# =====================================================================
# Section 7: MoE / GNN / Mamba (advanced)
# =====================================================================
def fuzz_advanced():
    tests = []

    def moe():
        m = qai.build(technique="moe", input_dim=16, n_experts=3, hidden_dim=8, n_classes=3, epochs=2)
        X = np.random.randn(20, 16).astype(np.float32)
        y = np.random.randint(0, 3, 20)
        m.train(X, y, verbose=False)
        return m.predict(X[:5])
    tests.append(("MoE train+predict", moe))

    def gnn():
        # GNN expects adj_matrix (N×N), not edge_index
        m = qai.build(technique="gnn", input_dim=16, hidden_dim=8, n_classes=3, epochs=2)
        X = np.random.randn(10, 16).astype(np.float32)
        adj = np.zeros((10, 10), dtype=np.float32)
        for i in range(9):
            adj[i][i+1] = 1.0
            adj[i+1][i] = 1.0
        y = np.random.randint(0, 3, 10)
        m.train(X, y, adj_matrix=adj, verbose=False, epochs=2)
        return m.predict(X, adj_matrix=adj)
    tests.append(("GNN train+predict (adj_matrix)", gnn))

    def mamba():
        # Mamba expects token IDs (like RNN/Transformer)
        m = qai.build(technique="mamba", d_model=16, d_state=8, n_classes=3, epochs=2,
                       vocab_size=100)
        X = np.random.randint(0, 100, (10, 8))
        y = np.random.randint(0, 3, 10)
        m.train(X, y, verbose=False)
        return m.predict(X[:3])
    tests.append(("Mamba train+predict (token IDs)", mamba))

    return _run_section("Section 7: MoE / GNN / Mamba", tests)


# =====================================================================
# Main
# =====================================================================
def main():
    print(f"qai v{qai.__version__} torch technique fuzzer")
    print(f"=" * 60)

    total_failures = 0
    total_failures += fuzz_neural_network()
    total_failures += fuzz_cnn()
    total_failures += fuzz_transformer()
    total_failures += fuzz_rnn()
    total_failures += fuzz_autoencoder()
    total_failures += fuzz_gan()
    total_failures += fuzz_advanced()

    print(f"\n{'='*60}")
    if total_failures == 0:
        print("ALL SECTIONS PASSED — no crashes found.")
    else:
        print(f"ISSUES FOUND: {total_failures} test(s) failed or errored.")
        print("Review the X/? lines above. Some may be expected (wrong-input")
        print("rejections), others may be real bugs.")
    print(f"{'='*60}")
    return 1 if total_failures > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
