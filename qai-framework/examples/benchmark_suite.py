"""Example: Benchmark Suite — evaluate models on standard benchmarks.

Shows how to use qai.BenchmarkSuite to evaluate models on MMLU, HumanEval,
GSM8K, GLUE, CommonsenseQA, and ARC subsets.

Usage:
    python examples/benchmark_suite.py
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import qai

# Build a simple classifier for benchmarking
m = qai.build(technique="classifier")
X = np.random.randn(30, 4)
y = np.random.randint(0, 3, 30)
m.train(X, y, verbose=False)
print("Model trained for benchmarking.\n")

# Run the benchmark suite
try:
    suite = qai.BenchmarkSuite()
    results = suite.run(m, benchmarks=["mmlu", "glue", "arc"])

    print("=" * 60)
    print("Benchmark Results")
    print("=" * 60)
    for name, result in results.items():
        score = result.get("score", result.get("accuracy", "N/A"))
        n = result.get("n_items", "?")
        print(f"  {name:20s}  score={score}  items={n}")
    print("=" * 60)
    print(f"\nOverall: {len(results)} benchmarks run")

except Exception as e:
    print(f"Benchmark suite needs specific setup: {e}")
    print("Running individual benchmark instead...")

    # Run a single benchmark
    from qai.benchmark_suite import MMLUBenchmark
    bench = MMLUBenchmark(n_questions=5)
    result = bench.evaluate(m)
    print(f"MMLU (5 questions): {result}")
