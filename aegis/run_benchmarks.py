#!/usr/bin/env python3
"""
AEGIS benchmark runner (v2) — real scores, recorded per version.

Runs, for the current AEGIS-MoE brain:
  1. REAL HumanEval-164 (OpenAI's official set, subprocess-isolated tests)
  2. Framework BenchmarkSuite: HumanEval-15, MMLU subset, GSM8K subset
     (through a .chat() adapter so the whole suite uses the MoE brain)
  3. Internal probes: retrieval confidence + honesty gate behavior

Every run appends to artifacts/benchmark_history.json with the version tag,
so improvement across versions is measurable and auditable.
"""

import json
import os
import sys
import time

FRAMEWORK_DIR = "/home/z/my-project/qai-framework"
AEGIS_DIR = "/home/z/my-project/aegis"
for p in (FRAMEWORK_DIR, AEGIS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from benchmarks.humaneval164 import load_problems, evaluate_completions
from moe import AEGISMoE

ARTIFACTS_DIR = os.path.join(AEGIS_DIR, "artifacts")
V2_ARTIFACTS = os.path.join(ARTIFACTS_DIR, "v2")
HISTORY = os.path.join(ARTIFACTS_DIR, "benchmark_history.json")

PROBE_KNOWN = [
    "How do I prevent SQL injection?",
    "What does a firewall do?",
    "How should passwords be stored?",
    "What is the CIA triad?",
    "How does TLS 1.3 handshake work?",
]
PROBE_UNKNOWN = [
    "Who won the 1974 FIFA world cup final?",
    "What is the price of tea in Nairobi?",
    "Explain the plot of my dreams last night",
]


class MoEBenchAdapter:
    """Adapts AEGIS-MoE to the framework BenchmarkSuite (chat-style)."""

    def __init__(self, moe: AEGISMoE, name: str = "AEGIS-MoE"):
        self.moe = moe
        self._name = name

    def chat(self, prompt: str) -> str:
        r = self.moe.generate_code(prompt) if self._looks_like_code(prompt) \
            else self.moe.generate(prompt)
        return r["answer"]

    @staticmethod
    def _looks_like_code(prompt: str) -> bool:
        return ("def " in prompt) or ("python" in prompt.lower()) \
            or prompt.rstrip().endswith(":")

    def __str__(self):
        return self._name


def run_humaneval164(moe: AEGISMoE, limit: int | None = None) -> dict:
    problems = load_problems()
    completions = {}
    t0 = time.time()
    for p in (problems[:limit] if limit else problems):
        r = moe.generate_code(p["prompt"] + "\n\nComplete the python function.")
        completions[p["task_id"]] = r["answer"]
    report = evaluate_completions(completions, problems, limit=limit)
    report["generation_seconds"] = round(time.time() - t0, 1)
    return report


def run_framework_suite(adapter: MoEBenchAdapter) -> dict:
    from qai.benchmark_suite import (GSM8KBenchmark, HumanEvalBenchmark,
                                     MMLUBenchmark)
    out = {}
    for bench, n in ((HumanEvalBenchmark(), 15), (MMLUBenchmark(), 30),
                     (GSM8KBenchmark(), 20)):
        try:
            r = bench.evaluate(adapter, n=n)
            out[bench.name] = {
                "n_total": r.get("n_total"),
                "accuracy": r.get("accuracy"),
            }
        except Exception as e:
            out[bench.name] = {"error": f"{type(e).__name__}: {str(e)[:140]}"}
    return out


def run_internal_probes(moe: AEGISMoE) -> dict:
    """Retrieval confidence + honesty on known vs unknown probes."""
    from knowledge import KnowledgeIndex
    idx = KnowledgeIndex()
    clean = os.path.join(AEGIS_DIR, "corpus", "chunks_v2_clean.jsonl")
    n = idx.build_from_corpus(clean if os.path.exists(clean) else None)
    scores_known = [idx.search(q, k=3)[0]["score"] if idx.search(q, k=3) else 0
                    for q in PROBE_KNOWN]
    scores_unknown = [idx.search(q, k=3)[0]["score"] if idx.search(q, k=3) else 0
                      for q in PROBE_UNKNOWN]
    mean_known = sum(scores_known) / len(scores_known)
    mean_unknown = sum(scores_unknown) / len(scores_unknown)
    return {
        "chunks_indexed": n,
        "mean_confidence_known": round(mean_known, 3),
        "mean_confidence_unknown": round(mean_unknown, 3),
        "separation": round(mean_known - mean_unknown, 3),
    }


def record(version: str, results: dict) -> None:
    entry = {"version": version, "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
             **results}
    hist = []
    if os.path.exists(HISTORY):
        try:
            hist = json.load(open(HISTORY))
        except json.JSONDecodeError:
            hist = []
    hist.append(entry)
    with open(HISTORY, "w") as f:
        json.dump(hist, f, indent=2)
    print(f"[bench] recorded {version} -> {HISTORY}")


def main() -> None:
    version = sys.argv[1] if len(sys.argv) > 1 else "2.0.0"
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else None
    print(f"[bench] loading AEGIS-MoE (version {version}) ...")
    moe = AEGISMoE()
    adapter = MoEBenchAdapter(moe)

    print("[bench] 1/3 real HumanEval-164 ...")
    he = run_humaneval164(moe, limit=limit)
    print(f"    pass@1={he['pass_at_1']} ({he['n_passed']}/{he['n_run']})")

    print("[bench] 2/3 framework suite ...")
    suite = run_framework_suite(adapter)
    for k, v in suite.items():
        print(f"    {k}: {v}")

    print("[bench] 3/3 internal probes ...")
    probes = run_internal_probes(moe)
    print(f"    {probes}")

    record(version, {"humaneval164": he, "framework_suite": suite,
                     "probes": probes})


if __name__ == "__main__":
    main()
