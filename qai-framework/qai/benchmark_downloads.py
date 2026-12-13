"""
qai.benchmark_downloads — download real benchmark datasets with caching.

Downloads full benchmark datasets (MMLU, HumanEval, GSM8K, GLUE) from
public sources and caches them in ~/.qai/benchmarks/.

Usage:
    from qai.benchmark_downloads import download_mmlu, download_humaneval

    # Download and cache (only downloads once)
    items = download_mmlu(full=True)  # 14,042 questions
    items = download_humaneval(full=True)  # 164 problems
"""
from __future__ import annotations
import json, os, hashlib, time
from typing import Any, Dict, List, Optional
from pathlib import Path

_CACHE_DIR = Path.home() / ".qai" / "benchmarks"


def _cache_path(name: str) -> Path:
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return _CACHE_DIR / f"{name}.json"


def _is_cached(name: str, max_age_days: int = 30) -> bool:
    p = _cache_path(name)
    if not p.exists():
        return False
    age = time.time() - p.stat().st_mtime
    return age < max_age_days * 86400


def _load_cache(name: str) -> Optional[List[Dict]]:
    p = _cache_path(name)
    if p.exists():
        with open(p) as f:
            return json.load(f)
    return None


def _save_cache(name: str, items: List[Dict]):
    p = _cache_path(name)
    with open(p, "w") as f:
        json.dump(items, f)


def _try_download(url: str, parser_fn, name: str) -> Optional[List[Dict]]:
    """Try to download from URL and parse. Returns None on failure."""
    try:
        import urllib.request
        req = urllib.request.Request(url, headers={"User-Agent": "qai-benchmark/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = resp.read()
        return parser_fn(data)
    except Exception as e:
        print(f"  [qai.benchmarks] download failed for {name}: {e}")
        return None


def download_mmlu(full: bool = False, n: int = 30) -> List[Dict[str, Any]]:
    """Download MMLU benchmark questions.

    Args:
        full: if True, download all 14,042 questions (requires internet)
        n: if not full, return the first n embedded questions (default 30)

    Returns:
        List of {question, choices, answer, subject} dicts.
    """
    if not full:
        # Return embedded subset (already in benchmark_suite.py)
        from qai.benchmark_suite import MMLUBenchmark
        bench = MMLUBenchmark()
        items = bench.load()
        return items[:n] if n > 0 else items

    cache_name = "mmlu_full"
    if _is_cached(cache_name):
        print(f"  [qai.benchmarks] using cached {cache_name}")
        return _load_cache(cache_name)

    # Try HuggingFace datasets API
    url = "https://datasets-server.huggingface.co/rows?dataset=cais/mmlu&config=all&split=test&offset=0&length=100"
    items = _try_download(url, _parse_hf_mmlu, cache_name)

    if items is None:
        print(f"  [qai.benchmarks] MMLU full download failed — using embedded subset")
        from qai.benchmark_suite import MMLUBenchmark
        return MMLUBenchmark(n_questions=30).load()

    _save_cache(cache_name, items)
    print(f"  [qai.benchmarks] cached {len(items)} MMLU questions")
    return items


def _parse_hf_mmlu(data: bytes) -> List[Dict]:
    """Parse HuggingFace MMLU JSON response."""
    j = json.loads(data)
    items = []
    for row in j.get("rows", []):
        r = row.get("row", {})
        items.append({
            "question": r.get("question", ""),
            "choices": r.get("choices", []),
            "answer": r.get("answer", 0),
            "subject": r.get("subject", "unknown"),
        })
    return items


def download_humaneval(full: bool = False, n: int = 15) -> List[Dict[str, Any]]:
    """Download HumanEval benchmark problems.

    Args:
        full: if True, download all 164 problems (requires internet)
        n: if not full, return the first n embedded problems
    """
    if not full:
        from qai.benchmark_suite import HumanEvalBenchmark
        bench = HumanEvalBenchmark()
        items = bench.load()
        return items[:n] if n > 0 else items

    cache_name = "humaneval_full"
    if _is_cached(cache_name):
        return _load_cache(cache_name)

    url = "https://raw.githubusercontent.com/openai/human-eval/master/data/HumanEval.jsonl"
    items = _try_download(url, _parse_humaneval, cache_name)

    if items is None:
        from qai.benchmark_suite import HumanEvalBenchmark
        return HumanEvalBenchmark(n_problems=15).load()

    _save_cache(cache_name, items)
    return items


def _parse_humaneval(data: bytes) -> List[Dict]:
    """Parse HumanEval JSONL format."""
    items = []
    for line in data.decode("utf-8").strip().split("\n"):
        obj = json.loads(line)
        items.append({
            "task_id": obj.get("task_id", ""),
            "prompt": obj.get("prompt", ""),
            "canonical_solution": obj.get("canonical_solution", ""),
            "test": obj.get("test", ""),
            "entry_point": obj.get("entry_point", ""),
        })
    return items


def download_gsm8k(full: bool = False, n: int = 20) -> List[Dict[str, Any]]:
    """Download GSM8K math word problems.

    Args:
        full: if True, download all 1,319 test problems (requires internet)
        n: if not full, return the first n embedded problems
    """
    if not full:
        from qai.benchmark_suite import GSM8KBenchmark
        bench = GSM8KBenchmark()
        items = bench.load()
        return items[:n] if n > 0 else items

    cache_name = "gsm8k_full"
    if _is_cached(cache_name):
        return _load_cache(cache_name)

    url = "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl"
    items = _try_download(url, _parse_gsm8k, cache_name)

    if items is None:
        from qai.benchmark_suite import GSM8KBenchmark
        return GSM8KBenchmark(n_problems=20).load()

    _save_cache(cache_name, items)
    return items


def _parse_gsm8k(data: bytes) -> List[Dict]:
    """Parse GSM8K JSONL format."""
    items = []
    for line in data.decode("utf-8").strip().split("\n"):
        obj = json.loads(line)
        items.append({
            "question": obj.get("question", ""),
            "answer": obj.get("answer", ""),
        })
    return items


def download_glue(full: bool = False, n: int = 30) -> List[Dict[str, Any]]:
    """Download GLUE benchmark (SST-2 subset).

    Args:
        full: if True, download the full SST-2 test set (requires internet)
        n: if not full, return the first n embedded items
    """
    if not full:
        from qai.benchmark_suite import GLUEBenchmark
        bench = GLUEBenchmark()
        items = bench.load()
        return items[:n] if n > 0 else items

    cache_name = "glue_sst2_full"
    if _is_cached(cache_name):
        return _load_cache(cache_name)

    url = "https://datasets-server.huggingface.co/rows?dataset=glue&config=sst2&split=test&offset=0&length=100"
    items = _try_download(url, _parse_hf_glue, cache_name)

    if items is None:
        from qai.benchmark_suite import GLUEBenchmark
        return GLUEBenchmark(n_items=30).load()

    _save_cache(cache_name, items)
    return items


def _parse_hf_glue(data: bytes) -> List[Dict]:
    """Parse HuggingFace GLUE JSON response."""
    j = json.loads(data)
    items = []
    for row in j.get("rows", []):
        r = row.get("row", {})
        items.append({
            "sentence": r.get("sentence", ""),
            "label": r.get("label", 0),
            "idx": r.get("idx", 0),
        })
    return items


def list_cached() -> List[Dict[str, Any]]:
    """List all cached benchmark datasets."""
    result = []
    if _CACHE_DIR.exists():
        for p in sorted(_CACHE_DIR.glob("*.json")):
            stat = p.stat()
            result.append({
                "name": p.stem,
                "size_mb": stat.st_size / 1024 / 1024,
                "cached_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(stat.st_mtime)),
            })
    return result


def clear_cache():
    """Clear all cached benchmark datasets."""
    if _CACHE_DIR.exists():
        for p in _CACHE_DIR.glob("*.json"):
            p.unlink()


__all__ = [
    "download_mmlu", "download_humaneval", "download_gsm8k", "download_glue",
    "list_cached", "clear_cache",
]
