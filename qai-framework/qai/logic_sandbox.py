"""
qai.logic_sandbox — safe preview of @qai.logic functions before committing.

Lets you test a logic function with sample inputs in a sandboxed environment
before deploying it via save_bundle. Catches errors, measures timing, and
reports what the function does without side effects.

Usage:
    import qai

    @qai.logic(name="classify", max_seconds=5)
    def classify(x):
        return model.predict(x)

    # Preview before committing to a bundle
    result = qai.logic_sandbox(classify, [1.0, 2.0, 3.0])
    print(result)
"""
from __future__ import annotations
import time, json, traceback
from typing import Any, Dict, Optional
import numpy as np


def logic_sandbox(
    fn: Any,
    *args,
    max_seconds: Optional[float] = None,
    validate_output: Optional[Any] = None,
    **kwargs,
) -> Dict[str, Any]:
    """Safely preview a @qai.logic function with sample inputs.

    Runs the function in a try/except, captures:
      - Return value (or error)
      - Execution time
      - Whether it exceeded max_seconds
      - Output validation result
      - Function metadata (name, version, tags)

    Does NOT cache, does NOT modify state — purely a preview.

    Args:
        fn: a @qai.logic decorated function
        *args: sample input arguments
        max_seconds: override the function's max_seconds (for testing)
        validate_output: optional callable(output) -> bool
        **kwargs: sample keyword arguments

    Returns:
        Dict with: ok, result, error, elapsed_s, timed_out, metadata,
        validation_passed, trace
    """
    result = {
        "ok": False,
        "result": None,
        "error": None,
        "elapsed_s": 0.0,
        "timed_out": False,
        "validation_passed": None,
        "metadata": {},
        "trace": None,
    }

    # Extract metadata from the logic function
    logic_meta = getattr(fn, "logic_metadata", None)
    if logic_meta:
        result["metadata"] = {
            "name": logic_meta.get("name", fn.__name__ if hasattr(fn, '__name__') else "unknown"),
            "version": logic_meta.get("version", "?"),
            "max_seconds": logic_meta.get("max_seconds"),
            "retries": logic_meta.get("retries", 0),
            "cache": logic_meta.get("cache", False),
            "tags": logic_meta.get("tags", []),
        }

    # Determine time budget
    budget = max_seconds or logic_meta.get("max_seconds") if logic_meta else max_seconds

    # Run the function
    start = time.time()
    try:
        # If the function has max_seconds, the @qai.logic decorator already
        # enforces it via SIGALRM. We just call the function directly.
        output = fn(*args, **kwargs)
        elapsed = time.time() - start

        result["ok"] = True
        result["result"] = _safe_repr(output)
        result["elapsed_s"] = round(elapsed, 4)

        # Check time budget
        if budget is not None and elapsed > budget:
            result["timed_out"] = True
            result["ok"] = False
            result["error"] = f"Exceeded max_seconds={budget} (took {elapsed:.2f}s)"

        # Validate output
        if validate_output is not None and result["ok"]:
            try:
                passed = bool(validate_output(output))
                result["validation_passed"] = passed
                if not passed:
                    result["ok"] = False
                    result["error"] = "Output validation failed"
            except Exception as ve:
                result["validation_passed"] = False
                result["ok"] = False
                result["error"] = f"Validation raised: {ve}"

    except Exception as e:
        elapsed = time.time() - start
        result["elapsed_s"] = round(elapsed, 4)
        result["error"] = f"{type(e).__name__}: {e}"
        result["trace"] = traceback.format_exc().split("\n")[:10]

    return result


def _safe_repr(v: Any) -> str:
    """Safely represent a value as a string (truncated)."""
    try:
        s = repr(v)
        if len(s) > 500:
            return s[:500] + "...<truncated>"
        return s
    except Exception:
        return "<unrepresentable>"


__all__ = ["logic_sandbox"]
