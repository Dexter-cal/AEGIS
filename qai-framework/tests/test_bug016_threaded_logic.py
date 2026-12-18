#!/usr/bin/env python3
"""BUG-015 regression: @qai.logic tools with max_seconds must NOT crash
when called from a non-main thread (uvicorn/FastAPI threadpool pattern).

Before the fix, the SIGALRM deadline wrapper called signal.signal() in the
worker thread -> ValueError("signal only works in main thread") -> every
tool call under a threaded server returned HTTP 500.

Run: python tests/test_bug015_threaded_logic.py
"""
import sys
import threading

sys.path.insert(0, ".")

import qai


@qai.logic(name="bug015_main_ok", max_seconds=5.0)
def _main_thread_tool(x: int) -> int:
    return x * 2


@qai.logic(name="bug015_worker_ok", max_seconds=5.0)
def _worker_thread_tool(text: str) -> str:
    return text.upper()


results = {}


def worker():
    try:
        r = _worker_thread_tool(text="dictionary tools work in threads")
        results["worker"] = r
    except Exception as e:                       # noqa: BLE001
        results["worker"] = e


def worker_import_and_call():
    """The exact server pattern: define + call inside a threadpool worker."""
    try:
        @qai.logic(name="bug015_inline", max_seconds=3.0)
        def inline(word: str) -> str:
            return f"looked up: {word}"

        results["inline"] = inline(word="serendipity")
    except Exception as e:                       # noqa: BLE001
        results["inline"] = e


def main() -> int:
    # 1. main thread still enforces the deadline path (SIGALRM armed)
    assert _main_thread_tool(x=21) == 42, "main-thread tool call broke"

    # 2. worker thread: the crash case -> must now succeed
    t = threading.Thread(target=worker)
    t.start()
    t.join()
    assert isinstance(results["worker"], str) and \
        results["worker"].isupper(), f"worker call failed: {results['worker']}"

    # 3. tool defined AND called entirely inside a worker thread
    t2 = threading.Thread(target=worker_import_and_call)
    t2.start()
    t2.join()
    assert isinstance(results["inline"], str) and \
        "serendipity" in results["inline"], \
        f"inline worker call failed: {results['inline']}"

    print("BUG-015 REGRESSION TEST: PASS")
    print("  main-thread deadline tool:", _main_thread_tool(x=21))
    print("  worker-thread tool:       ", results["worker"][:40])
    print("  inline worker tool:       ", results["inline"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
