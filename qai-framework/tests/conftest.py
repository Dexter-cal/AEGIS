"""Pytest configuration — ensures test fixtures are importable.

Many test files do `from fixtures_huggingface_iris import load` which
requires the tests/ directory to be on sys.path. Without this conftest.py,
pytest doesn't add tests/ to sys.path, so 19 test files fail to collect
with `ModuleNotFoundError: No module named 'fixtures_huggingface_iris'`.

Some test files are script-style (they run code at import time and call
sys.exit(0) when a dependency is missing). These crash pytest's collector.
We set PYTEST_RUNNING so they can check and skip instead of exiting.
"""
import os
import sys

# Add the tests directory to sys.path so test fixtures are importable
_tests_dir = os.path.dirname(os.path.abspath(__file__))
if _tests_dir not in sys.path:
    sys.path.insert(0, _tests_dir)

# Set PYTEST_RUNNING so script-style tests can skip instead of sys.exit(0)
os.environ["PYTEST_RUNNING"] = "1"
