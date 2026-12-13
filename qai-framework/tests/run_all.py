"""Run all qai tests sequentially and report pass/fail counts.

The runner dispatches each test file to the right invocation based on
its style:

  * **pytest-style** files (containing ``def test_*`` functions, with
    or without ``unittest.TestCase`` classes) are invoked via
    ``python -m pytest <file>``. Pytest discovers both the
    top-level ``def test_*`` functions and any ``TestCase`` classes,
    so every test in the file actually runs. (Running these as plain
    scripts used to invoke ``unittest.main()``, which finds zero
    ``TestCase`` classes for a pure-function file, exits 1, and the
    runner reported "FAIL: NO TESTS RAN" for files that were fine.)
  * **script-style** files (top-level ``assert`` statements, no
    ``def test_*`` functions) are invoked via ``python <file>``.
    Their asserts run as side effects of import, so this is the
    honest way to drive them. (``python -m pytest <file>`` would
    collect 0 tests and exit 5 here, which would be a false FAIL.)

Process isolation between files is preserved either way: a crash or
import-time error in one file does not take down the others.

The runner reports per-file PASS / FAIL / TMO / ERR and a final
summary.
"""
import os, re, sys, subprocess, time
TEST_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(TEST_DIR)
sys.path.insert(0, PROJECT_ROOT)

# Pass project root via env so child processes can find qai
env = os.environ.copy()
env["PYTHONPATH"] = PROJECT_ROOT + os.pathsep + env.get("PYTHONPATH", "")

test_files = sorted(f for f in os.listdir(TEST_DIR) if f.startswith("test_") and f.endswith(".py"))

# Per-file timeout. The biggest file (test_cli.py) takes ~30s; the
# slowest logic-persistence suite takes ~17s. 180s leaves headroom for
# a cold-cache import without letting a genuine hang run forever.
PER_FILE_TIMEOUT = 180

# Match top-level ``def test_*`` or indented ``    def test_*`` (inside
# a TestCase class). Either is enough to make the file pytest-collectable.
_PYTEST_FUNC_RE = re.compile(r"^([ \t]*)def test_", re.MULTILINE)


def _is_pytest_style(path: str) -> bool:
    """True if the file contains any ``def test_*`` function definition
    (top-level or inside a class)."""
    with open(path, "r", errors="replace") as f:
        src = f.read()
    return bool(_PYTEST_FUNC_RE.search(src))


passed, failed, errored = [], [], []
start = time.time()

for tf in test_files:
    path = os.path.join(TEST_DIR, tf)
    pytest_style = _is_pytest_style(path)
    if pytest_style:
        cmd = [sys.executable, "-m", "pytest", path,
               "-q", "--tb=line", "--no-header",
               "-p", "no:cacheprovider"]
    else:
        cmd = [sys.executable, path]
    t0 = time.time()
    try:
        result = subprocess.run(
            cmd,
            capture_output=True, text=True,
            timeout=PER_FILE_TIMEOUT,
            cwd=TEST_DIR, env=env,
        )
        elapsed = time.time() - t0
        if result.returncode == 0:
            passed.append((tf, elapsed))
            tag = "pytest" if pytest_style else "script"
            print(f"  PASS  {tf:50s}  {elapsed:5.1f}s  [{tag}]")
        else:
            tail = (result.stdout or "") + "\n" + (result.stderr or "")
            tail_lines = tail.splitlines()[-6:]
            failed.append((tf, "\n".join(tail_lines)))
            tag = "pytest" if pytest_style else "script"
            print(f"  FAIL  {tf:50s}  {elapsed:5.1f}s  [{tag}]")
            for line in tail_lines:
                print(f"        {line}")
    except subprocess.TimeoutExpired:
        errored.append((tf, f"TIMEOUT (>{PER_FILE_TIMEOUT}s)"))
        print(f"  TMO   {tf:50s}  >{PER_FILE_TIMEOUT}s")
    except Exception as e:
        errored.append((tf, str(e)[:100]))
        print(f"  ERR   {tf:50s}  {e}")

print()
print("=" * 70)
print(f"TEST SUMMARY")
print(f"  Passed:  {len(passed)}")
print(f"  Failed:  {len(failed)}")
print(f"  Errors:  {len(errored)}")
print(f"  Total:   {len(test_files)}")
print(f"  Time:    {time.time()-start:.1f}s")
print("=" * 70)

if failed:
    print("\nFAILURES:")
    for tf, err in failed:
        print(f"\n{tf}:")
        print(f"  {err}")

sys.exit(0 if not failed and not errored else 1)
