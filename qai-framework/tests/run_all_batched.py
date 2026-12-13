"""Run the qai test suite in batches (to fit within shell timeouts).

Splits the test files into N batches, runs each batch via the same
style-aware dispatch as run_all.py, and accumulates the results into
a single summary at the end.
"""
import os, re, sys, subprocess, time

TEST_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(TEST_DIR)
sys.path.insert(0, PROJECT_ROOT)

env = os.environ.copy()
env["PYTHONPATH"] = PROJECT_ROOT + os.pathsep + env.get("PYTHONPATH", "")

test_files = sorted(f for f in os.listdir(TEST_DIR) if f.startswith("test_") and f.endswith(".py"))

PER_FILE_TIMEOUT = 180
BATCH_SIZE = 33  # ~3 batches for 99 files

_PYTEST_FUNC_RE = re.compile(r"^([ \t]*)def test_", re.MULTILINE)


def _is_pytest_style(path: str) -> bool:
    with open(path, "r", errors="replace") as f:
        src = f.read()
    return bool(_PYTEST_FUNC_RE.search(src))


passed, failed, errored = [], [], []
start = time.time()

batches = [test_files[i:i + BATCH_SIZE] for i in range(0, len(test_files), BATCH_SIZE)]
for batch_idx, batch in enumerate(batches, 1):
    print(f"\n{'=' * 70}")
    print(f"BATCH {batch_idx}/{len(batches)} ({len(batch)} files)")
    print(f"{'=' * 70}", flush=True)
    for tf in batch:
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
                cmd, capture_output=True, text=True,
                timeout=PER_FILE_TIMEOUT, cwd=TEST_DIR, env=env,
            )
            elapsed = time.time() - t0
            if result.returncode == 0:
                passed.append((tf, elapsed))
                tag = "pytest" if pytest_style else "script"
                print(f"  PASS  {tf:50s}  {elapsed:5.1f}s  [{tag}]", flush=True)
            else:
                tail = (result.stdout or "") + "\n" + (result.stderr or "")
                tail_lines = tail.splitlines()[-6:]
                failed.append((tf, "\n".join(tail_lines)))
                tag = "pytest" if pytest_style else "script"
                print(f"  FAIL  {tf:50s}  {elapsed:5.1f}s  [{tag}]", flush=True)
                for line in tail_lines:
                    print(f"        {line}", flush=True)
        except subprocess.TimeoutExpired:
            errored.append((tf, f"TIMEOUT (>{PER_FILE_TIMEOUT}s)"))
            print(f"  TMO   {tf:50s}  >{PER_FILE_TIMEOUT}s", flush=True)
        except Exception as e:
            errored.append((tf, str(e)[:100]))
            print(f"  ERR   {tf:50s}  {e}", flush=True)

print()
print("=" * 70)
print("TEST SUMMARY (all batches)")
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
