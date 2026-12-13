"""Collect real per-test pass/skip/fail counts across the whole suite.

Runs each test file via pytest, parses the summary line, and accumulates
the per-test counts. Prints a per-file breakdown and a grand total.
"""
import os, re, sys, subprocess, time

TEST_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tests")
TEST_DIR = os.path.abspath(TEST_DIR)
PROJECT_ROOT = os.path.dirname(TEST_DIR)
sys.path.insert(0, PROJECT_ROOT)

env = os.environ.copy()
env["PYTHONPATH"] = PROJECT_ROOT + os.pathsep + env.get("PYTHONPATH", "")

test_files = sorted(f for f in os.listdir(TEST_DIR) if f.startswith("test_") and f.endswith(".py"))

total_pass, total_skip, total_fail, total_err = 0, 0, 0, 0
per_file = []
start = time.time()

for tf in test_files:
    path = os.path.join(TEST_DIR, tf)
    result = subprocess.run(
        [sys.executable, "-m", "pytest", path, "-q", "--tb=no", "--no-header",
         "-p", "no:cacheprovider"],
        capture_output=True, text=True, timeout=300, cwd=TEST_DIR, env=env,
    )
    out = result.stdout
    # Parse the last summary line: "X passed, Y skipped, Z failed"
    nums = {"passed": 0, "skipped": 0, "failed": 0, "error": 0}
    for line in out.splitlines():
        for n, k in re.findall(r"(\d+) (passed|skipped|failed|error)", line):
            nums[k] = int(n)
    p, s, f, e = nums["passed"], nums["skipped"], nums["failed"], nums["error"]
    total_pass += p
    total_skip += s
    total_fail += f
    total_err += e
    per_file.append((tf, p, s, f, e))
    status = "OK" if f == 0 and e == 0 else "FAIL"
    print(f"  {status}  {tf:50s}  {p:4d}p {s:3d}s {f:3d}f {e:3d}e", flush=True)

elapsed = time.time() - start
print()
print("=" * 70)
print(f"GRAND TOTAL ({len(test_files)} files, {elapsed:.0f}s)")
print(f"  Passed:  {total_pass}")
print(f"  Skipped: {total_skip}")
print(f"  Failed:  {total_fail}")
print(f"  Errors:  {total_err}")
print(f"  Total:   {total_pass + total_skip + total_fail + total_err}")
print("=" * 70)

# List files with any skips (so we can see what's still being skipped)
skipped_files = [(tf, s) for tf, p, s, f, e in per_file if s > 0]
if skipped_files:
    print(f"\nFiles with skips ({len(skipped_files)}):")
    for tf, s in sorted(skipped_files, key=lambda x: -x[1]):
        print(f"  {s:3d} skipped  {tf}")

# List files with any failures
failed_files = [(tf, f, e) for tf, p, s, f, e in per_file if f > 0 or e > 0]
if failed_files:
    print(f"\nFiles with failures ({len(failed_files)}):")
    for tf, f, e in failed_files:
        print(f"  {f}f {e}e  {tf}")

sys.exit(0 if total_fail == 0 and total_err == 0 else 1)
