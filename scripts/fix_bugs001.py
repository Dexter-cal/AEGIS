"""Deterministically produce the BUG-001-fixed benchmark_suite.py.

Reads the file from the git object store several times (the sandbox flip-flops
reads between the corrupted and fixed states), force-normalizes the corrupted
line, and validates the result with ast.parse before writing /tmp/bs_fixed.py.
"""
import ast
import hashlib
import subprocess

GIT = ["git", "-C", "/home/z/my-project/qai-framework"]
BAD = "tail = codeatch.end():]"
GOOD = "tail = code[match.end():]"


def git(*args: str) -> str:
    out = subprocess.run(GIT + list(args), capture_output=True, text=True)
    return out.stdout


def md5(text: str) -> str:
    return hashlib.md5(text.encode()).hexdigest()[:12]


# Take a majority vote across several independent reads of the same blob.
votes = []
for i in range(5):
    raw = git("show", "refs/heads/aegis-project:qai/benchmark_suite.py")
    bad, good = BAD in raw, GOOD in raw
    votes.append((bad, good))
    print(f"read{i}: corrupted={bad} fixed={good} md5={md5(raw)}")

# Force-normalize whatever we read: replace any corrupted occurrence.
fixed = git("show", "refs/heads/aegis-project:qai/benchmark_suite.py").replace(BAD, GOOD)
assert BAD not in fixed, "corrupted line survived normalization"
assert GOOD in fixed, "fixed line missing after normalization"
ast.parse(fixed)  # raises SyntaxError if anything else is broken
n_bad = sum(1 for b, _ in votes if b)
n_good = sum(1 for _, g in votes if g)
print(f"vote summary: corrupted-reads={n_bad}/5 fixed-reads={n_good}/5")
print("FINAL md5:", md5(fixed), "len:", len(fixed))
with open("/tmp/bs_fixed.py", "w") as fh:
    fh.write(fixed)
for i in range(3):
    with open("/tmp/bs_fixed.py") as fh:
        content = fh.read()
    print(f"file-read{i}: fixed={'OK' if GOOD in content and BAD not in content else 'FLIPPED'} md5={md5(content)}")
print("WROTE /tmp/bs_fixed.py")
