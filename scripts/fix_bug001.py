#!/usr/bin/env python3
"""Deterministically re-apply the BUG-001 fix to benchmark_suite.py.

The sandbox file-state flip-flop previously captured corrupted bytes into
git (md5 d9e4ca... = the CORRUPTED content, pushed upstream). This script
replaces the corrupted line at the byte level and verifies the result in
the same process AND leaves evidence for a second-process check.
"""
import ast
import hashlib
import sys

PATH = "/home/z/my-project/qai-framework/qai/benchmark_suite.py"
CORRUPT = b"tail = codeatch.end():]"
FIXED = b"tail = code[match.end():]"

data = open(PATH, "rb").read()
n = data.count(CORRUPT)
print("corrupted-line occurrences in bytes:", n)
if n == 0:
    if FIXED in data:
        print("already fixed")
        sys.exit(0)
    print("UNEXPECTED: neither corrupted nor fixed pattern found")
    sys.exit(2)

fixed = data.replace(CORRUPT, FIXED)
assert CORRUPT not in fixed
assert fixed.count(FIXED) == n
text = fixed.decode("utf-8")
ast.parse(text)  # sanity (sandbox interpreter may tolerate either; substring is decisive)

with open(PATH, "wb") as f:
    f.write(fixed)

# same-process read-back, byte level
check = open(PATH, "rb").read()
assert CORRUPT not in check, "post-write read shows corruption"
assert check.count(FIXED) == n, "post-write read misses fix"
print("same-process verify OK | md5:", hashlib.md5(check).hexdigest())
with open("/home/z/my-project/scripts/.bug001_fixed_md5", "w") as f:
    f.write(hashlib.md5(check).hexdigest() + "\n")
print("fixed. occurrences of fix:", check.count(FIXED))
