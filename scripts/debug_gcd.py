#!/usr/bin/env python3
"""Debug why gcd snippet composition fails in the live agent path."""
import re
import sys

sys.path.insert(0, "/home/z/my-project/qai-framework")
sys.path.insert(0, "/home/z/my-project/aegis")
from tools import tool_run_code  # noqa: E402

LIB = "/home/z/my-project/aegis/artifacts/v2/snippet_library.json"
import json
lib = json.load(open(LIB))
print(f"library: {len(lib)} snippets")

desc = "Write a function greatest_common_divisor(a, b) that returns the greatest common divisor."
tests = ["assert greatest_common_divisor(3, 5) == 1",
         "assert greatest_common_divisor(25, 15) == 5"]
dkw = set(re.findall(r"[a-z0-9_]{3,}", desc.lower()))
print("desc keywords:", sorted(dkw))

ranked = sorted(lib.items(), key=lambda kv: -len(dkw & set(kv[1].get("keywords", []))))
for name, snip in ranked[:5]:
    ov = len(dkw & set(snip.get("keywords", [])))
    print(f"\n- {name} overlap={ov} keywords={snip.get('keywords', [])[:8]}")
    if ov == 0:
        continue
    code = snip["code"]
    names = re.findall(r"assert\s+(\w+)\s*\(", " ".join(tests))
    entry = max(set(names), key=names.count)
    m = re.search(r"def\s+(\w+)\s*\(", code)
    if m and m.group(1) != entry:
        code = re.sub(rf"\b{re.escape(m.group(1))}\b", entry, code)
        print(f"  renamed def {m.group(1)} -> {entry}")
    run = tool_run_code(code, tests=tests, timeout=6.0)
    print("  run result:", {k: v for k, v in run.items() if k != "stdout"})
    if run.get("all_tests_passed"):
        print("  => WOULD PASS")
        break
