#!/usr/bin/env python3
"""Smoke test: after the tokenizer/expert-filename fix, generation must work."""
import sys

sys.path.insert(0, "/home/z/my-project/aegis")
from moe import AEGISMoE  # noqa: E402

m = AEGISMoE()
print("experts loaded:", list(m.experts.keys()), "| files:", m.expert_files)
print("tokenizer vocab:", m.tok.vocab_size, "| fitted:", m.tok._fitted)
assert m.tok.vocab_size > 1000, "tokenizer still unfitted!"
assert set(m.experts) == {"code", "chat", "plan", "it-security"}, \
    f"expected 4 experts, got {list(m.experts)}"

prompts = [
    "USER: how do I keep my passwords safe",
    "Task: write a python function to reverse a string",
    "sql injection is",
    "Goal: deploy a web service with HTTPS",
]
ok = 0
for p in prompts:
    out = m.generate(p, max_new_tokens=24)
    ans = (out["answer"] or "").strip()
    bad = ans.startswith("[generation error") or not ans
    ok += (not bad)
    print(f"\n--- {p!r}\n  winner={out['winner']}  {'BAD' if bad else 'OK'}")
    print("  " + ans[:220].replace("\n", " | "))
print(f"\nSMOKE RESULT: {ok}/{len(prompts)} generations OK")
sys.exit(0 if ok == len(prompts) else 1)
