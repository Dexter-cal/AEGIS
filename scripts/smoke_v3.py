#!/usr/bin/env python3
"""Quick smoke test right after v3 training: router, math, code, chat, tool-use."""

import json
import sys

FW = "/home/z/my-project/qai-framework"
AEGIS = "/home/z/my-project/aegis"
for p in (FW, AEGIS):
    if p not in sys.path:
        sys.path.insert(0, p)

import moe as _m
print("weights dir:", _m.ARTIFACTS_DIR)
from moe import AEGISMoE

moe = AEGISMoE()
print("experts loaded:", list(moe.experts.keys()))

tests = [
    ("MATH", "Q: Natalia sold clips to 48 of her friends in April, then sold "
             "half as many in May. How many clips did she sell in all?"),
    ("CODE", "Instruction: write a python function to reverse a string"),
    ("CHAT", "USER: how do I stay motivated learning to code?"),
    ("TOOL", "SYSTEM: You have access to a weather function. USER: what is "
             "the weather in Nairobi right now?"),
    ("ITSEC", "SQL injection is"),
]

for tag, q in tests:
    r = moe.generate(q, max_new_tokens=64,
                     temperature=0.3 if tag in ("MATH", "CODE") else 0.7)
    print(f"\n=== {tag} | router={r['router']['top_domain']} "
          f"({r['router']['top_confidence']}) | winner={r['winner']}")
    print("   ", r["answer"].replace("\n", " ")[:220])

# math path through the adapter exactly as the benchmark does it
from run_benchmarks import MoEBenchAdapter
ad = MoEBenchAdapter(moe, index=None)
prompt = ("Q: A rectangle has length 12 cm and width 8 cm. What is its area "
          "in square centimeters?\n\nThink step by step, then end with a line "
          "of the form 'Answer: <number>'.")
print("\nADAPTER MATH:", ad.chat(prompt), "(expected 96)")
