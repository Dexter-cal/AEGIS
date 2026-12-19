#!/usr/bin/env python3
"""Regression test for the domain-format bleed guard (_sanitize_toolbleed).

Cases are the ACTUAL garbage shapes seen in live fluency probes.
"""
import sys

sys.path.insert(0, "/home/z/my-project/aegis")
sys.path.insert(0, "/home/z/my-project/qai-framework")

from moe import AEGISMoE  # noqa: E402

S = AEGISMoE._sanitize_toolbleed

CASES = [
    # (raw garbage, must-not-contain, description)
    ('hello! how are you today??" world."".." let?"""}()},"":{"":"","":". json"}}} '
     '< / tool_call > < tool_call >{" name":""',
     ["tool_call", '""', "}()}", "{"],
     "greeting: echo + json + tool markers"),
    ('what is your favorite color? aegis:{"":"","":""} it is a great way to do and your.',
     ['{"":""', "aegis:{"],
     "smalltalk: role-prefixed json fragment kept prose"),
    ('can you tell me more? aegis:{"":"","":" -","":""',
     ["aegis:{", '""'],
     "follow-up: trailing role-json"),
    ("what did you do today? in the end of the? what is the? aegis: what you can you have?",
     ["aegis:{"],
     "smalltalk2: role prefix without json survives prose"),
    ("I am AEGIS, a self-improving defensive IT agent. My creator is Henry Calvin.",
     [],
     "clean identity answer passes through unchanged"),
    ("< / tool_call > {\"\":\"\"}",
     ["tool_call", '""'],
     "pure garbage -> empty-ish"),
    ('',
     [],
     "empty string safe"),
]

ok = 0
for raw, banned, desc in CASES:
    out = S(raw)
    problems = [b for b in banned if b in out]
    if problems:
        print(f"FAIL [{desc}]: banned {problems} remain in: {out!r}")
    else:
        print(f"PASS [{desc}]: -> {out[:70]!r}")
        ok += 1

print(f"\n{ok}/{len(CASES)} passed")
sys.exit(0 if ok == len(CASES) else 1)
