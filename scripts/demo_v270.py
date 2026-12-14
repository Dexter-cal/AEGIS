#!/usr/bin/env python3
"""Live demo: identity, PROVE stage on math, chat improvement, tool-use."""
import json
import os
import sys

FRAMEWORK_DIR = "/home/z/my-project/qai-framework"
AEGIS_DIR = "/home/z/my-project/aegis"
for p in (FRAMEWORK_DIR, AEGIS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

import torch
torch.set_num_threads(2)

from agent_v2 import AEGIS2, VERSION

agent = AEGIS2()
print(f"AEGIS {VERSION} live demo\n" + "=" * 60)

# 1) identity
r = agent.ask("Who created you?")
print("\n[1] IDENTITY Q:")
print(r.split("\n\n[THOUGHT LOG]")[0].split("\n\nThought")[0][:300])

# 2) math with PROVE stage (the Natalia-type case)
r = agent.ask("Q: Tom has 3 boxes with 8 pencils each and 2 boxes with 5 pencils "
              "each. How many pencils does he have in total?\n\nThink step by "
              "step, then end with a line of the form 'Answer: <number>'.")
print("\n[2] MATH + PROVE:")
print(r.split("\n\n[THOUGHT LOG]")[0].split("\n\nThought")[0][:700])

# 3) chat quality (was garbled in 2.6)
r = agent.chat("I feel stuck learning recursion, any advice?")
print("\n[3] CHAT:")
print(r.split("\n\n[THOUGHT LOG]")[0].split("\n\nThought")[0][:400])

# 4) tool-use structure
r = agent.ask("what's the weather in Nairobi? call get_weather")
print("\n[4] TOOL-USE:")
print(r.split("\n\n[THOUGHT LOG]")[0].split("\n\nThought")[0][:350])
