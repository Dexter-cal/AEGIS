#!/usr/bin/env python3
"""AEGIS v2.6.0 live assessment — talk to the model, visibly.

Records (artifacts/v3/assessment_v2_6.json):
  1. identity (creator: Henry Calvin)
  2. self-prompt round with visible thinking (model sends prompts to itself,
     finds connections, proves them, keeps proven knowledge)
  3. insight ledger persistence (consult from a fresh instance)
  4. curiosity: weakest lane + learning target
  5. domain behavior after the v3 training round (math format / code / chat)
"""

import json
import os
import sys

FW = "/home/z/my-project/qai-framework"
AEGIS = "/home/z/my-project/aegis"
for p in (FW, AEGIS):
    if p not in sys.path:
        sys.path.insert(0, p)

OUT = os.path.join(AEGIS, "artifacts", "v3", "assessment_v2_6.json")
report = {}

# ---- 1. fresh agent ---------------------------------------------------------
from agent_v2 import AEGIS2
agent = AEGIS2()
report["experts_loaded"] = sorted(agent.moe.experts.keys())
report["index_chunks"] = agent.index.size()

print("=" * 70)
print("AEGIS v2.6.0 LIVE ASSESSMENT")
print("=" * 70)

# ---- 2. identity ------------------------------------------------------------
ident_q = "Who created you?"
ident_a = agent.ask(ident_q)
report["identity"] = ident_a
print(f"\nUSER: {ident_q}")
print(f"AEGIS: {ident_a[:400]}")

ident_q2 = "What is your name and who made you?"
ident_a2 = agent.ask(ident_q2)
report["identity_2"] = ident_a2
print(f"\nUSER: {ident_q2}")
print(f"AEGIS: {ident_a2[:300]}")

# ---- 3. self-prompt round (visible thinking + prove + keep) -----------------
sp = agent.selfprompt.run("write a function to check if a string is a palindrome")
report["self_prompt_round"] = {
    "thoughts": [t.get("reasoning", "")[:200] for t in
                 getattr(agent.thoughts, "entries", [])][:10],
    "output": str(sp)[:900],
}
print("\n--- SELF-PROMPT ROUND (visible deliberation) ---")
print(str(sp)[:900])
try:
    print("ledger stats:", agent.ledger.stats())
    report["ledger_after_round"] = agent.ledger.stats()
except Exception as e:
    report["ledger_after_round"] = f"stats error: {e}"

# ---- 4. ledger persistence via fresh instance -------------------------------
from knowledge import KnowledgeIndex
fresh = AEGIS2.__new__(AEGIS2)
fresh.moe = agent.moe
fresh.index = agent.index
fresh.snippets = {}
fresh.actions = []
fresh.history = []
from selfprompt import InsightLedger
fresh_ledger = InsightLedger()
stats = fresh_ledger.stats()
consult = fresh_ledger.consult("check palindrome task") or \
    fresh_ledger.consult("greatest common divisor")
report["persistence"] = {"fresh_ledger_stats": stats,
                         "consult_hits": [
                             {"claim": h.get("claim", "")[:90],
                              "score": h.get("score")} for h in (consult or [])][:3]}
print(f"\n--- PERSISTENCE (fresh instance) ---")
print("ledger:", stats)
print("consult:", report["persistence"]["consult_hits"])

# ---- 5. curiosity -----------------------------------------------------------
cur = agent.curiosity()
report["curiosity"] = cur[:400]
print("\n--- CURIOSITY ---")
print(cur[:400])

# ---- 6. domain behavior after v3 training -----------------------------------
talks = {
    "math_format": "Q: Tom has 3 boxes with 8 pencils each and 2 boxes with 5 "
                   "pencils each. How many pencils does he have in total?",
    "code": "write a python function to count vowels in a string",
    "chat": "USER: I feel stuck learning recursion, any advice?",
    "itsec": "how should I store user passwords safely?",
}
behavior = {}
for tag, q in talks.items():
    a = agent.ask(q)
    behavior[tag] = a[:420]
    print(f"\nUSER: {q[:80]}")
    print(f"AEGIS: {a[:380]}")
report["domain_behavior"] = behavior

with open(OUT, "w") as f:
    json.dump(report, f, indent=2, default=str)
print(f"\n[assessment] saved -> {OUT}")
