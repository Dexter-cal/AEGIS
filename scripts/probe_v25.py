#!/usr/bin/env python3
"""AEGIS v2.5 behavioral assessment: identity, self-prompting,
connections ("this is similar to this"), prove-and-keep ledger,
and curiosity. Saves artifacts/v2/assessment_v2_5.json."""

import json
import os
import sys

AEGIS_DIR = "/home/z/my-project/aegis"
sys.path.insert(0, AEGIS_DIR)
os.chdir(AEGIS_DIR)

from agent_v2 import AEGIS2  # noqa: E402

OUT = os.path.join(AEGIS_DIR, "artifacts", "v2", "assessment_v2_5.json")
report = {}

print("building AEGIS v2.5 ...")
a = AEGIS2()
print(f"index: {a.index.size()} chunks; snippets: {len(a.snippets)}; "
      f"ledger: {a.ledger.stats()}")

# ------------------------------------------------------------- 1. identity
print("\n=== probe 1: identity ===")
for q in ("Who created you?", "What is your name?"):
    r = a.ask(q)
    head = r.split("\n\n")[0]
    ok = "Henry Calvin" in r
    report.setdefault("identity", []).append(
        {"q": q, "ok": ok, "answer_head": head[:200]})
    print(f"[{'PASS' if ok else 'FAIL'}] {q} -> {head[:110]}")

# ----------------------------------------- 2. self-prompt + prove-and-keep
print("\n=== probe 2: self-prompting + prove-and-keep (code lane) ===")
tests = ["gcd(48, 18) == 6", "gcd(10, 5) == 5", "gcd(7, 13) == 1"]
r = a.think_about("write a function to compute the greatest common divisor "
                  "of two numbers", tests=tests)
print(r.split("\n\n")[0][:900])
ledger_after = a.ledger.stats()
report["self_prompt_code"] = {
    "ledger_after_first_run": ledger_after,
    "full_output_head": r.split("\n\n")[0][:600],
}
gcd_proven = any(e["status"] == "proven" and "divisor" in e["claim"]
                 for e in a.ledger.entries)
print(f"gcd connection proven + kept: {gcd_proven}")

# ------------------------------- 3. persistence: kept knowledge survives a restart
print("\n=== probe 3: kept knowledge is reused by a FRESH instance ===")
b = AEGIS2()
consult = b.ledger.consult("compute greatest common divisor of two integers")
report["persistence"] = {
    "fresh_instance_ledger": b.ledger.stats(),
    "consult_hits": [{"claim": h["entry"]["claim"][:80],
                      "score": h["score"], "shared": h["shared"]}
                     for h in consult],
}
ok3 = len(consult) > 0
print(f"[{'PASS' if ok3 else 'FAIL'}] fresh instance recalls {len(consult)} proven insight(s)")
for h in consult:
    print(f"   recalled: {h['entry']['claim'][:60]} (score {h['score']}, shared {h['shared'][:4]})")

# --------------------------------------- 4. knowledge-lane connections
print("\n=== probe 4: knowledge analogies ===")
r4 = b.think_about("brute force password attack against a login form")
head4 = r4.split("\n\n")[0]
report["self_prompt_knowledge"] = {"head": head4[:700]}
print(head4[:600])

# ------------------------------------------------------- 5. curiosity
print("\n=== probe 5: curiosity (morale to learn by itself) ===")
r5 = b.curiosity()
head5 = r5.split("\n\n")[0]
report["curiosity"] = {"head": head5[:400]}
print(head5[:400])

# ------------------------------------------------------------- summary
report["ledger_final"] = b.ledger.stats()
report["verdict"] = {
    "identity": all(x["ok"] for x in report.get("identity", [])),
    "prove_and_keep": bool(gcd_proven),
    "persistence": ok3,
}
with open(OUT, "w") as f:
    json.dump(report, f, indent=2, default=str)
print(f"\nsaved -> {OUT}")
print("verdict:", json.dumps(report["verdict"]))
