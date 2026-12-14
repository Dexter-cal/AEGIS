#!/usr/bin/env python3
"""v2.6.0 improvement round driver:
1. improve_code_library: grow the sandbox-verified snippet library (+30)
2. improver sweep: per-domain student cycles with meta-model gating
   (stream fresh data -> retrain -> per-domain ppl gate -> absorb/rollback)
"""

import json
import os
import sys

FW = "/home/z/my-project/qai-framework"
AEGIS = "/home/z/my-project/aegis"
for p in (FW, AEGIS):
    if p not in sys.path:
        sys.path.insert(0, p)

import improver

LIB_PATH = os.path.join(AEGIS, "artifacts", "v2", "snippet_library.json")

# ---- 1) grow the verified code library ----------------------------------
print("=== improve_code_library (+30) ===")
snippets = {}
if os.path.exists(LIB_PATH):
    try:
        snippets = json.load(open(LIB_PATH))
    except Exception:
        snippets = {}
before = len(snippets)
r = improver.improve_code_library(snippets, max_templates=30)
json.dump(snippets, open(LIB_PATH, "w"), indent=1)
print(f"library: {before} -> {len(snippets)} (tested {r['tested']}, "
      f"absorbed {r['absorbed']})")

# ---- 2) student-cycle sweep across domains --------------------------------
print("\n=== improver sweep ===")
results = {}
for dom in improver.DOMAINS:
    print(f"\n--- study cycle: {dom} ---", flush=True)
    res = improver.study_cycle(dom)
    results[dom] = res
    print(json.dumps(res, indent=2, default=str)[:700], flush=True)

with open(os.path.join(AEGIS, "artifacts", "v3", "improver_sweep_v3.json"), "w") as f:
    json.dump(results, f, indent=2, default=str)

absorbed = [d for d, r in results.items() if r.get("absorbed")]
print("\n[sweep] absorbed:", absorbed or "none (all gates honest)")
