#!/usr/bin/env python3
"""v2.4 training round: grow verified templates + one bounded student cycle.

1. improve_code_library: sandbox-verify new MBPP-style templates -> absorb.
2. study_cycle("chat"): stream fresh data, retrain a candidate expert,
   absorb ONLY on real held-out perplexity gain (the student loop).
Results go to artifacts/v2/improver_v24.json.
"""
import json
import os
import sys
import time

sys.path.insert(0, "/home/z/my-project/qai-framework")
sys.path.insert(0, "/home/z/my-project/aegis")

import improver  # noqa: E402

LIB_PATH = "/home/z/my-project/aegis/artifacts/v2/snippet_library.json"
OUT_PATH = "/home/z/my-project/aegis/artifacts/v2/improver_v24.json"

report = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S")}

# --- 1. grow the verified code library --------------------------------------
lib = json.load(open(LIB_PATH))
before = len(lib)
print(f"[library] before: {before} verified templates", flush=True)
try:
    librep = improver.improve_code_library(lib, max_templates=12)
    json.dump(lib, open(LIB_PATH, "w"), indent=2)
    report["code_library"] = {**librep, "size_before": before,
                              "size_after": len(lib)}
    print(f"[library] tested={librep.get('tested')} "
          f"absorbed={librep.get('absorbed')} -> now {len(lib)}", flush=True)
except Exception as e:  # noqa: BLE001
    report["code_library"] = {"error": f"{type(e).__name__}: {e}"}
    print(f"[library] FAILED: {e}", flush=True)

# --- 2. one bounded student cycle on the chat expert -------------------------
print("\n[study] chat expert study cycle (epochs=2, n_new=250)...", flush=True)
t0 = time.time()
try:
    rep = improver.study_cycle("chat", epochs=2, n_new=250)
    report["study_chat"] = rep
    print(f"[study] absorbed={rep.get('absorbed')} "
          f"gain={rep.get('gain_pct', rep.get('gain', '?'))} "
          f"({time.time()-t0:.0f}s)", flush=True)
    print(json.dumps(rep, indent=2, default=str)[:1200], flush=True)
except Exception as e:  # noqa: BLE001
    report["study_chat"] = {"absorbed": False,
                            "reason": f"{type(e).__name__}: {str(e)[:200]}"}
    print(f"[study] FAILED: {type(e).__name__}: {str(e)[:200]}", flush=True)

json.dump(report, open(OUT_PATH, "w"), indent=2, default=str)
print(f"\nsaved -> {OUT_PATH}", flush=True)
