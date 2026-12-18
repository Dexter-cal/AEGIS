#!/usr/bin/env python3
"""Live fluency probe of the local AEGIS v2.7.0 agent (v3.1 models).

Answers Henry's question: is the model getting better at fluency / texting
back? We probe greeting, conversation, identity, and one tech question,
printing each answer as it happens.
"""
import json
import sys
import time

sys.path.insert(0, "/home/z/my-project/aegis")
sys.path.insert(0, "/home/z/my-project/qai-framework")

t0 = time.time()
print(f"[probe] loading agent...", flush=True)
from agent_v2 import AEGIS2  # noqa: E402

a = AEGIS2()
print(f"[probe] loaded in {time.time()-t0:.0f}s", flush=True)

PROBES = [
    ("greeting", "hello! how are you today?"),
    ("identity", "who created you and what is your name?"),
    ("smalltalk", "what did you do today?"),
    ("follow-up", "can you tell me more about that?"),
    ("tech", "what is a firewall?"),
    ("math", "what is 17 plus 25?"),
]

results = {}
for tag, q in PROBES:
    t = time.time()
    try:
        ans = a.ask(q)
        ans = str(ans)
        dt = time.time() - t
        results[tag] = {"q": q, "a": ans[:400], "seconds": round(dt, 1)}
        print(f"\n[{tag}] Q: {q}", flush=True)
        print(f"[{tag}] A ({dt:.1f}s): {ans[:300]}", flush=True)
    except Exception as e:
        results[tag] = {"q": q, "error": f"{type(e).__name__}: {e}"}
        print(f"\n[{tag}] ERROR: {type(e).__name__}: {e}", flush=True)

with open("/home/z/my-project/aegis/artifacts/fluency_probe_live.json", "w") as f:
    json.dump({"ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
               "agent": "2.7.0 local v3.1 models", "results": results}, f, indent=2)
print("\n[probe] saved artifacts/fluency_probe_live.json", flush=True)
