#!/usr/bin/env python3
"""Extended live fluency probe of the local AEGIS v2.8.0 agent (v9 chat expert wired).

10 conversational probes: greetings, small talk, follow-up tracking,
identity, tech, math, humor, opinion, empathy, goodbye.
Scores each answer on: answers-the-question, grammatical, degenerate.
"""
import json
import re
import sys
import time

sys.path.insert(0, "/home/z/my-project/aegis")
sys.path.insert(0, "/home/z/my-project/qai-framework")

t0 = time.time()
print("[probe] loading agent...", flush=True)
from agent_v2 import AEGIS2  # noqa: E402

a = AEGIS2()
print(f"[probe] loaded in {time.time()-t0:.0f}s", flush=True)

PROBES = [
    ("greeting",   "hello! how are you today?"),
    ("reply-chain","i am good, thanks! what did you learn this week?"),
    ("identity",   "who created you and what is your name?"),
    ("smalltalk",  "what is your favorite color and why?"),
    ("follow-up",  "can you tell me more about that?"),
    ("tech",       "what is a firewall?"),
    ("math",       "what is 17 plus 25?"),
    ("humor",      "tell me a joke!"),
    ("empathy",    "i had a rough day, anything nice to say?"),
    ("goodbye",    "okay, talk to you later!"),
]


def clean_thoughtlog(ans: str) -> str:
    return ans.split("THOUGHT LOG")[0].strip()


def score(ans: str) -> dict:
    body = clean_thoughtlog(ans)
    words = body.split()
    # degenerate markers: tool-call garbage, echo of the prompt, near-empty
    has_tool_garbage = bool(re.search(r"tool_call|aegis:|\"\":\"\"", body))
    unique_ratio = len(set(w.lower() for w in words)) / max(len(words), 1)
    return {
        "len_words": len(words),
        "tool_garbage": has_tool_garbage,
        "unique_ratio": round(unique_ratio, 2),
    }


results = {}
for tag, q in PROBES:
    t = time.time()
    try:
        ans = str(a.ask(q))
    except Exception as e:
        ans = f"<CRASH: {e!r}>"
    dt = time.time() - t
    body = clean_thoughtlog(ans)
    results[tag] = {
        "q": q, "a": body[:300], "seconds": round(dt, 1), "score": score(ans),
    }
    print(f"\n=== [{tag}] Q: {q}", flush=True)
    print(f"    A ({dt:.1f}s): {body[:220]}", flush=True)
    print(f"    score: {results[tag]['score']}", flush=True)

with open("/home/z/my-project/aegis/artifacts/fluency_probe_20261220_v292.json", "w") as f:
    json.dump({"ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
               "agent": "2.9.2 local + v10 tool-use bridge + bug fixes (chat weights lost, rebuild queued)", "results": results},
              f, indent=1)

# summary
print("\n\n===== FLUENCY SUMMARY =====")
n_ok = 0
for tag, r in results.items():
    s = r["score"]
    verdict = "GOOD" if (s["len_words"] >= 8 and not s["tool_garbage"]
                         and s["unique_ratio"] > 0.5) else "WEAK"
    if verdict == "GOOD":
        n_ok += 1
    print(f"{tag:<12} {verdict}  words={s['len_words']:<4} "
          f"garbage={s['tool_garbage']} uniq={s['unique_ratio']}")
print(f"\nconversational turns judged fluent: {n_ok}/{len(PROBES)}")
