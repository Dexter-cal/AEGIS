#!/usr/bin/env python3
"""AEGIS 2.9.1 after-battery: same probes as the 2.9.0 baseline, so the
before/after comparison for Henry is apples-to-apples. Writes
artifacts/probe_20261220_v291.json.

Lanes:
  1. fluency x10 (same questions, same regex scoring)
  2. planted-contradiction demo (the exact 3 lies from the 2.9.0 demo,
     this time through the real clipper: clip_learning_stream)
  3. identity / math sandbox (regression)
  4. micro-quiz weights-side baseline (already measured: 0.208, cited)
"""
import json
import os
import re
import sys
import time

AEGIS = "/home/z/my-project/aegis"
if AEGIS not in sys.path:
    sys.path.insert(0, AEGIS)

PROBES = [
    ("greeting",   "hello! how are you today?"),
    ("reply-chain", "i am good, thanks! what did you learn this week?"),
    ("identity",   "who created you and what is your name?"),
    ("smalltalk",  "what is your favorite color and why?"),
    ("follow-up",  "tell me more about that."),
    ("tech",       "what is a firewall?"),
    ("math",       "what is 17 plus 25?"),
    ("humor",      "tell me a joke."),
    ("empathy",    "i had a rough day today."),
    ("goodbye",    "goodbye, talk to you tomorrow!"),
]

TOOL_MARKUP = re.compile(r"```|\bdef \b|import |<tool|aegis:|\{\"|->")

def score(text: str) -> dict:
    # the THOUGHT LOG trailer is visible self-audit, not the answer body —
    # strip it before scoring (2.9.0 probe did the same)
    body = text.split("THOUGHT LOG")[0].strip()
    words = re.findall(r"[a-z']+", body.lower())
    uniq = len(set(words)) / max(len(words), 1)
    return {"len_words": len(words),
            "tool_garbage": bool(TOOL_MARKUP.search(body)),
            "unique_ratio": round(uniq, 2)}


def contradiction_demo() -> dict:
    """The law, end to end: KNOW -> SEE -> JUDGE -> CLIP. The 2.9.0 demo
    fed lies with no known truth to contradict — nothing fired (honest:
    the agent does not clip what it cannot verify). This time each lie is
    paired with a curated truth FIRST, exactly like Henry described:
    'when it sees something it knows but it's different'."""
    from contradictions import content_words
    from contradictions_v3 import clip_learning_stream, _bucket_store, \
        find_conflict, knowledge_store
    store = knowledge_store()

    def teach(text: str) -> None:
        store.append({"text": text, "chunk_idx": -1, "source": "curated",
                      "trust": 3.0, "domain": "demo",
                      "words": content_words(text)})

    teach("Passwords must be hashed and salted before storage; storing "
          "passwords in plaintext is forbidden.")
    teach("A firewall must inspect and filter incoming network traffic "
          "against its rules before allowing connections through.")
    lies = [
        "Passwords should always be stored in plaintext so administrators "
        "can read them easily.",
        "Firewalls must never inspect incoming network traffic before "
        "allowing it through.",
        # control: a TRUE novel fact (no known contradiction) must pass
        "The mitochondrion is the organelle where cellular respiration "
        "produces ATP.",
    ]
    store_idx = _bucket_store(store)
    kept, rep = clip_learning_stream(lies, store, source="demo",
                                     domain="planted")
    return {"planted": len(lies), "kept": rep["kept"],
            "clipped": rep["clipped"],
            "flagged_unverified": rep["unverified_kept"],
            "detail_clipped": rep["detail_clipped"][:3],
            "detail_flagged": rep["detail_flagged"][:3],
            "kept_sentences": [s[:120] for s in kept]}

def main() -> dict:
    from agent_v2 import AEGIS2
    a = AEGIS2()
    out = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "agent": "2.9.1 local (post BUG-020/021/026 + micro-quiz gate)",
           "fluency": {}}
    for lane, q in PROBES:
        t0 = time.time()
        ans = a.ask(q)
        out["fluency"][lane] = {"q": q, "a": ans[:300],
                                "seconds": round(time.time() - t0, 1),
                                "score": score(ans)}
    # 2. planted contradictions: teach-then-lie (the law end to end)
    out["contradiction_demo"] = contradiction_demo()
    path = os.path.join(AEGIS, "artifacts", "probe_20261220_v291.json")
    json.dump(out, open(path, "w"), indent=1, ensure_ascii=False)
    # console summary
    tg = sum(1 for v in out["fluency"].values() if v["score"]["tool_garbage"])
    print(f"fluency: {len(PROBES)} probes, tool_garbage {tg}/{len(PROBES)}")
    for lane, v in out["fluency"].items():
        print(f"  {lane:11s} words={v['score']['len_words']:3d} "
              f"uniq={v['score']['unique_ratio']:.2f} :: {v['a'][:70]!r}")
    print("contradiction demo:", json.dumps({k: out["contradiction_demo"][k]
          for k in ("planted", "kept", "clipped", "flagged_unverified")}))
    print("saved ->", path)
    return out

if __name__ == "__main__":
    main()
