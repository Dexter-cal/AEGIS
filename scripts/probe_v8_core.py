#!/usr/bin/env python3
"""Standalone fluency probe of the ACCEPTED v8 run-2 core (Kaggle, ppl 56.5)
using the SAME questions as the live 2.7.0 agent probe, for an honest A/B.

No MoE, no router — just the raw pretrained core so we can see what the
GB-scale corpus actually bought in conversational ability.
"""
import json
import sys
import time

sys.path.insert(0, "/home/z/my-project/aegis")
sys.path.insert(0, "/home/z/my-project/qai-framework")

import torch
from qai.tokenizers.bpe_fast import BPETokenizerFast

ART = "/home/z/my-project/aegis/artifacts/v8-kaggle"

t0 = time.time()
print("[probe] loading v8 core...", flush=True)
import qai
core = qai.load_model(f"{ART}/core.qmodel")
tok = BPETokenizerFast.load(f"{ART}/core_tokenizer.json")
print(f"[probe] loaded in {time.time()-t0:.0f}s", flush=True)

PROBES = [
    ("greeting",   "user: hello! how are you today?\naegis:"),
    ("reply-chain","user: i am good, thanks! what did you learn this week?\naegis:"),
    ("identity",   "user: who are you?\naegis:"),
    ("smalltalk",  "user: what is your favorite color and why?\naegis:"),
    ("tech",       "Q: what is a firewall?\nA:"),
    ("math",       "Q: what is 17 plus 25?\nA:"),
    ("humor",      "user: tell me a joke!\naegis:"),
    ("empathy",    "user: i had a rough day, anything nice to say?\naegis:"),
    ("goodbye",    "user: okay, talk to you later!\naegis:"),
    ("dictionary", "What does generosity mean? generosity means"),
]

@torch.no_grad()
def probe(prompt: str, max_new: int = 60, temp: float = 0.75) -> str:
    tech = core.technique
    ids = tok.encode(prompt)[:512 - max_new]
    x = torch.tensor([ids], device=tech.device)
    out = []
    for _ in range(max_new):
        logits = tech.net(x[:, -512:])[0][-1].float()
        nid = int(torch.multinomial(torch.softmax(logits / temp, -1), 1))
        if nid == 3:  # EOS
            break
        out.append(nid)
        x = torch.cat([x, torch.tensor([[nid]], device=tech.device)], 1)
        if x.shape[1] >= 512:
            break
    return tok.decode(out)

import re
def coherence(text: str) -> dict:
    words = re.findall(r"[A-Za-z']{2,}", text)
    distinct = len({w.lower() for w in words})
    tri = [text[i:i+3].lower() for i in range(max(len(text) - 2, 1))]
    rep = 1.0 - (len(set(tri)) / max(len(tri), 1))
    return {"words": len(words), "distinct": distinct, "rep": round(rep, 2),
            "coherent": bool(len(words) >= 6 and distinct >= 4 and rep < 0.45)}

results = {}
for tag, q in PROBES:
    t = time.time()
    try:
        ans = probe(q)
    except Exception as e:
        ans = f"<CRASH {e!r}>"
    c = coherence(ans)
    results[tag] = {"q": q, "a": ans[:260], "coh": c}
    print(f"\n=== [{tag}] {q!r}", flush=True)
    print(f"    A ({time.time()-t:.1f}s): {ans[:200]!r}", flush=True)
    print(f"    coh: {c}", flush=True)

n_ok = sum(1 for r in results.values() if r["coh"]["coherent"])
print(f"\n===== v8 CORE STANDALONE: {n_ok}/{len(PROBES)} coherent turns =====")
json.dump({"ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "model": "v8 run-2 core (accepted, sft ppl 56.46)",
           "results": results},
          open("/home/z/my-project/aegis/artifacts/v8_core_fluency_probe.json", "w"),
          indent=1)
