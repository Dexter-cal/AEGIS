#!/usr/bin/env python3
"""Offline eval 2: self-consistency voting on GSM8K holdout (rows 7300..7319).

Samples k reasoning chains per question at temperature 0.8 (the model tries
other ideas), extracts each chain's final number, majority-votes.
Also tries vote-over-proved-answers as a variant.
"""
import json
import os
import re
import sys
from collections import Counter

FRAMEWORK_DIR = "/home/z/my-project/qai-framework"
AEGIS_DIR = "/home/z/my-project/aegis"
for p in (FRAMEWORK_DIR, AEGIS_DIR):
    sys.path.insert(0, p)

import torch
torch.set_num_threads(1)

import qai
from qai.streaming import stream_dataset
from qai.tokenizers import WordTokenizer
from calc_prove import prove_math

ART = os.path.join(AEGIS_DIR, "artifacts", "v3")
tok = WordTokenizer.load(os.path.join(ART, "core_tokenizer.json"))
model = qai.load_model(os.path.join(ART, "expert_plan.qmodel"))

K = 5

rows, idx = [], 0
for batch in stream_dataset("openai/gsm8k", config="main", split="train",
                            batch_size=200, max_samples=7400):
    for s in batch["batch"]:
        if 7300 <= idx < 7320:
            rows.append(s)
        idx += 1


def gen(prompt, max_new_tokens=60, temperature=0.8):
    return model.technique.generate(prompt, max_new_tokens=max_new_tokens,
                                    tokenizer=tok, temperature=temperature,
                                    top_k=40)


def stated_num(text):
    m = re.findall(r"answer\s*[:is]*\s*(-?\d[\d,\.]*)", text.lower())
    if m:
        try:
            return float(m[-1].replace(",", ""))
        except ValueError:
            pass
    nums = re.findall(r"-?\d[\d,\.]*", text)
    try:
        return float(nums[-1].replace(",", "")) if nums else None
    except ValueError:
        return None


vote_ok = vote_prov_ok = raw_ok = 0
n = 0
for s in rows:
    q = re.sub(r"\s+", " ", str(s.get("question", "")))
    gold = str(s.get("answer", "")).split("####")[-1].strip().replace(",", "")
    prompt = (f"Q: {q}\n\nThink step by step, then end with a line of the "
              f"form 'Answer: <number>'.")
    votes, prov_votes = [], []
    for _ in range(K):
        out = gen(prompt)
        sn = stated_num(out)
        if sn is not None:
            votes.append(sn)
        _, _, pa = prove_math(out)
        if pa is not None:
            prov_votes.append(pa)
    if votes:
        best = Counter(votes).most_common(1)[0][0]
        vote_ok += int(abs(best - float(gold)) < 1e-6)
    if prov_votes:
        best = Counter(prov_votes).most_common(1)[0][0]
        vote_prov_ok += int(abs(best - float(gold)) < 1e-6)
    n += 1
    print(f"[{n:2d}] gold={gold:>6} votes={Counter(votes).most_common(3)} "
          f"prov_votes={Counter(prov_votes).most_common(2)}", flush=True)

print(f"\nGSM8K holdout n={n}: self-consistency vote {vote_ok}/{n} "
      f"({vote_ok/n:.2f}) | vote-over-proved {vote_prov_ok}/{n}")
with open(os.path.join(ART, "selfconsistency_eval.json"), "w") as f:
    json.dump({"k": K, "n": n, "vote": vote_ok, "vote_prov": vote_prov_ok}, f,
              indent=2)
print("saved -> artifacts/v3/selfconsistency_eval.json")
