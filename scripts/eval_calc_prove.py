#!/usr/bin/env python3
"""Offline eval: plan expert raw vs plan expert + calc-prove on GSM8K holdout."""
import json
import os
import re
import sys

FRAMEWORK_DIR = "/home/z/my-project/qai-framework"
AEGIS_DIR = "/home/z/my-project/aegis"
for p in (FRAMEWORK_DIR, AEGIS_DIR):
    sys.path.insert(0, p)

import torch
torch.set_num_threads(1)

import qai
from qai.streaming import stream_dataset
from calc_prove import prove_math, answer_str

ART = os.path.join(AEGIS_DIR, "artifacts", "v3")
from qai.tokenizers import WordTokenizer
tok = WordTokenizer.load(os.path.join(ART, "core_tokenizer.json"))
model = qai.load_model(os.path.join(ART, "expert_plan.qmodel"))

# --- holdout rows 7300..7320
rows, idx = [], 0
for batch in stream_dataset("openai/gsm8k", config="main", split="train",
                            batch_size=200, max_samples=7400):
    for s in batch["batch"]:
        if 7300 <= idx < 7320:
            rows.append(s)
        idx += 1

def gen(prompt, max_new_tokens=60):
    return model.technique.generate(prompt, max_new_tokens=max_new_tokens,
                                    tokenizer=tok, temperature=0.25, top_k=40)

raw_ok = prov_ok = 0
details = []
for s in rows:
    q = re.sub(r"\s+", " ", str(s.get("question", "")))
    gold = str(s.get("answer", "")).split("####")[-1].strip().replace(",", "")
    prompt = (f"Q: {q}\n\nThink step by step, then end with a line of the "
              f"form 'Answer: <number>'.")
    out = gen(prompt)
    fixed, proof, prov_ans = prove_math(out)
    m = re.findall(r"answer\s*[:is]*\s*(-?\d[\d,\.]*)", out.lower())
    raw_pred = (m[-1].replace(",", "") if m
                else (re.findall(r"-?\d[\d,\.]*", out) or ["0"])[-1])
    try:
        r_ok = abs(float(raw_pred) - float(gold)) < 1e-6
    except ValueError:
        r_ok = False
    try:
        p_ok = prov_ans is not None and abs(float(prov_ans) - float(gold)) < 1e-6
    except (ValueError, TypeError):
        p_ok = False
    raw_ok += int(r_ok)
    prov_ok += int(p_ok)
    details.append({"q": q[:55], "gold": gold, "raw": raw_pred,
                    "proved": prov_ans, "raw_ok": r_ok, "prov_ok": p_ok,
                    "steps": proof["n_steps"], "fixed": proof["fixed"],
                    "src": proof["source"]})

print(f"\nGSM8K holdout (rows 7300..7319): raw {raw_ok}/20  "
      f"calc-prove {prov_ok}/20")
for d in details:
    print(f"  {'R' if d['raw_ok'] else '.'}{'P' if d['prov_ok'] else '.'} "
          f"gold={d['gold']:>6} raw={str(d['raw']):>8} proved={str(d['proved']):>8} "
          f"steps={d['steps']} fixed={d['fixed']} src={d['src'][:14]} | {d['q']}")

with open(os.path.join(ART, "calc_prove_eval.json"), "w") as f:
    json.dump({"raw": raw_ok, "proved": prov_ok, "n": len(rows),
               "details": details}, f, indent=2)
print("saved -> artifacts/v3/calc_prove_eval.json")
