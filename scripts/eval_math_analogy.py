#!/usr/bin/env python3
"""Offline eval 3: math-analogy on GSM8K holdout rows 7300..7319."""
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

from qai.streaming import stream_dataset
from math_analogy import MathAnalogy

ART = os.path.join(AEGIS_DIR, "artifacts", "v3")

rows, idx = [], 0
for batch in stream_dataset("openai/gsm8k", config="main", split="train",
                            batch_size=200, max_samples=7400):
    for s in batch["batch"]:
        if 7300 <= idx < 7320:
            rows.append(s)
        idx += 1

ma = MathAnalogy(os.path.join(AEGIS_DIR, "corpus", "corpus_v3_1.jsonl"))

ok = 0
n = 0
rows_data = []
for s in rows:
    q = re.sub(r"\s+", " ", str(s.get("question", "")))
    gold = str(s.get("answer", "")).split("####")[-1].strip().replace(",", "")
    ans, tr = ma.solve(q)
    hit = ans is not None and abs(ans - float(gold)) < 1e-6
    ok += int(hit)
    n += 1
    print(f"[{n:2d}] {'HIT ' if hit else 'miss'} gold={gold:>7} "
          f"analogy={str(ans)[:9]:>9} score={tr['score']:.2f} "
          f"chain={tr['chain'][-1] if tr['chain'] else '-':>28} | {q[:48]}",
          flush=True)
    rows_data.append({"q": q, "gold": gold, "analogy": ans,
                      "score": tr["score"], "chain": tr["chain"]})

print(f"\nGSM8K holdout n={n}: math-analogy {ok}/{n} ({ok/n:.3f})")
with open(os.path.join(ART, "math_analogy_eval.json"), "w") as f:
    json.dump({"n": n, "correct": ok, "accuracy": round(ok / n, 3),
               "rows": rows_data}, f, indent=2)
print("saved -> artifacts/v3/math_analogy_eval.json")
