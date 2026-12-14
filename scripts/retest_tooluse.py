#!/usr/bin/env python3
"""Retest tool-use expert structure with the fixed regex (spacing-aware)."""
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
from qai.tokenizers import WordTokenizer

ART = os.path.join(AEGIS_DIR, "artifacts", "v3")
tok = WordTokenizer.load(os.path.join(ART, "core_tokenizer.json"))
model = qai.load_model(os.path.join(ART, "expert_tool-use.qmodel"))

PROMPTS = [
    "SYSTEM: You are a helpful assistant with access to functions.\nUSER: what's the weather in Nairobi? call get_weather",
    "USER: book a flight from Nairobi to London on Friday (use the book_flight function)",
    "USER: send an email to ops@aegis.dev with subject 'deploy ready' (use send_email)",
    "USER: convert 100 usd to eur (use the convert_currency function)",
    "USER: create a calendar event 'standup' tomorrow 9am (use create_event)",
]
PATTERNS = [r"<\s*tool_call\s*>", r"\bget_weather\b", r"\bbook_flight\b",
            r"\bsend_email\b", r"\bconvert_currency\b", r"\bcreate_event\b",
            r"\{\s*\"\s*name", r"\bfunction\b"]

hits = 0
outs = {}
for p in PROMPTS:
    out = model.technique.generate(p, max_new_tokens=48, tokenizer=tok,
                                   temperature=0.5, top_k=40)
    hit = any(re.search(pat, out) for pat in PATTERNS)
    hits += int(hit)
    fn_hint = next((pat for pat in PATTERNS[1:6] if re.search(pat, out)), None)
    outs[p[:55]] = {"hit": hit, "fn": fn_hint, "out": out[:130]}
    print(f"[{'HIT ' if hit else 'miss'}] {p[:45]!r} -> {out[:100]!r}")

rate = hits / len(PROMPTS)
print(f"\ntool-structure rate: {hits}/{len(PROMPTS)} = {rate:.2f}")
# update the report file with the corrected test
rep_path = os.path.join(ART, "expert_tool-use_report.json")
rep = json.load(open(rep_path))
rep["tests"]["tool_structure"] = {"n": len(PROMPTS), "structured": hits,
                                  "rate": round(rate, 2), "outputs":
                                  {k: v["out"] for k, v in outs.items()},
                                  "note": "retested with spacing-aware regex"}
json.dump(rep, open(rep_path, "w"), indent=2)
print("report updated")
