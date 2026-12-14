#!/usr/bin/env python3
"""Corpus v3 patch 3: mixed-language code (CodeAlpaca-20k) + hermes tool-use.

Honest finding recorded: nuprl/MultiPL-E is an EVAL harness (test split only,
no reference completions) — it cannot serve as training data. Training-side
multilingual coverage comes from CodeAlpaca-20k's mixed-language instructions
(javascript / c++ / java / sql / bash / html alongside python).
"""

import json
import os
import re
import sys
import time

FRAMEWORK_DIR = "/home/z/my-project/qai-framework"
if FRAMEWORK_DIR not in sys.path:
    sys.path.insert(0, FRAMEWORK_DIR)

from qai.streaming import stream_dataset

AEGIS_DIR = "/home/z/my-project/aegis"
CORPUS_DIR = os.path.join(AEGIS_DIR, "corpus")

MULTI_LANG_HINTS = re.compile(
    r"\b(javascript|js|java|c\+\+|cpp|c#|php|ruby|go|golang|swift|kotlin|"
    r"typescript|html|css|bash|shell|sql|mysql|react|node)", re.I)


def norm_ws(t: str) -> str:
    return re.sub(r"[ \t]+", " ", t).strip()


def clean_code(t: str) -> str:
    t = re.sub(r"^```[a-zA-Z]*\n?", "", t.strip())
    t = re.sub(r"```$", "", t.strip())
    return t.strip()


def main() -> None:
    t0 = time.time()
    path = os.path.join(CORPUS_DIR, "corpus_v3.jsonl")
    recs = [json.loads(l) for l in open(path, encoding="utf-8")]
    before = len(recs)
    seen_keys = {r["text"][:180] for r in recs}
    stats = {}

    # ---- 1) CodeAlpaca-20k: multilingual mixed instructions ----
    n_multi, n_py = 0, 0
    try:
        for batch in stream_dataset("sahil2801/CodeAlpaca-20k", split="train",
                                    batch_size=50, max_samples=2500):
            for s in batch["batch"]:
                instr = norm_ws(str(s.get("instruction", "")))
                inp = norm_ws(str(s.get("input", "")))
                out = clean_code(str(s.get("output", "")))
                if not instr or not out:
                    continue
                q = instr + (f" Input: {inp}" if inp and inp.lower() != "nan" else "")
                text = f"Instruction: {q}\nSolution:\n{out}"
                if not (70 <= len(text) <= 2200) or text[:180] in seen_keys:
                    continue
                is_multi = bool(MULTI_LANG_HINTS.search(q)) and \
                    "python" not in q.lower()
                topic = "codealpaca-multi-lang" if is_multi else "codealpaca-py"
                seen_keys.add(text[:180])
                recs.append({"domain": "code", "topic": topic,
                             "source": "hf:CodeAlpaca-20k",
                             "url": "hf://sahil2801/CodeAlpaca-20k", "text": text})
                if is_multi:
                    n_multi += 1
                else:
                    n_py += 1
    except Exception as e:
        print(f"[patch] codealpaca failed: {type(e).__name__}: {str(e)[:110]}")
    stats["codealpaca_multi_lang"] = n_multi
    stats["codealpaca_py"] = n_py
    print(f"[patch] CodeAlpaca: multi-lang {n_multi}, py {n_py}")

    # ---- 2) hermes (budget now available) ----
    n = 0
    try:
        for batch in stream_dataset("NousResearch/hermes-function-calling-v1",
                                    split="train", batch_size=40,
                                    max_samples=700):
            for s in batch["batch"]:
                conv = s.get("conversations") or []
                parts = []
                for m in conv:
                    if not isinstance(m, dict):
                        continue
                    role = str(m.get("from", m.get("role", ""))).upper()
                    val = norm_ws(str(m.get("value", m.get("content", ""))))[:500]
                    if val:
                        parts.append(f"{role}: {val}")
                text = "\n".join(parts)[:2000]
                # hermes system messages are boilerplate-identical at the head,
                # so the dedupe key must sample the tail (per-doc tool JSON)
                key = text[:180] + "|" + text[300:440]
                if not (120 <= len(text) <= 2200) or key in seen_keys:
                    continue
                seen_keys.add(key)
                recs.append({"domain": "tool-use", "topic": "hermes-fc",
                             "source": "hf:hermes-fc",
                             "url": "hf://NousResearch/hermes-function-calling-v1",
                             "text": text})
                n += 1
                if n >= 250:
                    break
            if n >= 250:
                break
    except Exception as e:
        print(f"[patch] hermes failed: {type(e).__name__}: {str(e)[:110]}")
    stats["hermes"] = n
    print(f"[patch] hermes kept {n}")

    with open(path, "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # rebuild chunks + router + manifest
    n_chunks = 0
    with open(os.path.join(CORPUS_DIR, "chunks_v3.jsonl"), "w",
              encoding="utf-8") as f:
        for r in recs:
            words, chunk, size = r["text"].split(), [], 0
            for w in words:
                chunk.append(w)
                size += len(w) + 1
                if size >= 600:
                    f.write(json.dumps({"domain": r["domain"],
                                        "topic": r.get("topic", ""),
                                        "source": r.get("source", ""),
                                        "url": r.get("url", ""),
                                        "text": " ".join(chunk)},
                                       ensure_ascii=False) + "\n")
                    n_chunks += 1
                    chunk, size = [], 0
            if chunk:
                f.write(json.dumps({"domain": r["domain"],
                                    "topic": r.get("topic", ""),
                                    "source": r.get("source", ""),
                                    "url": r.get("url", ""),
                                    "text": " ".join(chunk)},
                                   ensure_ascii=False) + "\n")
                n_chunks += 1

    by_domain = {}
    for r in recs:
        by_domain.setdefault(r["domain"], []).append(r["text"])
    n_router = 0
    with open(os.path.join(CORPUS_DIR, "router_data_v3.jsonl"), "w",
              encoding="utf-8") as f:
        for domain, texts in sorted(by_domain.items()):
            for t in texts[: min(len(texts), 1500)]:
                f.write(json.dumps({"label": domain, "text": t[:1200]},
                                   ensure_ascii=False) + "\n")
                n_router += 1

    man_path = os.path.join(CORPUS_DIR, "v3_manifest.json")
    man = json.load(open(man_path))
    man["new_sources"]["codealpaca-tooluse-patch"] = stats
    man["notes_multipl_e"] = ("nuprl/MultiPL-E is eval-only (test split, no "
                              "reference completions) — kept as future "
                              "multilingual benchmark, NOT training data")
    man["docs"] = len(recs)
    man["docs_by_domain"] = {}
    man["chars_by_domain"] = {}
    total = 0
    for r in recs:
        d = r["domain"]
        man["docs_by_domain"][d] = man["docs_by_domain"].get(d, 0) + 1
        man["chars_by_domain"][d] = man["chars_by_domain"].get(d, 0) + len(r["text"])
        total += len(r["text"])
    man["total_chars"] = total
    man["retrieval_chunks"] = n_chunks
    man["router_samples"] = n_router
    man["domains"] = sorted(man["chars_by_domain"].keys())
    json.dump(man, open(man_path, "w"), indent=2)

    print(f"[patch] corpus_v3.jsonl: {before} -> {len(recs)} docs, {total:,} chars")
    for d, c in sorted(man["chars_by_domain"].items()):
        print(f"      {d}: {man['docs_by_domain'][d]} docs, {c:,} chars")
    print(f"[patch] done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
