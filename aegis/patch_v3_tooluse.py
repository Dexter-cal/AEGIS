#!/usr/bin/env python3
"""Supplemental corpus v3 patch 2: TOOL-USE domain (glaive + hermes)."""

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

BUDGET_TOOL = 300_000


def norm_ws(t: str) -> str:
    return re.sub(r"[ \t]+", " ", t).strip()


def main() -> None:
    t0 = time.time()
    path = os.path.join(CORPUS_DIR, "corpus_v3.jsonl")
    recs = [json.loads(l) for l in open(path, encoding="utf-8")]
    before = len(recs)
    seen_keys = {r["text"][:180] for r in recs}
    chars = 0
    stats = {}

    # ---- glaive (correct ID: glaiveai/) ----
    n = 0
    try:
        for batch in stream_dataset("glaiveai/glaive-function-calling-v2",
                                    split="train", batch_size=40,
                                    max_samples=1500):
            for s in batch["batch"]:
                text = norm_ws((str(s.get("system", ""))[:700] + "\n"
                                + str(s.get("chat", "")))[:2000])
                if not (60 <= len(text) <= 2200) or text[:180] in seen_keys:
                    continue
                if chars + len(text) > BUDGET_TOOL:
                    break
                seen_keys.add(text[:180])
                recs.append({"domain": "tool-use", "topic": "glaive-fc",
                             "source": "hf:glaive-v2",
                             "url": "hf://glaiveai/glaive-function-calling-v2",
                             "text": text})
                chars += len(text)
                n += 1
                if n >= 500:
                    break
            if n >= 500 or chars > BUDGET_TOOL:
                break
    except Exception as e:
        print(f"[patch] glaive failed: {type(e).__name__}: {str(e)[:110]}")
    stats["glaive"] = n
    print(f"[patch] glaive kept {n}")

    # ---- hermes (conversations/from/value) ----
    n = 0
    try:
        for batch in stream_dataset("NousResearch/hermes-function-calling-v1",
                                    split="train", batch_size=40,
                                    max_samples=900):
            for s in batch["batch"]:
                conv = s.get("conversations") or []
                parts = []
                for m in conv:
                    if not isinstance(m, dict):
                        continue
                    role = str(m.get("from", m.get("role", ""))).upper()
                    val = norm_ws(str(m.get("value", m.get("content", ""))))[:600]
                    if val:
                        parts.append(f"{role}: {val}")
                text = "\n".join(parts)[:2000]
                if not (120 <= len(text) <= 2200) or text[:180] in seen_keys:
                    continue
                if chars + len(text) > BUDGET_TOOL:
                    break
                seen_keys.add(text[:180])
                recs.append({"domain": "tool-use", "topic": "hermes-fc",
                             "source": "hf:hermes-fc",
                             "url": "hf://NousResearch/hermes-function-calling-v1",
                             "text": text})
                chars += len(text)
                n += 1
                if n >= 300:
                    break
            if n >= 300 or chars > BUDGET_TOOL:
                break
    except Exception as e:
        print(f"[patch] hermes failed: {type(e).__name__}: {str(e)[:110]}")
    stats["hermes"] = n
    print(f"[patch] hermes kept {n}")

    with open(path, "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # rebuild chunks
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

    # rebuild router data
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
    man["new_sources"]["tool-use-patch"] = stats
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
    print(f"[patch] chunks {n_chunks}, router {n_router}, "
          f"done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
