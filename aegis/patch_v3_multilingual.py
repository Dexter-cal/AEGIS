#!/usr/bin/env python3
"""
Supplemental corpus v3 patch: MULTILINGUAL code via nuprl/MultiPL-E.

The main v3 build ran before MultiPL-E's real config names (mbpp-js,
mbpp-rs, ...) and test-only split were discovered. This patch appends
~10 language configurations to corpus_v3.jsonl and rebuilds
chunks_v3 / router_data_v3 / v3_manifest honestly.
"""

import json
import os
import sys
import time

FRAMEWORK_DIR = "/home/z/my-project/qai-framework"
if FRAMEWORK_DIR not in sys.path:
    sys.path.insert(0, FRAMEWORK_DIR)

from qai.streaming import stream_dataset

AEGIS_DIR = "/home/z/my-project/aegis"
CORPUS_DIR = os.path.join(AEGIS_DIR, "corpus")

# real MultiPL-E configs (verified via get_dataset_config_names) -> language
CONFIGS = [
    ("mbpp-js", "javascript"), ("mbpp-java", "java"), ("mbpp-cpp", "cpp"),
    ("mbpp-go", "go"), ("mbpp-rs", "rust"), ("mbpp-php", "php"),
    ("mbpp-rb", "ruby"), ("mbpp-swift", "swift"), ("mbpp-lua", "lua"),
    ("mbpp-ts", "typescript"),
]
PER_LANG = 80


def clean_code(t: str) -> str:
    import re
    t = re.sub(r"^```[a-zA-Z]*\n?", "", t.strip())
    t = re.sub(r"```$", "", t.strip())
    return t.strip()


def main() -> None:
    import re
    path = os.path.join(CORPUS_DIR, "corpus_v3.jsonl")
    recs = [json.loads(l) for l in open(path, encoding="utf-8")]
    before = len(recs)

    seen_keys = {r["text"][:180] for r in recs}
    added = {}
    for cfg, lang in CONFIGS:
        n = 0
        try:
            for batch in stream_dataset("nuprl/MultiPL-E", config=cfg,
                                        split="test", batch_size=30,
                                        max_samples=120):
                for s in batch["batch"]:
                    prompt = str(s.get("prompt", "")).strip()
                    comp = clean_code(str(s.get("completion", "")))
                    if not prompt or not comp:
                        continue
                    text = (f"Instruction (language: {lang}):\n{prompt[:600]}"
                            f"\nSolution in {lang}:\n{comp}")
                    t = re.sub(r"[ \t]+", " ", text).strip()
                    if not (70 <= len(t) <= 2200) or t[:180] in seen_keys:
                        continue
                    seen_keys.add(t[:180])
                    recs.append({"domain": "code", "topic": f"multipl-e-{lang}",
                                 "source": f"hf:MultiPL-E-{cfg}",
                                 "url": "hf://nuprl/MultiPL-E", "text": t})
                    n += 1
                    if n >= PER_LANG:
                        break
                if n >= PER_LANG:
                    break
        except Exception as e:
            print(f"[patch] {cfg} failed: {type(e).__name__}: {str(e)[:100]}")
        added[lang] = n
        print(f"[patch] {lang}: {n}")

    with open(path, "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[patch] corpus_v3.jsonl: {before} -> {len(recs)} docs")

    # rebuild chunks
    chunks_path = os.path.join(CORPUS_DIR, "chunks_v3.jsonl")
    n_chunks = 0
    with open(chunks_path, "w", encoding="utf-8") as f:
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

    # update manifest honestly
    man_path = os.path.join(CORPUS_DIR, "v3_manifest.json")
    man = json.load(open(man_path))
    man["new_sources"]["multipl-e-patch"] = added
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
    man["multilingual_languages"] = sorted(added.keys())
    json.dump(man, open(man_path, "w"), indent=2)
    print(f"[patch] multilingual languages: {sorted(added.keys())}")
    print(f"[patch] total docs {len(recs)}, chars {total:,}, "
          f"chunks {n_chunks}, router {n_router}")


if __name__ == "__main__":
    main()
