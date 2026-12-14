#!/usr/bin/env python3
"""
AEGIS corpus v3.1 PATCH builder — fixes v3 gaps found in the 2.6.0 round:
  * tool-use had only 448 docs and hermes contributed 1 (repo ships raw JSON,
    not parquet -> stream_dataset never saw it). Now: direct JSON download.
  * glaiveai/glaive-function-calling-v2 died -> glaiveai/glaive-function-calling
  * new streamable FC sources: Locutusque/function-calling-chatml,
    interstellarninja/json-mode-agentic
  * chat expert ppl 260 -> boost with FULL no_robots train_sft + more oasst2 EN
  * it-security only 201 docs -> open cyber sources (graceful if 404)
  * plan/math: gsm8k rows 4000..7300 are UNSEEN by v3 training and BELOW the
    7300 benchmark holdout -> 3300 fresh aligned docs, zero benchmark leak.

Outputs: corpus_v3_1.jsonl / chunks_v3_1.jsonl / router_data_v3_1.jsonl
         / v3_1_manifest.json  (v3 files untouched)
"""

import json
import os
import re
import sys
import time

FRAMEWORK_DIR = "/home/z/my-project/qai-framework"
sys.path.insert(0, FRAMEWORK_DIR)

import qai  # noqa: E402
from qai.streaming import stream_dataset  # noqa: E402
from huggingface_hub import hf_hub_download  # noqa: E402

AEGIS_DIR = "/home/z/my-project/aegis"
CORPUS_DIR = os.path.join(AEGIS_DIR, "corpus")
GSM8K_PROMPT_TAG = ("Think step by step, then end with a line of the form "
                    "'Answer: <number>'.")
BUDGET = {"tool-use": 3_400_000, "chat": 1_900_000, "it-security": 1_800_000,
          "plan": 1_200_000}


def norm_ws(t: str) -> str:
    return re.sub(r"\s+", " ", str(t)).strip()


class Sink:
    def __init__(self, seed_keys):
        self.records = []
        self.chars = {d: 0 for d in BUDGET}
        self.counts = {d: 0 for d in BUDGET}
        self.seen = set(seed_keys)

    def add(self, domain, topic, source, url, text,
            max_len=2200, min_len=60):
        text = norm_ws(text)
        if len(text) < min_len or len(text) > max_len:
            return False
        key = text[:180]
        if key in self.seen:
            return False
        if domain in self.chars and self.chars[domain] + len(text) > BUDGET[domain]:
            return False
        self.seen.add(key)
        self.records.append({"domain": domain, "topic": topic,
                             "source": source, "url": url, "text": text})
        self.chars[domain] += len(text)
        self.counts[domain] += 1
        return True

    def stat(self, domain):
        return self.counts[domain]


def parse_messages(conv, limit=600):
    """Generic HF chat-record -> 'ROLE: text' transcript."""
    parts = []
    if isinstance(conv, str):
        return conv
    for m in conv or []:
        if not isinstance(m, dict):
            continue
        role = str(m.get("role", m.get("from", ""))).upper()
        role = {"HUMAN": "USER", "BOT": "AEGIS", "GPT": "AEGIS",
                "USER": "USER", "ASSISTANT": "AEGIS",
                "SYSTEM": "SYSTEM", "TOOL": "TOOL", "FUNCTION": "TOOL"}.get(
            role, role)
        content = str(m.get("content", m.get("value", "")) or "")
        content = norm_ws(content)[:limit]
        if content:
            parts.append(f"{role}: {content}")
    return "\n".join(parts)


def main() -> None:
    t0 = time.time()
    base = [json.loads(l) for l in open(
        os.path.join(CORPUS_DIR, "corpus_v3.jsonl"), encoding="utf-8")]
    seed = {r["text"][:180] for r in base}
    sink = Sink(seed)
    stats = {}
    print(f"[patch] base corpus_v3: {len(base)} docs, seed dedup {len(seed)}")

    # ------------------------------------------------ 1) hermes (direct JSON)
    n_ok = 0
    try:
        files = ["func-calling.json", "func-calling-singleturn.json",
                 "json-mode-agentic.json", "json-mode-singleturn.json",
                 "glaive-function-calling-5k.json"]
        for fn in files:
            try:
                p = hf_hub_download("NousResearch/hermes-function-calling-v1",
                                    fn, repo_type="dataset")
                data = json.load(open(p))
                if isinstance(data, dict):
                    data = data.get("data") or list(data.values())[0]
                for s in data:
                    if not isinstance(s, dict):
                        continue
                    sys_txt = ""
                    tools = s.get("tools")
                    if tools:
                        try:
                            sys_txt = norm_ws(json.dumps(tools))[:400]
                        except Exception:
                            sys_txt = ""
                    conv = s.get("messages") or s.get("conversations") or []
                    text = parse_messages(conv)
                    if sys_txt:
                        text = f"SYSTEM: {sys_txt}\n" + text
                    if sink.add("tool-use", "hermes-fc", "hf:hermes-fc",
                                "hf://NousResearch/hermes-function-calling-v1",
                                text):
                        n_ok += 1
            except Exception as e:
                print(f"[patch] hermes file {fn} failed: "
                      f"{type(e).__name__}: {str(e)[:80]}")
    except Exception as e:
        print(f"[patch] hermes failed: {type(e).__name__}: {str(e)[:120]}")
    stats["hermes"] = n_ok
    print(f"[patch] hermes kept {n_ok}")

    # ------------------------------------------------ 2) glaive (new repo)
    n_ok = 0
    try:
        p = hf_hub_download("glaiveai/glaive-function-calling",
                            "glaive_function_calling.json", repo_type="dataset")
        data = json.load(open(p))
        for s in data:
            chat = s.get("sample") if isinstance(s, dict) else s
            chat = str(chat or "")
            chat = re.sub(r"FUNCTION RESPONSE:", "TOOL:", chat)
            if sink.add("tool-use", "glaive-fc", "hf:glaive-fc",
                        "hf://glaiveai/glaive-function-calling", chat[:2000]):
                n_ok += 1
    except Exception as e:
        print(f"[patch] glaive failed: {type(e).__name__}: {str(e)[:120]}")
    stats["glaive"] = n_ok
    print(f"[patch] glaive kept {n_ok}")

    # ------------------------------------- 3) two streamable FC parquet sets
    n_ok = 0
    try:
        for batch in stream_dataset("Locutusque/function-calling-chatml",
                                    split="train", batch_size=40,
                                    max_samples=1200):
            for s in batch["batch"]:
                head = f"SYSTEM: {norm_ws(str(s.get('system_message', '') or ''))[:200]}"
                fdesc = norm_ws(str(s.get("function_description", "") or ""))[:300]
                if fdesc:
                    head += f"\nFUNCTION: {fdesc}"
                text = head + "\n" + parse_messages(
                    s.get("conversations") or s.get("messages"))
                if sink.add("tool-use", "fc-chatml", "hf:fc-chatml",
                            "hf://Locutusque/function-calling-chatml", text):
                    n_ok += 1
            if n_ok >= 900:
                break
    except Exception as e:
        print(f"[patch] fc-chatml failed: {type(e).__name__}: {str(e)[:120]}")
    stats["fc-chatml"] = n_ok
    print(f"[patch] fc-chatml kept {n_ok}")

    n_ok = 0
    try:
        for batch in stream_dataset("interstellarninja/json-mode-agentic",
                                    split="train", batch_size=40,
                                    max_samples=1200):
            for s in batch["batch"]:
                text = parse_messages(s.get("messages") or s.get("conversations"))
                if sink.add("tool-use", "json-agentic", "hf:json-agentic",
                            "hf://interstellarninja/json-mode-agentic", text):
                    n_ok += 1
            if n_ok >= 900:
                break
    except Exception as e:
        print(f"[patch] json-agentic failed: {type(e).__name__}: {str(e)[:120]}")
    stats["json-agentic"] = n_ok
    print(f"[patch] json-agentic kept {n_ok}")

    # ------------------------------------------------ 4) chat boost
    n_ok = 0
    try:
        for batch in stream_dataset("HuggingFaceH4/no_robots",
                                    split="train",
                                    batch_size=40, max_samples=12000):
            for s in batch["batch"]:
                text = parse_messages(s.get("messages") or
                                      s.get("prompt_messages") or
                                      s.get("conversations"), limit=500)
                if sink.add("chat", "no-robots", "hf:no-robots",
                            "hf://HuggingFaceH4/no_robots", text, min_len=80):
                    n_ok += 1
            if n_ok >= 2400:
                break
    except Exception as e:
        print(f"[patch] no_robots failed: {type(e).__name__}: {str(e)[:120]}")
    stats["no_robots"] = n_ok
    print(f"[patch] no_robots kept {n_ok}")

    n_ok = 0
    try:
        for batch in stream_dataset("OpenAssistant/oasst2", split="train",
                                    batch_size=60, max_samples=30000):
            for s in batch["batch"]:
                role = str(s.get("role", ""))
                lang = str(s.get("lang", ""))
                if role != "assistant" or lang != "en":
                    continue
                txt = s.get("text", "")
                if not txt or len(txt) < 80:
                    continue
                text = f"USER: (question)\nAEGIS: {norm_ws(txt)[:1400]}"
                if sink.add("chat", "oasst2-en", "hf:oasst2",
                            "hf://OpenAssistant/oasst2", text, min_len=100):
                    n_ok += 1
            if n_ok >= 1200:
                break
    except Exception as e:
        print(f"[patch] oasst2 failed: {type(e).__name__}: {str(e)[:120]}")
    stats["oasst2"] = n_ok
    print(f"[patch] oasst2 kept {n_ok}")

    # ------------------------------------------- 5) it-security boost
    # verified open sources (Hub search, 2025-12): witfoo precinct6, MITRE QA,
    # dattaraj attack jsonl, CyberNative vuln DPO
    n_ok = 0

    def cyber_from_text(text):
        nonlocal n_ok
        text = norm_ws(text)[:2000]
        if sink.add("it-security", "cyber-open", "hf:cyber-open",
                    "hf://(see stats)", text, min_len=120):
            n_ok += 1

    try:
        for batch in stream_dataset("witfoo/precinct6-cybersecurity",
                                    split="train", batch_size=30,
                                    max_samples=2500):
            for s in batch["batch"]:
                body = (s.get("text") or s.get("content") or s.get("body")
                        or s.get("description") or s.get("summary")
                        or "")
                if body:
                    cyber_from_text(body)
            if n_ok >= 500:
                break
    except Exception as e:
        print(f"[patch] precinct6 failed: {type(e).__name__}: {str(e)[:80]}")
    stats["precinct6"] = n_ok
    n6 = n_ok

    try:
        for batch in stream_dataset("ismailtasdelen/mitre-attack-techniques-qa",
                                    split="train", batch_size=30,
                                    max_samples=1500):
            for s in batch["batch"]:
                q = s.get("question") or s.get("prompt") or s.get("query") or ""
                a = s.get("answer") or s.get("completion") or s.get("response") or ""
                if q and a:
                    cyber_from_text(f"Q: {q}\nA: {a}")
            if n_ok >= n6 + 400:
                break
    except Exception as e:
        print(f"[patch] mitre-qa failed: {type(e).__name__}: {str(e)[:80]}")
    stats["mitre-qa"] = n_ok - n6

    n_mitre = n_ok
    try:
        for batch in stream_dataset("dattaraj/security-attacks-MITRE",
                                    split="train", batch_size=30,
                                    max_samples=1200):
            for s in batch["batch"]:
                body = s.get("text") or s.get("description") or ""
                if body:
                    cyber_from_text(body)
            if n_ok >= n_mitre + 300:
                break
    except Exception as e:
        print(f"[patch] dattaraj failed: {type(e).__name__}: {str(e)[:80]}")
    stats["dattaraj"] = n_ok - n_mitre

    n_d = n_ok
    try:
        for batch in stream_dataset("CyberNative/Code_Vulnerability_Security_DPO",
                                    split="train", batch_size=30,
                                    max_samples=1200):
            for s in batch["batch"]:
                q = s.get("question") or s.get("prompt") or ""
                a = s.get("chosen") or s.get("answer") or ""
                if q and a:
                    cyber_from_text(f"Q: {norm_ws(q)[:400]}\nA: {a}")
            if n_ok >= n_d + 300:
                break
    except Exception as e:
        print(f"[patch] cybernative failed: {type(e).__name__}: {str(e)[:80]}")
    stats["cybernative"] = n_ok - n_d
    print(f"[patch] cyber-open kept {n_ok}")

    # --------------------------------- 6) fresh gsm8k rows 4000..7300 (no leak)
    n_ok = 0
    try:
        seen = 0
        for batch in stream_dataset("openai/gsm8k", config="main",
                                    split="train", batch_size=50,
                                    max_samples=7300):
            for s in batch["batch"]:
                seen += 1
                if seen <= 4000:      # rows 0..4000 already in v3
                    continue
                q = norm_ws(str(s.get("question", "")))
                a = str(s.get("answer", ""))
                if not q or not a:
                    continue
                a = re.sub(r"<<[^>]*>>", "", a)
                a = a.replace("####", "Final answer:").strip()
                steps = a.split("Final answer:")[0].strip()
                final = a.split("Final answer:")[-1].strip().replace(",", "")
                text = (f"Q: {q}\n\n{GSM8K_PROMPT_TAG}\n"
                        f"Reasoning step by step:\n{steps}\nAnswer: {final}")
                if len(text.split()) <= 124 and \
                        sink.add("plan", "math-aligned-fresh", "hf:gsm8k",
                                 "hf://openai/gsm8k", text, min_len=80):
                    n_ok += 1
    except Exception as e:
        print(f"[patch] gsm8k fresh failed: {type(e).__name__}: {str(e)[:120]}")
    stats["gsm8k-fresh"] = n_ok
    print(f"[patch] gsm8k-fresh kept {n_ok}")

    # ---------------------------------------------------------- write out
    all_recs = base + sink.records
    corpus_path = os.path.join(CORPUS_DIR, "corpus_v3_1.jsonl")
    with open(corpus_path, "w", encoding="utf-8") as f:
        for r in all_recs:
            f.write(json.dumps({k: r[k] for k in
                                ("domain", "topic", "source", "url", "text")},
                               ensure_ascii=False) + "\n")

    dom_docs, dom_chars = {}, {}
    total_chars = 0
    for r in all_recs:
        d = r["domain"]
        dom_docs[d] = dom_docs.get(d, 0) + 1
        dom_chars[d] = dom_chars.get(d, 0) + len(r["text"])
        total_chars += len(r["text"])

    n_chunks = 0
    with open(os.path.join(CORPUS_DIR, "chunks_v3_1.jsonl"), "w",
              encoding="utf-8") as f:
        for r in all_recs:
            words = r["text"].split()
            chunk, size = [], 0
            for w in words:
                chunk.append(w)
                size += len(w) + 1
                if size >= 600:
                    f.write(json.dumps({k: r.get(k, "") for k in
                                        ("domain", "topic", "source", "url",
                                         "text")}, ensure_ascii=False) + "\n")
                    n_chunks += 1
                    chunk, size = [], 0
            if chunk:
                f.write(json.dumps({k: r.get(k, "") for k in
                                    ("domain", "topic", "source", "url",
                                     "text")}, ensure_ascii=False) + "\n")
                n_chunks += 1

    by_domain = {}
    for r in all_recs:
        by_domain.setdefault(r["domain"], []).append(r["text"])
    n_router = 0
    with open(os.path.join(CORPUS_DIR, "router_data_v3_1.jsonl"), "w",
              encoding="utf-8") as f:
        for domain, texts in sorted(by_domain.items()):
            take = texts[: min(len(texts), 1500)]
            for t in take:
                f.write(json.dumps({"label": domain, "text": t[:1200]},
                                   ensure_ascii=False) + "\n")
                n_router += 1

    manifest = {
        "version": "corpus-v3.1",
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "build_seconds": round(time.time() - t0, 1),
        "base_docs": len(base),
        "patch_sources": stats,
        "patch_docs": len(sink.records),
        "docs": len(all_recs),
        "docs_by_domain": dom_docs,
        "total_chars": total_chars,
        "chars_by_domain": dom_chars,
        "retrieval_chunks": n_chunks,
        "router_samples": n_router,
        "gsm8k_training_window": "rows 0..4000 (v3) + 4000..7300 (v3.1); "
                                 "benchmark holdout 7300+ NEVER trained on",
        "framework": f"QAI {qai.__version__}",
    }
    with open(os.path.join(CORPUS_DIR, "v3_1_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"\n[patch] corpus_v3_1.jsonl: {len(all_recs)} docs, "
          f"{total_chars:,} chars")
    for d, c in sorted(dom_chars.items()):
        print(f"      {d}: {dom_docs.get(d, 0)} docs, {c:,} chars")
    print(f"[patch] chunks {n_chunks}, router samples {n_router}")
    print(f"[patch] done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
