#!/usr/bin/env python3
"""
AEGIS corpus v3 builder — the GROWTH round diet.

Extends corpus v2 (kept as base) with the 2.4.1-r audited gap-filling data,
streamed live from HuggingFace via qai.streaming.stream_dataset:

  PLAN (math/reasoning, benchmark-ALIGNED format):
    - openai/gsm8k                    3000  Q:/Think step by step/Answer: <number>
    - meta-math/MetaMathQA            1400  incl. self-verification (ask-itself) items
    - microsoft/orca-math-word-problems-200k   700
    - hotpot_qa (distractor)           350  multi-hop LINKING (facts -> answer)
    - vitaminc                         300  claim/evidence/verdict (prove gate fuel)

  CODE (python + MULTILINGUAL + SQL):
    - iamtarun/python_code_instructions (offset 3000+) 2000
    - mbpp sanitized (offset 1200+)     400
    - nuprl/MultiPL-E  (8 languages)    640  js/java/cpp/go/rust/php/ruby/swift
    - b-mc2/sql-create-context          300

  CHAT (fluency, human-written):
    - no_robots (offset 4500+)          800
    - OpenAssistant/oasst2              800
    - CohereForAI/aya_dataset           400  (100+ languages)
    - HuggingFaceH4/ultrafeedback_binarized (chosen) 500

  TOOL-USE (new 5th domain — function calling traces):
    - glaiveai2/glaive-function-calling-v2  500
    - NousResearch/hermes-function-calling-v1 300

Outputs: corpus_v3.jsonl / chunks_v3.jsonl / router_data_v3.jsonl / v3_manifest.json
"""

import json
import os
import re
import sys
import time

FRAMEWORK_DIR = "/home/z/my-project/qai-framework"
if FRAMEWORK_DIR not in sys.path:
    sys.path.insert(0, FRAMEWORK_DIR)

import qai
from qai.streaming import stream_dataset

AEGIS_DIR = "/home/z/my-project/aegis"
CORPUS_DIR = os.path.join(AEGIS_DIR, "corpus")
os.makedirs(CORPUS_DIR, exist_ok=True)

GSM8K_PROMPT_TAG = ("Think step by step, then end with a line of the form "
                    "'Answer: <number>'.")

# char budgets per domain for the NEW v3 additions
BUDGET = {
    "code": 3_200_000,
    "chat": 1_700_000,
    "plan": 3_000_000,
    "tool-use": 300_000,
}

MULTIPL_E_CONFIGS = ["mbpp-javascript", "mbpp-java", "mbpp-cpp", "mbpp-go",
                     "mbpp-rust", "mbpp-php", "mbpp-ruby", "mbpp-swift"]


def norm_ws(t: str) -> str:
    return re.sub(r"[ \t]+", " ", t).strip()


def clean_code(t: str) -> str:
    t = re.sub(r"^```[a-zA-Z]*\n?", "", t.strip())
    t = re.sub(r"```$", "", t.strip())
    return t.strip()


class Sink:
    """Dedup + budget-guarded record collector."""

    def __init__(self):
        self.records = []          # (domain, topic, source, url, text)
        self.chars = {d: 0 for d in BUDGET}
        self.counts = {d: 0 for d in BUDGET}
        self.seen = set()

    def add(self, domain, topic, source, url, text, max_len=2200, min_len=60):
        text = norm_ws(text)
        if len(text) < min_len or len(text) > max_len:
            return False
        key = text[:180]
        if key in self.seen:
            return False
        if domain in BUDGET and self.chars[domain] + len(text) > BUDGET[domain]:
            return False
        self.seen.add(key)
        self.records.append((domain, topic, source, url, text))
        self.chars[domain] += len(text)
        self.counts[domain] += 1
        return True

    def stat(self, domain):
        return self.counts[domain]


def gsm8k_aligned(q: str, a: str) -> str:
    """Benchmark-ALIGNED math doc: matches the framework GSM8KBenchmark
    prompt exactly, then reasoning, then the final 'Answer: <number>' line."""
    a = re.sub(r"<<[^>]*>>", "", a)
    a = a.replace("####", "Final answer:").strip()
    steps = a.split("Final answer:")[0].strip()
    final = a.split("Final answer:")[-1].strip().replace(",", "")
    # keep only docs whose full word count fits max_seq_len=128
    text = (f"Q: {q}\n\n{GSM8K_PROMPT_TAG}\nReasoning step by step:\n{steps}\n"
            f"Answer: {final}")
    return text if len(text.split()) <= 124 else ""


def gsm8k_plain(q: str, a: str) -> str:
    a = re.sub(r"<<[^>]*>>", "", a)
    a = a.replace("####", "Final answer:").strip()
    return f"Problem: {q}\nReasoning step by step:\n{a}"


def main() -> None:
    t0 = time.time()
    sink = Sink()
    stats = {}

    # ---------------------------------------------------------- v2 base kept
    v2_path = os.path.join(CORPUS_DIR, "corpus_v2.jsonl")
    base_recs = []
    with open(v2_path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            base_recs.append(r)
    print(f"[v3] v2 base kept: {len(base_recs)} docs")

    # ------------------------------------------------------------- math: plan
    # 1) gsm8k — aligned + plain formats
    n_ok = 0
    try:
        seen = 0
        for batch in stream_dataset("openai/gsm8k", config="main", split="train",
                                    batch_size=50, max_samples=4000):
            for s in batch["batch"]:
                seen += 1
                q = norm_ws(str(s.get("question", "")))
                a = str(s.get("answer", ""))
                if not q or not a:
                    continue
                if seen % 5 < 3:      # 60% aligned, 40% plain
                    t = gsm8k_aligned(q, a)
                    if t and sink.add("plan", "math-aligned", "hf:gsm8k",
                                      "hf://openai/gsm8k", t, min_len=80):
                        n_ok += 1
                else:
                    t = gsm8k_plain(q, a)
                    if sink.add("plan", "math-reasoning", "hf:gsm8k",
                                "hf://openai/gsm8k", t, min_len=80):
                        n_ok += 1
    except Exception as e:
        print(f"[v3] gsm8k failed: {type(e).__name__}: {str(e)[:120]}")
    stats["gsm8k"] = n_ok
    print(f"[v3] gsm8k kept {n_ok}")

    # 2) MetaMathQA — includes self-verification items (the model asks itself)
    n_ok = 0
    try:
        seen = 0
        for batch in stream_dataset("meta-math/MetaMathQA", split="train",
                                    batch_size=50, max_samples=3000):
            for s in batch["batch"]:
                seen += 1
                q = norm_ws(str(s.get("query", "")))
                a = norm_ws(str(s.get("response", "")))
                typ = str(s.get("type", ""))
                if not q or not a:
                    continue
                if "SV" in typ or "FOBAR" in typ:
                    # self-verification style: the model is asked to CHECK its
                    # own answer given a known result — ask-itself training
                    text = (f"Self-check task:\nQ: {q}\nThink step by step and "
                            f"verify the known answer.\n{a}\n"
                            f"Answer: {a.split('The answer is:')[-1].strip()[:24]}")
                else:
                    text = f"Problem: {q}\nReasoning step by step:\n{a}"
                if sink.add("plan", f"metamath-{typ.lower()[:18] or 'general'}",
                            "hf:MetaMathQA", "hf://meta-math/MetaMathQA", text,
                            min_len=80):
                    n_ok += 1
                if n_ok >= 1400:
                    break
            if n_ok >= 1400:
                break
    except Exception as e:
        print(f"[v3] MetaMathQA failed: {type(e).__name__}: {str(e)[:120]}")
    stats["MetaMathQA"] = n_ok
    print(f"[v3] MetaMathQA kept {n_ok}")

    # 3) orca-math
    n_ok = 0
    try:
        for batch in stream_dataset("microsoft/orca-math-word-problems-200k",
                                    split="train", batch_size=50,
                                    max_samples=1400):
            for s in batch["batch"]:
                q = norm_ws(str(s.get("question", "")))
                a = norm_ws(str(s.get("answer", "")))
                if not q or not a:
                    continue
                text = f"Problem: {q}\nReasoning step by step:\n{a}"
                if sink.add("plan", "orca-math", "hf:orca-math",
                            "hf://microsoft/orca-math-word-problems-200k", text,
                            min_len=80):
                    n_ok += 1
                if n_ok >= 700:
                    break
            if n_ok >= 700:
                break
    except Exception as e:
        print(f"[v3] orca-math failed: {type(e).__name__}: {str(e)[:120]}")
    stats["orca-math"] = n_ok
    print(f"[v3] orca-math kept {n_ok}")

    # 4) hotpot_qa — multi-hop LINKING
    n_ok = 0
    try:
        for batch in stream_dataset("hotpotqa/hotpot_qa", config="distractor",
                                    split="train", batch_size=40,
                                    max_samples=900):
            for s in batch["batch"]:
                q = norm_ws(str(s.get("question", "")))
                a = norm_ws(str(s.get("answer", "")))
                if not q or not a:
                    continue
                facts = s.get("context") or {}
                titles = facts.get("title", []) or []
                sents = facts.get("sentences", []) or []
                pieces = []
                for ti, sents_i in zip(titles[:3], sents[:3]):
                    joined = norm_ws(" ".join(sents_i)[:260])
                    if joined:
                        pieces.append(f"- {ti}: {joined}")
                link = "\n".join(pieces) if pieces else "(no linked evidence)"
                text = (f"Multi-hop question: {q}\nLinked facts:\n{link}\n"
                        f"Connect the facts across documents.\nAnswer: {a}")
                if sink.add("plan", "hotpot-linking", "hf:hotpot_qa",
                            "hf://hotpotqa/hotpot_qa", text, min_len=90):
                    n_ok += 1
                if n_ok >= 350:
                    break
            if n_ok >= 350:
                break
    except Exception as e:
        print(f"[v3] hotpot failed: {type(e).__name__}: {str(e)[:120]}")
    stats["hotpot_qa"] = n_ok
    print(f"[v3] hotpot_qa kept {n_ok}")

    # 5) vitaminc — claim/evidence/verdict (prove gate fuel)
    n_ok = 0
    try:
        for batch in stream_dataset("tals/vitaminc", split="train",
                                    batch_size=40, max_samples=700):
            for s in batch["batch"]:
                claim = norm_ws(str(s.get("Claim", "")))
                ev = norm_ws(str(s.get("Evidence", "")))
                label = str(s.get("Label", "")).upper()
                if not claim or not ev or label not in ("TRUE", "FALSE"):
                    continue
                verdict = "SUPPORTED" if label == "TRUE" else "REFUTED"
                text = (f"Claim: {claim}\nEvidence: {ev[:600]}\n"
                        f"Verify the claim against the evidence.\nVerdict: {verdict}")
                if sink.add("plan", "claim-verification", "hf:vitaminc",
                            "hf://tals/vitaminc", text, min_len=80):
                    n_ok += 1
                if n_ok >= 300:
                    break
            if n_ok >= 300:
                break
    except Exception as e:
        print(f"[v3] vitaminc failed: {type(e).__name__}: {str(e)[:120]}")
    stats["vitaminc"] = n_ok
    print(f"[v3] vitaminc kept {n_ok}")

    # ------------------------------------------------------------- code
    # 6) python instructions (fresh window, offset 3000+)
    n_ok = 0
    try:
        seen = 0
        for batch in stream_dataset("iamtarun/python_code_instructions_18k_alpaca",
                                    split="train", batch_size=50, max_samples=5500):
            for s in batch["batch"]:
                seen += 1
                if seen <= 3000:
                    continue
                instr = norm_ws(str(s.get("instruction", "")))
                inp = norm_ws(str(s.get("input", "")))
                out = clean_code(str(s.get("output", "")))
                if not instr or not out:
                    continue
                q = instr + (f" Input: {inp}" if inp and inp.lower() != "nan" else "")
                text = f"Instruction: {q}\nPython solution:\n{out}"
                if sink.add("code", "py-instructions",
                            "hf:python_code_instructions_18k_alpaca",
                            "hf://iamtarun/python_code_instructions_18k_alpaca", text):
                    n_ok += 1
                if n_ok >= 2000:
                    break
            if n_ok >= 2000:
                break
    except Exception as e:
        print(f"[v3] py-instructions failed: {type(e).__name__}: {str(e)[:120]}")
    stats["py_instructions_offset3000"] = n_ok
    print(f"[v3] py-instructions (offset 3000+) kept {n_ok}")

    # 7) mbpp (fresh window offset 1200+)
    n_ok = 0
    try:
        seen = 0
        for batch in stream_dataset("google-research-datasets/mbpp",
                                    config="sanitized", split="train",
                                    batch_size=40, max_samples=2000):
            for s in batch["batch"]:
                seen += 1
                if seen <= 1200:
                    continue
                prompt = norm_ws(str(s.get("prompt", "")))
                code = clean_code(str(s.get("code", "")))
                test = str(s.get("test_list", "") or "")
                if not prompt or not code:
                    continue
                text = (f"Task: {prompt}\nPython solution:\n{code}\n"
                        f"Test cases: {test[:220]}")
                if sink.add("code", "mbpp", "hf:mbpp-sanitized",
                            "hf://google-research-datasets/mbpp", text):
                    n_ok += 1
                if n_ok >= 400:
                    break
            if n_ok >= 400:
                break
    except Exception as e:
        print(f"[v3] mbpp failed: {type(e).__name__}: {str(e)[:120]}")
    stats["mbpp_offset1200"] = n_ok
    print(f"[v3] mbpp (offset 1200+) kept {n_ok}")

    # 8) MultiPL-E — MULTILINGUAL code (18+ languages; 8 configs here)
    ml_total = 0
    for cfg in MULTIPL_E_CONFIGS:
        lang = cfg.split("-", 1)[1]
        n_ok = 0
        try:
            for batch in stream_dataset("nuprl/MultiPL-E", config=cfg,
                                        split="train", batch_size=30,
                                        max_samples=120):
                for s in batch["batch"]:
                    prompt = str(s.get("prompt", "")).strip()
                    comp = clean_code(str(s.get("completion", "")))
                    if not prompt or not comp:
                        continue
                    text = (f"Instruction (language: {lang}):\n{prompt.strip()[:600]}"
                            f"\nSolution in {lang}:\n{comp}")
                    if sink.add("code", f"multipl-e-{lang}", f"hf:MultiPL-E-{cfg}",
                                "hf://nuprl/MultiPL-E", text, min_len=70):
                        n_ok += 1
                    if n_ok >= 80:
                        break
                if n_ok >= 80:
                    break
        except Exception as e:
            print(f"[v3] MultiPL-E {cfg} failed: {type(e).__name__}: {str(e)[:100]}")
        stats[f"multipl-e-{lang}"] = n_ok
        ml_total += n_ok
        print(f"[v3] MultiPL-E {lang}: {n_ok}")
    print(f"[v3] MultiPL-E total: {ml_total}")

    # 9) SQL
    n_ok = 0
    try:
        for batch in stream_dataset("b-mc2/sql-create-context", split="train",
                                    batch_size=40, max_samples=700):
            for s in batch["batch"]:
                q = norm_ws(str(s.get("question", "")))
                ctx = norm_ws(str(s.get("context", "")))[:300]
                a = clean_code(str(s.get("answer", "")))
                if not q or not a:
                    continue
                text = f"Instruction: {q}\nSchema: {ctx}\nSQL:\n{a}"
                if sink.add("code", "sql", "hf:sql-create-context",
                            "hf://b-mc2/sql-create-context", text, min_len=70):
                    n_ok += 1
                if n_ok >= 300:
                    break
            if n_ok >= 300:
                break
    except Exception as e:
        print(f"[v3] sql failed: {type(e).__name__}: {str(e)[:120]}")
    stats["sql-create-context"] = n_ok
    print(f"[v3] sql kept {n_ok}")

    # ------------------------------------------------------------- chat
    # 10) no_robots fresh window
    n_ok = 0
    try:
        seen = 0
        for batch in stream_dataset("HuggingFaceH4/no_robots", split="train",
                                    batch_size=50, max_samples=6000):
            for s in batch["batch"]:
                seen += 1
                if seen <= 4500:
                    continue
                cat = (s.get("category") or "").strip().lower()
                if cat not in ("chat", "generation", "open qa", "openqa",
                               "brainstorm", "rewrite", "summarize"):
                    continue
                msgs = s.get("messages") or []
                parts = []
                for m in msgs:
                    content = norm_ws(str(m.get("content", "")))
                    if not content:
                        continue
                    who = "USER" if m.get("role") in ("user", "system") else "AEGIS"
                    parts.append(f"{who}: {content}")
                if sink.add("chat", f"cat-{cat.replace(' ', '-')}", "hf:no_robots",
                            "hf://HuggingFaceH4/no_robots", "\n".join(parts)):
                    n_ok += 1
                if n_ok >= 800:
                    break
            if n_ok >= 800:
                break
    except Exception as e:
        print(f"[v3] no_robots failed: {type(e).__name__}: {str(e)[:120]}")
    stats["no_robots_offset4500"] = n_ok
    print(f"[v3] no_robots (offset 4500+) kept {n_ok}")

    # 11) oasst2
    n_ok = 0
    try:
        for batch in stream_dataset("OpenAssistant/oasst2", split="train",
                                    batch_size=50, max_samples=2500):
            for s in batch["batch"]:
                lang = str(s.get("lang", ""))
                role = str(s.get("role", ""))
                text_in = norm_ws(str(s.get("text", "")))
                if lang != "en" or not text_in:
                    continue
                who = "USER" if role == "user" else "AEGIS"
                if sink.add("chat", "oasst2-turn", "hf:oasst2",
                            "hf://OpenAssistant/oasst2", f"{who}: {text_in}"):
                    n_ok += 1
                if n_ok >= 800:
                    break
            if n_ok >= 800:
                break
    except Exception as e:
        print(f"[v3] oasst2 failed: {type(e).__name__}: {str(e)[:120]}")
    stats["oasst2"] = n_ok
    print(f"[v3] oasst2 kept {n_ok}")

    # 12) aya_dataset (multilingual chat fluency)
    n_ok = 0
    try:
        for batch in stream_dataset("CohereForAI/aya_dataset", split="train",
                                    batch_size=40, max_samples=1200):
            for s in batch["batch"]:
                inp = norm_ws(str(s.get("inputs", "")))
                out = norm_ws(str(s.get("targets", "")))
                lang = str(s.get("language", "unknown"))
                if not inp or not out:
                    continue
                text = (f"[language: {lang}]\nUSER: {inp}\nAEGIS: {out}")
                if sink.add("chat", "aya-multilingual", "hf:aya_dataset",
                            "hf://CohereForAI/aya_dataset", text):
                    n_ok += 1
                if n_ok >= 400:
                    break
            if n_ok >= 400:
                break
    except Exception as e:
        print(f"[v3] aya failed: {type(e).__name__}: {str(e)[:120]}")
    stats["aya_dataset"] = n_ok
    print(f"[v3] aya kept {n_ok}")

    # 13) ultrafeedback chosen (preference-verified fluency)
    n_ok = 0
    try:
        for batch in stream_dataset("HuggingFaceH4/ultrafeedback_binarized",
                                    split="train_prefs", batch_size=40,
                                    max_samples=1200):
            for s in batch["batch"]:
                prompt = norm_ws(str(s.get("prompt", "")))
                chosen = s.get("chosen") or []
                parts = [f"USER: {prompt}"]
                for m in chosen:
                    if isinstance(m, dict) and m.get("role") == "assistant":
                        c = norm_ws(str(m.get("content", "")))
                        if c:
                            parts.append(f"AEGIS: {c}")
                if len(parts) < 2:
                    continue
                if sink.add("chat", "ultrafeedback-chosen", "hf:ultrafeedback",
                            "hf://HuggingFaceH4/ultrafeedback_binarized",
                            "\n".join(parts)):
                    n_ok += 1
                if n_ok >= 500:
                    break
            if n_ok >= 500:
                break
    except Exception as e:
        print(f"[v3] ultrafeedback failed: {type(e).__name__}: {str(e)[:120]}")
    stats["ultrafeedback"] = n_ok
    print(f"[v3] ultrafeedback kept {n_ok}")

    # ---------------------------------------------------------- tool-use (G)
    # 14) glaive function calling
    n_ok = 0
    try:
        for batch in stream_dataset("glaiveai2/glaive-function-calling-v2",
                                    split="train", batch_size=40,
                                    max_samples=1200):
            for s in batch["batch"]:
                chat = norm_ws(str(s.get("chat", "")))
                if not chat:
                    continue
                text = chat[:2000]
                if sink.add("tool-use", "glaive-fc", "hf:glaive-v2",
                            "hf://glaiveai2/glaive-function-calling-v2", text):
                    n_ok += 1
                if n_ok >= 500:
                    break
            if n_ok >= 500:
                break
    except Exception as e:
        print(f"[v3] glaive failed: {type(e).__name__}: {str(e)[:120]}")
    stats["glaive"] = n_ok
    print(f"[v3] glaive kept {n_ok}")

    # 15) hermes function calling
    n_ok = 0
    try:
        for batch in stream_dataset("NousResearch/hermes-function-calling-v1",
                                    split="train", batch_size=40,
                                    max_samples=800):
            for s in batch["batch"]:
                conv = s.get("messages") or s.get("conversations") or []
                parts = []
                for m in conv:
                    if not isinstance(m, dict):
                        continue
                    role = str(m.get("role", "")).upper()
                    content = str(m.get("content", "") or m.get("value", ""))
                    content = norm_ws(content)[:600]
                    if content:
                        parts.append(f"{role}: {content}")
                if sink.add("tool-use", "hermes-fc", "hf:hermes-fc",
                            "hf://NousResearch/hermes-function-calling-v1",
                            "\n".join(parts)):
                    n_ok += 1
                if n_ok >= 300:
                    break
            if n_ok >= 300:
                break
    except Exception as e:
        print(f"[v3] hermes failed: {type(e).__name__}: {str(e)[:120]}")
    stats["hermes"] = n_ok
    print(f"[v3] hermes kept {n_ok}")

    # ------------------------------------------------------------- write out
    corpus_path = os.path.join(CORPUS_DIR, "corpus_v3.jsonl")
    with open(corpus_path, "w", encoding="utf-8") as f:
        for r in base_recs:            # v2 base first (it-security + v2 diet)
            f.write(json.dumps({"domain": r["domain"], "topic": r["topic"],
                                "source": r["source"], "url": r["url"],
                                "text": r["text"]}, ensure_ascii=False) + "\n")
        for domain, topic, source, url, text in sink.records:
            f.write(json.dumps({"domain": domain, "topic": topic,
                                "source": source, "url": url,
                                "text": text}, ensure_ascii=False) + "\n")

    # stats over the FULL corpus
    all_recs = base_recs + [{"domain": d, "text": t} for d, _, _, _, t in sink.records]
    dom_chars, dom_docs = {}, {}
    total_chars = 0
    for r in all_recs:
        d = r["domain"]
        dom_chars[d] = dom_chars.get(d, 0) + len(r["text"])
        dom_docs[d] = dom_docs.get(d, 0) + 1
        total_chars += len(r["text"])

    # retrieval chunks
    chunks_path = os.path.join(CORPUS_DIR, "chunks_v3.jsonl")
    n_chunks = 0
    with open(chunks_path, "w", encoding="utf-8") as f:
        for r in all_recs:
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

    # router data
    router_path = os.path.join(CORPUS_DIR, "router_data_v3.jsonl")
    by_domain = {}
    for r in all_recs:
        by_domain.setdefault(r["domain"], []).append(r["text"])
    n_router = 0
    with open(router_path, "w", encoding="utf-8") as f:
        for domain, texts in sorted(by_domain.items()):
            take = texts[: min(len(texts), 1500)]
            for t in take:
                f.write(json.dumps({"label": domain, "text": t[:1200]},
                                   ensure_ascii=False) + "\n")
                n_router += 1

    manifest = {
        "version": "corpus-v3",
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "build_seconds": round(time.time() - t0, 1),
        "streaming_backend": f"qai.streaming.stream_dataset (QAI {qai.__version__})",
        "v2_base_docs": len(base_recs),
        "new_sources": stats,
        "docs": len(all_recs),
        "docs_by_domain": dom_docs,
        "total_chars": total_chars,
        "chars_by_domain": dom_chars,
        "retrieval_chunks": n_chunks,
        "router_samples": n_router,
        "domains": sorted(dom_chars.keys()),
        "gsm8k_aligned_format": GSM8K_PROMPT_TAG,
    }
    with open(os.path.join(CORPUS_DIR, "v3_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"\n[v3] corpus_v3.jsonl: {len(all_recs)} docs, {total_chars:,} chars")
    for d, c in sorted(dom_chars.items()):
        print(f"      {d}: {dom_docs.get(d,0)} docs, {c:,} chars")
    print(f"[v3] chunks {n_chunks}, router samples {n_router}")
    print(f"[v3] build done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
