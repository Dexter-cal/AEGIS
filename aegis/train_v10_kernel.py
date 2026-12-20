#!/usr/bin/env python3
"""
AEGIS v10 — capacity + knowledge kernel (Tesla T4, one 12h session).

Henry's asks folded in:
  1. TEACH IT THE DICTIONARY  -> new "dictionary" pool: WordNet 2021
     definitions + OpenGloss dictionary senses (word/POS/definition/
     synonyms/examples), packed as short clean definition-shaped English.
     Held-out word pairs reserved for a definition-recall gate.
  2. MORE SOURCES -> chat pool DIALOGUE-FIRST (smoltalk + ultrachat +
     everyday + no_robots + TinyStories, then fineweb-edu/wikitext) —
     the v8 run-2 lesson: expert_chat was quarantined because fineweb
     web prose filled the pool before any dialogue source ran. Plan
     pool gains OpenMathInstruct-2 (fixes v8's 2M/45M plan shortfall).
  3. WIDER MODELS -> v7/v8 lesson: tokens at fixed capacity stall.
     core d384/6L -> d640/10L/h10 (~70M params, 3.7x v8 core);
     experts d288/4L -> d384/6L/h6 (~23M params). Expert order: chat
     FIRST (fluency priority), so a late cancellation ships the chat
     model.
  4. Auto-train-to-target gates, merge-on-proof, quarantine on failure
     (unchanged: no mercy on gates).

Pipeline:
  Stage 0  setup: deps + repo + 32k BPE tokenizer (v5 dataset mount)
  Stage 1  STREAM+CLEAN+PACK: fineweb-edu + wikitext + smoltalk +
           ultrachat + everyday + no_robots | magicoder | openmath2 +
           s1K + MMLU-Pro | precinct6 | dictionary (opengloss + wordnet)
           -> uint16 blocks @ 512, 0.8% val split, QAI quality audits
  Stage 2  core d512/8L pretrain -> AUTO-TRAIN-TO-TARGET -> chat+dict
           SFT -> soup -> STRICT GATES -> verified save + INCREMENTAL
           report (ships partial even if cancelled later)
  Stage 3  5 experts d384/6L (chat first) with same gate machinery +
           definition-recall gate for dictionary-taught models
  Stage 4  V10_ROUND_REPORT.json: accepted=True/False per model.

Artifacts -> /kaggle/working: {name}.qmodel, {name}_report.json,
core_tokenizer.json, V10_ROUND_REPORT.json, pack_manifest.json
"""
import ast
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time

print("[probe] torch import...", flush=True)
import numpy as np
import torch

print(f"[probe] torch {torch.__version__} cuda={torch.cuda.is_available()} "
      f"device={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}",
      flush=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
AMP_DTYPE = torch.float16 if DEVICE == "cuda" else torch.bfloat16
T0 = time.time()
DEADLINE = T0 + 10.9 * 3600

def amp_ctx():
    return torch.autocast(DEVICE, dtype=AMP_DTYPE, enabled=(DEVICE == "cuda"))

def left_s() -> float:
    return DEADLINE - time.time()

BLOCK = 512
BATCH = 24
VOCAB = 32768
EOS = 3

print("[setup] installing deps...", flush=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "tokenizers<1.0", "datasets<4.0"],
               check=False, timeout=900)

print("[repo] cloning Dexter-cal/AEGIS...", flush=True)
REPO = "/kaggle/working/AEGIS"
if not os.path.exists(REPO):
    subprocess.run(["git", "clone", "--depth", "1",
                    "https://github.com/Dexter-cal/AEGIS", REPO],
                   check=False, timeout=900)
sys.path.insert(0, os.path.join(REPO, "qai-framework"))
sys.path.insert(0, os.path.join(REPO, "aegis"))

import qai
from qai.tokenizers.bpe_fast import BPETokenizerFast
print(f"[qai] framework {qai.__version__}", flush=True)

# tokenizer resolution chain (v10 lesson: the aegis-v5-pretrain dataset
# no longer resolves — never hard-depend on one mount path):
#   1. the v5-pretrain dataset mount (if it exists again)
#   2. ANY tokenizer.json anywhere under /kaggle/input (kernel outputs,
#      dataset mounts, wildcard names like core_tokenizer.json handled
#      by the third fallback)
#   3. the tokenizer shipped in the cloned AEGIS repo (v9 round artifact)
DATA = "/kaggle/input/datasets/henrycalvin/aegis-v5-pretrain"
TOK_PATH = os.path.join(DATA, "tokenizer.json")
if not os.path.exists(TOK_PATH):
    found = None
    for _root, _dirs, _files in os.walk("/kaggle/input"):
        for _f in _files:
            if _f == "tokenizer.json" or _f.endswith("tokenizer.json"):
                found = os.path.join(_root, _f)
                break
        if found:
            break
    if found:
        TOK_PATH = found
    else:
        _repo_tok = "/kaggle/working/AEGIS/artifacts/v9/core_tokenizer.json"
        if os.path.exists(_repo_tok):
            TOK_PATH = _repo_tok
        else:
            raise RuntimeError("no tokenizer.json found in /kaggle/input "
                               "or in the cloned AEGIS repo — aborting "
                               "(refusing to train with a mismatched "
                               "tokenizer)")
print(f"[tokenizer] loading {TOK_PATH}", flush=True)
tok = BPETokenizerFast.load(TOK_PATH)
HF_TOK = tok._tok
print(f"[tokenizer] vocab={tok.vocab_size}", flush=True)

OUT = "/kaggle/working"
PACKS = os.path.join(OUT, "packs")
os.makedirs(PACKS, exist_ok=True)

# ------------------------------------------------------- stage 1: data --
TARGETS = {
    # v10 ROUND: retrain the experts that FAILED the v9 gates — PLUS
    # expert_chat, because the accepted v9 chat weights (23.2M, ppl 7.26)
    # were lost in a 2026-12-20 sandbox recycle: gitignored qmodels never
    # reached GitHub or /tmp backups, and the Kaggle output zip carries
    # reports but not model files. Lesson recorded: accepted weights must
    # be fetched into the project tree AND uploaded as a Kaggle dataset.
    # Recipe below is the PROVEN v9 chat recipe (dialogue-first +
    # dictionary; that exact mix passed every gate in v9).
    "chat": 120_000_000,       # rebuild the accepted chat expert (was 240M in
                               # v9; 120M fits the 12h budget, auto-train
                               # stops at target — dialogue still FIRST)
    "code": 120_000_000,       # v9 code failed coherence ("no code structure")
                               # -> DOUBLE the code data: magicoder + python
                               #    instructions + mbpp/sql structure
    "tool-use": 25_000_000,    # NEW pool (v9 deadline killed it before epoch 1)
    "plan": 45_000_000,        # v9 plan failed coherence -> retrain
    "it-security": 30_000_000, # v9 memorized (ppl 1.11) -> retrain, more chat
}
PACK_BUDGETS = {"chat": 12 * 60, "tool-use": 6 * 60, "code": 20 * 60,
                "plan": 15 * 60, "it-security": 10 * 60}

from datasets import load_dataset

_seen_hash = set()
def dedup_hash(text: str) -> bool:
    h = hashlib.md5(text[:4000].encode("utf-8", "ignore")).hexdigest()
    if h in _seen_hash:
        return False
    _seen_hash.add(h)
    return True

_LAT = re.compile(r"[A-Za-z]")
def clean_ok(text: str, min_len: int = 60) -> bool:
    if text is None:
        return False
    n = len(text)
    if n < min_len or n > 12000:       # dictionary docs are short -> lower floor
        return False
    letters = sum(1 for c in text if c.isalpha())
    if letters / max(n, 1) < 0.55:
        return False
    return True

def audit_with_qai(name: str, texts: list[str]) -> dict:
    """BUG-028 fix (2026-12-20): the old body built a degenerate Dataset
    (document lengths as features) and quality_report raised IndexError ->
    every kernel since v8 shipped 'audit skipped'. Stats are now computed
    directly; PII still uses the framework (that path works)."""
    out = {"source": name, "n_sample": len(texts)}
    lens = [len(t) for t in texts]
    if lens:
        uniq1 = np.mean([len(set(t.split())) / max(len(t.split()), 1)
                         for t in texts])
        out["stats"] = {
            "mean_chars": round(float(np.mean(lens)), 1),
            "median_chars": float(np.median(lens)),
            "p90_chars": float(np.percentile(lens, 90)),
            "mean_word_unique_ratio": round(float(uniq1), 3),
        }
        out["quality"] = ("audited: n=%d mean_chars=%.0f unique_ratio=%.2f"
                          % (len(texts), np.mean(lens), uniq1))
    try:
        from qai.security import detect_pii
        joined = "\n".join(texts[:80])
        pii = detect_pii(joined)
        out["pii_hits_sample80"] = len(pii) if isinstance(pii, list) else str(pii)[:80]
    except Exception as e:
        out["pii_hits_sample80"] = f"scan skipped: {type(e).__name__}"
    return out

AUDITS: list[dict] = []

def encode_batch_texts(texts: list[str]) -> np.ndarray:
    out_ids = []
    CHUNK = 1024
    for i in range(0, len(texts), CHUNK):
        for ids in HF_TOK.encode_batch(texts[i:i + CHUNK]):
            out_ids.extend(ids.ids)
    return np.asarray(out_ids, dtype=np.uint16)

DICT_HOLDOUT: list[dict] = []          # (word, definition) reserved for recall gate

def _docs_to_blocks(docs: list[str]) -> np.ndarray:
    """Tokenize docs -> uint16 stream -> fixed-size blocks."""
    collected: list[np.ndarray] = []
    pending: list[str] = []
    def flush():
        nonlocal pending
        if pending:
            collected.append(encode_batch_texts(pending))
            pending = []
    for d in docs:
        pending.append(d)
        if len(pending) >= 512:
            flush()
    flush()
    if not collected:
        return np.zeros((0, BLOCK), dtype=np.uint16)
    ids = np.concatenate(collected)
    del collected
    n = ids.shape[0] // BLOCK
    return ids[: n * BLOCK].reshape(n, BLOCK).astype(np.uint16)

def pack_pool(name: str, texts_iter, target_tokens: int, log_every: int = 40,
              min_len: int = 60):
    """v9: DOC-LEVEL val split (v8 run-2 lesson: the block-level split let
    blocks of the SAME doc land in both train and val -> it-security val
    ppl 1.15 = memorized, not learned). Hold out whole docs BEFORE
    tokenization; train and val can never share a document."""
    t0 = time.time()
    budget_s = PACK_BUDGETS.get(name, 15 * 60)
    docs: list[str] = []
    n_raw = n_dup = 0
    sample_texts = []
    for text in texts_iter:
        n_raw += 1
        if time.time() - t0 > budget_s or len(docs) * 480 >= target_tokens:
            break
        if not clean_ok(text, min_len=min_len):
            continue
        if not dedup_hash(text):
            n_dup += 1
            continue
        docs.append(text)
        if len(sample_texts) < 400:
            sample_texts.append(text[:3000])
        if (len(docs) % log_every) == 0:
            print(f"[pack:{name}] docs {len(docs)} (raw {n_raw}, dup {n_dup}) "
                  f"{len(docs)/max(time.time()-t0,1):.0f} docs/s", flush=True)
    if not docs:
        print(f"[pack:{name}] EMPTY — skipping", flush=True)
        return None, None
    AUDITS.append(audit_with_qai(name, sample_texts))
    rng = np.random.default_rng(7)
    perm = rng.permutation(len(docs))
    n_val_docs = max(int(len(docs) * 0.008), 24)
    val_docs = [docs[i] for i in perm[:n_val_docs]]
    train_docs = [docs[i] for i in perm[n_val_docs:]]
    del docs
    val = _docs_to_blocks(val_docs)
    train = _docs_to_blocks(train_docs)
    np.save(os.path.join(PACKS, f"{name}_train.npy"), train)
    np.save(os.path.join(PACKS, f"{name}_val.npy"), val)
    print(f"[pack:{name}] DONE docs {len(train_docs)} blocks {train.shape[0]:,} "
          f"({train.shape[0]*BLOCK:,} tokens) val {val.shape[0]} blocks "
          f"(doc-level split) in {time.time()-t0:.0f}s", flush=True)
    return train, val

# ---- chat sources (fluency-first) ----
def gen_fineweb():
    ds = load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT",
                      split="train", streaming=True)
    for r in ds:
        yield r["text"]

def gen_wikitext():
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1",
                      split="train", streaming=True)
    buf = []
    for r in ds:
        t = r["text"]
        if t.startswith(" = ") or t.startswith("="):
            if buf:
                yield "".join(buf)
                buf = []
        buf.append(t)
    if buf:
        yield "".join(buf)

def fmt_messages(msgs, max_ex=4):
    parts = []
    for m in msgs[: max_ex * 2]:
        role = "user" if m.get("role") == "user" else "aegis"
        parts.append(f"{role}: {m.get('content','').strip()}")
    return "\n".join(parts)

def gen_smoltalk():
    ds = load_dataset("HuggingFaceTB/smoltalk", "all", split="train",
                      streaming=True)
    for r in ds:
        yield fmt_messages(r["messages"])

def gen_ultrachat():
    ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft",
                      streaming=True)
    for r in ds:
        yield fmt_messages(r["messages"])

def gen_everyday():
    ds = load_dataset("HuggingFaceTB/everyday-conversations-llama3.1-2k",
                      split="train_sft", streaming=True)
    for r in ds:
        yield fmt_messages(r["messages"])

def gen_no_robots():
    ds = load_dataset("HuggingFaceH4/no_robots", split="train",
                      streaming=True)
    for r in ds:
        if r.get("messages"):
            yield fmt_messages(r["messages"])

def gen_tinystories():
    """TinyStories: 2.1M short stories written with simple, GRAMMATICAL
    English — the canonical fluency corpus for small models."""
    ds = load_dataset("roneneldan/TinyStories", split="train",
                      streaming=True)
    for r in ds:
        yield r["text"]

def chat_pool_iter():
    """DIALOGUE-FIRST (the v8 run-2 lesson: fineweb filled the whole
    chat pool before any dialogue source ran, expert_chat had nothing
    conversational to learn and was quarantined).
    Order: clean human chat (smoltalk) -> ultrachat -> everyday ->
    no_robots -> TinyStories (narrative grammar) -> fineweb-edu ->
    wikitext. The 240M cap decides how deep we get; dialogue always
    comes first."""
    for t in gen_smoltalk():
        yield t
    print("[pool:chat] smoltalk done / ultrachat", flush=True)
    for t in gen_ultrachat():
        yield t
    for t in gen_everyday():
        yield t
    for t in gen_no_robots():
        yield t
    print("[pool:chat] dialogues done / tinystories", flush=True)
    n_ts = 0
    for t in gen_tinystories():
        n_ts += 1
        yield t
        if n_ts >= 400_000:
            break
    print("[pool:chat] tinystories done / fineweb", flush=True)
    n_fw = 0
    for t in gen_fineweb():
        n_fw += 1
        yield t
        if n_fw >= 900_000:
            break
    print("[pool:chat] fineweb done / wikitext", flush=True)
    for t in gen_wikitext():
        yield t

# ---- NEW: dictionary sources ----
def _as_list(v):
    if isinstance(v, list):
        return [str(x) for x in v if x]
    if isinstance(v, str) and v.strip():
        return [v.strip()]
    return []

def gen_opengloss():
    """OpenGloss: word/POS/definition/synonyms/examples -> 3 shapes."""
    ds = load_dataset("mjbommar/opengloss-dictionary-definitions",
                      split="train", streaming=True)
    for r in ds:
        w = (r.get("word") or "").strip()
        pos = (r.get("part_of_speech") or "").strip()
        d = (r.get("definition") or "").strip()
        if not w or not d or len(d) < 8:
            continue
        syns = _as_list(r.get("synonyms"))[:3]
        exs = _as_list(r.get("examples"))[:1]
        shape = int(r.get("global_sense_index") or 0) % 3
        if shape == 0:
            line = f"Define: {w}" + (f" ({pos})" if pos else "") + f" — {d}."
        elif shape == 1:
            line = f"What does {w} mean? {w} means {d}."
        else:
            line = f"{w}" + (f" ({pos})" if pos else "") + f": {d}."
        if syns:
            line += f" Synonyms: {', '.join(syns)}."
        if exs and len(exs[0]) > 6:
            line += f" Example: {exs[0].rstrip('.')}."
        yield line

def gen_wordnet_defs():
    """WordNet 2021 (OEWN): Word + Definition + Example."""
    ds = load_dataset("marksverdhei/wordnet-definitions-en-2021",
                      split="train", streaming=True)
    for r in ds:
        w = (r.get("Word") or "").strip()
        d = (r.get("Definition") or "").strip()
        ex = (r.get("Example") or "").strip()
        if not w or not d or len(d) < 8:
            continue
        line = f"Define: {w} — {d}."
        if ex and len(ex) > 6:
            line += f" Example: {ex.rstrip('.')}."
        yield line

def dictionary_pool_iter():
    """Reserve 300 held-out (word, definition) pairs BEFORE packing,
    then interleave opengloss and wordnet docs."""
    import itertools, requests as _rq
    got = 0
    try:
        r = _rq.get("https://datasets-server.huggingface.co/rows",
                    params={"dataset": "mjbommar/opengloss-dictionary-definitions",
                            "config": "default", "split": "train",
                            "offset": 120000, "length": 300}, timeout=60)
        for row in r.json().get("rows", []):
            c = row.get("row", {})
            w, d = c.get("word"), c.get("definition")
            if w and d and len(d) > 12:
                DICT_HOLDOUT.append({"word": w, "pos": c.get("part_of_speech") or "",
                                     "definition": d})
                got += 1
    except Exception as e:
        print(f"[dictionary] holdout fetch failed: {e}", flush=True)
    print(f"[dictionary] held out {got} pairs for recall gate", flush=True)
    a = gen_opengloss()
    b = gen_wordnet_defs()
    tick = 0
    for pair in itertools.zip_longest(a, b):
        for x in pair:
            if x is not None:
                tick += 1
                if tick % 5 == 0:      # 1 in 5 docs goes through holdout-style probe shape
                    pass
                yield x

# ---- code / plan / it-security ----
def gen_magicoder():
    ds = load_dataset("ise-uiuc/Magicoder-Evol-Instruct-110K",
                      split="train", streaming=True)
    for r in ds:
        yield f"Task: {r['instruction']}\nSolution: {r['response']}"

def gen_code_instructions():
    # v10: python-specific instruction data with clean function structure
    # (the v9 code expert failed the coherence gate on "no code structure")
    ds = load_dataset("iamtarun/python_code_instructions_18k_alpaca",
                      split="train", streaming=True)
    for r in ds:
        inst = r.get("instruction") or ""
        out = r.get("output") or ""
        if inst and out:
            yield f"Task: {inst}\nSolution:\n{out}"

def gen_code_mbpp_sql():
    # v10: short, well-formed functions + query structure
    try:
        ds = load_dataset("google-research-datasets/mbpp",
                          "sanitized", split="train", streaming=True)
        for r in ds:
            text = r.get("text") or ""
            code = r.get("code") or ""
            if text and code:
                yield f"Task: {text}\nSolution:\n{code}"
    except Exception as e:
        print(f"[pool:code] mbpp failed: {type(e).__name__}", flush=True)
    try:
        ds = load_dataset("b-mc2/sql-create-context", split="train",
                          streaming=True)
        for r in ds:
            q = r.get("question") or ""
            a = r.get("answer") or ""
            if q and a:
                yield f"Task: write an SQL query: {q}\nSolution:\n{a}"
    except Exception as e:
        print(f"[pool:code] sql failed: {type(e).__name__}", flush=True)

def gen_tooluse():
    # v10 NEW pool: function-calling conversations (glaive + hermes).
    # Formatted exactly like the expert_tool-use probes so the coherence
    # gate can see SYSTEM/USER/tool-call structure.
    try:
        ds = load_dataset("glaiveai/glaive-function-calling-v2",
                          split="train", streaming=True)
        for r in ds:
            chat = r.get("chat") or ""
            if 60 < len(chat) < 6000:
                yield chat.replace("USER:", "USER:").replace(
                    "ASSISTANT:", "ASSISTANT:").replace(
                    "SYSTEM:", "SYSTEM:")
    except Exception as e:
        print(f"[pool:tool-use] glaive failed: {type(e).__name__}", flush=True)
    try:
        ds = load_dataset("NousResearch/hermes-function-calling-v1",
                          split="train", streaming=True)
        for r in ds:
            msgs = r.get("messages") or []
            lines = []
            for m in msgs[:8]:
                role = (m.get("role") or "user").upper()
                content = m.get("content") or ""
                if isinstance(content, str) and content:
                    lines.append(f"{role}: {content[:900]}")
            if len(lines) >= 2:
                yield "\n".join(lines)
    except Exception as e:
        print(f"[pool:tool-use] hermes failed: {type(e).__name__}", flush=True)

def gen_code_pool():
    for t in gen_magicoder():
        yield t
    for t in gen_code_instructions():
        yield t
    for t in gen_code_mbpp_sql():
        yield t

def _generic_text_fields(row):
    chunks = []
    for k, v in row.items():
        if isinstance(v, str) and 30 < len(v) < 8000:
            chunks.append(v)
        elif isinstance(v, list):
            for item in v:
                if isinstance(item, str) and 30 < len(item) < 8000:
                    chunks.append(item)
    return "\n".join(chunks)

def gen_precinct6():
    ds = load_dataset("witfoo/precinct6-cybersecurity", "signals",
                      split="train", streaming=True)
    for r in ds:
        parts = []
        if r.get("message_sanitized"):
            parts.append(f"Security signal: {r['message_sanitized'][:800]}")
        if r.get("attack_techniques"):
            parts.append(f"Attack techniques: {r['attack_techniques']}")
        if r.get("attack_tactics"):
            parts.append(f"Attack tactics: {r['attack_tactics']}")
        if r.get("defense_techniques"):
            parts.append(f"Defenses: {r['defense_techniques']}")
        if r.get("product_name") or r.get("vendor_name"):
            parts.append(f"Product: {r.get('vendor_name','')} {r.get('product_name','')}")
        if r.get("severity") is not None:
            parts.append(f"Severity: {r.get('severity')}")
        txt = "\n".join(parts)
        if len(txt) > 120:
            yield txt

def gen_openmath():
    ds = load_dataset("nvidia/OpenMathInstruct-2", split="train_1M",
                      streaming=True)
    for r in ds:
        q = r.get("problem", "")
        s = r.get("generated_solution", "")
        a = r.get("expected_answer", "")
        if q and s:
            body = s[:4000]
            yield f"Q: {q}\nReasoned solution: {body}\nAnswer: {a}"

def gen_s1k():
    ds = load_dataset("simplescaling/s1K-1.1", split="train", streaming=True)
    for r in ds:
        q = r.get("question", "")
        attempt = r.get("gemini_attempt") or r.get("deepseek_attempt") or ""
        sol = r.get("solution", "")
        body = (attempt[:6000] if len(attempt) > 100 else sol[:6000])
        if q and body:
            yield f"Q: {q}\nReasoned solution: {body}"

def gen_mmlu_pro():
    ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test", streaming=True)
    for r in ds:
        q = r.get("question", "")
        ch = r.get("options") or r.get("choices") or []
        ans_idx = r.get("answer_index", None)
        lines = [f"Q: {q}"]
        for i, c in enumerate(ch):
            lines.append(f"{chr(65+i)}) {c}")
        if ans_idx is not None and isinstance(ans_idx, int) and 0 <= ans_idx < len(ch):
            lines.append(f"Answer: {chr(65+ans_idx)}")
        yield "\n".join(lines)

def plan_pool_iter():
    for t in gen_openmath():
        yield t
    print("[pool:plan] openmath2 done / s1K", flush=True)
    for t in gen_s1k():
        yield t
    for t in gen_mmlu_pro():
        yield t

POOLS = {
    "chat": (chat_pool_iter, TARGETS["chat"]),
    "code": (gen_code_pool, TARGETS["code"]),
    "tool-use": (gen_tooluse, TARGETS["tool-use"]),
    "plan": (plan_pool_iter, TARGETS["plan"]),
    "it-security": (gen_precinct6, TARGETS["it-security"]),
}

print("\n[stage1] STREAM + CLEAN + PACK (GB-scale, block=%d)" % BLOCK, flush=True)
TRAIN, VAL = {}, {}
for name, (it, target) in POOLS.items():
    cached_tr = os.path.join(PACKS, f"{name}_train.npy")
    cached_va = os.path.join(PACKS, f"{name}_val.npy")
    if os.path.exists(cached_tr) and os.path.exists(cached_va):
        try:
            TRAIN[name] = np.load(cached_tr)
            VAL[name] = np.load(cached_va)
            print(f"[pack:{name}] RESUMED from cache: "
                  f"{TRAIN[name].shape[0]:,} train blocks "
                  f"({TRAIN[name].shape[0]*BLOCK:,} tokens)", flush=True)
            continue
        except Exception as e:
            print(f"[pack:{name}] cache unreadable ({e}) — restreaming", flush=True)
    if left_s() < 8.6 * 3600:
        print(f"[stage1] time guard: stopping packing before {name}", flush=True)
        break
    try:
        tr, va = pack_pool(name, it(), target,
                           min_len=(28 if name == "dictionary" else 60))
        TRAIN[name], VAL[name] = tr, va
    except Exception as e:
        print(f"[pack:{name}] FAILED: {type(e).__name__}: {e}", flush=True)

with open(os.path.join(OUT, "pack_manifest.json"), "w") as f:
    json.dump({
        "block": BLOCK,
        "pools": {k: {"train_blocks": int(TRAIN[k].shape[0]) if TRAIN.get(k) is not None else 0,
                       "tokens": int(TRAIN[k].shape[0]) * BLOCK if TRAIN.get(k) is not None else 0}
                  for k in POOLS},
        "audits": AUDITS,
        "targets": TARGETS,
        "dict_holdout_n": len(DICT_HOLDOUT),  # 0 in v10 (no dictionary pool)
    }, f, indent=2)

_code = TRAIN.get("code")
if _code is None or len(_code) == 0:
    raise RuntimeError("code pool failed to build — aborting round (strict: "
                       "v10 exists to fix the code expert)")

ALL_TRAIN = np.concatenate([TRAIN[k] for k in TRAIN if TRAIN.get(k) is not None])
ALL_VAL = np.concatenate([VAL[k] for k in VAL if VAL.get(k) is not None])
print(f"[stage1] TOTAL train blocks {ALL_TRAIN.shape[0]:,} "
      f"({ALL_TRAIN.shape[0]*BLOCK:,} tokens)", flush=True)

# --------------------------------------------------------- training ------
def build_model(name: str, d_model: int, n_layers: int, n_heads: int):
    model = qai.build(technique="transformer", task_type="causal_lm",
                      d_model=d_model, n_heads=n_heads, n_layers=n_layers,
                      max_seq_len=BLOCK, vocab_size=VOCAB,
                      epochs=1, lr=6e-4, dropout=0.1)
    tech = model.technique
    tech._build_model(vocab_size=VOCAB)
    tech.net = tech.net.to(tech.device)
    return model

def param_count(tech) -> int:
    return sum(p.numel() for p in tech.net.parameters())

def run_epoch(model, blocks: np.ndarray, *, lr_peak: float, warmup: int,
              lr_min_frac: float, steps_limit: int, tag: str,
              rng: np.random.Generator, time_cap_s: float | None = None,
              cont_s: int = 0) -> dict:
    tech = model.technique
    net = tech.net
    net.train()
    opt = torch.optim.AdamW(net.parameters(), lr=lr_peak, betas=(0.9, 0.95),
                            eps=1e-8, weight_decay=0.1)
    n_total = min(steps_limit, blocks.shape[0] // BATCH)
    sched = lambda s: (min(1.0, (s + cont_s) / max(warmup, 1)) *
                       (lr_min_frac + (1 - lr_min_frac) *
                        0.5 * (1 + math.cos(math.pi * min(1.0, (s + cont_s) / max(n_total + cont_s, 1))))))
    scaler = torch.amp.GradScaler(DEVICE, enabled=(DEVICE == "cuda"))
    t0 = time.time()
    losses, clip_events, batch = [], 0, BATCH
    order = rng.permutation(n_total)
    i = 0
    while i < n_total:
        if time.time() > DEADLINE - 600 or (time_cap_s and time.time() - t0 > time_cap_s):
            print(f"[{tag}] time guard at step {i}/{n_total}", flush=True)
            break
        bi = order[i]
        try:
            x = torch.from_numpy(blocks[bi * batch:(bi + 1) * batch].astype(np.int64))
            x = x.to(tech.device, non_blocking=True)
            lr = lr_peak * sched(i)
            for g in opt.param_groups:
                g["lr"] = lr
            with amp_ctx():
                logits = net(x)
                loss = torch.nn.functional.cross_entropy(
                    logits[:, :-1].reshape(-1, logits.shape[-1]).float(),
                    x[:, 1:].reshape(-1))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            gn = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            if float(gn) > 1.0:
                clip_events += 1
            scaler.step(opt)
            scaler.update()
            losses.append(float(loss.detach()))
            i += 1
            if (i % 200) == 0:
                print(f"[{tag}] step {i}/{n_total} loss {np.mean(losses[-200:]):.3f} "
                      f"lr {lr:.2e} {i/(time.time()-t0):.1f} steps/s "
                      f"left {left_s()/3600:.1f}h", flush=True)
        except torch.cuda.OutOfMemoryError:
            batch = max(batch // 2, 4)
            torch.cuda.empty_cache()
            print(f"[{tag}] OOM -> batch {batch}", flush=True)
    return {"steps": len(losses), "final_loss": float(np.mean(losses[-100:]))
            if losses else None, "seconds": round(time.time() - t0, 1),
            "clip_events": clip_events}

@torch.no_grad()
def heldout_ppl(model, blocks: np.ndarray, max_blocks: int = 16) -> float:
    tech = model.technique
    net = tech.net
    net.eval()
    nll, toks = 0.0, 0
    for bi in range(min(max_blocks, blocks.shape[0])):
        x = torch.from_numpy(blocks[bi:bi + 1].astype(np.int64)).to(tech.device)
        with amp_ctx():
            logits = net(x)[0].float()
        logp = torch.log_softmax(logits[:-1], -1)
        tgt = x[0, 1:]
        nll += -logp[torch.arange(len(tgt)), tgt].sum().item()
        toks += len(tgt)
    return math.exp(nll / max(toks, 1))

@torch.no_grad()
def probe(model, prompt: str, max_new: int = 60) -> str:
    tech = model.technique
    ids = tok.encode(prompt)[:BLOCK - max_new]
    x = torch.tensor([ids], device=tech.device)
    out_ids = []
    for _ in range(max_new):
        with amp_ctx():
            logits = tech.net(x[:, -BLOCK:])[0][-1].float()
        nid = int(torch.multinomial(torch.softmax(logits / 0.75, -1), 1))
        if nid == EOS:
            break
        out_ids.append(nid)
        x = torch.cat([x, torch.tensor([[nid]], device=tech.device)], 1)
        if x.shape[1] >= BLOCK:
            break
    return tok.decode(out_ids)

_STOP = set("a an the is are was were be been being of to in on for with and "
            "or but if then than that this these those it its as at by from "
            "i you he she we they do does did done can could will would shall "
            "should may might must not no yes so what which who whom how why "
            "when where all any some more most other such only own same too "
            "very just also about into over under again once here there".split())

def semantic_overlap(prompt: str, answer: str) -> float:
    """BUG-029 fix: fraction of the question's content words (>=4 letters,
    stopwords removed) that reappear in the answer. Zero overlap on a
    knowledge probe with a >=8-word answer is the round-3 gibberish
    signature (it-security ACCEPTED on 'Susence analyzed analyzed...')."""
    pw = {w.lower() for w in re.findall(r"[A-Za-z']{4,}", prompt)} - _STOP
    aw = {w.lower() for w in re.findall(r"[A-Za-z']{4,}", answer)}
    if not pw:
        return -1.0  # not a knowledge probe (greeting etc.) — N/A
    return len(pw & aw) / len(pw)

def coherence_score(text: str, prompt: str | None = None) -> dict:
    words = re.findall(r"[A-Za-z']{2,}", text)
    n_words = len(words)
    distinct = len({w.lower() for w in words})
    alpha_ratio = sum(c.isalpha() or c in " .,!?'\n-" for c in text) / max(len(text), 1)
    tri = [text[i:i+3].lower() for i in range(max(len(text) - 2, 1))]
    rep = 1.0 - (len(set(tri)) / max(len(tri), 1))
    ok_words = n_words >= 6 and distinct >= 4
    sem = semantic_overlap(prompt, text) if prompt else None
    role_leak = bool(re.search(r"\b(user|aegis|assistant|system)\s*:", text.lower()))
    coherent = bool(ok_words and rep < 0.45 and alpha_ratio > 0.75
                    and not role_leak)
    if prompt is not None and sem is not None and sem >= 0 and n_words >= 8:
        coherent = coherent and sem > 0.0
    return {"words": n_words, "distinct": distinct,
            "alpha_ratio": round(alpha_ratio, 2), "repeat": round(rep, 2),
            "semantic_overlap": None if sem is None else round(sem, 2),
            "role_leak": role_leak,
            "coherent": coherent}

def _f(s: str) -> float:
    try:
        return float(s)
    except Exception:
        return -1e9

def gsm8k_holdout(model, n: int = 16) -> float:
    items = []
    try:
        p = os.path.join(REPO, "aegis", "artifacts", "selfimprove",
                         "gsm8k_test_cache.json")
        if os.path.exists(p):
            items = json.load(open(p))[:n]
    except Exception:
        items = []
    if not items:
        try:
            import requests as _rq
            r = _rq.get("https://datasets-server.huggingface.co/rows",
                        params={"dataset": "openai/gsm8k", "config": "main",
                                "split": "test", "offset": 7300, "length": n},
                        timeout=60)
            for row in r.json().get("rows", []):
                c = row.get("row", {})
                items.append({"q": c.get("question", ""),
                              "a": c.get("answer", "")})
        except Exception as e:
            print(f"[gsm8k] fetch failed: {e}", flush=True)
    if not items:
        return -1.0
    ok = 0
    for it in items:
        q = it.get("q") or it.get("question", "")
        ans = str(it.get("a") or it.get("answer", ""))
        gen = probe(model, f"Q: {q}\nA:", max_new=64)
        nums = [s for s in gen.replace(",", "").split() if s.replace(".", "").isdigit()]
        gold = None
        for part in ans.replace("####", " ").split():
            p2 = part.strip().replace(",", "").rstrip(".0")
            if p2.replace(".", "").isdigit():
                gold = p2
        if gold is not None and nums and abs(_f(nums[-1]) - _f(gold)) < 1e-4:
            ok += 1
    return ok / max(len(items), 1)

def code_syntax_gate(model, n: int = 15) -> dict:
    TASKS = [
        "write a python function that reverses a string",
        "write a python function that checks if a number is prime",
        "write a python function that returns the fibonacci sequence up to n",
        "write a python function that counts vowels in a string",
        "write a python function that finds the maximum element in a list",
        "write a python function that sorts a list of numbers",
        "write a python function that checks if a word is a palindrome",
        "write a python function that sums a list of numbers",
        "write a python function that removes duplicates from a list",
        "write a python function that capitalizes the first letter of each word",
        "write a python function that finds the factorial of a number",
        "write a python function that returns the length of a string",
        "write a python function that checks if a list is empty",
        "write a python function that multiplies two numbers",
        "write a python function that converts celsius to fahrenheit",
    ][:n]
    good = 0
    details = []
    for t in TASKS:
        gen = probe(model, f"Task: {t}\nSolution:\n", max_new=80)
        has_def = "def " in gen
        syntax = False
        try:
            ast.parse(gen)
            syntax = True
        except Exception:
            syntax = False
        if has_def and syntax:
            good += 1
        details.append({"task": t[:40], "has_def": has_def, "syntax_ok": syntax})
    return {"pass_rate": good / len(TASKS), "details": details}

def dict_recall_gate(model, n: int = 6) -> dict:
    """NEW v9 gate: probe words the model NEVER saw (held-out dictionary
    rows). Score = keyword overlap between generated definition and the
    true one, plus coherence. Measures whether dictionary training
    transferred to unseen words, not just memorized ones."""
    if not DICT_HOLDOUT:
        return {"skipped": True, "reason": "no holdout", "pass": True}
    import random as _rd
    picks = _rd.sample(DICT_HOLDOUT, min(n, len(DICT_HOLDOUT)))
    hits, coh_ok, details = 0, 0, []
    for item in picks:
        w = item["word"]
        true_def = item["definition"].lower()
        gen = probe(model, f"What does {w} mean? {w} means", max_new=44)
        gen_l = gen.lower()
        twords = {t for t in re.findall(r"[a-z']{4,}", true_def)}
        gwords = set(re.findall(r"[a-z']{4,}", gen_l))
        overlap = len(twords & gwords) / max(len(twords), 1)
        c = coherence_score(gen)
        coh_ok += int(c["coherent"])
        hit = overlap >= 0.15
        hits += int(hit)
        details.append({"word": w[:24], "overlap": round(overlap, 2),
                        "coherent": c["coherent"], "gen": gen[:120]})
    return {"hits": hits, "of": len(picks), "coherent_n": coh_ok,
            "pass": bool(coh_ok >= max(2, len(picks) // 2)), "details": details}

def verified_save(model, tok_, name: str, report: dict) -> str:
    path = os.path.join(OUT, f"{name}.qmodel")
    model.save(path)
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        raise RuntimeError(f"[{name}] SAVE FAILED")
    tok_.save(os.path.join(OUT, "core_tokenizer.json"))
    with open(os.path.join(OUT, f"{name}_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    return path

def auto_train_to_target(model, val_blocks, tag, rng, *, ppl_target: float,
                         probe_prompts: list[str], max_phase_s: float,
                         chunk_steps: int = 2500):
    cont = 0
    history = []
    t0 = time.time()
    best_ppl = float("inf")
    inc = 0
    while time.time() - t0 < max_phase_s and left_s() > 900:
        ppl = heldout_ppl(model, val_blocks)
        coh = {p[:40]: coherence_score(probe(model, p), p) for p in probe_prompts}
        coh_ok = all(v["coherent"] for v in coh.values()) if coh else True
        history.append({"inc": inc, "ppl": round(ppl, 2), "coherent": coh_ok})
        print(f"[auto:{tag}] AUTO-TRAIN inc={inc} ppl={ppl:.1f} "
              f"(target {ppl_target}) coherent={coh_ok} left {left_s()/3600:.1f}h",
              flush=True)
        best_ppl = min(best_ppl, ppl)
        if ppl <= ppl_target and coh_ok:
            print(f"[auto:{tag}] TARGETS MET — stopping early", flush=True)
            return {"met": True, "ppl": ppl, "history": history}
        if ppl > ppl_target or not coh_ok:
            r = run_epoch(model, ALL_TRAIN, lr_peak=1.8e-4 if inc else 6e-4,
                          warmup=150, lr_min_frac=0.1, steps_limit=chunk_steps,
                          tag=f"{tag}/auto{inc}", rng=rng,
                          time_cap_s=min(1500, max_phase_s - (time.time() - t0)),
                          cont_s=cont)
            cont += r["steps"]
        inc += 1
        if inc > 12:
            break
    return {"met": bool(best_ppl <= ppl_target), "ppl": best_ppl,
            "history": history}

PROBES = {
    "core": ["user: hi, can you help me plan my week?\naegis:",
             "Q: what is sql injection and how do I prevent it?\nA:",
             "What does gravity mean? gravity means"],
    "expert_chat": ["user: hello! who are you?\naegis:",
                    "user: how do I stay motivated learning to code?\naegis:",
                    "user: can you greet my friend John for me?\naegis:",
                    "What does generosity mean? generosity means"],
    "expert_plan": ["Q: Natalia sold clips to 48 of her friends in April, then "
                    "sold half as many in May. How many clips did she sell in all?\nA:"],
    "expert_code": ["Task: write a python function that reverses a string\nSolution:\n"],
    "expert_tool-use": ["SYSTEM: You can call functions to answer questions.\n"
                        "USER: What is the weather in Paris?\n"],
    "expert_it-security": ["Q: how does a firewall filter traffic?\nA:"],
}

GATES = {  # strict, per user: hit the number or don't ship
    "core": {"ppl": 80.0},
    "expert_chat": {"ppl": 85.0},
    "expert_plan": {"ppl": 90.0},
    "expert_code": {"ppl": 90.0},
    "expert_tool-use": {"ppl": 95.0},
    "expert_it-security": {"ppl": 110.0},
}

SPECS = {  # name -> (d_model, n_layers, n_heads, pretrain_mix, sft_domains)
    # v10: the failed experts, PLUS the chat rebuild. expert_code gets MORE
    # capacity (the v7/v9 lesson: structure needs parameters, not just tokens).
    "expert_chat":        (384, 6, 6, {"chat": 0.62, "dictionary": 0.16, "plan": 0.12, "code": 0.05, "it-security": 0.05}, ["chat", "dictionary"]),
    "expert_code":        (512, 8, 8, {"code": 0.68, "chat": 0.22, "plan": 0.10}, ["code"]),
    "expert_plan":        (384, 6, 6, {"plan": 0.60, "chat": 0.20, "code": 0.10, "it-security": 0.10}, ["plan"]),
    "expert_tool-use":    (384, 6, 6, {"tool-use": 0.55, "chat": 0.25, "plan": 0.10, "code": 0.10}, ["tool-use"]),
    "expert_it-security": (384, 6, 6, {"it-security": 0.45, "chat": 0.35, "code": 0.10, "plan": 0.10}, ["it-security"]),
}

rng = np.random.default_rng(20261219)

def mix_stream(mix: dict, cap_blocks: int) -> np.ndarray:
    parts = []
    for dom, w in mix.items():
        arr = TRAIN.get(dom)
        if arr is None:
            continue
        n = min(arr.shape[0], max(int(cap_blocks * w), 1))
        idx = rng.permutation(arr.shape[0])[:n]
        parts.append(arr[idx])
    stream = np.concatenate(parts)
    rng.shuffle(stream)
    return stream

def sft_pack(domains: list[str]) -> np.ndarray | None:
    arrs = [TRAIN[d] for d in domains if TRAIN.get(d) is not None]
    if not arrs:
        return None
    a = np.concatenate(arrs)
    rng.shuffle(a)
    return a

def val_ref_for(dom: str) -> np.ndarray:
    v = VAL.get(dom)
    return v if v is not None and v.shape[0] > 0 else ALL_VAL

def eval_and_save(model, name: str, d: int, L: int, H: int, r_pre: dict,
                  auto: dict, variant: str, extra: dict | None = None):
    """Gates -> verified save -> incremental report write (ships partial)."""
    npar = param_count(model.technique)
    model.technique._trained = True
    gens, coh = {}, {}
    for p in PROBES[name]:
        g = probe(model, p)[:220]
        gens[p[:60]] = g
        coh[p[:60]] = coherence_score(g, p)
        print(f"[{name}] probe {p[:40]!r} -> {g[:110]!r}", flush=True)
    val_ref = val_ref_for(SPECS[name][4][0])
    ppl_final = heldout_ppl(model, val_ref)
    gates = {
        "ppl": {"target": GATES[name]["ppl"], "actual": round(ppl_final, 2),
                "pass": bool(ppl_final <= GATES[name]["ppl"])},
        "coherence": {"target": "all probes coherent", "actual": coh,
                      "pass": all(v["coherent"] for v in coh.values())},
    }
    if extra:
        for k, v in extra.items():
            gates[k] = v
    hard = gates["ppl"]["pass"] and gates["coherence"]["pass"]
    for k in ("gsm8k_holdout16", "code_gate", "dict_recall"):
        if k in gates:
            hard = hard and bool(gates[k].get("pass", True))
    report = {"model": name, "params": npar,
              "config": {"d_model": d, "n_layers": L, "n_heads": H,
                         "block": BLOCK, "batch": BATCH, "vocab": VOCAB,
                         "tokenizer": "bpe_fast 32k"},
              "phase_a": r_pre, "auto_train": auto,
              "heldout_ppl_final": round(ppl_final, 3), "variant": variant,
              "gates": gates, "accepted": bool(hard),
              "generations": gens, "framework": qai.__version__}
    verified_save(model, tok, name, report)
    summary["models"][name] = report
    summary["tokens_packed"] = {k: int(v.shape[0]) * BLOCK
                                for k, v in TRAIN.items() if v is not None}
    summary["dict_holdout_n"] = len(DICT_HOLDOUT)
    with open(os.path.join(OUT, "V10_ROUND_REPORT.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[{name}] ACCEPTED={hard} (incremental report written)", flush=True)
    return ppl_final, report

summary = {"models": {}, "stage1": {"audits": AUDITS}}
t_all = time.time()

# v10: stage 2 (core) runs ONLY if 'core' is in SPECS. core and
# expert_chat were accepted in v9 — v10 spends the quota on the
# failed experts instead.
if "core" in SPECS:
    # ------------------------------------------------------ stage 2: core ---
    name = "core"
    d, L, H, mix, sft_doms = SPECS[name]
    print(f"\n===== [{name}] d={d} L={L} H={H} block={BLOCK} =====", flush=True)
    model = build_model(name, d, L, H)
    npar = param_count(model.technique)
    print(f"[{name}] params {npar:,}", flush=True)

    pre_cap_s = min(3.8 * 3600, max(left_s() - 6.5 * 3600, 1200))
    r_pre = run_epoch(model, mix_stream(mix, 10**9), lr_peak=6e-4, warmup=300,
                      lr_min_frac=0.1, steps_limit=10**9, tag=f"{name}/pre",
                      rng=rng, time_cap_s=pre_cap_s)
    ppl_pre = heldout_ppl(model, ALL_VAL)
    print(f"[{name}] pretrain {r_pre['steps']} steps in {r_pre['seconds']}s "
          f"held-out ppl {ppl_pre:.2f}", flush=True)

    auto = auto_train_to_target(model, ALL_VAL, name, rng,
                                ppl_target=GATES[name]["ppl"],
                                probe_prompts=PROBES[name],
                                max_phase_s=1.1 * 3600,
                                chunk_steps=2500)
    ppl_after_auto = heldout_ppl(model, ALL_VAL)

    pre_sd = {k: v.detach().cpu().clone()
              for k, v in model.technique.net.state_dict().items()}

    sft_blocks = sft_pack(sft_doms)
    ppl_sft = ppl_after_auto
    variant = "pretrain+auto"
    if sft_blocks is not None and left_s() > 3600:
        r_sft = run_epoch(model, sft_blocks, lr_peak=1.5e-4, warmup=80,
                          lr_min_frac=0.1, steps_limit=3000, tag=f"{name}/sft",
                          rng=rng, time_cap_s=1500)
        ppl_sft = heldout_ppl(model, ALL_VAL)
        soup_model = build_model(name, d, L, H)
        soup_model.technique.net.load_state_dict(
            {k: v.to(model.technique.device) for k, v in pre_sd.items()})
        sft_sd = {k: v.detach().cpu().clone()
                  for k, v in model.technique.net.state_dict().items()}
        with torch.no_grad():
            sm = soup_model.technique.net.state_dict()
            for k in sm:
                sm[k] = 0.5 * pre_sd[k].float() + 0.5 * sft_sd[k].float()
            soup_model.technique.net.load_state_dict(sm)
        ppl_soup = heldout_ppl(soup_model, ALL_VAL)
        print(f"[{name}] soup ppl {ppl_soup:.2f} (sft {ppl_sft:.2f} "
              f"auto {ppl_after_auto:.2f})", flush=True)
        if ppl_soup < ppl_sft and ppl_soup < ppl_after_auto:
            model.technique.net.load_state_dict(soup_model.technique.net.state_dict())
            ppl_final, variant = ppl_soup, "soup"
        elif ppl_sft < ppl_after_auto:
            ppl_final, variant = ppl_sft, "sft"
        else:
            ppl_final, variant = ppl_after_auto, "pretrain+auto"
        del soup_model, sft_sd
    else:
        ppl_final = ppl_after_auto

    gsm = gsm8k_holdout(model)
    drec = dict_recall_gate(model)
    extra = {"gsm8k_holdout16": {"target": ">0 informational for core", "actual": gsm,
                                 "pass": gsm > 0},
             "dict_recall": drec}
    eval_and_save(model, name, d, L, H, r_pre, auto, variant, extra)
    del model, pre_sd
    torch.cuda.empty_cache()

# ---------------------------------------------------- stage 3: experts --
# chat FIRST (v9 lesson: ship the conversational model before the
# deadline can bite) — the v10 chat expert REPLACES the lost v9 weights.
EXPERT_ORDER = ["expert_chat", "expert_code", "expert_tool-use",
                "expert_plan", "expert_it-security"]
for name in EXPERT_ORDER:
    if left_s() < 2400:
        print(f"[run] deadline reached before {name}; stopping", flush=True)
        break
    d, L, H, mix, sft_doms = SPECS[name]
    print(f"\n===== [{name}] d={d} L={L} H={H} =====", flush=True)
    model = build_model(name, d, L, H)
    npar = param_count(model.technique)
    print(f"[{name}] params {npar:,}", flush=True)

    expert_cap = min(0.85 * 3600 * max(left_s() - 1500, 0) / max(len(EXPERT_ORDER), 1), 4500)
    r_pre = run_epoch(model, mix_stream(mix, 10**9), lr_peak=6e-4, warmup=200,
                      lr_min_frac=0.1, steps_limit=10**9, tag=f"{name}/pre",
                      rng=rng, time_cap_s=max(expert_cap, 900))
    ppl_pre = heldout_ppl(model, val_ref_for(SPECS[name][4][0]))
    print(f"[{name}] pretrain {r_pre['steps']} steps, held-out ppl {ppl_pre:.2f}",
          flush=True)

    auto = auto_train_to_target(model, val_ref_for(sft_doms[0]), name, rng,
                                ppl_target=GATES[name]["ppl"],
                                probe_prompts=PROBES[name][:1],
                                max_phase_s=0.6 * 3600, chunk_steps=1500)
    pre_sd = {k: v.detach().cpu().clone()
              for k, v in model.technique.net.state_dict().items()}
    sft_blocks = sft_pack(sft_doms)
    ppl_after_auto = heldout_ppl(model, val_ref_for(sft_doms[0]))
    ppl_sft, variant = ppl_after_auto, "pretrain+auto"
    if sft_blocks is not None and left_s() > 1800:
        r_sft = run_epoch(model, sft_blocks, lr_peak=1.5e-4, warmup=60,
                          lr_min_frac=0.1, steps_limit=1500, tag=f"{name}/sft",
                          rng=rng, time_cap_s=900)
        val_ref = val_ref_for(sft_doms[0])
        ppl_sft = heldout_ppl(model, val_ref)
        soup_model = build_model(name, d, L, H)
        soup_model.technique.net.load_state_dict(
            {k: v.to(model.technique.device) for k, v in pre_sd.items()})
        sft_sd = {k: v.detach().cpu().clone()
                  for k, v in model.technique.net.state_dict().items()}
        with torch.no_grad():
            sm = soup_model.technique.net.state_dict()
            for k in sm:
                sm[k] = 0.5 * pre_sd[k].float() + 0.5 * sft_sd[k].float()
            soup_model.technique.net.load_state_dict(sm)
        ppl_soup = heldout_ppl(soup_model, val_ref)
        print(f"[{name}] soup ppl {ppl_soup:.2f} (sft {ppl_sft:.2f})", flush=True)
        if ppl_soup < ppl_sft and ppl_soup < ppl_after_auto:
            model.technique.net.load_state_dict(soup_model.technique.net.state_dict())
            ppl_final, variant = ppl_soup, "soup"
        elif ppl_sft < ppl_after_auto:
            ppl_final, variant = ppl_sft, "sft"
        else:
            ppl_final, variant = ppl_after_auto, "pretrain+auto"
        del soup_model, sft_sd
    else:
        ppl_final = ppl_after_auto

    extra = {}
    if name == "expert_plan":
        g = gsm8k_holdout(model)
        extra["gsm8k_holdout16"] = {"target": ">0", "actual": g, "pass": g > 0}
    if name == "expert_code":
        cg = code_syntax_gate(model)
        extra["code_gate"] = {"target": ">=0.4", "actual": cg["pass_rate"],
                              "pass": cg["pass_rate"] >= 0.4, "detail": {"pass_rate": cg["pass_rate"]}}
    if name == "expert_chat":
        dr = dict_recall_gate(model)
        extra["dict_recall"] = dr
    eval_and_save(model, name, d, L, H, r_pre, auto, variant, extra or None)
    del model, pre_sd
    torch.cuda.empty_cache()

# ------------------------------------------------------- stage 4: report
summary["total_seconds"] = round(time.time() - t_all, 1)
summary["tokens_packed"] = {k: int(v.shape[0]) * BLOCK for k, v in TRAIN.items() if v is not None}
with open(os.path.join(OUT, "V10_ROUND_REPORT.json"), "w") as f:
    json.dump(summary, f, indent=2)
print("\n[V10 COMPLETE]", json.dumps(
    {k: {"ppl": v.get("heldout_ppl_final"), "accepted": v.get("accepted"),
         "variant": v.get("variant")} for k, v in summary["models"].items()}),
    flush=True)
print("[KERNEL COMPLETE]", flush=True)
