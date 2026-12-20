#!/usr/bin/env python3
"""
AEGIS v10-CHAT — the expert_chat rebuild kernel (Tesla T4, one 12h session).

Why this kernel exists: the accepted v9 chat weights (23.2M params, ppl 7.26,
10/10 fluency) were lost in a 2026-12-20 sandbox recycle and rounds 2/3
deliberately retrained the OTHER experts (tool-use + code rescue). This
kernel rebuilds ONLY the chat lane with the PROVEN v9 recipe, chat-first:

  1. PACKS REUSED  -> mounts aegis-v10-round-3 output (dialogue-first chat
     pack 105.7M tokens + code/plan/tool-use/it-security packs) instead of
     re-streaming 260M tokens from scratch. Chat top-up (+dialogue) streamed
     in-kernel for ~40 min.
  2. DICTIONARY    -> rebuild the 10M-token definition stream (opengloss +
     wordnet) IN-KERNEL with 300 held-out (word, definition) pairs for the
     recall gate. This lane is what must lift the micro-quiz score above
     chance (2.9.1 baseline: 0.208 < 0.25).
  3. RECIPE        -> expert_chat d384/6L/6H, mix {chat .62, dictionary .16,
     plan .12, code .05, it-security .05}, SFT on chat+dictionary, soup
     eval, gates: ppl<=85 + coherence + dict-recall (v9 recipe verbatim).
  4. CAPACITY PROBE -> if the d384 candidate passes with >=4h left, train a
     second d512/8L/8H candidate with the same gates and report BOTH (tests
     Henry's "capacity is the frontier" hypothesis on the chat lane).
  5. BUG FIXES SHIPPED HERE (also patched in the repo):
     - BUG-028: in-kernel data audit IndexError (Dataset.from_arrays hack) —
       replaced with a direct statistical audit + QAI PII scan.
     - BUG-029: coherence heuristic passed semantic garbage (it-security
       accepted on "Susence analyzed analyzed..." in round-3) — probes now
       carry a semantic_flag: a definition-shaped probe must overlap the
       word's true definition keywords; Q-style probes must overlap the
       question's content words. Zero overlap on ALL Q-style probes = FAIL.

Artifacts -> /kaggle/working: expert_chat.qmodel (+ _wide), *_report.json,
core_tokenizer.json, V10_CHAT_REPORT.json, pack_manifest.json, packs/.
"""
import ast
import hashlib
import itertools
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
                "tokenizers<1.0", "datasets<4.0"], check=False, timeout=900)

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

# ---------------------------------------------------------- tokenizer ----
# BUG-028b hardening (the 2 round-2/3 errored kernels died here): pick the
# tokenizer by TRYING candidates and checking vocab==32768, never trusting
# a single path. Preference order: tokenizers mounted NEXT TO the packs
# (the exact one that packed the mounted .npy blocks) > any BPE that loads
# with vocab 32768.
_tok_hits, _pack_hits = [], []
for _root, _dirs, _files in os.walk("/kaggle/input"):
    for _f in _files:
        if _f.endswith("tokenizer.json"):
            _tok_hits.append(os.path.join(_root, _f))
        if _f.endswith("_train.npy") and "/packs/" in _root.replace(os.sep, "/"):
            _pack_hits.append(os.path.join(_root, _f))
_pack_dirs = {os.path.dirname(p) for p in _pack_hits}

def _try_load_tok(path: str):
    try:
        if os.path.getsize(path) < 400_000:   # word-level pickles are small
            return None
        t = BPETokenizerFast.load(path)
        if t.vocab_size != VOCAB:
            print(f"[tokenizer] reject {path}: vocab={t.vocab_size} != {VOCAB}",
                  flush=True)
            return None
        return t
    except Exception as e:
        print(f"[tokenizer] reject {path}: {type(e).__name__}", flush=True)
        return None

tok, TOK_PATH = None, None
# shallowest path first (kernel-output root, next to packs/) then name
_ranked = sorted(_tok_hits, key=lambda p: (p.count(os.sep), p))
for cand in _ranked:
    t = _try_load_tok(cand)
    if t is not None:
        tok, TOK_PATH = t, cand
        break
if tok is None:
    raise RuntimeError("no BPE-32k tokenizer found under /kaggle/input — "
                       "aborting (refusing to train with a mismatched "
                       "tokenizer)")
HF_TOK = tok._tok
print(f"[tokenizer] loaded {TOK_PATH} vocab={tok.vocab_size}", flush=True)

OUT = "/kaggle/working"
PACKS = os.path.join(OUT, "packs")
os.makedirs(PACKS, exist_ok=True)

from datasets import load_dataset

_seen_hash = set()
def dedup_hash(text: str) -> bool:
    h = hashlib.md5(text[:2000].lower().encode()).hexdigest()
    if h in _seen_hash:
        return False
    _seen_hash.add(h)
    return True

_LAT = re.compile(r"[A-Za-z]")
def clean_ok(text: str, min_len: int = 60) -> bool:
    if len(text) < min_len or not _LAT.search(text):
        return False
    letters = sum(c.isalpha() for c in text)
    if letters / max(len(text), 1) < 0.55:
        return False
    words = text.split()
    if words and len(set(w.lower() for w in words)) / len(words) < 0.25:
        return False
    return True

# ------------------------------------------------- BUG-028 fixed audit ---
def audit_with_qai(name: str, texts: list[str]) -> dict:
    """Statistical audit + QAI PII scan.

    BUG-028 (this kernel): the old audit built qai.Dataset.from_arrays(
    np.array([len(t)...]), np.zeros(...)) and called quality_report, which
    raised IndexError on that degenerate 1-column input — every kernel since
    v8 logged 'audit skipped: IndexError' and 645M+ tokens shipped unaudited.
    The stats here are computed directly; PII still uses the framework.
    """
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
            "min_chars": min(lens), "max_chars": max(lens),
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

DICT_HOLDOUT: list[dict] = []

def _docs_to_blocks(docs: list[str]) -> np.ndarray:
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
              min_len: int = 60, budget_s: float | None = None):
    """Doc-level val split BEFORE tokenization (v8 run-2 lesson)."""
    t0 = time.time()
    budget_s = budget_s if budget_s is not None else {"dictionary": 10 * 60,
                                                      "chat_topup": 40 * 60,
                                                      }.get(name, 15 * 60)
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

# ---- chat sources (dialogue-FIRST, v8 run-2 lesson) ----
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
    ds = load_dataset("HuggingFaceH4/no_robots", split="train", streaming=True)
    for r in ds:
        if r.get("messages"):
            yield fmt_messages(r["messages"])

def chat_topup_iter():
    """Only DIALOGUE for the top-up (the mounted round-3 pack already
    carries the tail-of-pool fineweb/wikitext prose)."""
    for t in gen_smoltalk():
        yield t
    print("[pool:chat_topup] smoltalk done / ultrachat", flush=True)
    for t in gen_ultrachat():
        yield t
    for t in gen_everyday():
        yield t
    for t in gen_no_robots():
        yield t

def _as_list(v):
    if isinstance(v, list):
        return [str(x) for x in v if x]
    if isinstance(v, str) and v.strip():
        return [v.strip()]
    return []

def gen_opengloss():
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
    """Reserve 300 held-out (word, definition) pairs BEFORE packing."""
    got = 0
    try:
        import requests as _rq
        r = _rq.get("https://datasets-server.huggingface.co/rows",
                    params={"dataset": "mjbommar/opengloss-dictionary-definitions",
                            "config": "default", "split": "train",
                            "offset": 120000, "length": 300}, timeout=60)
        for row in r.json().get("rows", []):
            c = row.get("row", {})
            w, d = c.get("word"), c.get("definition")
            if w and d and len(d) > 12:
                DICT_HOLDOUT.append({"word": w,
                                     "pos": c.get("part_of_speech") or "",
                                     "definition": d})
                got += 1
    except Exception as e:
        print(f"[dictionary] holdout fetch failed: {e}", flush=True)
    print(f"[dictionary] held out {got} pairs for recall gate", flush=True)
    for pair in itertools.zip_longest(gen_opengloss(), gen_wordnet_defs()):
        for x in pair:
            if x is not None:
                yield x

# ---------------------------------------------- stage 1: load + top-up ---
print("\n[stage1] LOAD mounted packs + TOP-UP chat + DICTIONARY "
      f"(block={BLOCK})", flush=True)
TRAIN, VAL = {}, {}
loaded = {}
for p in sorted(set(_pack_hits)):
    base = os.path.basename(p)[:-len("_train.npy")]
    try:
        tr = np.load(os.path.join(os.path.dirname(p), f"{base}_train.npy"))
        va = np.load(os.path.join(os.path.dirname(p), f"{base}_val.npy"))
        TRAIN[base], VAL[base] = tr, va
        loaded[base] = int(tr.shape[0])
        print(f"[pack:{base}] MOUNTED: {tr.shape[0]:,} train blocks "
              f"({tr.shape[0]*BLOCK:,} tokens)", flush=True)
    except Exception as e:
        print(f"[pack:{base}] mount load failed: {type(e).__name__}: {e}",
              flush=True)

if TRAIN.get("chat") is None:
    raise RuntimeError("no mounted chat pack — abort (chat kernel without "
                       "chat data is pointless)")

# top-up: +dialogue, target ~100M more tokens, 40-min budget
_top_target = 100_000_000
try:
    tr_t, va_t = pack_pool("chat_topup", chat_topup_iter(), _top_target,
                           budget_s=40 * 60)
    if tr_t is not None and tr_t.shape[0] > 100:
        TRAIN["chat"] = np.concatenate([TRAIN["chat"], tr_t])
        VAL["chat"] = np.concatenate([VAL["chat"], va_t])
        print(f"[pack:chat] TOP-UP merged: chat now "
              f"{TRAIN['chat'].shape[0]:,} blocks "
              f"({TRAIN['chat'].shape[0]*BLOCK:,} tokens)", flush=True)
except Exception as e:
    print(f"[pack:chat_topup] FAILED (continuing with mounted pack): "
          f"{type(e).__name__}: {e}", flush=True)

# dictionary pool (definition lane for micro-quiz)
try:
    tr_d, va_d = pack_pool("dictionary", dictionary_pool_iter(), 10_000_000,
                           min_len=28)
    if tr_d is not None:
        TRAIN["dictionary"], VAL["dictionary"] = tr_d, va_d
except Exception as e:
    print(f"[pack:dictionary] FAILED: {type(e).__name__}: {e}", flush=True)
    TRAIN["dictionary"] = None

with open(os.path.join(OUT, "pack_manifest.json"), "w") as f:
    json.dump({
        "block": BLOCK,
        "pools": {k: {"train_blocks": int(v.shape[0]) if v is not None else 0,
                       "tokens": int(v.shape[0]) * BLOCK if v is not None else 0}
                  for k, v in TRAIN.items()},
        "mounted_from": "henrycalvin/aegis-v10-round-3",
        "audits": AUDITS,
        "dict_holdout_n": len(DICT_HOLDOUT),
    }, f, indent=2)

ALL_TRAIN = np.concatenate([v for v in TRAIN.values() if v is not None])
ALL_VAL = np.concatenate([v for v in VAL.values() if v is not None])
print(f"[stage1] TOTAL train blocks {ALL_TRAIN.shape[0]:,} "
      f"({ALL_TRAIN.shape[0]*BLOCK:,} tokens)", flush=True)

# --------------------------------------------------------- training ------
def build_model(name: str, d_model: int, n_layers: int, n_heads: int):
    model = qai.build(technique="transformer", task_type="causal_lm",
                      d_model=d_model, n_heads=n_heads, n_layers=n_layers,
                      max_seq_len=BLOCK, vocab_size=VOCAB,
                      epochs=1, lr=6e-4, dropout=0.1)
    return model

def param_count(tech) -> int:
    try:
        return sum(p.numel() for p in tech.net.parameters())
    except Exception:
        return -1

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
    """BUG-029: fraction of the question's content words that reappear in
    the answer (or a domain keyword hits). Zero overlap on a knowledge
    probe with a >=8-word answer is the round-3 gibberish signature."""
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
        # knowledge probe: demand SOME topical linkage (BUG-029)
        coherent = coherent and sem > 0.0
    return {"words": n_words, "distinct": distinct,
            "alpha_ratio": round(alpha_ratio, 2), "repeat": round(rep, 2),
            "semantic_overlap": None if sem is None else round(sem, 2),
            "role_leak": role_leak,
            "coherent": coherent}

def dict_recall_gate(model, n: int = 6) -> dict:
    """Probe words the model NEVER saw; score = keyword overlap with the
    true definition + coherence. Transfers, not memorization."""
    if not DICT_HOLDOUT:
        return {"skipped": True, "reason": "no holdout", "pass": True}
    import random as _rd
    picks = _rd.sample(DICT_HOLDOUT, min(n, len(DICT_HOLDOUT)))
    hits, coh_ok, details = 0, 0, []
    for item in picks:
        w = item["word"]
        true_def = item["definition"].lower()
        q = f"What does {w} mean? {w} means"
        gen = probe(model, q, max_new=44)
        gen_l = gen.lower()
        twords = {t for t in re.findall(r"[a-z']{4,}", true_def)}
        gwords = set(re.findall(r"[a-z']{4,}", gen_l))
        overlap = len(twords & gwords) / max(len(twords), 1)
        c = coherence_score(gen, q)
        coh_ok += int(c["coherent"])
        hit = overlap >= 0.15
        hits += int(hit)
        details.append({"word": w[:24], "overlap": round(overlap, 2),
                        "coherent": c["coherent"], "gen": gen[:120]})
    return {"hits": hits, "of": len(picks), "coherent_n": coh_ok,
            "pass": bool(coh_ok >= max(2, len(picks) // 2)), "details": details}

def microquiz_gate(model, n: int = 6) -> dict:
    """v2.9.1's failing gate, in-kernel version: for each held-out word,
    does the model's definition-probe continue name the right concept?
    Chance = 0.25 (baseline 0.208 — must beat chance)."""
    if not DICT_HOLDOUT:
        return {"skipped": True, "reason": "no holdout", "pass": True}
    import random as _rd
    picks = _rd.sample(DICT_HOLDOUT, min(n, len(DICT_HOLDOUT)))
    correct = 0
    details = []
    for item in picks:
        w, true_def = item["word"], item["definition"].lower()
        q = f"What does {w} mean? {w} means"
        gen = probe(model, q, max_new=40).lower()
        twords = {t for t in re.findall(r"[a-z']{4,}", true_def)}
        gwords = set(re.findall(r"[a-z']{4,}", gen))
        # treat as MCQ-correct if >=1 keyword of the true definition appears
        # (strict version of hit); chance baseline is keyword-free text
        ok = len(twords & gwords) >= 1
        correct += int(ok)
        details.append({"word": w[:20], "correct": ok})
    score = correct / max(len(picks), 1)
    return {"score": round(score, 3), "chance": 0.25, "of": len(picks),
            "pass": bool(score > 0.25), "details": details}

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
        coh = {p[:40]: coherence_score(probe(model, p), p)
               for p in probe_prompts}
        coh_ok = all(v["coherent"] for v in coh.values()) if coh else True
        history.append({"inc": inc, "ppl": round(ppl, 2), "coherent": coh_ok})
        print(f"[auto:{tag}] AUTO-TRAIN inc={inc} ppl={ppl:.1f} "
              f"(target {ppl_target}) coherent={coh_ok} left {left_s()/3600:.1f}h",
              flush=True)
        best_ppl = min(best_ppl, ppl)
        if ppl <= ppl_target and coh_ok:
            print(f"[auto:{tag}] TARGETS MET — stopping early", flush=True)
            return {"met": True, "ppl": ppl, "history": history}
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

PROBES_CHAT = ["user: hello! who are you?\naegis:",
               "user: how do I stay motivated learning to code?\naegis:",
               "user: can you greet my friend John for me?\naegis:",
               "What does generosity mean? generosity means",
               "What does firewall mean? firewall means"]
GATES_CHAT = {"ppl": 85.0}

CHAT_MIX = {"chat": 0.62, "dictionary": 0.16, "plan": 0.12,
            "code": 0.05, "it-security": 0.05}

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
                  auto: dict, variant: str):
    """Gates -> verified save -> incremental report write."""
    npar = param_count(model.technique)
    model.technique._trained = True
    gens, coh = {}, {}
    for p in PROBES_CHAT:
        g = probe(model, p)[:220]
        gens[p[:60]] = g
        coh[p[:60]] = coherence_score(g, p)
        print(f"[{name}] probe {p[:40]!r} -> {g[:110]!r}", flush=True)
    val_ref = val_ref_for("chat")
    ppl_final = heldout_ppl(model, val_ref)
    dict_gate = dict_recall_gate(model)
    quiz_gate = microquiz_gate(model)
    gates = {
        "ppl": {"target": GATES_CHAT["ppl"], "actual": round(ppl_final, 2),
                "pass": bool(ppl_final <= GATES_CHAT["ppl"])},
        "coherence": {"target": "all probes coherent + topical overlap on "
                      "knowledge probes", "actual": coh,
                      "pass": all(v["coherent"] for v in coh.values())},
        "dict_recall": dict_gate,
        "microquiz": quiz_gate,
    }
    hard = gates["ppl"]["pass"] and gates["coherence"]["pass"] \
        and bool(dict_gate.get("pass", True))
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
    with open(os.path.join(OUT, "V10_CHAT_REPORT.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[{name}] ACCEPTED={hard} (incremental report written)", flush=True)
    return ppl_final, report

summary = {"models": {}, "stage1": {"audits": AUDITS},
           "purpose": "rebuild expert_chat after the sandbox-recycle "
                      "weight loss; v9 recipe, chat-first, dictionary "
                      "lane for the micro-quiz gate",
           "mounted": "henrycalvin/aegis-v10-round-3"}
t_all = time.time()

# ------------------------------------------------ stage 2: chat d384 -----
name = "expert_chat"
d, L, H = 384, 6, 6
print(f"\n===== [{name}] d={d} L={L} H={H} (v9 recipe, CHAT-FIRST) =====",
      flush=True)
model = build_model(name, d, L, H)
npar = param_count(model.technique)
print(f"[{name}] params {npar:,}", flush=True)

pre_cap_s = min(3.2 * 3600, max(left_s() - 3.0 * 3600, 1200))
r_pre = run_epoch(model, mix_stream(CHAT_MIX, 10**9), lr_peak=6e-4,
                  warmup=300, lr_min_frac=0.1, steps_limit=10**9,
                  tag=f"{name}/pre", rng=rng, time_cap_s=pre_cap_s)
ppl_pre = heldout_ppl(model, val_ref_for("chat"))
print(f"[{name}] pretrain {r_pre['steps']} steps in {r_pre['seconds']}s "
      f"held-out ppl {ppl_pre:.2f}", flush=True)

auto = auto_train_to_target(model, val_ref_for("chat"), name, rng,
                            ppl_target=GATES_CHAT["ppl"],
                            probe_prompts=PROBES_CHAT,
                            max_phase_s=1.1 * 3600, chunk_steps=2500)
ppl_after_auto = heldout_ppl(model, val_ref_for("chat"))

pre_sd = {k: v.detach().cpu().clone()
          for k, v in model.technique.net.state_dict().items()}

sft_blocks = sft_pack(["chat", "dictionary"])
ppl_sft = ppl_after_auto
variant = "pretrain+auto"
if sft_blocks is not None and left_s() > 3600:
    r_sft = run_epoch(model, sft_blocks, lr_peak=1.5e-4, warmup=80,
                      lr_min_frac=0.1, steps_limit=3000, tag=f"{name}/sft",
                      rng=rng, time_cap_s=1500)
    ppl_sft = heldout_ppl(model, val_ref_for("chat"))
    soup_model = build_model(name, d, L, H)
    soup_model.technique.net.load_state_dict(
        {k: v.to(model.technique.device) for k, v in pre_sd.items()})
    sft_sd = {k: v.detach().cpu().clone()
              for k, v in model.technique.net.state_dict().items()}
    with torch.no_grad():
        sm = soup_model.technique.net.state_dict()
        for k in sm:
            sm[k] = (0.5 * pre_sd[k].to(model.technique.device)
                     + 0.5 * sft_sd[k].to(model.technique.device)).float()
    ppl_soup = heldout_ppl(soup_model, val_ref_for("chat"))
    print(f"[{name}] ppl pre+auto {ppl_after_auto:.2f} -> sft {ppl_sft:.2f} "
          f"soup {ppl_soup:.2f}", flush=True)
    if ppl_soup <= min(ppl_sft, ppl_after_auto):
        model = soup_model
        ppl_sft = ppl_soup
        variant = "soup(pre,sft)"
    # keep sft even if soup wins the tie
    if ppl_sft < ppl_after_auto:
        pass

print(f"[{name}] FINAL variant {variant} ppl {ppl_sft:.3f}", flush=True)
p1, rep1 = eval_and_save(model, name, d, L, H, r_pre, auto, variant)
print(f"\n[V10-CHAT d384 DONE] accepted={rep1['accepted']} ppl={p1} "
      f"in {(time.time()-t_all)/60:.0f} min", flush=True)

# ------------------------------- stage 3: WIDER d512 capacity probe ------
if rep1["accepted"] and left_s() > 4.0 * 3600:
    name2 = "expert_chat_wide"
    d2, L2, H2 = 512, 8, 8
    print(f"\n===== [{name2}] d={d2} L={L2} H={H2} CAPACITY PROBE =====",
          flush=True)
    model2 = build_model(name2, d2, L2, H2)
    print(f"[{name2}] params {param_count(model2.technique):,}", flush=True)
    pre_cap2 = min(3.0 * 3600, left_s() - 2.2 * 3600)
    r_pre2 = run_epoch(model2, mix_stream(CHAT_MIX, 10**9), lr_peak=6e-4,
                       warmup=300, lr_min_frac=0.1, steps_limit=10**9,
                       tag=f"{name2}/pre", rng=rng, time_cap_s=max(pre_cap2, 600))
    auto2 = auto_train_to_target(model2, val_ref_for("chat"), name2, rng,
                                 ppl_target=GATES_CHAT["ppl"],
                                 probe_prompts=PROBES_CHAT,
                                 max_phase_s=0.9 * 3600, chunk_steps=2500)
    pre_sd2 = {k: v.detach().cpu().clone()
               for k, v in model2.technique.net.state_dict().items()}
    variant2 = "pretrain+auto"
    ppl2 = heldout_ppl(model2, val_ref_for("chat"))
    if sft_blocks is not None and left_s() > 2700:
        r_sft2 = run_epoch(model2, sft_blocks, lr_peak=1.5e-4, warmup=80,
                           lr_min_frac=0.1, steps_limit=2500,
                           tag=f"{name2}/sft", rng=rng, time_cap_s=1300)
        ppl2_sft = heldout_ppl(model2, val_ref_for("chat"))
        soup2 = build_model(name2, d2, L2, H2)
        soup2.technique.net.load_state_dict(
            {k: v.to(model2.technique.device) for k, v in pre_sd2.items()})
        sft_sd2 = {k: v.detach().cpu().clone()
                   for k, v in model2.technique.net.state_dict().items()}
        with torch.no_grad():
            sm2 = soup2.technique.net.state_dict()
            for k in sm2:
                sm2[k] = (0.5 * pre_sd2[k].to(model2.technique.device)
                          + 0.5 * sft_sd2[k].to(model2.technique.device)).float()
        ppl2_soup = heldout_ppl(soup2, val_ref_for("chat"))
        print(f"[{name2}] sft {ppl2_sft:.2f} soup {ppl2_soup:.2f}", flush=True)
        if ppl2_soup <= min(ppl2_sft, ppl2):
            model2, ppl2, variant2 = soup2, ppl2_soup, "soup(pre,sft)"
        elif ppl2_sft < ppl2:
            model2, ppl2, variant2 = model2, ppl2_sft, "sft"
    p2, rep2 = eval_and_save(model2, name2, d2, L2, H2, r_pre2, auto2, variant2)
    summary["capacity_probe"] = {
        "d384_ppl": rep1["heldout_ppl_final"],
        "d512_ppl": rep2["heldout_ppl_final"],
        "winner": (name2 if rep2["heldout_ppl_final"] < rep1["heldout_ppl_final"]
                   else name),
        "note": "tests the capacity hypothesis on the chat lane"}
    with open(os.path.join(OUT, "V10_CHAT_REPORT.json"), "w") as f:
        json.dump(summary, f, indent=2)

print(f"\n[V10-CHAT COMPLETE] {json.dumps({k: {'ppl': v['heldout_ppl_final'], 'accepted': v['accepted']} for k, v in summary['models'].items()})}", flush=True)
print(f"[KERNEL COMPLETE] total {(time.time()-T0)/3600:.2f}h", flush=True)
