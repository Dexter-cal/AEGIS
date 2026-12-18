#!/usr/bin/env python3
"""
AEGIS v8 — GB-scale fluency kernel (Tesla T4, one 12h session).

The mission from Henry: stop training on MBs. Stream GIGABYTES of real
data straight from Hugging Face inside the kernel, clean it, pack it,
then auto-train the models up to strict gates before anything is accepted.

Pipeline (all inside this kernel, nothing hand-limited to MBs):
  Stage 0  setup: deps + repo + the 32k BPE tokenizer (from v5 dataset)
  Stage 1  STREAM+CLEAN+PACK ~GBs: fineweb-edu + wikitext-103 + UltraChat +
           everyday-conversations + Magicoder + precinct6 + s1K + MMLU-Pro
           (exact-hash dedup, latin/length filters, QAI quality_report audit
           on samples, 0.8% held-out val split)  -> uint16 blocks @ 512
  Stage 2  CORE d384/6L block512: pretrain -> AUTO-TRAIN-TO-TARGET loop
           (QAI.AutoTrainTarget pattern: keep training in increments until
           the held-out ppl gate + coherence gates pass or budget ends)
           -> chat SFT -> soup -> STRICT GATES -> verified save
  Stage 3  5 experts d288/4L: domain-weighted pretrain + domain SFT +
           same gate machinery
  Stage 4  V8_ROUND_REPORT.json: every model gets accepted=True/False.
           A model that fails its gate is NOT accepted (merge-on-proof).

Artifacts -> /kaggle/working: {name}.qmodel, {name}_report.json,
core_tokenizer.json, V8_ROUND_REPORT.json, pack_manifest.json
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
DEADLINE = T0 + 10.6 * 3600          # hard stop well inside the 12h cap

def amp_ctx():
    return torch.autocast(DEVICE, dtype=AMP_DTYPE, enabled=(DEVICE == "cuda"))

def left_s() -> float:
    return DEADLINE - time.time()

BLOCK = 512
BATCH = 24
VOCAB = 32768
EOS = 3

# ---------------------------------------------------------------- setup --
print("[setup] installing deps...", flush=True)
# tokenizers<1.0: the 1.0 rewrite moved encode/decode behind .compile() and
# removed the trainers API (BUG-013 lesson: unpinned deps killed run #1).
# datasets<4.0: keep the streaming API the stage-1 packers were written for.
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

# tokenizer: v5 dataset mount (slug henrycalvin/aegis-v5-pretrain)
DATA = "/kaggle/input/datasets/henrycalvin/aegis-v5-pretrain"
if not os.path.exists(os.path.join(DATA, "tokenizer.json")):
    for _root, _dirs, _files in os.walk("/kaggle/input"):
        if "tokenizer.json" in _files:
            DATA = _root
            break
TOK_PATH = os.path.join(DATA, "tokenizer.json")
print(f"[tokenizer] loading {TOK_PATH}", flush=True)
tok = BPETokenizerFast.load(TOK_PATH)
HF_TOK = tok._tok                    # rust tokenizer for bulk encode_batch
print(f"[tokenizer] vocab={tok.vocab_size}", flush=True)

OUT = "/kaggle/working"
# packs are scratch (GBs) — keep them OUT of the kernel output (models only)
# packs live in /kaggle/working so they SURVIVE a cancelled/crashed run
# (v8 run #1 lost its packs to /tmp — BUG-V8-1 lesson). Output quota ~20GB
# is plenty: 375M uint16 tokens ~= 750MB.
PACKS = os.path.join(OUT, "packs")
os.makedirs(PACKS, exist_ok=True)

# ------------------------------------------------------- stage 1: data --
TARGETS = {  # tokens per pool (upper bounds; streaming stops when hit)
    "chat": 240_000_000,   # fineweb-edu + wikitext + ultrachat
    "code": 60_000_000,    # magicoder
    "plan": 45_000_000,    # s1K + MMLU-Pro
    "it-security": 30_000_000,  # precinct6
}
# per-pool streaming budgets (minutes): chat is the fluency priority
PACK_BUDGETS = {"chat": 45 * 60, "code": 12 * 60, "plan": 10 * 60,
                "it-security": 10 * 60}

from datasets import load_dataset

_seen_hash = set()
def dedup_hash(text: str) -> bool:
    h = hashlib.md5(text[:4000].encode("utf-8", "ignore")).hexdigest()
    if h in _seen_hash:
        return False
    _seen_hash.add(h)
    return True

_LAT = re.compile(r"[A-Za-z]")
def clean_ok(text: str) -> bool:
    if text is None:
        return False
    n = len(text)
    if n < 200 or n > 12000:
        return False
    letters = sum(1 for c in text if c.isalpha())
    if letters / max(n, 1) < 0.55:      # mostly prose, not code/tables
        return False
    return True

def audit_with_qai(name: str, texts: list[str]) -> dict:
    """QAI data-tool audit on a sample — quality_report + PII scan."""
    out = {"source": name, "n_sample": len(texts)}
    try:
        from qai.data import quality_report
        ds = qai.Dataset.from_arrays(np.array([len(t) for t in texts]),
                                     np.zeros(len(texts)))
        rep = quality_report(ds)
        out["quality"] = str(getattr(rep, "summary", lambda: rep)())[:220]
    except Exception as e:
        out["quality"] = f"audit skipped: {type(e).__name__}"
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
    """Batched rust tokenization (HF encode_batch is rust-parallel)."""
    out_ids = []
    CHUNK = 1024
    for i in range(0, len(texts), CHUNK):
        for ids in HF_TOK.encode_batch(texts[i:i + CHUNK]):
            out_ids.extend(ids.ids)
    return np.asarray(out_ids, dtype=np.uint16)

def pack_pool(name: str, texts_iter, target_tokens: int, log_every: int = 40):
    """Stream -> clean -> dedup -> BATCH-tokenize -> block-pack -> npy + val."""
    t0 = time.time()
    budget_s = PACK_BUDGETS.get(name, 15 * 60)
    collected = []          # list of uint16 arrays
    pending: list[str] = []
    n_tok = 0
    n_raw = n_ok = n_dup = 0
    sample_texts = []
    def flush_pending():
        nonlocal pending
        if pending:
            arr = encode_batch_texts(pending)
            collected.append(arr)
            pending = []
            return arr.shape[0]
        return 0
    for text in texts_iter:
        n_raw += 1
        if time.time() - t0 > budget_s or n_tok >= target_tokens:
            break
        if not clean_ok(text):
            continue
        if not dedup_hash(text):
            n_dup += 1
            continue
        n_ok += 1
        if len(sample_texts) < 400:
            sample_texts.append(text[:3000])
        pending.append(text)
        if len(pending) >= 512:
            n_tok += flush_pending()
        if (n_ok % log_every) == 0:
            print(f"[pack:{name}] docs {n_ok} (raw {n_raw}, dup {n_dup}) "
                  f"tokens {n_tok:,} {n_tok/max(time.time()-t0,1)/1000:.0f}K tok/s",
                  flush=True)
    n_tok += flush_pending()
    if not collected:
        print(f"[pack:{name}] EMPTY — skipping", flush=True)
        return None, None
    AUDITS.append(audit_with_qai(name, sample_texts))
    ids = np.concatenate(collected)
    del collected
    n = ids.shape[0] // BLOCK
    blocks = ids[: n * BLOCK].reshape(n, BLOCK)
    rng = np.random.default_rng(7)
    rng.shuffle(blocks)
    n_val = max(int(n * 0.008), 24)
    val, train = blocks[:n_val], blocks[n_val:]
    np.save(os.path.join(PACKS, f"{name}_train.npy"), train)
    np.save(os.path.join(PACKS, f"{name}_val.npy"), val)
    print(f"[pack:{name}] DONE docs {n_ok} blocks {train.shape[0]:,} "
          f"({train.shape[0]*BLOCK:,} tokens) val {val.shape[0]} "
          f"in {time.time()-t0:.0f}s", flush=True)
    return train, val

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
        if t.startswith(" = ") or t.startswith("="):   # heading boundary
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

def gen_magicoder():
    ds = load_dataset("ise-uiuc/Magicoder-Evol-Instruct-110K",
                      split="train", streaming=True)
    for r in ds:
        yield f"Task: {r['instruction']}\nSolution: {r['response']}"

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

def chat_pool_iter():
    """fineweb-edu first (bulk prose), then wikitext, then dialogues."""
    n_fw = 0
    for t in gen_fineweb():
        n_fw += 1
        yield t
        if n_fw >= 900_000:
            break
    print("[pool:chat] fineweb phase done / moving to wikitext", flush=True)
    for t in gen_wikitext():
        yield t
    print("[pool:chat] wikitext phase done / moving to ultrachat", flush=True)
    for t in gen_ultrachat():
        yield t
    for t in gen_everyday():
        yield t

def plan_pool_iter():
    for t in gen_s1k():
        yield t
    for t in gen_mmlu_pro():
        yield t

POOLS = {
    "chat": (chat_pool_iter, TARGETS["chat"]),
    "code": (gen_magicoder, TARGETS["code"]),
    "plan": (plan_pool_iter, TARGETS["plan"]),
    "it-security": (gen_precinct6, TARGETS["it-security"]),
}

print("\n[stage1] STREAM + CLEAN + PACK (GB-scale, block=%d)" % BLOCK, flush=True)
TRAIN, VAL = {}, {}
for name, (it, target) in POOLS.items():
    # resume: reuse packs saved by an earlier run when present (kernel
    # restarts should not pay the streaming cost twice)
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
        tr, va = pack_pool(name, it(), target)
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
    }, f, indent=2)

# BUG-V8-1 fix (run #1 crashed here): TRAIN values are numpy arrays, so
# `not TRAIN.get("chat")` raises "truth value of an array is ambiguous".
# An empty ndarray is falsy-safe only via len(), never via `not`.
_chat = TRAIN.get("chat")
if _chat is None or len(_chat) == 0:
    raise RuntimeError("chat pool failed to build — aborting round (strict)")

ALL_TRAIN = np.concatenate([TRAIN[k] for k in TRAIN if TRAIN.get(k) is not None])
ALL_VAL = np.concatenate([VAL[k] for k in VAL if VAL.get(k) is not None])
print(f"[stage1] TOTAL train blocks {ALL_TRAIN.shape[0]:,} "
      f"({ALL_TRAIN.shape[0]*BLOCK:,} tokens)", flush=True)

# --------------------------------------------------------- training ------
def build_model(name: str, d_model: int, n_layers: int, n_heads: int = 6):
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
    """Packed fp16 loop; OOM halves batch; deadline + time_cap guards."""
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

def coherence_score(text: str) -> dict:
    """Strict fluency heuristic: real English words, no char-spam loops."""
    words = re.findall(r"[A-Za-z']{2,}", text)
    n_words = len(words)
    distinct = len({w.lower() for w in words})
    alpha_ratio = sum(c.isalpha() or c in " .,!?'\n-" for c in text) / max(len(text), 1)
    tri = [text[i:i+3].lower() for i in range(max(len(text) - 2, 1))]
    rep = 1.0 - (len(set(tri)) / max(len(tri), 1))
    ok_words = n_words >= 6 and distinct >= 4
    return {"words": n_words, "distinct": distinct, "alpha_ratio": round(alpha_ratio, 2),
            "repeat": round(rep, 2), "coherent": bool(ok_words and rep < 0.45
                                                      and alpha_ratio > 0.75)}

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
    """Strict code gate: generate solutions to MBPP-style tasks, require
    syntactically-valid python with a function def."""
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
    """QAI AutoTrainTarget pattern, adapted for LM pretraining:
    train in increments, re-run gates, stop when targets hit or budget out."""
    cont = 0
    history = []
    t0 = time.time()
    best_ppl = float("inf")
    inc = 0
    while time.time() - t0 < max_phase_s and left_s() > 900:
        ppl = heldout_ppl(model, val_blocks)
        coh = {p[:40]: coherence_score(probe(model, p)) for p in probe_prompts}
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
             "Q: what is sql injection and how do I prevent it?\nA:"],
    "expert_chat": ["user: hello! who are you?\naegis:",
                    "user: how do I stay motivated learning to code?\naegis:",
                    "user: can you greet my friend John for me?\naegis:"],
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

SPECS = {  # name -> (d_model, n_layers, pretrain_mix, sft_domains)
    "core":               (384, 6, {"chat": 0.62, "code": 0.14, "plan": 0.12, "it-security": 0.12}, ["chat", "plan"]),
    "expert_chat":        (288, 4, {"chat": 0.80, "plan": 0.10, "code": 0.05, "it-security": 0.05}, ["chat"]),
    "expert_plan":        (288, 4, {"plan": 0.55, "chat": 0.30, "code": 0.15}, ["plan"]),
    "expert_code":        (288, 4, {"code": 0.60, "chat": 0.30, "plan": 0.10}, ["code"]),
    "expert_tool-use":    (288, 4, {"plan": 0.45, "chat": 0.40, "code": 0.15}, ["plan"]),
    "expert_it-security": (288, 4, {"it-security": 0.55, "chat": 0.35, "code": 0.10}, ["it-security"]),
}

rng = np.random.default_rng(20261216)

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
    """SFT = the dialogue/knowledge pools themselves (already formatted)."""
    arrs = [TRAIN[d] for d in domains if TRAIN.get(d) is not None]
    if not arrs:
        return None
    a = np.concatenate(arrs)
    rng.shuffle(a)
    return a

def val_ref_for(dom: str) -> np.ndarray:
    """Domain val if it exists, else the global val (never None)."""
    v = VAL.get(dom)
    return v if v is not None and v.shape[0] > 0 else ALL_VAL

summary = {"models": {}, "stage1": {"audits": AUDITS}}
t_all = time.time()

# ------------------------------------------------------ stage 2: core ---
name = "core"
d, L, mix, sft_doms = SPECS[name]
print(f"\n===== [{name}] d={d} L={L} block={BLOCK} =====", flush=True)
model = build_model(name, d, L)
npar = param_count(model.technique)
print(f"[{name}] params {npar:,}", flush=True)

pre_cap_s = 4.0 * 3600
r_pre = run_epoch(model, mix_stream(mix, 10**9), lr_peak=6e-4, warmup=300,
                  lr_min_frac=0.1, steps_limit=10**9, tag=f"{name}/pre",
                  rng=rng, time_cap_s=pre_cap_s)
ppl_pre = heldout_ppl(model, ALL_VAL)
print(f"[{name}] pretrain {r_pre['steps']} steps in {r_pre['seconds']}s "
      f"held-out ppl {ppl_pre:.2f}", flush=True)

# AUTO-TRAIN-TO-TARGET: keep going until gates pass or budget gone
auto = auto_train_to_target(model, ALL_VAL, name, rng,
                            ppl_target=GATES[name]["ppl"],
                            probe_prompts=PROBES[name],
                            max_phase_s=1.2 * 3600,
                            chunk_steps=2500)
ppl_after_auto = heldout_ppl(model, ALL_VAL)

pre_sd = {k: v.detach().cpu().clone()
          for k, v in model.technique.net.state_dict().items()}

# Phase B: chat SFT (fluency polish)
sft_blocks = sft_pack(sft_doms)
ppl_sft = ppl_after_auto
variant = "pretrain+auto"
if sft_blocks is not None and left_s() > 3600:
    r_sft = run_epoch(model, sft_blocks, lr_peak=1.5e-4, warmup=80,
                      lr_min_frac=0.1, steps_limit=3000, tag=f"{name}/sft",
                      rng=rng, time_cap_s=1500)
    ppl_sft = heldout_ppl(model, ALL_VAL)
    soup_model = build_model(name, d, L)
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

model.technique._trained = True
gens = {}
coh = {}
for p in PROBES[name]:
    g = probe(model, p)[:220]
    gens[p[:60]] = g
    coh[p[:60]] = coherence_score(g)
    print(f"[{name}] probe {p[:40]!r} -> {g[:110]!r}", flush=True)
gsm = gsm8k_holdout(model)
ppl_final = heldout_ppl(model, ALL_VAL)
gates = {
    "ppl": {"target": GATES[name]["ppl"], "actual": round(ppl_final, 2),
            "pass": bool(ppl_final <= GATES[name]["ppl"])},
    "coherence": {"target": "all probes coherent",
                  "actual": coh, "pass": all(v["coherent"] for v in coh.values())},
    "gsm8k_holdout16": {"target": ">0 informational for core",
                        "actual": gsm, "pass": gsm > 0},
}
accepted = gates["ppl"]["pass"] and gates["coherence"]["pass"]
report = {"model": name, "params": npar,
          "config": {"d_model": d, "n_layers": L, "n_heads": 6, "block": BLOCK,
                     "batch": BATCH, "vocab": VOCAB, "tokenizer": "bpe_fast 32k"},
          "phase_a": r_pre, "auto_train": auto,
          "heldout_ppl_final": round(ppl_final, 3), "variant": variant,
          "gates": gates, "accepted": bool(accepted),
          "generations": gens, "framework": qai.__version__}
verified_save(model, tok, name, report)
summary["models"][name] = report
# incremental partial report: core ships even if experts later crash
summary["tokens_packed"] = {k: int(v.shape[0]) * BLOCK
                            for k, v in TRAIN.items() if v is not None}
with open(os.path.join(OUT, "V8_ROUND_REPORT.json"), "w") as f:
    json.dump(summary, f, indent=2)
print(f"[{name}] ACCEPTED={accepted} (partial report written)", flush=True)
del model, pre_sd
torch.cuda.empty_cache()

# ---------------------------------------------------- stage 3: experts --
EXPERT_ORDER = ["expert_chat", "expert_it-security", "expert_plan",
                "expert_code", "expert_tool-use"]
for name in EXPERT_ORDER:
    if left_s() < 2400:
        print(f"[run] deadline reached before {name}; stopping", flush=True)
        break
    d, L, mix, sft_doms = SPECS[name]
    print(f"\n===== [{name}] d={d} L={L} =====", flush=True)
    model = build_model(name, d, L)
    npar = param_count(model.technique)
    print(f"[{name}] params {npar:,}", flush=True)

    expert_cap = min(0.95 * 3600 * max(left_s() - 1500, 0) / len(EXPERT_ORDER), 4200)
    r_pre = run_epoch(model, mix_stream(mix, 10**9), lr_peak=6e-4, warmup=200,
                      lr_min_frac=0.1, steps_limit=10**9, tag=f"{name}/pre",
                      rng=rng, time_cap_s=max(expert_cap, 900))
    ppl_pre = heldout_ppl(model, val_ref_for(SPECS[name][3][0]))
    print(f"[{name}] pretrain {r_pre['steps']} steps, held-out ppl {ppl_pre:.2f}",
          flush=True)

    auto = auto_train_to_target(model, val_ref_for(sft_doms[0]), name, rng,
                                ppl_target=GATES[name]["ppl"],
                                probe_prompts=PROBES[name][:1],
                                max_phase_s=0.7 * 3600, chunk_steps=1500)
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
        soup_model = build_model(name, d, L)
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

    model.technique._trained = True
    gens, coh = {}, {}
    for p in PROBES[name]:
        g = probe(model, p)[:220]
        gens[p[:60]] = g
        coh[p[:60]] = coherence_score(g)
        print(f"[{name}] probe {p[:40]!r} -> {g[:110]!r}", flush=True)
    val_ref = val_ref_for(sft_doms[0])
    ppl_final = heldout_ppl(model, val_ref)
    extra = {}
    if name == "expert_plan":
        extra["gsm8k_holdout16"] = gsm8k_holdout(model)
        gates_gsm = {"target": ">0", "actual": extra["gsm8k_holdout16"],
                     "pass": extra["gsm8k_holdout16"] > 0}
    if name == "expert_code":
        extra["code_gate"] = code_syntax_gate(model)
        gates_gsm = {"target": ">=0.4", "actual": extra["code_gate"]["pass_rate"],
                     "pass": extra["code_gate"]["pass_rate"] >= 0.4}
    gates = {
        "ppl": {"target": GATES[name]["ppl"], "actual": round(ppl_final, 2),
                "pass": bool(ppl_final <= GATES[name]["ppl"])},
        "coherence": {"target": "all probes coherent", "actual": coh,
                      "pass": all(v["coherent"] for v in coh.values())},
    }
    if extra:
        gates.update(gates_gsm if name == "expert_plan" else
                     {"code_gate": gates_gsm} if name == "expert_code" else {})
    accepted = gates["ppl"]["pass"] and gates["coherence"]["pass"] and \
        all(v.get("pass", True) for k, v in gates.items() if k in ("gsm8k_holdout16", "code_gate"))
    report = {"model": name, "params": npar,
              "config": {"d_model": d, "n_layers": L, "n_heads": 6,
                         "block": BLOCK, "batch": BATCH, "vocab": VOCAB,
                         "tokenizer": "bpe_fast 32k"},
              "phase_a": r_pre, "auto_train": auto,
              "heldout_ppl_final": round(ppl_final, 3), "variant": variant,
              "gates": gates, "accepted": bool(accepted),
              "generations": gens, "framework": qai.__version__}
    report.update(extra)
    verified_save(model, tok, name, report)
    summary["models"][name] = report
    # incremental partial report: a cancelled run still ships finished models
    summary["tokens_packed"] = {k: int(v.shape[0]) * BLOCK
                                for k, v in TRAIN.items() if v is not None}
    with open(os.path.join(OUT, "V8_ROUND_REPORT.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[{name}] ACCEPTED={accepted} (partial report written)", flush=True)
    del model, pre_sd
    torch.cuda.empty_cache()

# ------------------------------------------------------- stage 4: report
summary["total_seconds"] = round(time.time() - t_all, 1)
summary["tokens_packed"] = {k: int(v.shape[0]) * BLOCK for k, v in TRAIN.items() if v is not None}
with open(os.path.join(OUT, "V8_ROUND_REPORT.json"), "w") as f:
    json.dump(summary, f, indent=2)
print("\n[V8 COMPLETE]", json.dumps(
    {k: {"ppl": v.get("heldout_ppl_final"), "accepted": v.get("accepted"),
         "variant": v.get("variant")} for k, v in summary["models"].items()}),
    flush=True)
print("[KERNEL COMPLETE]", flush=True)
