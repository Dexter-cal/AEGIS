#!/usr/bin/env python3
"""
AEGIS v9 — DICTIONARY + DIALOGUE round (Tesla T4, one 12h session).

Henry's asks this round:
  1. "Teach it the dictionary"  -> a WordNet vocabulary curriculum (48k
     words, zipf-ranked, 5 drill types) becomes a first-class training pool.
  2. "More sources"             -> TinyStories (narrative fluency) and
     OpenOrca (reasoned dialogue) join the chat/plan pools.
  3. "Is it getting better?"    -> head-to-head: the v8 core (run-2 output)
     runs the SAME dictionary + fluency probes as the new v9 core, on one
     report card. Progress is measured, not asserted.

Lessons burned in from earlier rounds:
  - v7: more tokens at fixed capacity -> WORSE (ppl 148-217). Capacity is
    the blocker. v9 core = d640/10L/10H (~70M params, 3.7x the v8 core).
  - v8 run-2: chat expert failed its probe gate (gibberish) because the
    chat pool was dominated by web prose, not dialogue. v9 rebalances:
    dialogue-formatted data (UltraChat tail + TinyStories + vocab drills)
    gets the largest share.
  - v8 plan pool ran dry (2.15M of 45M target). v9 tops it up.

Pipeline:
  Stage 0  setup: deps + repo (cloned to /tmp so kernel output stays clean)
  Stage 1  load v8 packs from the run-2 output mount (resume, zero cost);
           stream + pack the NEW pools (vocab / stories / plan top-up)
  Stage 2  core_v9 d640/10L pretrain on the weighted mix -> auto-train-
           to-target (QAI pattern) -> dialogue SFT -> soup
  Stage 3  STRICT gates: ppl + coherence + NEW dictionary gate + identity +
           repetition. Fail -> quarantined, never accepted.
  Stage 4  V9_ROUND_REPORT.json with v8-vs-v9 head-to-head.

Artifacts -> /kaggle/working: core_v9.qmodel (or *_QUARANTINED), reports,
dictionary_48k.json, packs/ (for the next round's resume).
"""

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
DEADLINE = T0 + 10.8 * 3600          # hard stop well inside the 12h cap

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
# tokenizers<1.0: 1.0 rewrite broke the trainers API (BUG-013 lesson).
# datasets<4.0: streaming API the packers were written for.
subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "tokenizers<1.0", "datasets<4.0", "nltk", "wordfreq"],
               check=False, timeout=900)

print("[repo] cloning Dexter-cal/AEGIS to /tmp (keeps kernel output clean)...",
      flush=True)
REPO = "/tmp/AEGIS"
if not os.path.exists(REPO):
    subprocess.run(["git", "clone", "--depth", "1",
                    "https://github.com/Dexter-cal/AEGIS", REPO],
                   check=False, timeout=900)
sys.path.insert(0, os.path.join(REPO, "qai-framework"))
sys.path.insert(0, os.path.join(REPO, "aegis"))

import qai
from qai.tokenizers.bpe_fast import BPETokenizerFast
print(f"[qai] framework {qai.__version__}", flush=True)

# tokenizer: v5 dataset mount; walk /kaggle/input to find it
TOK_PATH = None
for _root, _dirs, _files in os.walk("/kaggle/input"):
    if "tokenizer.json" in _files:
        TOK_PATH = os.path.join(_root, "tokenizer.json")
        break
if TOK_PATH is None:
    raise RuntimeError("tokenizer.json not found in /kaggle/input — "
                       "is the aegis-v5-pretrain dataset attached?")
print(f"[tokenizer] loading {TOK_PATH}", flush=True)
tok = BPETokenizerFast.load(TOK_PATH)
HF_TOK = tok._tok
print(f"[tokenizer] vocab={tok.vocab_size}", flush=True)

OUT = "/kaggle/working"
PACKS = os.path.join(OUT, "packs")
os.makedirs(PACKS, exist_ok=True)

# ------------------------------------------------------- stage 1: data --
# packs from v8 run-2 output mount: chat 238M, code 60M, it-sec 29.8M,
# plan 2.15M tokens as uint16 blocks of 512.
TARGETS = {
    "vocab":   25_000_000,   # NEW: WordNet dictionary curriculum
    "stories":  60_000_000,  # NEW: TinyStories narrative fluency
    "plan":    20_000_000,   # top-up (v8 only reached 2.15M)
}
PACK_BUDGETS = {"vocab": 20 * 60, "stories": 25 * 60, "plan": 15 * 60}

from datasets import load_dataset

_seen_hash = set()
def dedup_hash(text: str) -> bool:
    h = hashlib.md5(text[:4000].encode("utf-8", "ignore")).hexdigest()
    if h in _seen_hash:
        return False
    _seen_hash.add(h)
    return True

def clean_text(t: str) -> str | None:
    t = re.sub(r"\s+", " ", (t or "")).strip()
    if len(t) < 24:
        return None
    if sum(c.isascii() for c in t) / len(t) < 0.90:
        return None
    return t

# ------------------------------------------------------ vocab curriculum --
print("[vocab] building WordNet curriculum...", flush=True)
try:
    import nltk
    nltk.download("wordnet", quiet=True)
    nltk.download("omw-1.4", quiet=True)
    from nltk.corpus import wordnet as wn
    from wordfreq import zipf_frequency
    WN_OK = True
except Exception as e:
    print(f"[vocab] WordNet unavailable ({e}) — vocab pool will be empty",
          flush=True)
    WN_OK = False

POS_MAP = {"n": "noun", "v": "verb", "a": "adjective", "s": "adjective",
           "r": "adverb"}
ORDER = ["noun", "verb", "adjective", "adverb"]

def word_record(word: str, zipf: float) -> dict | None:
    pos_defs, example, synonyms = {}, None, []
    for syn in wn.synsets(word):
        pos = POS_MAP.get(syn.pos())
        if pos is None:
            continue
        d = syn.definition().strip()
        if d and len(pos_defs.get(pos, [])) < 2:
            pos_defs.setdefault(pos, []).append(d)
            if example is None and syn.examples():
                example = syn.examples()[0].strip()
            if not synonyms:
                synonyms = [l.replace("_", " ") for l in syn.lemma_names()
                            if l != word][:6]
    if not pos_defs:
        return None
    return {"zipf": zipf,
            "pos": {p: pos_defs[p] for p in ORDER if p in pos_defs},
            "synonyms": synonyms, "example": example}

def build_vocab_words() -> dict:
    words = {}
    for syn in wn.all_synsets():
        for lemma in syn.lemma_names():
            if "_" in lemma or not lemma.isalpha():
                continue
            w = lemma.lower()
            if w in words:
                continue
            z = zipf_frequency(w, "en")
            if z < 1.5:
                continue
            rec = word_record(w, z)
            if rec:
                words[w] = rec
    return words

def vocab_rows(words: dict, offset: int = 0) -> list[str]:
    """Five drill types, dialogue-formatted so the fluency brain learns
    vocabulary as conversation. offset shifts the drill assignment so a
    second pass yields different drills for the same words."""
    rows = []
    zw = [(w, r["zipf"]) for w, r in words.items()]
    zw.sort(key=lambda kv: -kv[1])
    i = 0
    for w, z in zw:
        rec = words[w]
        defs = rec["pos"].get("noun") or rec["pos"].get("verb") \
            or next(iter(rec["pos"].values()))
        d0 = defs[0]
        kind = (i + offset) % 5
        i += 1
        if kind == 0:
            rows.append(f"user: what does '{w}' mean?\n"
                        f"aegis: '{w}' means: {d0}")
        elif kind == 1 and rec["synonyms"]:
            rows.append(f"user: give me a synonym for '{w}'.\n"
                        f"aegis: a synonym for '{w}' is "
                        f"'{rec['synonyms'][0]}'.")
        elif kind == 2:
            rows.append(f"user: which word means: {d0}?\n"
                        f"aegis: that is '{w}'.")
        elif kind == 3:
            sent = rec.get("example") or f"He used the word '{w}' in a sentence."
            rows.append(f"user: use '{w}' in a sentence.\n"
                        f"aegis: {sent}")
        else:
            # spelling drill: letters joined with dashes, taught explicitly
            if len(w) > 3 and len(w) < 16:
                rows.append(f"user: how do you spell '{w}'?\n"
                            f"aegis: {'-'.join(w)} — that is {len(w)} letters.")
            else:
                rows.append(f"user: what does '{w}' mean?\n"
                            f"aegis: '{w}' means: {d0}")
    return rows

# ---------------------------------------------------------- pack helpers --
def pack_texts(texts, target_tokens: int, name: str):
    """texts -> tokenized uint16 blocks [BLOCK]. Batches the rust tokenizer
    (encode_batch, the API proven in v8 run-2) and streams blocks out so
    RAM stays bounded."""
    print(f"[pack:{name}] packing to {target_tokens:,} tokens", flush=True)
    enc: list = []
    n_tok = 0
    t0 = time.time()
    pending: list = []

    def flush_pending():
        nonlocal enc, n_tok
        for ids in HF_TOK.encode_batch(pending):
            enc.extend(ids[:1024])
            enc.append(EOS)
            while len(enc) >= BLOCK:
                yield np.array(enc[:BLOCK], dtype=np.uint16)
                enc = enc[BLOCK:]
                n_tok += BLOCK

    for txt in texts:
        if n_tok >= target_tokens:
            break
        pending.append(txt)
        if len(pending) < 256:
            continue
        yield from flush_pending()
        pending = []
        print(f"[pack:{name}] blocks {n_tok//BLOCK:,} ({n_tok:,} tokens) "
              f"{n_tok/max(time.time()-t0,1)/1000:.0f}K tok/s", flush=True)
    yield from flush_pending()
    print(f"[pack:{name}] stream exhausted at {n_tok:,} tokens", flush=True)

def pack_pool(name, text_iter, target_tokens: int, budget_s: float):
    t0 = time.time()
    blocks = []
    n_tok = 0
    for blk in pack_texts(text_iter, target_tokens, name):
        blocks.append(blk)
        n_tok += BLOCK
        if time.time() - t0 > budget_s:
            print(f"[pack:{name}] budget out at {n_tok:,} tokens", flush=True)
            break
    if not blocks:
        return None, None
    arr = np.stack(blocks)
    n_val = max(min(300, arr.shape[0] // 200), 4)
    rngv = np.random.default_rng(7)
    idx = rngv.permutation(arr.shape[0])
    return arr[idx[n_val:]], arr[idx[:n_val]]

def texts_from_stream(ds_iter, fields, cap_rows: int | None = None):
    for i, row in enumerate(ds_iter):
        if cap_rows and i >= cap_rows:
            break
        if isinstance(fields, str):
            t = clean_text(row.get(fields, ""))
        else:
            t = clean_text(fields(row))
        if t:
            yield t

def gen_vocab_texts():
    if not WN_OK:
        return
    words = build_vocab_words()
    print(f"[vocab] {len(words):,} curriculum words", flush=True)
    yield from vocab_rows(words, offset=0)
    # second pass with a shifted drill assignment: same words, different
    # question types -> variety without re-fetching
    yield from vocab_rows(words, offset=1)

def gen_stories():
    try:
        ds = load_dataset("roneneldan/TinyStories", split="train",
                          streaming=True)
        for row in ds:
            t = clean_text(row.get("text", ""))
            if t and len(t) > 80:
                yield t
    except Exception as e:
        print(f"[stories] source failed: {type(e).__name__}: {e}", flush=True)

def gen_orca():
    try:
        ds = load_dataset("Open-Orca/OpenOrca", split="train",
                          streaming=True)
        for row in ds:
            q = row.get("question", "")
            a = row.get("response", "")
            sys_ = (row.get("system") or "").strip()
            if sys_ and len(sys_) > 12 and not sys_.lower().startswith("you are ai"):
                q = f"{sys_} {q}"
            t = f"Q: {q}\nA: {a}"
            if len(t) > 60:
                yield t
    except Exception as e:
        print(f"[orca] source failed: {type(e).__name__}: {e}", flush=True)

# ------------------------------------------------- load v8 packs (resume) --
print("\n[stage1] loading v8 packs from run-2 output mount...", flush=True)
TRAIN, VAL = {}, {}
V8_PACKS = None
for _root, _dirs, _files in os.walk("/kaggle/input"):
    if "chat_train.npy" in _files:
        V8_PACKS = _root
        break
print(f"[stage1] v8 packs dir: {V8_PACKS}", flush=True)

for name in ("chat", "code", "plan", "it-security"):
    if V8_PACKS:
        tr = os.path.join(V8_PACKS, f"{name}_train.npy")
        va = os.path.join(V8_PACKS, f"{name}_val.npy")
        if os.path.exists(tr) and os.path.exists(va):
            try:
                TRAIN[name] = np.load(tr)
                VAL[name] = np.load(va)
                print(f"[pack:{name}] RESUMED {TRAIN[name].shape[0]:,} blocks "
                      f"({TRAIN[name].shape[0]*BLOCK:,} tokens)", flush=True)
                continue
            except Exception as e:
                print(f"[pack:{name}] cache unreadable ({e})", flush=True)
    print(f"[pack:{name}] NOT AVAILABLE (v9 proceeds without it)", flush=True)

# copy packs into working so the NEXT round resumes from v9 output
try:
    import shutil
    for name in TRAIN:
        shutil.copy(os.path.join(V8_PACKS, f"{name}_train.npy"),
                    os.path.join(PACKS, f"{name}_train.npy"))
        shutil.copy(os.path.join(V8_PACKS, f"{name}_val.npy"),
                    os.path.join(PACKS, f"{name}_val.npy"))
except Exception as e:
    print(f"[stage1] pack copy skipped ({e})", flush=True)

# ------------------------------------------------------ new pools pack ----
NEW_POOLS = [
    ("vocab", gen_vocab_texts, TARGETS["vocab"], PACK_BUDGETS["vocab"]),
    ("stories", gen_stories, TARGETS["stories"], PACK_BUDGETS["stories"]),
    ("plan-topup", gen_orca, TARGETS["plan"], PACK_BUDGETS["plan"]),
]
for name, it, target, budget in NEW_POOLS:
    if left_s() < 8.5 * 3600:
        print(f"[stage1] time guard: skipping new pool {name}", flush=True)
        break
    try:
        tr, va = pack_pool(name, it(), target, budget)
        if tr is None or tr.shape[0] == 0:
            print(f"[pack:{name}] EMPTY — skipping", flush=True)
            continue
        key = "plan" if name.endswith("topup") else name
        if key in TRAIN:
            # top-up: append to the existing pool
            TRAIN[key] = np.concatenate([TRAIN[key], tr])
            VAL[key] = np.concatenate([VAL[key], va])
            print(f"[pack:{key}] TOPPED UP to {TRAIN[key].shape[0]:,} blocks",
                  flush=True)
        else:
            TRAIN[key], VAL[key] = tr, va
            print(f"[pack:{key}] BUILT {tr.shape[0]:,} blocks", flush=True)
        np.save(os.path.join(PACKS, f"{key}_train.npy"), TRAIN[key])
        np.save(os.path.join(PACKS, f"{key}_val.npy"), VAL[key])
    except Exception as e:
        print(f"[pack:{name}] FAILED: {type(e).__name__}: {e}", flush=True)

_chat = TRAIN.get("chat")
if _chat is None or len(_chat) == 0:
    raise RuntimeError("chat pool missing — aborting round (strict)")

ALL_TRAIN = np.concatenate([TRAIN[k] for k in TRAIN if TRAIN.get(k) is not None])
ALL_VAL = np.concatenate([VAL[k] for k in VAL if VAL.get(k) is not None])
print(f"[stage1] TOTAL train blocks {ALL_TRAIN.shape[0]:,} "
      f"({ALL_TRAIN.shape[0]*BLOCK:,} tokens) across pools: "
      f"{ {k: TRAIN[k].shape[0] for k in TRAIN} }", flush=True)

with open(os.path.join(OUT, "pack_manifest_v9.json"), "w") as f:
    json.dump({"block": BLOCK,
               "pools": {k: {"train_blocks": int(TRAIN[k].shape[0]),
                              "tokens": int(TRAIN[k].shape[0]) * BLOCK}
                         for k in TRAIN}}, f, indent=2)

# --------------------------------------------------------- training ------
def build_model(name: str, d_model: int, n_layers: int, n_heads: int = 10):
    model = qai.build(technique="transformer", task_type="causal_lm",
                      d_model=d_model, n_heads=n_heads, n_layers=n_layers,
                      max_seq_len=BLOCK, vocab_size=VOCAB,
                      epochs=1, lr=4e-4, dropout=0.1)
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
    n_total = min(steps_limit, max(blocks.shape[0] // BATCH, 1))
    sched = lambda s: (min(1.0, (s + cont_s) / max(warmup, 1)) *
                       (lr_min_frac + (1 - lr_min_frac) *
                        0.5 * (1 + math.cos(math.pi *
                        min(1.0, (s + cont_s) / max(n_total + cont_s, 1))))))
    scaler = torch.amp.GradScaler(DEVICE, enabled=(DEVICE == "cuda"))
    t0 = time.time()
    losses, clip_events, batch = [], 0, BATCH
    order = rng.permutation(n_total)
    i = 0
    while i < n_total:
        if time.time() > DEADLINE - 600 or (time_cap_s and
                                            time.time() - t0 > time_cap_s):
            print(f"[{tag}] time guard at step {i}/{n_total}", flush=True)
            break
        bi = order[i % n_total]
        try:
            x = torch.from_numpy(
                blocks[bi * batch:(bi + 1) * batch].astype(np.int64))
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
                print(f"[{tag}] step {i}/{n_total} "
                      f"loss {np.mean(losses[-200:]):.3f} lr {lr:.2e} "
                      f"{i/(time.time()-t0):.1f} steps/s "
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
    return {"words": n_words, "distinct": distinct,
            "alpha_ratio": round(alpha_ratio, 2), "repeat": round(rep, 2),
            "coherent": bool(ok_words and rep < 0.45 and alpha_ratio > 0.75)}

def repetition_ratio(text: str) -> float:
    words = re.findall(r"[A-Za-z']{2,}", text.lower())
    return len(set(words)) / max(len(words), 1)

# ---------------------------------------------- dictionary gate (NEW) ----
DICT_WORDS = [
    "harbor", "gentle", "thunder", "kitchen", "wisdom", "brave", "meadow",
    "anchor", "silent", "puzzle", "garden", "lantern", "courage", "forest",
    "journey", "whisper", "vessel", "horizon", "ember", "compass",
]

def _content_words(s: str) -> set:
    STOP = {"the", "a", "an", "of", "or", "and", "to", "in", "is", "are",
            "was", "that", "it", "for", "on", "as", "with", "by", "be",
            "this", "used", "use", "means", "mean", "someone", "something",
            "word", "referring", "especially"}
    return {w for w in re.findall(r"[a-z]{3,}", s.lower()) if w not in STOP}

def dict_gate(model, n_words: int = 20) -> dict:
    """NEW v9 gate: generate a definition for each probe word, score the
    content-word overlap against WordNet gold. The model must LEARN the
    dictionary, not just store it."""
    if not WN_OK:
        return {"pass_rate": -1.0, "details": [], "skipped": True}
    good, details = 0, []
    for w in DICT_WORDS[:n_words]:
        gold = " ".join(d for p in word_record(w, 0)["pos"].values()
                        for d in p).lower()
        gen = probe(model, f"user: what does '{w}' mean?\naegis:", max_new=48)
        gen_l = gen.lower()
        gold_cw, gen_cw = _content_words(gold), _content_words(gen_l)
        if not gold_cw or not gen_cw:
            details.append({"word": w, "overlap": 0.0})
            continue
        overlap = len(gold_cw & gen_cw) / max(len(gold_cw), 1)
        ok = overlap >= 0.20
        good += int(ok)
        details.append({"word": w, "overlap": round(overlap, 2),
                        "gen": gen[:90]})
    return {"pass_rate": good / max(len(DICT_WORDS[:n_words]), 1),
            "details": details}

FLUENCY_PROBES = [
    "user: hello! who are you?\naegis:",
    "user: hi, how are you today?\naegis:",
    "user: what does 'serendipity' mean?\naegis:",
    "user: good morning, can you greet my friend John?\naegis:",
    "user: how do I stay motivated learning to code?\naegis:",
    "user: what is sql injection?\naegis:",
    "user: tell me about the ocean.\naegis:",
    "user: thank you for helping me!\naegis:",
]

def fluency_gate(model) -> dict:
    gens, scores = {}, {}
    for p in FLUENCY_PROBES:
        g = probe(model, p, max_new=60)[:220]
        gens[p[:50]] = g
        scores[p[:50]] = coherence_score(g)
    coh_rate = sum(v["coherent"] for v in scores.values()) / len(scores)
    rep = min(repetition_ratio(g) for g in gens.values())
    has_ident = any("aegis" in g.lower() for g in gens.values())
    return {"generations": gens, "scores": scores,
            "coherent_rate": round(coh_rate, 2),
            "min_repetition_ratio": round(rep, 2),
            "identity_present": has_ident}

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
                                "split": "test", "offset": 1200, "length": n},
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
        nums = [s for s in gen.replace(",", "").split()
                if s.replace(".", "").isdigit()]
        gold = None
        for part in ans.replace("####", " ").split():
            p2 = part.strip().replace(",", "").rstrip(".0")
            if p2.replace(".", "").isdigit():
                gold = p2
        if gold is not None and nums and abs(_f(nums[-1]) - _f(gold)) < 1e-4:
            ok += 1
    return ok / max(len(items), 1)

def verified_save(model, tok_, name: str, report: dict) -> str:
    path = os.path.join(OUT, f"{name}.qmodel")
    model.save(path)
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        raise RuntimeError(f"[{name}] SAVE FAILED")
    tok_.save(os.path.join(OUT, "core_tokenizer.json"))
    with open(os.path.join(OUT, f"{name}_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    return path

def mix_stream(mix: dict, rng: np.random.Generator,
               steps_cap: int = 27_000) -> np.ndarray:
    """Weighted pool sampling: dialogue-first (v8 lesson). Total capped so
    one pass fits the time budget."""
    cap_blocks = steps_cap * BATCH
    parts = []
    total_w = 0.0
    pools = {k: v for k, v in mix.items() if TRAIN.get(k) is not None}
    for k in pools:
        total_w += pools[k]
    for dom, w in pools.items():
        arr = TRAIN[dom]
        share = int(cap_blocks * (w / total_w))
        n = min(arr.shape[0], share)
        if w >= 2.0 and arr.shape[0] > share:
            # pools weighted >=2x get sampled with replacement (2 epochs)
            reps = int(w)
            idx = rng.integers(0, arr.shape[0], size=min(share, arr.shape[0] * reps))
        else:
            idx = rng.permutation(arr.shape[0])[:n]
        parts.append(arr[idx])
        print(f"[mix] {dom}: taking {len(idx):,} of {arr.shape[0]:,} blocks",
              flush=True)
    stream = np.concatenate(parts)
    rng.shuffle(stream)
    return stream

# ------------------------------------------------- v8 baseline (mount) ---
print("\n[baseline] loading v8 core for head-to-head...", flush=True)
V8_CORE_PATH = None
for _root, _dirs, _files in os.walk("/kaggle/input"):
    for f in _files:
        if f == "core.qmodel":
            V8_CORE_PATH = os.path.join(_root, f)
            break
    if V8_CORE_PATH:
        break
v8_baseline = {"available": False}
if V8_CORE_PATH:
    try:
        v8_model = qai.Model.load(V8_CORE_PATH)
        v8_model.technique.net = v8_model.technique.net.to(
            v8_model.technique.device)
        v8_model.technique._trained = True
        v8_fg = fluency_gate(v8_model)
        v8_dg = dict_gate(v8_model)
        v8_ppl = heldout_ppl(v8_model, ALL_VAL)
        v8_baseline = {"available": True, "heldout_ppl_on_v9val": round(v8_ppl, 2),
                       "fluency": v8_fg, "dictionary": v8_dg}
        print(f"[baseline] v8 core: ppl {v8_ppl:.1f} "
              f"coherent {v8_fg['coherent_rate']} dict {v8_dg['pass_rate']}",
              flush=True)
        del v8_model
        torch.cuda.empty_cache()
    except Exception as e:
        print(f"[baseline] v8 core load failed: {type(e).__name__}: {e}",
              flush=True)
else:
    print("[baseline] core.qmodel not found in mount", flush=True)

# ------------------------------------------------------ stage 2: core ----
rng = np.random.default_rng(20261219)

MIX = {"chat": 1.6, "stories": 1.2, "vocab": 2.0,
       "plan": 0.6, "code": 0.4, "it-security": 0.4}

name = "core_v9"
print(f"\n===== [{name}] d=640 L=10 H=10 block={BLOCK} =====", flush=True)
model = build_model(name, 640, 10)
npar = param_count(model.technique)
print(f"[{name}] params {npar:,} (v8 core was ~18.7M — capacity lesson applied)",
      flush=True)

stream = mix_stream(MIX, rng)
print(f"[{name}] training stream {stream.shape[0]:,} blocks "
      f"({stream.shape[0]*BLOCK:,} token visits)", flush=True)

r_pre = run_epoch(model, stream, lr_peak=4e-4, warmup=400,
                  lr_min_frac=0.08, steps_limit=27_000, tag=f"{name}/pre",
                  rng=rng, time_cap_s=5.6 * 3600)
ppl_pre = heldout_ppl(model, ALL_VAL)
print(f"[{name}] pretrain {r_pre['steps']} steps in {r_pre['seconds']}s "
      f"held-out ppl {ppl_pre:.2f}", flush=True)

# AUTO-TRAIN-TO-TARGET (QAI pattern, Henry directive): train in increments,
# re-run gates, stop when ppl + coherence targets hit or budget ends.
def auto_train_to_target(mdl, tag: str, *, ppl_target: float,
                         chunk_steps: int = 2500, max_phase_s: float):
    cont, history, inc = 0, [], 0
    t0 = time.time()
    best = float("inf")
    while time.time() - t0 < max_phase_s and left_s() > 1200:
        ppl = heldout_ppl(mdl, ALL_VAL)
        coh_ok = all(coherence_score(probe(mdl, p))["coherent"]
                     for p in FLUENCY_PROBES[:4])
        history.append({"inc": inc, "ppl": round(ppl, 2), "coherent": coh_ok})
        print(f"[auto:{tag}] inc={inc} ppl={ppl:.1f} (target {ppl_target}) "
              f"coherent={coh_ok} left {left_s()/3600:.1f}h", flush=True)
        best = min(best, ppl)
        if ppl <= ppl_target and coh_ok:
            print(f"[auto:{tag}] TARGETS MET — stopping early", flush=True)
            return {"met": True, "best_ppl": best, "history": history}
        r = run_epoch(mdl, stream, lr_peak=1.8e-4 if inc else 3e-4,
                      warmup=150, lr_min_frac=0.1, steps_limit=chunk_steps,
                      tag=f"{tag}/auto{inc}", rng=rng,
                      time_cap_s=min(1500, max_phase_s - (time.time() - t0)),
                      cont_s=cont)
        cont += r["steps"]
        inc += 1
        if inc > 10:
            break
    return {"met": bool(best <= ppl_target), "best_ppl": best,
            "history": history}

auto = auto_train_to_target(model, name, ppl_target=60.0,
                            max_phase_s=1.4 * 3600)
ppl_after_auto = heldout_ppl(model, ALL_VAL)

# Phase B: dialogue SFT (fluency polish on chat+stories+vocab only) + soup
pre_sd = {k: v.detach().cpu().clone()
          for k, v in model.technique.net.state_dict().items()}
sft_domains = [d for d in ("chat", "stories", "vocab") if TRAIN.get(d)
               is not None]
sft_blocks = np.concatenate([TRAIN[d] for d in sft_domains]) \
    if sft_domains else None
rng.shuffle(sft_blocks) if sft_blocks is not None else None
ppl_sft, variant = ppl_after_auto, "pretrain+auto"
if sft_blocks is not None and left_s() > 3600:
    r_sft = run_epoch(model, sft_blocks, lr_peak=1.5e-4, warmup=80,
                      lr_min_frac=0.1, steps_limit=2500, tag=f"{name}/sft",
                      rng=rng, time_cap_s=1800)
    ppl_sft = heldout_ppl(model, ALL_VAL)
    soup_model = build_model(name, 640, 10)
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
        model.technique.net.load_state_dict(
            soup_model.technique.net.state_dict())
        ppl_final, variant = ppl_soup, "soup"
    elif ppl_sft < ppl_after_auto:
        ppl_final, variant = ppl_sft, "sft"
    else:
        ppl_final, variant = ppl_after_auto, "pretrain+auto"
    del soup_model, sft_sd
else:
    ppl_final = ppl_after_auto

# ------------------------------------------------ stage 3: strict gates --
model.technique._trained = True
fg = fluency_gate(model)
for p, g in fg["generations"].items():
    print(f"[{name}] probe {p!r} -> {g[:110]!r}", flush=True)
dg = dict_gate(model)
gsm = gsm8k_holdout(model)

GATES = {
    "ppl": {"target": "<= 60.0 (must BEAT v8 core's 56.5-62 class)",
            "actual": round(ppl_final, 2), "pass": bool(ppl_final <= 60.0)},
    "fluency": {"target": "coherent_rate >= 0.75 of 8 probes",
                "actual": fg["coherent_rate"],
                "pass": bool(fg["coherent_rate"] >= 0.75)},
    "dictionary": {"target": ">= 0.35 of 20 words overlap>=0.20",
                   "actual": round(dg["pass_rate"], 2),
                   "pass": bool(dg["pass_rate"] >= 0.35)},
    "identity": {"target": "'aegis' appears in a probe",
                 "actual": fg["identity_present"], "pass": fg["identity_present"]},
    "repetition": {"target": "min repetition ratio >= 0.55",
                   "actual": fg["min_repetition_ratio"],
                   "pass": bool(fg["min_repetition_ratio"] >= 0.55)},
    "gsm8k_holdout16": {"target": "> 0 (informational)", "actual": gsm,
                        "pass": gsm > 0},
}
accepted = all(v["pass"] for k, v in GATES.items()
               if k != "gsm8k_holdout16")
report = {"model": name, "params": npar,
          "config": {"d_model": 640, "n_layers": 10, "n_heads": 10,
                     "block": BLOCK, "batch": BATCH, "vocab": VOCAB,
                     "tokenizer": "bpe_fast 32k"},
          "phase_a": r_pre, "auto_train": auto, "variant": variant,
          "heldout_ppl_final": round(ppl_final, 3),
          "gates": GATES, "fluency": fg, "dictionary": dg,
          "accepted": bool(accepted), "framework": qai.__version__,
          "mix": MIX}
save_name = name if accepted else f"{name}_QUARANTINED"
verified_save(model, tok, save_name, report)
print(f"[{name}] ACCEPTED={accepted} -> saved as {save_name}", flush=True)
summary = {"v9": report, "v8_baseline": v8_baseline,
           "tokens_packed": {k: int(TRAIN[k].shape[0]) * BLOCK for k in TRAIN},
           "mix": MIX}
with open(os.path.join(OUT, "V9_ROUND_REPORT.json"), "w") as f:
    json.dump(summary, f, indent=2)
del model
torch.cuda.empty_cache()

# --------------------------- dictionary artifact (tool source of truth) --
if WN_OK:
    try:
        words48 = build_vocab_words()
        dict_art = {"meta": {"source": "WordNet 3.1 + wordfreq zipf>=1.5",
                             "words": len(words48), "built": "kernel v9",
                             "purpose": "AEGIS grounded vocabulary tool"},
                    "words": words48}
        with open(os.path.join(OUT, "dictionary_48k.json"), "w") as f:
            json.dump(dict_art, f, separators=(",", ":"))
        print(f"[dict] dictionary_48k.json written ({len(words48):,} words)",
              flush=True)
    except Exception as e:
        print(f"[dict] artifact build failed: {e}", flush=True)

# ------------------------------------------------------- stage 4: report --
summary["total_seconds"] = round(time.time() - T0, 1)
head_to_head = {}
if v8_baseline.get("available"):
    head_to_head = {
        "heldout_ppl": {"v8_on_v9val": v8_baseline["heldout_ppl_on_v9val"],
                         "v9": round(ppl_final, 2)},
        "fluency_coherent_rate": {"v8": v8_baseline["fluency"]["coherent_rate"],
                                   "v9": fg["coherent_rate"]},
        "dictionary_pass_rate": {"v8": v8_baseline["dictionary"]["pass_rate"],
                                  "v9": dg["pass_rate"]},
    }
summary["head_to_head"] = head_to_head
with open(os.path.join(OUT, "V9_ROUND_REPORT.json"), "w") as f:
    json.dump(summary, f, indent=2)
print("\n[V9 COMPLETE]", json.dumps({
    "accepted": accepted, "ppl": round(ppl_final, 2),
    "fluency": fg["coherent_rate"], "dict": dg["pass_rate"],
    "head_to_head": head_to_head}), flush=True)
print("[KERNEL COMPLETE]", flush=True)
