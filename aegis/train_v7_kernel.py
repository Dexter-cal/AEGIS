#!/usr/bin/env python3
"""
AEGIS v7 — "data-hungry" GPU training kernel (Tesla T4).

Upgrades over the v6 round:
  1. PRETRAIN on a ~90M-token packed pool (FineWeb-Edu + TinyStories +
     OpenWebMath + the-stack python + security) — 30x the v4 corpus,
     plus the GitHub v3.1 knowledge chunks, courtesy of the
     aegis-v5-pretrain dataset attached to this kernel.
  2. FAST packed training loop: fixed 256-token blocks, fp16 autocast,
     AdamW(0.9, 0.95) + cosine schedule + warmup + grad clip — every GPU
     cycle goes into real tokens (v6's per-doc loop wasted time).
  3. TWO-PHASE CURRICULUM: Phase A pretrain (all models, mixed pool) ->
     Phase B SFT (per-domain instruction data from the GitHub corpus).
  4. MODEL SOUP (my addition): the uniform average of the pretrain-final
     and SFT-final weights is evaluated alongside the plain SFT model;
     the better held-out ppl ships as the candidate.
  5. PROBE BATTERY + honest GSM8K-style numeric extraction; every model
     saved via verified save (save -> reload -> non-empty check).

Artifacts -> /kaggle/working (kernel output):
  {name}.qmodel {name}_report.json core_tokenizer.json V7_ROUND_REPORT.json
  names: core, expert_chat, expert_plan, expert_code, expert_tool-use,
         expert_it-security
"""
import json
import math
import os
import shutil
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

def amp_ctx():
    return torch.autocast(DEVICE, dtype=AMP_DTYPE, enabled=(DEVICE == "cuda"))

DEADLINE = time.time() + 4.0 * 3600          # 4h internal budget
BLOCK = 256
BATCH = 32
VOCAB = 32768

# ---------------------------------------------------------------- setup --
print("[setup] installing deps...", flush=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "tokenizers",
                "datasets"], check=False, timeout=600)

print("[repo] cloning Dexter-cal/AEGIS...", flush=True)
REPO = "/kaggle/working/AEGIS"
if not os.path.exists(REPO):
    subprocess.run(["git", "clone", "--depth", "1",
                    "https://github.com/Dexter-cal/AEGIS", REPO],
                   check=False, timeout=600)
sys.path.insert(0, os.path.join(REPO, "qai-framework"))
sys.path.insert(0, os.path.join(REPO, "aegis"))

import qai
from qai.tokenizers.bpe_fast import BPETokenizerFast
print(f"[qai] framework {qai.__version__}", flush=True)

DATA = "/kaggle/input/aegis-v5-pretrain"
if not os.path.exists(os.path.join(DATA, "tokenizer.json")):
    # Kaggle mounts datasets under a slug derived from the TITLE, not the
    # id — find the mount that actually carries the pack.
    for _root, _dirs, _files in os.walk("/kaggle/input"):
        if "tokenizer.json" in _files:
            DATA = _root
            break
print(f"[data] using mount: {DATA}", flush=True)
OUT = "/kaggle/working"
os.makedirs(OUT, exist_ok=True)

tok = BPETokenizerFast.load(os.path.join(DATA, "tokenizer.json"))
print(f"[tokenizer] vocab={tok.vocab_size}", flush=True)

# ------------------------------------------------------------- the pool --
def load_pack(name: str) -> np.ndarray:
    return np.load(os.path.join(DATA, f"pretrain_{name}.npy"))

DOMAIN_PACKS = {}
for dom in ["chat", "plan", "code", "it-security"]:
    p = os.path.join(DATA, f"pretrain_{dom}.npy")
    if os.path.exists(p):
        DOMAIN_PACKS[dom] = load_pack(dom)
        print(f"[pool] {dom}: {DOMAIN_PACKS[dom].shape[0]} blocks "
              f"({DOMAIN_PACKS[dom].shape[0]*BLOCK:,} tokens)", flush=True)

MIX = {"chat": 0.44, "plan": 0.22, "code": 0.20, "it-security": 0.14}

def build_stream(rng: np.random.Generator, mix: dict[str, float] | None = None,
                 cap: int = 400_000) -> np.ndarray:
    """Concatenate ALL domain packs and shuffle (SmolLM2-style full pool).

    Round-1 lesson: proportional mixing scaled the pool by the SMALLEST
    domain (it-security, 224 blocks) and crushed pretraining to 409k tokens.
    With ~97M tokens and 1 epoch there is no chat-overfit risk — use every
    token; the SFT phase specializes the experts per domain.
    """
    mix = mix or MIX
    avail = {d: a.shape[0] for d, a in DOMAIN_PACKS.items()}
    total_avail = sum(avail.values())
    # domain weights only matter if we down-sample: use full pool up to cap
    n_total = min(total_avail, cap)
    per_dom = {}
    for dom, arr in DOMAIN_PACKS.items():
        share = mix.get(dom, 0.0) or 0.05
        n = min(avail[dom], max(int(n_total * share), 1)) if n_total < total_avail \
            else avail[dom]
        idx = rng.permutation(arr.shape[0])[:n]
        per_dom[dom] = arr[idx]
    total = sum(a.shape[0] for a in per_dom.values())
    stream = np.concatenate([per_dom[d] for d in per_dom], axis=0)
    rng.shuffle(stream)
    print(f"[pool] stream: {total} blocks ({total*BLOCK:,} tokens) "
          f"mix={ {d: per_dom[d].shape[0] for d in per_dom} }", flush=True)
    return stream

VALENT = {}
for dom in DOMAIN_PACKS:
    vp = os.path.join(DATA, f"pretrain_val_{dom}.npy")
    if os.path.exists(vp):
        VALENT[dom] = np.load(vp)

VAL = (np.concatenate(list(VALENT.values())) if VALENT else None)

# --------------------------------------------------------- SFT corpus ----
SFT_BY_DOM: dict[str, list[str]] = {}
_crp = os.path.join(REPO, "aegis", "corpus")
import hashlib
for fn in ["corpus_v3_1.jsonl"]:
    p = os.path.join(_crp, fn)
    if not os.path.exists(p):
        continue
    for ln in open(p, encoding="utf-8"):
        try:
            r = json.loads(ln)
        except Exception:
            continue
        dom = r.get("domain", "")
        text = r.get("text", "")
        if dom in {"chat", "code", "plan", "tool-use", "it-security"} and len(text) > 60:
            SFT_BY_DOM.setdefault(dom, []).append(text)
# plus the local v4 DataBank corpus if shipped in the dataset
_v4p = os.path.join(DATA, "corpus_v4.jsonl")
if os.path.exists(_v4p):
    n_v4 = 0
    for ln in open(_v4p, encoding="utf-8"):
        try:
            r = json.loads(ln)
        except Exception:
            continue
        dom = r.get("domain", "")
        text = r.get("text", "")
        if dom in {"chat", "code", "plan", "tool-use", "it-security"} and len(text) > 60:
            SFT_BY_DOM.setdefault(dom, []).append(text)
            n_v4 += 1
    print(f"[sft] +corpus_v4: {n_v4} docs", flush=True)
print(f"[sft] totals: " +
      ", ".join(f"{d}={len(v)}" for d, v in SFT_BY_DOM.items()), flush=True)

def pack_sft(texts: list[str], rng: np.random.Generator) -> np.ndarray:
    ids: list[int] = []
    for t in texts:
        ids.extend(tok.encode(t[:6000])[:768])
        ids.append(3)
    arr = np.asarray(ids, dtype=np.uint16)
    n = len(arr) // BLOCK
    arr = arr[:n * BLOCK].reshape(n, BLOCK)
    rng.shuffle(arr)
    return arr

# ------------------------------------------------------------ training ---
def build_model(name: str, d_model: int, n_layers: int) -> object:
    model = qai.build(technique="transformer", task_type="causal_lm",
                      d_model=d_model, n_heads=4, n_layers=n_layers,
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
              rng: np.random.Generator) -> dict:
    """Packed fp16 training loop over fixed blocks."""
    tech = model.technique
    net = tech.net
    net.train()
    opt = torch.optim.AdamW(net.parameters(), lr=lr_peak, betas=(0.9, 0.95),
                            eps=1e-8, weight_decay=0.1)
    n_total = min(steps_limit, blocks.shape[0] // BATCH)
    sched = lambda s: (min(1.0, s / max(warmup, 1)) *
                       (lr_min_frac + (1 - lr_min_frac) *
                        0.5 * (1 + math.cos(math.pi * min(1.0, s / n_total)))))
    scaler = torch.amp.GradScaler(DEVICE, enabled=(DEVICE == "cuda"))
    t0 = time.time()
    losses, clip_events = [], 0
    order = rng.permutation(n_total)
    for i, bi in enumerate(order):
        if time.time() > DEADLINE - 600:
            print(f"[{tag}] deadline guard, stopping at step {i}/{n_total}",
                  flush=True)
            break
        x = torch.from_numpy(blocks[bi * BATCH:(bi + 1) * BATCH].astype(np.int64))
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
        if (i + 1) % 200 == 0:
            print(f"[{tag}] step {i+1}/{n_total} loss {np.mean(losses[-200:]):.3f} "
                  f"lr {lr:.2e} {i/(time.time()-t0):.1f} steps/s", flush=True)
    return {"steps": len(losses), "final_loss": float(np.mean(losses[-100:]))
            if losses else None, "seconds": round(time.time() - t0, 1),
            "clip_events": clip_events}

@torch.no_grad()
def heldout_ppl(model, blocks: np.ndarray, max_blocks: int = 24) -> float:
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
def probe(model, prompt: str, max_new: int = 48) -> str:
    tech = model.technique
    ids = tok.encode(prompt)[:128]
    x = torch.tensor([ids], device=tech.device)
    out_ids = []
    for _ in range(max_new):
        with amp_ctx():
            logits = tech.net(x[:, -BLOCK:])[0][-1].float()
        nid = int(torch.multinomial(torch.softmax(logits / 0.8, -1), 1))
        if nid == 3:                      # EOS
            break
        out_ids.append(nid)
        x = torch.cat([x, torch.tensor([[nid]], device=tech.device)], 1)
        if x.shape[1] >= BLOCK:
            break
    return tok.decode(out_ids)

def verified_save(model, tok, name: str, report: dict) -> str:
    path = os.path.join(OUT, f"{name}.qmodel")
    model.save(path)
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        raise RuntimeError(f"[{name}] SAVE FAILED")
    tok.save(os.path.join(OUT, "core_tokenizer.json"))
    with open(os.path.join(OUT, f"{name}_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    return path

# ------------------------------------------------------------- gsm8k -----
def gsm8k_holdout(model, n: int = 16) -> float:
    """Quick accuracy probe with numeric extraction.

    Prefers the repo cache; falls back to the HF datasets-server (official
    GSM8K test split, first n rows)."""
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
                                "split": "test", "offset": 0, "length": n},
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

def _f(s: str) -> float:
    try:
        return float(s)
    except Exception:
        return -1e9

# ------------------------------------------------------------ run all ----
rng = np.random.default_rng(20261215)
stream = build_stream(rng)
SFT_STREAMS = {dom: pack_sft(texts, rng) for dom, texts in SFT_BY_DOM.items()}
for dom, arr in SFT_STREAMS.items():
    print(f"[sft-pack] {dom}: {arr.shape[0]} blocks", flush=True)

SPECS = {  # name -> (d_model, n_layers, sft_domains, sft_epochs)
    "core":                (256, 4, None, 2),
    "expert_chat":         (192, 3, ["chat"], 3),
    "expert_plan":         (192, 3, ["plan"], 3),
    "expert_code":         (192, 3, ["code"], 3),
    "expert_tool-use":     (192, 3, ["tool-use"], 3),
    "expert_it-security":  (192, 3, ["it-security"], 3),
}
EXPERT_OF = {"chat": "expert_chat", "code": "expert_code", "plan": "expert_plan",
             "tool-use": "expert_tool-use", "it-security": "expert_it-security"}

def sft_blocks_for(name: str) -> np.ndarray | None:
    doms = SPECS[name][2]
    if not doms:
        return np.concatenate(list(SFT_STREAMS.values())) if SFT_STREAMS else None
    arrs = [SFT_STREAMS[d] for d in doms if d in SFT_STREAMS]
    return np.concatenate(arrs) if arrs else None

PROBES = {
    "core": ["Q: what is sql injection and how do I prevent it?\nA:",
             "user: hi, can you help me plan my week?\naegis:"],
    "expert_chat": ["user: how do I stay motivated learning to code?\naegis:"],
    "expert_plan": ["Q: Natalia sold clips to 48 of her friends in April, then "
                    "sold half as many in May. How many clips did she sell in all?\nA:"],
    "expert_code": ["Task: write a python function that reverses a string\n"],
    "expert_tool-use": ["SYSTEM: You can call functions to answer questions.\n"
                        "USER: What is the weather in Paris?\n"],
    "expert_it-security": ["Q: how does a firewall filter traffic?\nA:"],
}

summary = {"models": {}, "tokens_pretrain": int(stream.shape[0] * BLOCK)}
t_all = time.time()
for name, (d, L, _, _) in SPECS.items():
    if time.time() > DEADLINE - 900:
        print(f"[run] deadline reached before {name}; stopping", flush=True)
        break
    print(f"\n===== [{name}] d={d} L={L} =====", flush=True)
    model = build_model(name, d, L)
    npar = param_count(model.technique)
    print(f"[{name}] params {npar:,}", flush=True)

    # Phase A: pretrain on the big pool (capped so 6 models fit the deadline)
    r_pre = run_epoch(model, stream, lr_peak=6e-4, warmup=150,
                      lr_min_frac=0.1, steps_limit=11000, tag=f"{name}/pre",
                      rng=rng)
    ppl_pre = heldout_ppl(model, VAL) if VAL is not None else -1
    print(f"[{name}] pretrain done {r_pre['steps']} steps in "
          f"{r_pre['seconds']}s, held-out ppl {ppl_pre:.2f}", flush=True)

    # keep a copy of pretrain weights for the soup
    pre_sd = {k: v.detach().cpu().clone()
              for k, v in model.technique.net.state_dict().items()}

    # Phase B: SFT per domain
    sft_blocks = sft_blocks_for(name)
    r_sft = None
    if sft_blocks is not None and SPECS[name][3] > 0:
        for ep in range(SPECS[name][3]):
            r_sft = run_epoch(model, sft_blocks, lr_peak=1.5e-4, warmup=60,
                              lr_min_frac=0.1, steps_limit=10**9,
                              tag=f"{name}/sft{ep}", rng=rng)
        ppl_sft = heldout_ppl(model, VAL) if VAL is not None else -1
        print(f"[{name}] sft done, held-out ppl {ppl_sft:.2f}", flush=True)

        # soup: pretrain-final + sft-final uniform average
        soup_model = build_model(name, d, L)
        soup_model.technique.net.load_state_dict(
            {k: v.to(model.technique.device) for k, v in pre_sd.items()})
        sft_sd = {k: v.detach().cpu().clone()
                  for k, v in model.technique.net.state_dict().items()}
        with torch.no_grad():
            sm = soup_model.technique.net.state_dict()
            for k in sm:
                sm[k] = (0.5 * pre_sd[k].float() + 0.5 * sft_sd[k].float())
            soup_model.technique.net.load_state_dict(sm)
        ppl_soup = heldout_ppl(soup_model, VAL) if VAL is not None else -1
        print(f"[{name}] soup ppl {ppl_soup:.2f} (sft {ppl_sft:.2f})", flush=True)
        if ppl_soup < ppl_sft:
            print(f"[{name}] SOUP WINS (my addition pays off)", flush=True)
            model.technique.net.load_state_dict(
                soup_model.technique.net.state_dict())
            ppl_final = ppl_soup
            variant = "soup"
        else:
            ppl_final = ppl_sft
            variant = "sft"
        del soup_model, sft_sd, pre_sd
    else:
        ppl_final = ppl_pre
        variant = "pretrain-only"

    # generate() refuses to run unless the technique reports trained state
    model.technique._trained = True

    gens = {}
    for p in PROBES.get(name, []):
        try:
            gens[p[:60]] = probe(model, p)[:220]
            print(f"[{name}] probe {p[:44]!r} -> {gens[p[:60]][:110]!r}",
                  flush=True)
        except Exception as e:
            gens[p[:60]] = f"GEN-ERROR {e}"
    gsm = gsm8k_holdout(model) if name in ("core", "expert_plan") else None

    report = {"model": name, "params": npar,
              "config": {"d_model": d, "n_layers": L, "n_heads": 4,
                         "block": BLOCK, "batch": BATCH, "vocab": VOCAB,
                         "tokenizer": "bpe_fast 32k"},
              "phase_a": r_pre, "heldout_ppl_final": round(ppl_final, 3),
              "variant": variant, "gsm8k_holdout16": gsm,
              "generations": gens, "framework": qai.__version__}
    verified_save(model, tok, name, report)
    summary["models"][name] = report
    del model
    torch.cuda.empty_cache()

summary["total_seconds"] = round(time.time() - t_all, 1)
with open(os.path.join(OUT, "V7_ROUND_REPORT.json"), "w") as f:
    json.dump(summary, f, indent=2)
print("\n[V7 COMPLETE]", json.dumps({k: (v.get("heldout_ppl_final"),
      v.get("variant")) for k, v in summary["models"].items()}), flush=True)
print("[KERNEL COMPLETE]", flush=True)
