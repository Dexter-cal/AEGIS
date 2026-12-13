#!/usr/bin/env python3
"""
AEGIS v2 trainer — trains the core + the three MoE experts on corpus v2.

Fixes the v1 trainer bugs (see BUGS.md BUG-003):
  * one EPOCHS constant used for build, print and report (no drift)
  * every model save is VERIFIED (file exists, non-empty, reloads)

Models:
  core   AEGIS-2   d_model=192, 3 layers, all four domains   (the generalist)
  expert code     d_model=128, 2 layers, code domain         (the coder)
  expert chat     d_model=128, 2 layers, chat domain         (the conversationalist)
  expert plan     d_model=128, 2 layers, plan domain         (the planner/reasoner)
  expert itsec    d_model=128, 2 layers, it-security domain  (the security analyst)

One shared WordTokenizer (v2) for all models -> consistent routing input.
"""

import json
import os
import sys
import time

import numpy as np

FRAMEWORK_DIR = "/home/z/my-project/qai-framework"
if FRAMEWORK_DIR not in sys.path:
    sys.path.insert(0, FRAMEWORK_DIR)

import torch
torch.set_num_threads(2)

import qai
from qai.tokenizers import WordTokenizer

AEGIS_DIR = "/home/z/my-project/aegis"
CORPUS_DIR = os.path.join(AEGIS_DIR, "corpus")
ARTIFACTS_DIR = os.path.join(AEGIS_DIR, "artifacts", "v2")
os.makedirs(ARTIFACTS_DIR, exist_ok=True)

EPOCHS = 5                    # single source of truth (BUG-003 fix)
MAX_SEQ_LEN = 128


def load_corpus() -> list[dict]:
    recs = []
    with open(os.path.join(CORPUS_DIR, "corpus_v2.jsonl"), encoding="utf-8") as f:
        for line in f:
            recs.append(json.loads(line))
    return recs


def perplexity(model, tokenizer, texts: list[str], max_docs: int = 40,
               max_len: int = 96) -> tuple[float, float]:
    """Honest held-out perplexity: exp(mean token NLL) over unseen docs."""
    net = model.technique.net
    net.eval()
    nll_total, n_tokens = 0.0, 0
    with torch.no_grad():
        for text in texts[:max_docs]:
            ids = tokenizer.encode(text)[: max_len + 1]
            if len(ids) < 8:
                continue
            x = torch.tensor([ids[:-1]], dtype=torch.long, device=model.technique.device)
            y = np.array(ids[1:])
            logits = net(x)[0].cpu().numpy()
            shifted = logits - logits.max(axis=-1, keepdims=True)
            logsumexp = np.log(np.exp(shifted).sum(axis=-1))
            logp = shifted[np.arange(len(y)), y] - logsumexp
            nll_total += float(-logp.sum())
            n_tokens += len(y)
    avg_nll = nll_total / max(n_tokens, 1)
    return float(np.exp(avg_nll)), avg_nll


def verified_save(model, tokenizer, name: str, report: dict) -> str:
    """Save with verification — the v1 run silently lost its model file."""
    tok_path = tokenizer.save(os.path.join(ARTIFACTS_DIR, f"{name}_tokenizer.json"))
    model_path = model.save(os.path.join(ARTIFACTS_DIR, f"{name}.qmodel"))
    if not os.path.exists(model_path) or os.path.getsize(model_path) == 0:
        raise RuntimeError(f"[{name}] SAVE FAILED — file missing or empty: {model_path}")
    # reload check
    try:
        reloaded = qai.load_model(model_path)
        if reloaded is None:
            raise RuntimeError("load_model returned None")
    except Exception as e:
        raise RuntimeError(f"[{name}] RELOAD FAILED after save: {e}")
    with open(os.path.join(ARTIFACTS_DIR, f"{name}_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(f"[{name}] saved+reloaded OK -> {model_path} "
          f"({os.path.getsize(model_path)/1e6:.1f} MB)")
    return model_path


def train_one(name: str, docs: list[str], d_model: int, n_layers: int,
              tok, hold_docs: list[str], prompts: list[str]) -> dict:
    print(f"\n=== [{name}] training: {len(docs)} docs, "
          f"{sum(len(d) for d in docs):,} chars, d_model={d_model}, "
          f"layers={n_layers}, epochs={EPOCHS} ===")
    t1 = time.time()
    model = qai.build(
        technique="transformer",
        task_type="causal_lm",
        d_model=d_model,
        n_heads=4,
        n_layers=n_layers,
        max_seq_len=MAX_SEQ_LEN,
        epochs=EPOCHS,
        lr=3e-4,
        dropout=0.1,
    )
    model.train(docs, tokenizer=tok)
    train_s = time.time() - t1
    ppl, avg_nll = perplexity(model, tok, hold_docs)
    print(f"[{name}] held-out perplexity: {ppl:.1f} (NLL {avg_nll:.3f}) in {train_s:.0f}s")
    gens = {}
    for p in prompts:
        try:
            out = model.technique.generate(p, max_new_tokens=16, tokenizer=tok,
                                           temperature=0.8, top_k=40)
            gens[p] = out.strip()[:120]
            print(f"[{name}] gen {p!r} -> {out.strip()[:90]!r}")
        except Exception as e:
            gens[p] = f"GEN-ERROR: {e}"
    report = {
        "model": name, "technique": "transformer causal_lm",
        "config": {"d_model": d_model, "n_heads": 4, "n_layers": n_layers,
                   "max_seq_len": MAX_SEQ_LEN, "epochs": EPOCHS, "lr": 3e-4,
                   "dropout": 0.1},
        "tokenizer": "WordTokenizer(min_freq=2, max_vocab=12000) shared-v2",
        "vocab_size": int(tok.vocab_size),
        "docs": len(docs), "chars": int(sum(len(d) for d in docs)),
        "train_seconds": round(train_s, 1),
        "heldout_perplexity": round(ppl, 2),
        "heldout_avg_nll": round(avg_nll, 4),
        "generations": gens,
        "framework": f"QAI {qai.__version__}",
    }
    verified_save(model, tok, name, report)
    return {"model": model, "report": report}


def main() -> None:
    t0 = time.time()
    recs = load_corpus()
    texts_all = [r["text"] for r in recs]
    print(f"[train] corpus v2: {len(recs)} docs, {sum(len(t) for t in texts_all):,} chars")

    # shared tokenizer
    tok = WordTokenizer(lowercase=True, min_freq=2, max_vocab=12000)
    tok.fit(texts_all)
    print(f"[train] shared tokenizer vocab: {tok.vocab_size}")

    # held-out split shared across models (same rng seed -> comparable)
    rng = np.random.RandomState(42)
    order = rng.permutation(len(texts_all))
    n_hold = max(30, int(len(texts_all) * 0.08))
    hold_set = set(order[:n_hold].tolist())
    hold_all = [texts_all[i] for i in sorted(hold_set)]

    def domain_docs(domain: str) -> list[str]:
        return [r["text"] for i, r in enumerate(recs) if r["domain"] == domain
                and i not in hold_set]

    results = {}

    # ---- core (generalist, all domains) -------------------------------------
    core_docs = [t for i, t in enumerate(texts_all) if i not in hold_set]
    r = train_one("core", core_docs, 192, 3, tok, hold_all,
                  ["sql injection is", "a firewall filters", "Instruction: write a function that adds two numbers",
                   "USER: how do I keep my passwords safe"])
    results["core"] = r["report"]

    # ---- experts -------------------------------------------------------------
    for domain, prompts in [
        ("code", ["Task: write a python function to reverse a string",
                  "Instruction: create a function that checks if a number is even"]),
        ("chat", ["USER: how do I stay motivated learning to code"]),
        ("plan", ["Problem: Natalia sold clips to 48 of her friends in April",
                  "Goal: deploy a web service with HTTPS"]),
        ("it-security", ["A firewall filters", "SQL injection is"]),
    ]:
        docs = domain_docs(domain)
        if len(docs) < 20:
            print(f"[{domain}] too few docs ({len(docs)}), skipping")
            continue
        r = train_one(f"expert_{domain}", docs, 128, 2, tok, hold_all, prompts)
        results[f"expert_{domain}"] = r["report"]

    # ---- summary --------------------------------------------------------------
    summary = {k: {"heldout_perplexity": v["heldout_perplexity"],
                   "train_seconds": v["train_seconds"],
                   "chars": v["chars"]}
               for k, v in results.items()}
    with open(os.path.join(ARTIFACTS_DIR, "train_v2_summary.json"), "w") as f:
        json.dump({"epochs": EPOCHS, "models": results,
                   "total_seconds": round(time.time() - t0, 1)}, f, indent=2)
    print("\n[train] SUMMARY")
    for k, v in summary.items():
        print(f"  {k:16s} ppl={v['heldout_perplexity']:8.1f}  "
              f"{v['train_seconds']:7.1f}s  {v['chars']:,} chars")
    print(f"[train] total {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
