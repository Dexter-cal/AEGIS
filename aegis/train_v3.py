#!/usr/bin/env python3
"""
AEGIS v3 trainer — GROWTH round (corpus v3).

Changes vs train_v2:
  * PER-DOMAIN held-out perplexity for experts (v2 scored experts against the
    global hold, inflating expert ppl numbers) + global hold for core.
  * 5 domains: code / chat / plan / it-security / tool-use
  * benchmark-aligned probe prompts (Q:/Think step by step/Answer:)
  * saves to artifacts/v3 (v2 artifacts untouched, kept as rollback)
  * verified saves + reload checks (BUG-003 fix carried over)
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
ARTIFACTS_DIR = os.path.join(AEGIS_DIR, "artifacts", "v3")
os.makedirs(ARTIFACTS_DIR, exist_ok=True)

EPOCHS = 4
MAX_SEQ_LEN = 128

PROBES = {
    "core": ["sql injection is", "a firewall filters",
             "Q: Natalia sold clips to 48 of her friends in April and sold half "
             "as many in May. How many clips did she sell in all?",
             "Instruction: write a function that adds two numbers",
             "USER: how do I keep my passwords safe"],
    "code": ["Task: write a python function to reverse a string",
             "Instruction: write a javascript function that checks if a number is even"],
    "chat": ["USER: how do I stay motivated learning to code",
             "USER: what are good ways to practice a new language?"],
    "plan": ["Q: Natalia sold clips to 48 of her friends in April, then sold half "
             "as many in May. How many clips did she sell in all?",
             "Multi-hop question: Who was born first, Ada Lovelace or Alan Turing?"],
    "tool-use": ["SYSTEM: You are a helpful assistant with access to functions",
                 "USER: what's the weather in Nairobi"],
    "it-security": ["A firewall filters", "SQL injection is"],
}


def load_corpus() -> list[dict]:
    recs = []
    with open(os.path.join(CORPUS_DIR, "corpus_v3.jsonl"), encoding="utf-8") as f:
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
    tok_path = tokenizer.save(os.path.join(ARTIFACTS_DIR, f"{name}_tokenizer.json"))
    model_path = model.save(os.path.join(ARTIFACTS_DIR, f"{name}.qmodel"))
    if not os.path.exists(model_path) or os.path.getsize(model_path) == 0:
        raise RuntimeError(f"[{name}] SAVE FAILED — file missing or empty: {model_path}")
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
          f"layers={n_layers}, epochs={EPOCHS} ===", flush=True)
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
    print(f"[{name}] held-out perplexity: {ppl:.1f} (NLL {avg_nll:.3f}) in {train_s:.0f}s",
          flush=True)
    gens = {}
    for p in prompts:
        try:
            out = model.technique.generate(p, max_new_tokens=24, tokenizer=tok,
                                           temperature=0.7, top_k=40)
            gens[p[:60]] = out.strip()[:150]
            print(f"[{name}] gen {p[:48]!r} -> {out.strip()[:100]!r}", flush=True)
        except Exception as e:
            gens[p[:60]] = f"GEN-ERROR: {e}"
    report = {
        "model": name, "technique": "transformer causal_lm",
        "config": {"d_model": d_model, "n_heads": 4, "n_layers": n_layers,
                   "max_seq_len": MAX_SEQ_LEN, "epochs": EPOCHS, "lr": 3e-4,
                   "dropout": 0.1},
        "tokenizer": "WordTokenizer(min_freq=2, max_vocab=12000) shared-v3",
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
    print(f"[train] corpus v3: {len(recs)} docs, {sum(len(t) for t in texts_all):,} chars")

    # shared tokenizer v3
    tok = WordTokenizer(lowercase=True, min_freq=2, max_vocab=12000)
    tok.fit(texts_all)
    tok.save(os.path.join(ARTIFACTS_DIR, "core_tokenizer.json"))
    print(f"[train] shared tokenizer vocab: {tok.vocab_size}")

    rng = np.random.RandomState(42)
    order = rng.permutation(len(texts_all))
    n_hold = max(30, int(len(texts_all) * 0.08))
    hold_set = set(order[:n_hold].tolist())
    hold_all = [texts_all[i] for i in sorted(hold_set)]

    # per-domain holds for honest expert evaluation
    hold_by_domain = {}
    for i in sorted(hold_set):
        d = recs[i]["domain"]
        hold_by_domain.setdefault(d, []).append(texts_all[i])

    results = {}

    # ---- core (generalist, all domains) -------------------------------------
    core_docs = [t for i, t in enumerate(texts_all) if i not in hold_set]
    r = train_one("core", core_docs, 192, 3, tok, hold_all, PROBES["core"])
    results["core"] = r["report"]

    # ---- experts (per-domain hold) ------------------------------------------
    for domain, d_model, layers in [
        ("code", 128, 2),
        ("chat", 128, 2),
        ("plan", 128, 3),        # math expert gets an extra layer (growth)
        ("tool-use", 96, 2),     # lighter expert for a narrower domain
        ("it-security", 128, 2),
    ]:
        docs = [r["text"] for r in recs if r["domain"] == domain and r["text"] not in set(hold_by_domain.get(domain, []))]
        hold_d = hold_by_domain.get(domain) or hold_all
        if len(docs) < 20:
            print(f"[{domain}] too few docs ({len(docs)}), skipping")
            continue
        r = train_one(f"expert_{domain}", docs, d_model, layers, tok, hold_d,
                      PROBES.get(domain, ["test"]))
        results[f"expert_{domain}"] = r["report"]

    # ---- summary --------------------------------------------------------------
    with open(os.path.join(ARTIFACTS_DIR, "train_v3_summary.json"), "w") as f:
        json.dump({"epochs": EPOCHS, "max_seq_len": MAX_SEQ_LEN,
                   "models": results,
                   "total_seconds": round(time.time() - t0, 1)}, f, indent=2)
    print("\n[train] SUMMARY (per-domain holds for experts)", flush=True)
    for k, v in results.items():
        print(f"  {k:22s} ppl={v['heldout_perplexity']:8.1f}  "
              f"{v['train_seconds']:7.1f}s  {v['chars']:,} chars")
    print(f"[train] total {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
