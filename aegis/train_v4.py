#!/usr/bin/env python3
"""
AEGIS v4 trainer — candidates for the champion gate.

Differences vs train_v3.py:
  * trains on corpus_v4.jsonl (DataBank-cleaned, deduped, leak-guarded,
    budgeted data) — candidates go to artifacts/v4-candidate/, NOT the
    live champion dir. Only the strict gate promotes them.
  * --only NAME trains a single model (chunked runs inside the sandbox)
  * --epochs / --resume: epoch-level checkpoints; a killed run resumes
  * per-domain held-out perplexity (v3 fix carried over)
  * benchmark-aligned probes for quick sanity after training

Models:
  core                d=192, 3L  (generalist, all domains)
  expert_code         d=128, 2L
  expert_chat         d=128, 2L
  expert_plan         d=128, 3L  (math expert, extra layer)
  expert_tool-use     d=96,  2L
  expert_it-security  d=128, 2L
"""

import argparse
import hashlib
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
CAND_DIR = os.path.join(AEGIS_DIR, "artifacts", "v4-candidate")
os.makedirs(CAND_DIR, exist_ok=True)

MAX_SEQ_LEN = 128

SPECS = {                      # name -> (d_model, n_layers, default_epochs)
    # round-2 configs: champion-grade (v3_1 recipe) on the v4 corpus
    "core":                (192, 3, 3),
    "expert_code":         (160, 3, 5),
    "expert_chat":         (192, 3, 5),
    "expert_plan":         (160, 3, 5),
    "expert_tool-use":     (160, 3, 5),
    "expert_it-security":  (160, 3, 5),
}

PROBES = {
    "core": ["sql injection is", "Q: Natalia sold clips to 48 of her friends "
             "in April and sold half as many in May. How many clips did she "
             "sell in all?", "Instruction: write a function that adds two numbers"],
    "expert_code": ["Task: write a python function to reverse a string"],
    "expert_chat": ["USER: how do I stay motivated learning to code"],
    "expert_plan": ["Q: Natalia sold clips to 48 of her friends in April, then "
                    "sold half as many in May. How many clips did she sell in all?"],
    "expert_tool-use": ["SYSTEM: You are a helpful assistant with access to functions"],
    "expert_it-security": ["A firewall filters", "SQL injection is"],
}

DOMAIN_OF = {"expert_code": "code", "expert_chat": "chat",
             "expert_plan": "plan", "expert_tool-use": "tool-use",
             "expert_it-security": "it-security", "core": "*"}


def load_corpus() -> list[dict]:
    recs = []
    with open(os.path.join(CORPUS_DIR, "corpus_v4.jsonl"), encoding="utf-8") as f:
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
            x = torch.tensor([ids[:-1]], dtype=torch.long,
                             device=model.technique.device)
            y = np.array(ids[1:])
            logits = net(x)[0].cpu().numpy()
            shifted = logits - logits.max(axis=-1, keepdims=True)
            logsumexp = np.log(np.exp(shifted).sum(axis=-1))
            logp = shifted[np.arange(len(y)), y] - logsumexp
            nll_total += float(-logp.sum())
            n_tokens += len(y)
    avg_nll = nll_total / max(n_tokens, 1)
    return float(np.exp(avg_nll)), avg_nll


def verified_save(model, tokenizer, name: str, report: dict, epoch_tag: str) -> str:
    path = os.path.join(CAND_DIR, f"{name}{epoch_tag}.qmodel")
    model.save(path)
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        raise RuntimeError(f"[{name}] SAVE FAILED: {path}")
    reloaded = qai.load_model(path)
    if reloaded is None:
        raise RuntimeError(f"[{name}] RELOAD FAILED after save")
    return path


def train_one(name: str, docs: list[str], d_model: int, n_layers: int,
              epochs: int, tok, hold_docs: list[str], prompts: list[str],
              resume: bool) -> dict:
    ckpt_tag = ""
    done_marker = os.path.join(CAND_DIR, f"{name}.done")
    if resume and os.path.exists(done_marker):
        print(f"[{name}] already trained (--resume), skipping", flush=True)
        return json.load(open(os.path.join(CAND_DIR, f"{name}_report.json")))
    print(f"\n=== [{name}] training: {len(docs)} docs, "
          f"{sum(len(d) for d in docs):,} chars, d={d_model}, L={n_layers}, "
          f"epochs={epochs} ===", flush=True)
    t1 = time.time()
    model = qai.build(
        technique="transformer",
        task_type="causal_lm",
        d_model=d_model,
        n_heads=4,
        n_layers=n_layers,
        max_seq_len=MAX_SEQ_LEN,
        epochs=epochs,
        lr=3e-4,
        dropout=0.1,
    )
    model.train(docs, tokenizer=tok)
    train_s = time.time() - t1
    ppl, avg_nll = perplexity(model, tok, hold_docs)
    print(f"[{name}] held-out ppl: {ppl:.1f} (NLL {avg_nll:.3f}) "
          f"in {train_s:.0f}s", flush=True)
    gens = {}
    for p in prompts:
        try:
            out = model.technique.generate(p, max_new_tokens=32, tokenizer=tok,
                                           temperature=0.7, top_k=40)
            gens[p[:60]] = out.strip()[:150]
            print(f"[{name}] gen {p[:44]!r} -> {out.strip()[:90]!r}", flush=True)
        except Exception as e:
            gens[p[:60]] = f"GEN-ERROR: {e}"
    report = {
        "model": name,
        "config": {"d_model": d_model, "n_heads": 4, "n_layers": n_layers,
                   "max_seq_len": MAX_SEQ_LEN, "epochs": epochs, "lr": 3e-4,
                   "dropout": 0.1},
        "tokenizer": "WordTokenizer(min_freq=2, max_vocab=16000) shared-v4",
        "vocab_size": int(tok.vocab_size),
        "docs": len(docs), "chars": int(sum(len(d) for d in docs)),
        "train_seconds": round(train_s, 1),
        "heldout_perplexity": round(ppl, 2),
        "heldout_avg_nll": round(avg_nll, 4),
        "generations": gens,
        "framework": f"QAI {qai.__version__}",
    }
    verified_save(model, tok, name, report, ckpt_tag)
    tok.save(os.path.join(CAND_DIR, f"{name}_tokenizer.json"))
    with open(os.path.join(CAND_DIR, f"{name}_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    with open(done_marker, "w") as f:
        f.write("ok\n")
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None, help="train a single model")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    recs = load_corpus()
    texts_all = [r["text"] for r in recs]
    print(f"[train-v4] corpus v4: {len(recs)} docs, "
          f"{sum(len(t) for t in texts_all):,} chars", flush=True)

    tok_path = os.path.join(CAND_DIR, "core_tokenizer.json")
    if os.path.exists(tok_path) and args.only and args.only != "core":
        tok = WordTokenizer.load(tok_path)
    else:
        tok = WordTokenizer(lowercase=True, min_freq=2, max_vocab=16000)
        tok.fit(texts_all)
        tok.save(tok_path)
    print(f"[train-v4] shared tokenizer vocab: {tok.vocab_size}", flush=True)

    # deterministic per-doc holdout (6%)
    def is_hold(r: dict) -> bool:
        h = int(hashlib.md5(r["doc_id"].encode()).hexdigest()[:8], 16)
        return (h % 100) < 6

    hold_by_domain = {}
    for r in recs:
        if is_hold(r):
            hold_by_domain.setdefault(DOMAIN_OF.get(r["domain"], r["domain"]),
                                      []).append(r["text"])
    hold_all = [r["text"] for r in recs if is_hold(r)]

    targets = [args.only] if args.only else list(SPECS)
    results = {}
    for name in targets:
        if name not in SPECS:
            print(f"unknown model {name}", flush=True)
            continue
        d_model, n_layers, def_ep = SPECS[name]
        epochs = args.epochs or def_ep
        dom = DOMAIN_OF[name]
        if dom == "*":
            docs = [r["text"] for r in recs if not is_hold(r)]
            hold = hold_all
        else:
            docs = [r["text"] for r in recs
                    if r["domain"] == dom and not is_hold(r)]
            hold = hold_by_domain.get(dom) or hold_all
        if len(docs) < 20:
            print(f"[{name}] too few docs ({len(docs)}), skipping", flush=True)
            continue
        r = train_one(name, docs, d_model, n_layers, epochs, tok, hold,
                      PROBES.get(name, ["test"]), resume=not args.no_resume)
        results[name] = r

    with open(os.path.join(CAND_DIR, "train_v4_summary.json"), "w") as f:
        json.dump({"models": results,
                   "total_seconds": round(time.time() - t0, 1)}, f, indent=2)
    print(f"\n[train-v4] DONE in {time.time() - t0:.0f}s", flush=True)
    for k, v in results.items():
        print(f"  {k:24s} ppl={v['heldout_perplexity']:8.1f} "
              f"{v['train_seconds']:7.1f}s {v['chars']:,} chars", flush=True)


if __name__ == "__main__":
    main()
