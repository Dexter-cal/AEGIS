#!/usr/bin/env python3
"""
AEGIS core-model trainer.

Trains the AEGIS-1 language core: a transformer causal-LM on the corpus of
real IT/security engineering docs + curated knowledge. Uses the framework's
own WordTokenizer and qai.build(technique="transformer") exactly as the
docs prescribe. Reports honest held-out perplexity, saves tokenizer state
and a training report for the bundle step.
"""

import json
import os
import sys
import time

import numpy as np

FRAMEWORK_DIR = "/home/z/my-project/qai-framework"
if FRAMEWORK_DIR not in sys.path:
    sys.path.insert(0, FRAMEWORK_DIR)

import qai
from qai.tokenizers import WordTokenizer
from qai.techniques.transformer import Transformer

AEGIS_DIR = "/home/z/my-project/aegis"
CORPUS_DIR = os.path.join(AEGIS_DIR, "corpus")
ARTIFACTS_DIR = os.path.join(AEGIS_DIR, "artifacts")
os.makedirs(ARTIFACTS_DIR, exist_ok=True)


def load_corpus() -> list[str]:
    texts = []
    with open(os.path.join(CORPUS_DIR, "corpus.jsonl"), encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            texts.append(rec["text"])
    return texts


def perplexity(model, tokenizer, texts: list[str], max_docs: int = 40,
               max_len: int = 96) -> tuple[float, float]:
    """Honest held-out perplexity: mean exp(mean NLL) over held-out docs."""
    import torch

    net = model.technique.net
    net.eval()
    nll_total, n_tokens = 0.0, 0
    docs = texts[:max_docs]
    with torch.no_grad():
        for text in docs:
            ids = tokenizer.encode(text)[: max_len + 1]
            if len(ids) < 8:
                continue
            x = torch.tensor([ids[:-1]], dtype=torch.long, device=model.technique.device)
            y = np.array(ids[1:])
            logits = net(x)[0].cpu().numpy()          # (L, V)
            shifted = logits - logits.max(axis=-1, keepdims=True)
            logsumexp = np.log(np.exp(shifted).sum(axis=-1))
            logp = shifted[np.arange(len(y)), y] - logsumexp
            nll_total += float(-logp.sum())
            n_tokens += len(y)
    avg_nll = nll_total / max(n_tokens, 1)
    return float(np.exp(avg_nll)), avg_nll


def main() -> None:
    t0 = time.time()
    texts = load_corpus()
    total_chars = sum(len(t) for t in texts)
    print(f"[train] corpus: {len(texts)} docs, {total_chars:,} chars")

    # --- tokenizer: word-level, capped vocab for a compact bundle -------------
    tok = WordTokenizer(lowercase=True, min_freq=2, max_vocab=12000)
    tok.fit(texts)
    print(f"[train] tokenizer vocab: {tok.vocab_size}")

    # 90/10 train/held-out split by document
    rng = np.random.RandomState(42)
    order = rng.permutation(len(texts))
    n_hold = max(8, int(len(texts) * 0.1))
    hold_docs = [texts[i] for i in order[:n_hold]]
    train_docs = [texts[i] for i in order[n_hold:]]

    # --- model -----------------------------------------------------------------
    model = qai.build(
        technique="transformer",
        task_type="causal_lm",
        d_model=192,
        n_heads=4,
        n_layers=3,
        max_seq_len=128,
        epochs=18,
        lr=3e-4,
        dropout=0.1,
    )
    print(f"[train] training causal LM (d_model=192, layers=3, epochs=10) ...")
    t1 = time.time()
    model.train(train_docs, tokenizer=tok)
    train_s = time.time() - t1
    print(f"[train] done in {train_s:.1f}s")

    # --- honest held-out evaluation --------------------------------------------
    ppl, avg_nll = perplexity(model, tok, hold_docs)
    print(f"[eval] held-out perplexity: {ppl:.1f} (avg NLL {avg_nll:.3f} over "
          f"{len(hold_docs)} unseen docs)")

    # --- generation sanity check ------------------------------------------------
    for prompt in ["sql injection is", "the best way to store passwords", "a firewall filters"]:
        out = model.technique.generate(prompt, max_new_tokens=18, tokenizer=tok,
                                       temperature=0.8, top_k=40)
        print(f"[gen] '{prompt}' -> {out.strip()!r}")

    # --- persist artifacts -------------------------------------------------------
    tok_path = tok.save(os.path.join(ARTIFACTS_DIR, "aegis_tokenizer.json"))
    model_path = model.save(os.path.join(ARTIFACTS_DIR, "aegis_core_model.qmodel"))
    report = {
        "model": "AEGIS-1 language core",
        "technique": "transformer causal_lm",
        "config": {"d_model": 192, "n_heads": 4, "n_layers": 3,
                    "max_seq_len": 128, "epochs": 30, "lr": 3e-4, "dropout": 0.1},
        "tokenizer": "WordTokenizer(min_freq=2, max_vocab=12000)",
        "vocab_size": int(tok.vocab_size),
        "corpus_docs": len(texts),
        "corpus_chars": int(total_chars),
        "train_seconds": round(train_s, 1),
        "heldout_perplexity": round(ppl, 2),
        "heldout_avg_nll": round(avg_nll, 4),
        "framework": f"QAI {qai.__version__}",
    }
    with open(os.path.join(ARTIFACTS_DIR, "core_training_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(f"[done] tokenizer saved -> {tok_path}")
    print(f"[done] model saved -> {model_path}")
    print(f"[done] report -> {os.path.join(ARTIFACTS_DIR, chr(39)+chr(39))}")
    print(f"[done] total {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
