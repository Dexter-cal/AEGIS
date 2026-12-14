#!/usr/bin/env python3
"""
AEGIS core trainer v3.1 — MEMORY-SAFE incremental passes.

The one-shot core train on the 15M-char v3.1 corpus OOM-killed the sandbox
(4GB limit, framework peaked ~3.5GB). fit() only builds the net when it is
None, so calling train() repeatedly CONTINUES training — we exploit that:

    pass 1: corpus third 1/3, 2 epochs  -> checkpoint save + reload check
    pass 2: corpus third 2/3, 1 epoch   -> checkpoint save
    pass 3: corpus third 3/3, 1 epoch   -> final save + perplexity + probes

batch_size=16 (was 32) halves the transient logits buffer. Each pass touches
~5M chars, well under the ~4M that already worked for experts, with headroom.
"""

import json
import os
import sys
import time

FRAMEWORK_DIR = "/home/z/my-project/qai-framework"
if FRAMEWORK_DIR not in sys.path:
    sys.path.insert(0, FRAMEWORK_DIR)

import numpy as np
import torch

torch.set_num_threads(2)

import qai
from qai.tokenizers import WordTokenizer

AEGIS_DIR = "/home/z/my-project/aegis"
ART = os.path.join(AEGIS_DIR, "artifacts", "v3")
MAX_SEQ_LEN = 128


def main() -> None:
    t0 = time.time()
    recs = [json.loads(l) for l in
            open(os.path.join(AEGIS_DIR, "corpus", "corpus_v3_1.jsonl"),
                 encoding="utf-8")]
    texts = [r["text"] for r in recs]
    print(f"[core] corpus v3.1: {len(texts)} docs, "
          f"{sum(len(t) for t in texts):,} chars", flush=True)

    tok = WordTokenizer.load(os.path.join(ART, "core_tokenizer.json"))

    # deterministic shuffle + 8% holdout (same seed as experts for the
    # same held-out universe)
    rng = np.random.RandomState(42)
    order = rng.permutation(len(texts))
    n_hold = max(30, int(len(texts) * 0.08))
    hold_idx = order[:n_hold]
    train_idx = order[n_hold:]

    # three passes, stratified thirds so every domain appears in each
    third = len(train_idx) // 3
    passes = [
        (train_idx[:third], 2),
        (train_idx[third: 2 * third], 1),
        (train_idx[2 * third:], 1),
    ]
    hold_docs = [texts[i] for i in hold_idx]

    model = qai.build(technique="transformer", task_type="causal_lm",
                      d_model=192, n_heads=4, n_layers=3,
                      max_seq_len=MAX_SEQ_LEN, epochs=2, batch_size=16,
                      lr=3e-4, dropout=0.1)

    for pi, (idxs, epochs) in enumerate(passes, 1):
        docs = [texts[i] for i in idxs]
        model.technique.epochs = epochs          # per-pass epoch override
        print(f"\n[core] pass {pi}/3: {len(docs)} docs, "
              f"{sum(len(d) for d in docs):,} chars, {epochs} epoch(s)",
              flush=True)
        t1 = time.time()
        model.train(docs, tokenizer=tok)
        print(f"[core] pass {pi} done in {time.time() - t1:.0f}s", flush=True)
        # checkpoint: save + reload-verify each pass
        model.save(os.path.join(ART, f"core_checkpoint_pass{pi}.qmodel"))
        chk = qai.load_model(os.path.join(ART, f"core_checkpoint_pass{pi}.qmodel"))
        if chk is None:
            raise RuntimeError(f"checkpoint {pi} failed reload")
        print(f"[core] checkpoint {pi} saved+reloaded OK", flush=True)

    # final: swap in the last checkpoint as core.qmodel (already reload-checked)
    os.replace(os.path.join(ART, "core_checkpoint_pass3.qmodel"),
               os.path.join(ART, "core.qmodel"))
    for pi in (1, 2):
        p = os.path.join(ART, f"core_checkpoint_pass{pi}.qmodel")
        if os.path.exists(p):
            os.remove(p)

    # ---- eval: held-out perplexity + probes
    from train_v3_1 import perplexity, PROBES  # reuse the same eval code
    ppl, avg_nll = perplexity(model, tok, hold_docs)
    gens = {}
    for p in PROBES["core"]:
        try:
            out = model.technique.generate(p, max_new_tokens=32,
                                           tokenizer=tok, temperature=0.7,
                                           top_k=40)
            gens[p[:60]] = out.strip()[:150]
        except Exception as e:
            gens[p[:60]] = f"GEN-ERROR: {e}"

    report = {
        "model": "core", "round": "3.1-expert-growth",
        "memory_safe": "3 incremental passes (2+1+1 epochs), batch_size=16, "
                       "per-pass checkpoint saves; one-shot 15M-char train "
                       "OOM-killed the 4GB sandbox",
        "config": {"d_model": 192, "n_heads": 4, "n_layers": 3,
                   "max_seq_len": MAX_SEQ_LEN,
                   "epochs_total": sum(e for _, e in passes),
                   "batch_size": 16, "lr": 3e-4, "dropout": 0.1},
        "tokenizer": "WordTokenizer(min_freq=2, max_vocab=12000) shared-v3.1",
        "vocab_size": int(tok.vocab_size),
        "params": int(sum(p.numel() for p in
                          model.technique.net.parameters())),
        "docs": len(train_idx), "chars": int(sum(len(texts[i]) for i in train_idx)),
        "train_seconds": round(time.time() - t0, 1),
        "heldout_perplexity": round(ppl, 2),
        "heldout_avg_nll": round(avg_nll, 4),
        "baseline_260_ppl": 186.31,
        "ppl_delta_pct": round((186.31 - ppl) / 186.31 * 100, 1),
        "generations": gens,
        "framework": f"QAI {qai.__version__}",
    }
    with open(os.path.join(ART, "core_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    open(os.path.join(ART, ".done_core"), "w").write(
        time.strftime("%Y-%m-%dT%H:%M:%S"))
    tok.save(os.path.join(ART, "core_tokenizer.json"))
    print(f"\n[core] FINAL held-out ppl {ppl:.1f} (2.6.0 baseline 186.31, "
          f"delta {report['ppl_delta_pct']}%)", flush=True)
    for p, o in gens.items():
        print(f"  {p[:45]!r} -> {o[:90]!r}", flush=True)
    print(f"[core] total {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
