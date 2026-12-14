#!/usr/bin/env python3
"""
AEGIS v3.1 trainer — EXPERT GROWTH round ("test the experts, keep improving
them until they get better").

vs train_v3 (2.6.0):
  * corpus v3.1 (tool-use fixed 448->1172 docs, chat boosted, fresh math
    rows 4000..7300 — benchmark holdout 7300+ still NEVER trained on)
  * bigger expert configs (v2.6.0 experts were d128/d96, 4 epochs — chat
    ppl 261, it-security ppl 813, tool-use trained on 1 doc)
  * POST-TRAINING EXPERT TESTS (the user's requirement):
      - plan        -> GSM8K-16 fresh holdout (offset 7300, exec-free, exact)
      - code        -> HumanEval-40 subset pass@1 (real subprocess tests)
      - chat        -> coherence probes + repetition ratio
      - tool-use    -> function-call structure match rate
      - it-security -> probes + repetition ratio
  * resume-safe: per-model .done markers; rerun continues where it stopped
  * delta table vs 2.6.0 baseline printed + saved
"""

import json
import os
import re
import sys
import time

FRAMEWORK_DIR = "/home/z/my-project/qai-framework"
if FRAMEWORK_DIR not in sys.path:
    sys.path.insert(0, FRAMEWORK_DIR)
AEGIS_DIR = "/home/z/my-project/aegis"
if AEGIS_DIR not in sys.path:
    sys.path.insert(0, AEGIS_DIR)

import numpy as np
import torch

torch.set_num_threads(2)

import qai
from qai.tokenizers import WordTokenizer

ARTIFACTS_DIR = os.path.join(AEGIS_DIR, "artifacts", "v3")
CORPUS_DIR = os.path.join(AEGIS_DIR, "corpus")
BACKUP_DIR = os.path.join(AEGIS_DIR, "artifacts", "v3_260_backup")
MAX_SEQ_LEN = 128

# honest 2.6.0 baseline (from train_v3_summary.json + benchmark_history.json)
BASELINE = {
    "core": {"ppl": 186.31, "d_model": 192, "n_layers": 3, "epochs": 4},
    "expert_code": {"ppl": 35.67, "d_model": 128, "n_layers": 2, "epochs": 4},
    "expert_chat": {"ppl": 260.84, "d_model": 128, "n_layers": 2, "epochs": 4},
    "expert_plan": {"ppl": 86.21, "d_model": 128, "n_layers": 3, "epochs": 4},
    "expert_tool-use": {"ppl": 353.61, "d_model": 96, "n_layers": 2, "epochs": 4},
    "expert_it-security": {"ppl": 812.87, "d_model": 128, "n_layers": 2, "epochs": 4},
    "gsm8k_holdout": 0.05, "humaneval_164": 1,
}

# expert growth configs: (d_model, n_layers, epochs)
CONFIGS = {
    "expert_tool-use": (160, 3, 8),
    "expert_it-security": (160, 3, 8),
    "expert_chat": (192, 3, 8),
    "expert_plan": (160, 3, 8),
    "expert_code": (160, 3, 6),
    "core": (192, 3, 4),
}

PROBES = {
    "expert_tool-use": [
        "SYSTEM: You are a helpful assistant with access to functions.\nUSER: what's the weather in Nairobi? call get_weather",
        "USER: book a flight from Nairobi to London on Friday (use the book_flight function)",
        "USER: send an email to ops@aegis.dev with subject 'deploy ready' (use send_email)",
    ],
    "expert_it-security": [
        "how should I store user passwords safely",
        "what is a sql injection attack",
        "explain how a firewall filters traffic",
    ],
    "expert_chat": [
        "USER: how do I stay motivated learning to code",
        "USER: what are good ways to practice a new language?",
        "USER: I feel stuck learning recursion, any advice?",
    ],
    "expert_plan": ["Q: Natalia sold clips to 48 friends, then half as many in May."],
    "expert_code": ["Task: write a python function to reverse a string"],
    "core": ["sql injection is", "Q: Natalia sold clips to 48 friends."],
}

TOOL_PATTERNS = [r"<\s*tool_call\s*>", r"<\|python_tag\|>", r"\bget_weather\b",
                 r"\bbook_flight\b", r"\bsend_email\b", r"\bfunction_call\b",
                 r"\{\s*\"\s*name"]


def load_corpus() -> list[dict]:
    path = os.path.join(CORPUS_DIR, "corpus_v3_1.jsonl")
    return [json.loads(l) for l in open(path, encoding="utf-8")]


def perplexity(model, tokenizer, texts, max_docs=40, max_len=96):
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


def count_params(model) -> int:
    return int(sum(p.numel() for p in model.technique.net.parameters()))


def repetition_ratio(text: str) -> float:
    words = text.lower().split()
    if len(words) < 4:
        return 0.0
    from collections import Counter
    c = Counter(words)
    return round(1.0 - len(c) / len(words), 3)


def verified_save(model, tokenizer, name: str, report: dict) -> str:
    tokenizer.save(os.path.join(ARTIFACTS_DIR, f"{name}_tokenizer.json"))
    model_path = model.save(os.path.join(ARTIFACTS_DIR, f"{name}.qmodel"))
    if not os.path.exists(model_path) or os.path.getsize(model_path) == 0:
        raise RuntimeError(f"[{name}] SAVE FAILED: {model_path}")
    reloaded = qai.load_model(model_path)
    if reloaded is None:
        raise RuntimeError(f"[{name}] RELOAD FAILED")
    with open(os.path.join(ARTIFACTS_DIR, f"{name}_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    open(os.path.join(ARTIFACTS_DIR, f".done_{name}"), "w").write(
        time.strftime("%Y-%m-%dT%H:%M:%S"))
    print(f"[{name}] saved+reloaded OK ({os.path.getsize(model_path)/1e6:.1f} MB)",
          flush=True)
    return model_path


def gen(model, tok, prompt, max_new_tokens=32, temperature=0.7):
    try:
        return model.technique.generate(prompt, max_new_tokens=max_new_tokens,
                                        tokenizer=tok, temperature=temperature,
                                        top_k=40)
    except Exception as e:
        return f"GEN-ERROR: {e}"


# ------------------------------------------------------------- expert tests
def test_gsm8k_holdout(model, tok, n=16) -> dict:
    """Fresh GSM8K rows at offset 7300 — the benchmark holdout, never trained."""
    from qai.streaming import stream_dataset
    rows = []
    idx = 0
    try:
        for batch in stream_dataset("openai/gsm8k", config="main",
                                    split="train", batch_size=200,
                                    max_samples=7400):
            for s in batch["batch"]:
                if 7300 <= idx < 7300 + n:
                    rows.append(s)
                idx += 1
    except Exception as e:
        return {"error": str(e)[:120]}
    correct = 0
    samples = []
    t1 = time.time()
    for s in rows:
        q = re.sub(r"\s+", " ", str(s.get("question", "")))
        gold = str(s.get("answer", "")).split("####")[-1].strip().replace(",", "")
        prompt = (f"Q: {q}\n\nThink step by step, then end with a line of the "
                  f"form 'Answer: <number>'.")
        out = gen(model, tok, prompt, max_new_tokens=60, temperature=0.25)
        m = re.findall(r"answer\s*[:is]*\s*(-?\d[\d,\.]*)", out.lower())
        pred = (m[-1].replace(",", "") if m
                else (re.findall(r"-?\d[\d,\.]*", out) or ["0"])[-1])
        try:
            ok = abs(float(pred) - float(gold)) < 1e-6
        except ValueError:
            ok = False
        correct += int(ok)
        samples.append({"q": q[:60], "expected": gold, "predicted": pred,
                        "correct": ok})
    secs = round(time.time() - t1, 1)
    return {"n": len(rows), "correct": correct, "accuracy": round(correct / max(len(rows), 1), 3),
            "seconds": secs, "samples": samples[:6]}


def test_humaneval(model, tok, n=40) -> dict:
    from benchmarks.humaneval164 import evaluate_completions, load_problems
    problems = load_problems()[:n]
    completions = {}
    for p in problems:
        prompt = ("Complete the following Python function.\n\n"
                  + p["prompt"].strip() + "\n\nPython code only, no prose:")
        out = gen(model, tok, prompt, max_new_tokens=110, temperature=0.2)
        completions[p["task_id"]] = out
    report = evaluate_completions(completions, problems=problems)
    return {"n": report["n_run"], "passed": report["n_passed"],
            "pass_at_1": report["pass_at_1"],
            "no_def_rate": report["no_def_rate"]}


def test_tool_structure(model, tok) -> dict:
    hits = 0
    outs = {}
    for p in PROBES["expert_tool-use"]:
        out = gen(model, tok, p, max_new_tokens=48, temperature=0.5)
        outs[p[:50]] = out[:120]
        if any(re.search(pat, out) for pat in TOOL_PATTERNS):
            hits += 1
    return {"n": len(PROBES["expert_tool-use"]), "structured": hits,
            "rate": round(hits / len(PROBES["expert_tool-use"]), 2),
            "outputs": outs}


def test_probes(model, tok, domain) -> dict:
    outs, rep = {}, []
    for p in PROBES[domain]:
        out = gen(model, tok, p, max_new_tokens=32, temperature=0.7)
        outs[p[:40]] = out[:120]
        rep.append(repetition_ratio(out))
    return {"repetition_ratio_avg": round(sum(rep) / len(rep), 3),
            "outputs": outs}


def train_one(name, docs, d_model, n_layers, epochs, tok, hold_docs, skip_tests=False):
    print(f"\n=== [{name}] {len(docs)} docs, {sum(len(d) for d in docs):,} chars, "
          f"d_model={d_model}, layers={n_layers}, epochs={epochs} ===", flush=True)
    t1 = time.time()
    model = qai.build(technique="transformer", task_type="causal_lm",
                      d_model=d_model, n_heads=4, n_layers=n_layers,
                      max_seq_len=MAX_SEQ_LEN, epochs=epochs, lr=3e-4,
                      dropout=0.1)
    model.train(docs, tokenizer=tok)
    train_s = time.time() - t1
    ppl, avg_nll = perplexity(model, tok, hold_docs)
    base_ppl = BASELINE.get(name, {}).get("ppl")
    delta = (round((base_ppl - ppl) / base_ppl * 100, 1)) if base_ppl else None
    print(f"[{name}] held-out ppl {ppl:.1f} (baseline {base_ppl}, delta {delta}%) "
          f"in {train_s:.0f}s", flush=True)

    tests = {}
    if not skip_tests:
        if name == "expert_plan":
            print(f"[{name}] running GSM8K fresh holdout test...", flush=True)
            tests["gsm8k_holdout"] = test_gsm8k_holdout(model, tok)
            print(f"[{name}] GSM8K: {tests['gsm8k_holdout']}", flush=True)
        elif name == "expert_code":
            print(f"[{name}] running HumanEval-40 test...", flush=True)
            tests["humaneval_40"] = test_humaneval(model, tok)
            print(f"[{name}] HumanEval-40: {tests['humaneval_40']}", flush=True)
        elif name == "expert_tool-use":
            tests["tool_structure"] = test_tool_structure(model, tok)
            print(f"[{name}] tool structure: {tests['tool_structure']['rate']}",
                  flush=True)
        else:
            tests["probes"] = test_probes(model, tok, name)

    report = {
        "model": name, "round": "3.1-expert-growth",
        "config": {"d_model": d_model, "n_heads": 4, "n_layers": n_layers,
                   "max_seq_len": MAX_SEQ_LEN, "epochs": epochs, "lr": 3e-4,
                   "dropout": 0.1},
        "tokenizer": "WordTokenizer(min_freq=2, max_vocab=12000) shared-v3.1",
        "vocab_size": int(tok.vocab_size), "params": count_params(model),
        "docs": len(docs), "chars": int(sum(len(d) for d in docs)),
        "train_seconds": round(train_s, 1),
        "heldout_perplexity": round(ppl, 2),
        "heldout_avg_nll": round(avg_nll, 4),
        "baseline_260_ppl": base_ppl, "ppl_delta_pct": delta,
        "tests": tests,
        "framework": f"QAI {qai.__version__}",
    }
    verified_save(model, tok, name, report)
    return report


def main() -> None:
    t0 = time.time()
    recs = load_corpus()
    texts_all = [r["text"] for r in recs]
    print(f"[train] corpus v3.1: {len(recs)} docs, "
          f"{sum(len(t) for t in texts_all):,} chars", flush=True)

    # rollback safety: keep the 2.6.0 models once
    os.makedirs(BACKUP_DIR, exist_ok=True)
    for f in os.listdir(ARTIFACTS_DIR):
        if f.endswith(".qmodel") and not os.path.exists(
                os.path.join(BACKUP_DIR, f)):
            import shutil
            shutil.copy2(os.path.join(ARTIFACTS_DIR, f),
                         os.path.join(BACKUP_DIR, f))
    print(f"[train] 2.6.0 backups ensured in {BACKUP_DIR}", flush=True)

    tok_path = os.path.join(ARTIFACTS_DIR, "core_tokenizer.json")
    texts_for_tok = texts_all
    tok = WordTokenizer(lowercase=True, min_freq=2, max_vocab=12000)
    if os.path.exists(tok_path) and os.path.exists(
            os.path.join(ARTIFACTS_DIR, ".done_tokenizer_v31")):
        tok = WordTokenizer.load(tok_path)
        print(f"[train] reused tokenizer, vocab {tok.vocab_size}", flush=True)
    else:
        tok.fit(texts_for_tok)
        tok.save(tok_path)
        open(os.path.join(ARTIFACTS_DIR, ".done_tokenizer_v31"), "w").write(
            time.strftime("%Y-%m-%dT%H:%M:%S"))
        print(f"[train] fresh tokenizer, vocab {tok.vocab_size}", flush=True)

    rng = np.random.RandomState(42)
    order = rng.permutation(len(texts_all))
    n_hold = max(30, int(len(texts_all) * 0.08))
    hold_set = set(order[:n_hold].tolist())
    hold_by_domain = {}
    for i in sorted(hold_set):
        hold_by_domain.setdefault(recs[i]["domain"], []).append(texts_all[i])

    summary = {"round": "3.1-expert-growth", "corpus": "v3.1",
               "baseline_260": BASELINE, "models": {}}

    # expert growth order: brokenest first
    for name, domain in [
        ("expert_tool-use", "tool-use"),
        ("expert_it-security", "it-security"),
        ("expert_chat", "chat"),
        ("expert_plan", "plan"),
        ("expert_code", "code"),
    ]:
        if os.path.exists(os.path.join(ARTIFACTS_DIR, f".done_{name}")):
            print(f"[skip] {name} already trained this round", flush=True)
            continue
        d_model, n_layers, epochs = CONFIGS[name]
        hold_d = set(hold_by_domain.get(domain, []))
        docs = [r["text"] for r in recs
                if r["domain"] == domain and r["text"] not in hold_d]
        if len(docs) < 20:
            print(f"[{name}] too few docs, skipping", flush=True)
            continue
        hold_docs = hold_by_domain.get(domain) or hold_d
        r = train_one(name, docs, d_model, n_layers, epochs, tok, hold_docs)
        summary["models"][name] = r
        with open(os.path.join(ARTIFACTS_DIR, "train_v3_1_summary.json"), "w") as f:
            json.dump(summary, f, indent=2)

    # core last (longest)
    if not os.path.exists(os.path.join(ARTIFACTS_DIR, ".done_core")):
        d_model, n_layers, epochs = CONFIGS["core"]
        core_docs = [t for i, t in enumerate(texts_all) if i not in hold_set]
        r = train_one("core", core_docs, d_model, n_layers, epochs, tok,
                      [texts_all[i] for i in sorted(hold_set)])
        summary["models"]["core"] = r
        with open(os.path.join(ARTIFACTS_DIR, "train_v3_1_summary.json"), "w") as f:
            json.dump(summary, f, indent=2)

    # ---- final delta table
    print("\n[train] ===== EXPERT GROWTH DELTA TABLE (ppl, lower=better) =====",
          flush=True)
    for k, v in summary["models"].items():
        base = BASELINE.get(k, {}).get("ppl", "-")
        print(f"  {k:22s} {base:>8} -> {v['heldout_perplexity']:>8.1f}  "
              f"({str(v.get('ppl_delta_pct')):>7}% better)", flush=True)
    print(f"[train] total {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
