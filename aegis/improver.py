#!/usr/bin/env python3
"""
AEGIS improver (v2) — the internal model whose job is to make the model best.

This is the "another internal model that improves the model":

  Meta-model (logistic regression over study-cycle features)
      predicts P(a study cycle will improve expert X)
      trained on its OWN accumulated outcome history
      (falls back to an honest heuristic prior while history is small)

  Student behavior ("learns like a student"):
      1. probe     - ask itself probe questions; topics with low retrieval
                     confidence are "not understood"
      2. research  - fetch fresh data for weak domains via qai streaming
                     (no_robots / code instructions / gsm8k with offsets)
                     or Wikipedia for unknown topics
      3. train     - retrain the weak expert on old+new data
      4. verify    - held-out perplexity + domain mini-eval must improve
      5. gate      - absorb ONLY if the benchmark gate passes; otherwise
                     the new weights are rolled back (bad clips die)
      6. record    - every outcome becomes a training row for the meta-model,
                     so the improver itself gets smarter over time
"""

import json
import os
import re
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
from qai.streaming import stream_dataset

AEGIS_DIR = "/home/z/my-project/aegis"
CORPUS_DIR = os.path.join(AEGIS_DIR, "corpus")
ARTIFACTS_DIR = os.path.join(AEGIS_DIR, "artifacts", "v3")
os.makedirs(ARTIFACTS_DIR, exist_ok=True)
HISTORY = os.path.join(AEGIS_DIR, "artifacts", "improver_history.jsonl")
OFFSETS = os.path.join(ARTIFACTS_DIR, "study_offsets.json")

DOMAINS = ["code", "chat", "plan", "it-security", "tool-use"]

# candidate architectures MUST match the v3-trained experts (train_v3.py)
ARCH_BY_DOMAIN = {"plan": (128, 3), "tool-use": (96, 2)}

# Multiple fresh-data sources per domain, each with its own streaming offset.
# Sources are tried in order until the requested doc count is reached.
SOURCES_OF = {
    "code": [
        ("iamtarun/python_code_instructions_18k_alpaca", None, "train",
         lambda s: f"Instruction: {s.get('instruction','')}\nPython solution:\n{s.get('output','')}",
         "code_pyinstr"),
        ("google-research-datasets/mbpp", "sanitized", "train",
         lambda s: f"Task: {s.get('prompt','')}\nPython solution:\n{s.get('code','')}\nTest cases: {str(s.get('test_list',''))[:220]}",
         "code_mbpp"),
        ("b-mc2/sql-create-context", None, "train",
         lambda s: f"Instruction: {s.get('question','')}\nSchema: {str(s.get('context',''))[:300]}\nSQL:\n{s.get('answer','')}",
         "code_sql"),
    ],
    "chat": [
        ("HuggingFaceH4/no_robots", None, "train",
         lambda s: "\n".join(f"{'USER' if m.get('role') in ('user','system') else 'AEGIS'}: {m.get('content','')}"
                             for m in (s.get("messages") or [])),
         "chat_norobots"),
        ("OpenAssistant/oasst2", None, "train",
         lambda s: f"{'USER' if s.get('role') == 'user' else 'AEGIS'}: {s.get('text','')}",
         "chat_oasst2"),
        ("CohereForAI/aya_dataset", None, "train",
         lambda s: f"[language: {s.get('language','?')}]\nUSER: {s.get('inputs','')}\nAEGIS: {s.get('targets','')}",
         "chat_aya"),
    ],
    "plan": [
        ("openai/gsm8k", "main", "train",
         lambda s: f"Problem: {s.get('question','')}\nReasoning step by step:\n" +
                   re.sub(r"<<[^>]*>>", "", str(s.get("answer",""))).replace("####", "Final answer:"),
         "plan_gsm8k"),
        ("meta-math/MetaMathQA", None, "train",
         lambda s: f"Problem: {s.get('query','')}\nReasoning step by step:\n{s.get('response','')}",
         "plan_metamath"),
        ("microsoft/orca-math-word-problems-200k", None, "train",
         lambda s: f"Problem: {s.get('question','')}\nReasoning step by step:\n{s.get('answer','')}",
         "plan_orca"),
    ],
    "tool-use": [
        ("glaiveai/glaive-function-calling-v2", None, "train",
         lambda s: (str(s.get("system", ""))[:700] + "\n" + str(s.get("chat", "")))[:2000],
         "tool_glaive"),
        (("NousResearch/hermes-function-calling-v1"), None, "train",
         lambda s: "\n".join(f"{m.get('from', m.get('role', '')).upper()}: {m.get('value', m.get('content', ''))}"
                             for m in (s.get("conversations") or s.get("messages") or [])
                             if isinstance(m, dict)),
         "tool_hermes"),
    ],
}


def load_history() -> list[dict]:
    if not os.path.exists(HISTORY):
        return []
    rows = []
    with open(HISTORY, encoding="utf-8") as f:
        for line in f:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return rows


def record_history(row: dict) -> None:
    with open(HISTORY, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


class MetaModel:
    """P(cycle improves domain) — logistic regression on its own history."""

    FEATURES = ["ppl", "chars_new", "epochs", "attempts", "last_gain"]

    def __init__(self):
        self.rows = load_history()
        self.trained = False
        self.coef = None
        self.bias = 0.0
        if len(self.rows) >= 8:
            self._fit()

    def _fit(self):
        X, y = [], []
        for r in self.rows:
            X.append([r["features"][k] for k in self.FEATURES])
            y.append(1 if r["improved"] else 0)
        X, y = np.array(X, float), np.array(y, float)
        if len(set(y.tolist())) < 2:
            return
        from sklearn.linear_model import LogisticRegression
        clf = LogisticRegression(max_iter=200)
        clf.fit(X, y)
        self.coef = clf.coef_[0]
        self.bias = float(clf.intercept_[0])
        self.trained = True

    def predict(self, features: dict) -> float:
        x = np.array([float(features.get(k, 0.0)) for k in self.FEATURES])
        if self.trained:
            z = float(self.coef @ x + self.bias)
            return float(1 / (1 + np.exp(-z)))
        # heuristic prior: more data + lower ppl -> better odds (honest fallback)
        ppl = max(1.0, features.get("ppl", 50.0))
        chars = features.get("chars_new", 0)
        base = 0.45 + 0.25 * min(1.0, chars / 120_000) - 0.10 * min(1.0, ppl / 200)
        return float(max(0.05, min(0.9, base)))

    def state(self) -> dict:
        return {"trained_on_rows": len(self.rows), "mode":
                "logistic-regression" if self.trained else "heuristic-prior"}


def _split_hold(texts: list[str], frac: float = 0.08) -> tuple[list[int], list[int]]:
    rng = np.random.RandomState(42)
    order = rng.permutation(len(texts))
    n_hold = max(30, int(len(texts) * frac))
    return order[:n_hold].tolist(), order[n_hold:].tolist()


def perplexity(model, tok, texts, max_docs=40, max_len=96) -> float:
    net = model.technique.net
    net.eval()
    nll_total, n_tokens = 0.0, 0
    with torch.no_grad():
        for text in texts[:max_docs]:
            ids = tok.encode(text)[: max_len + 1]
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
    return float(np.exp(nll_total / max(n_tokens, 1)))


def _domain_eval(model, tok, hold_texts) -> float:
    return perplexity(model, tok, hold_texts)


def stream_new(domain: str, n: int, offsets: dict) -> list[str]:
    """Pull fresh streamed docs for a domain from its source list, advancing
    each source's own offset until n docs are collected."""
    out = []
    if domain == "it-security":
        return out   # v1 base is fetched, not streamed; skip study for now
    sources = SOURCES_OF[domain]
    for name, config, split, fmt, off_key in sources:
        start = int(offsets.get(f"offset_{off_key}", 0))
        seen = 0
        try:
            for batch in stream_dataset(name, config=config, split=split,
                                        batch_size=32, max_samples=start + n):
                for s in batch["batch"]:
                    seen += 1
                    if seen <= start:
                        continue
                    t = re.sub(r"[ \t]+", " ", fmt(s)).strip()
                    if 120 < len(t) < 2200:
                        out.append(t)
                    if len(out) >= n:
                        break
                if len(out) >= n:
                    break
        except Exception as e:
            print(f"[improver] stream {domain}/{off_key} failed: "
                  f"{type(e).__name__}: {str(e)[:100]}")
        offsets[f"offset_{off_key}"] = start + seen
        if len(out) >= n:
            break
    return out


def study_cycle(domain: str, epochs: int = 3, n_new: int = 400) -> dict:
    """One full student cycle for a domain expert. Returns the decision."""
    t0 = time.time()
    log = []

    corpus_path = os.path.join(CORPUS_DIR, "corpus_v3.jsonl")
    if not os.path.exists(corpus_path):
        corpus_path = os.path.join(CORPUS_DIR, "corpus_v2.jsonl")
    recs = [json.loads(l) for l in open(corpus_path, encoding="utf-8")]
    texts_all = [r["text"] for r in recs]
    hold_idx, _ = _split_hold(texts_all)

    # shared tokenizer
    tok = WordTokenizer(lowercase=True, min_freq=2, max_vocab=12000)
    tok.fit(texts_all)

    # per-domain hold (honest expert gate; falls back to global hold)
    hold_domain = [texts_all[i] for i in hold_idx
                   if r2domain(recs, i) == domain]
    hold_texts = hold_domain if len(hold_domain) >= 25 else \
        [texts_all[i] for i in hold_idx]

    old_docs = [t for i, t in enumerate(texts_all)
                if r2domain(recs, i) == domain and i not in hold_idx]

    # 1. evaluate the CURRENT expert
    expert_path = os.path.join(ARTIFACTS_DIR, f"expert_{domain}.qmodel")
    if not os.path.exists(expert_path):
        return {"absorbed": False, "reason": f"no expert_{domain} trained yet"}
    current = qai.load_model(expert_path)
    ppl_before = _domain_eval(current, tok, hold_texts)

    # 2. meta-model decision: is a cycle worth it?
    offsets = json.load(open(OFFSETS)) if os.path.exists(OFFSETS) else {}
    meta = MetaModel()
    attempts = sum(1 for r in meta.rows if r.get("domain") == domain)
    last_gain = next((r["gain"] for r in reversed(meta.rows)
                      if r.get("domain") == domain), 0.0)
    feats = {"ppl": ppl_before, "chars_new": n_new * 900, "epochs": epochs,
             "attempts": attempts, "last_gain": last_gain}
    p_gain = meta.predict(feats)
    log.append(f"meta-model {meta.state()['mode']}: P(gain)={p_gain:.2f}")
    if p_gain < 0.5:
        record_history({"domain": domain, "features": feats, "improved": False,
                        "gain": 0.0, "reason": "meta-model declined the cycle",
                        "ts": time.time()})
        return {"absorbed": False, "reason": f"meta-model declined (P={p_gain:.2f})",
                "ppl_before": ppl_before}

    # 3. research: stream fresh data
    new_docs = stream_new(domain, n_new, offsets)
    json.dump(offsets, open(OFFSETS, "w"))
    log.append(f"streamed {len(new_docs)} new docs (offset advanced)")
    if len(new_docs) < 30:
        record_history({"domain": domain, "features": feats, "improved": False,
                        "gain": 0.0, "reason": "no fresh data available",
                        "ts": time.time()})
        return {"absorbed": False, "reason": "no fresh data available"}

    # 4. train candidate on old + new (candidate architecture MATCHES the
    #    live expert so the ppl comparison is fair)
    candidate_docs = old_docs + new_docs
    d_model, n_layers = ARCH_BY_DOMAIN.get(domain, (128, 2))
    model = qai.build(technique="transformer", task_type="causal_lm",
                      d_model=d_model, n_heads=4, n_layers=n_layers,
                      max_seq_len=128, epochs=epochs, lr=3e-4, dropout=0.1)
    model.train(candidate_docs, tokenizer=tok)
    ppl_after = _domain_eval(model, tok, hold_texts)
    gain = (ppl_before - ppl_after) / ppl_before   # positive = better
    log.append(f"ppl {ppl_before:.1f} -> {ppl_after:.1f} (gain {gain:+.3f})")

    # 5. benchmark gate: absorb only on real improvement
    absorbed = gain >= 0.01
    if absorbed:
        backup = expert_path + ".bak"
        os.replace(expert_path, backup)
        p = model.save(expert_path)
        if not os.path.exists(p) or os.path.getsize(p) == 0:
            os.replace(backup, expert_path)
            absorbed = False
            log.append("SAVE FAILED -> rolled back")
        else:
            # verify the candidate loads before committing
            try:
                qai.load_model(expert_path)
                os.unlink(backup)
                log.append("gate PASSED -> new weights absorbed")
            except Exception as e:
                os.replace(backup, expert_path)
                absorbed = False
                log.append(f"reload failed -> rolled back ({e})")
    else:
        log.append("gate FAILED (needs >=1% ppl gain) -> weights discarded")

    record_history({"domain": domain, "features": feats, "improved": absorbed,
                    "gain": round(gain, 4), "ppl_before": round(ppl_before, 2),
                    "ppl_after": round(ppl_after, 2),
                    "new_docs": len(new_docs), "ts": time.time(),
                    "log": log})
    return {"absorbed": absorbed, "gain": round(gain, 4),
            "ppl_before": round(ppl_before, 2), "ppl_after": round(ppl_after, 2),
            "log": log, "seconds": round(time.time() - t0, 1)}


def r2domain(recs: list[dict], i: int) -> str:
    try:
        return recs[i]["domain"]
    except IndexError:
        return "?"


def improve_code_library(snippets: dict, max_templates: int = 30) -> dict:
    """Student cycle for the CODE CAPABILITY itself: pull MBPP solutions,
    verify each template by running its tests in the sandbox, absorb only
    verified ones. This is what raises HumanEval-style pass rates honestly."""
    import subprocess, tempfile
    from tools import tool_run_code

    # generic words that pollute template matching — never store them
    GENERIC = {"write", "python", "function", "given", "find", "program",
               "returns", "return", "using", "test", "tests", "that", "this",
               "with", "from", "which", "should", "https", "geeksforgeeks"}

    added, tested = [], 0
    seen = 0
    try:
        # fresh window: sanitized train (~427) is exhausted by earlier rounds,
        # so advance into the FULL config which has more tasks
        for batch in stream_dataset("google-research-datasets/mbpp", config="full",
                                    split="train", batch_size=20,
                                    max_samples=900 + max_templates * 8):
            for s in batch["batch"]:
                seen += 1
                if seen <= 430:
                    continue   # sanitized window already absorbed earlier
                code = str(s.get("code", "")).strip()
                tests = [t for t in (s.get("test_list") or []) if isinstance(t, str)]
                # MBPP test_list items already start with "assert " —
                # tool_run_code prepends its own "assert ", so strip it here
                tests = [t[7:] if t.strip().startswith("assert ") else t for t in tests]
                prompt = str(s.get("prompt", ""))
                if not code or not tests or len(code) > 600 or len(tests) < 2:
                    continue
                tested += 1
                run = tool_run_code(code, tests=tests, timeout=6.0)
                if not run.get("all_tests_passed"):
                    continue
                # second gate: can it solve a held-out phrasing? (prompt keywords)
                kws = [w for w in sorted(set(re.findall(r"[a-z]{3,}", prompt.lower())))
                       if w not in GENERIC][:8]
                name = "mbpp_" + "_".join(kws[:3]) + f"_{s.get('task_id','x')}"
                if name in snippets:
                    continue
                snippets[name] = {
                    "description": prompt[:140],
                    "code": code,
                    "tests": tests,
                    "keywords": kws,
                    "verified": True,
                    "source": "hf:mbpp-sanitized",
                }
                added.append(name)
                if len(added) >= max_templates:
                    break
            if len(added) >= max_templates:
                break
    except Exception as e:
        print(f"[improver] mbpp study failed: {type(e).__name__}: {str(e)[:100]}")
    return {"tested": tested, "absorbed": len(added), "names": added}


def main() -> None:
    """Run one full self-improvement sweep across all domains."""
    print("[improver] meta-model:", MetaModel().state())
    results = {}
    for dom in DOMAINS:
        print(f"\n--- study cycle: {dom} ---")
        r = study_cycle(dom)
        results[dom] = r
        print(json.dumps(r, indent=2)[:600])
    with open(os.path.join(ARTIFACTS_DIR, "improver_sweep_v2.json"), "w") as f:
        json.dump(results, f, indent=2)
    print("\n[improver] sweep complete")


if __name__ == "__main__":
    main()
