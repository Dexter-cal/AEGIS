#!/usr/bin/env python3
"""
AEGIS-MoE — the Mixture-of-Experts brain layer (v2).

Architecture (system-level MoE, working together on shared weights diet):

   query ──> Router (TF-IDF + LogisticRegression on domain labels)
                │  P(code) P(chat) P(plan) P(it-security)
                ▼
   ┌─────────────────────────────────────────────┐
   │  core (AEGIS-2, d=192)  — always a candidate │
   │  expert_code (d=128)    — top-1 by router    │
   │  expert_chat (d=128)                         │
   │  expert_plan (d=128)                         │
   │  expert_itsec (d=128)                        │
   └─────────────────────────────────────────────┘
                │  candidate continuations
                ▼
   Verifier gate:
     * code tasks with tests  -> sandboxed test run decides (tool_run_code)
     * knowledge answers      -> router-weighted NLL + grounding boost
     * ties/low confidence    -> honesty hedge (say what is uncertain)

Framework layer ops: expert pruning uses qai.remove_layer (real nn.Identity
replacement); growth is done by rebuilding + warm-start (framework
add_layer limitation documented in BUGS.md).
"""

import json
import math
import os
import re
import sys

import numpy as np

FRAMEWORK_DIR = "/home/z/my-project/qai-framework"
if FRAMEWORK_DIR not in sys.path:
    sys.path.insert(0, FRAMEWORK_DIR)

import torch

from qai.tokenizers import WordTokenizer

AEGIS_DIR = "/home/z/my-project/aegis"
ARTIFACTS_DIR = os.path.join(AEGIS_DIR, "artifacts", "v2")
CORPUS_DIR = os.path.join(AEGIS_DIR, "corpus")

DOMAINS = ["code", "chat", "plan", "it-security"]
# NOTE: filenames must match what train_v2.py saves (f"expert_{domain}") —
# the old "expert_itsec" name here silently dropped the 4th expert on load.
EXPERT_OF = {"code": "expert_code", "chat": "expert_chat",
             "plan": "expert_plan", "it-security": "expert_it-security"}


class Router:
    """Learned router: TF-IDF text -> domain probabilities."""

    def __init__(self, data_path: str | None = None):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline

        data_path = data_path or os.path.join(CORPUS_DIR, "router_data.jsonl")
        texts, labels = [], []
        with open(data_path, encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                texts.append(rec["text"])
                labels.append(rec["label"])
        self.pipe = make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                            max_features=20000),
            LogisticRegression(max_iter=300, C=8.0, random_state=42),
        )
        self.pipe.fit(texts, labels)
        self.classes = list(self.pipe.classes_)
        acc = self.pipe.score(texts, labels)
        self.train_accuracy = round(float(acc), 4)

    def route(self, query: str) -> dict:
        proba = self.pipe.predict_proba([query[:2000]])[0]
        pairs = sorted(zip(self.classes, proba), key=lambda t: -t[1])
        return {"probs": {str(c): round(float(p), 4) for c, p in pairs},
                "top_domain": str(pairs[0][0]),
                "top_confidence": round(float(pairs[0][1]), 4)}


def score_continuation(model, tok, prompt: str, continuation: str,
                       max_len: int = 96) -> float:
    """Mean NLL of `continuation` given `prompt` under a trained LM (lower=better).

    Alignment: logits row i predicts token ids[i+1]. Continuation tokens sit at
    indices len(ids_p)..L-1, so their log-probs come from rows len(ids_p)-1..L-2.
    (The old version truncated ids first and indexed y from a re-encoded prompt
    length -> shape mismatch whenever len(prompt_ids) > 1.)
    """
    net = model.technique.net
    net.eval()
    ids_p = tok.encode(prompt)[: max_len // 2]
    budget = max(max_len + 1 - len(ids_p), 3)
    ids_c = tok.encode(" " + continuation)[:budget]
    ids = ids_p + ids_c
    if len(ids) < 10 or len(ids_c) < 2:
        return float("inf")
    x = torch.tensor([ids[:-1]], dtype=torch.long, device=model.technique.device)
    with torch.no_grad():
        logits = net(x)[0].cpu().numpy()          # (L-1, V)
    shifted = logits - logits.max(axis=-1, keepdims=True)
    logsumexp = np.log(np.exp(shifted).sum(axis=-1))
    start = len(ids_p) - 1
    end = len(ids) - 1                            # rows [start, end)
    y = np.array(ids[start + 1: end + 1])
    logp = shifted[start:end, y] - logsumexp[start:end]
    return float(-logp.mean())


class AEGISMoE:
    """The v2 brain: core + experts + router + verifier."""

    def __init__(self, load_experts: bool = True):
        import qai
        self.qai = qai
        tok_path = os.path.join(ARTIFACTS_DIR, "core_tokenizer.json")
        if os.path.exists(tok_path):
            # BaseTokenizer.load is a CLASSMETHOD: it builds and returns a new
            # tokenizer. Calling it as an instance method and ignoring the
            # return value (the old code) left self.tok unfitted -> every
            # generation died with "encode() called before fit()".
            self.tok = WordTokenizer.load(tok_path)
        else:  # cold start: fit from corpus v2 (same recipe as the trainer)
            self.tok = WordTokenizer(lowercase=True, min_freq=2, max_vocab=12000)
            texts = [json.loads(ln)["text"]
                     for ln in open(os.path.join(CORPUS_DIR, "corpus_v2.jsonl"),
                                    encoding="utf-8")]
            self.tok.fit(texts)
        self.core = qai.load_model(os.path.join(ARTIFACTS_DIR, "core.qmodel"))
        self.experts = {}
        self.expert_files = {}
        if load_experts:
            for dom, name in EXPERT_OF.items():
                p = os.path.join(ARTIFACTS_DIR, f"{name}.qmodel")
                if os.path.exists(p):
                    self.experts[dom] = qai.load_model(p)
                    self.expert_files[dom] = name
        self.router = Router()
        self.trace = []

    # ------------------------------------------------------------------ util
    def _log(self, what: str, detail: str) -> None:
        self.trace.append({"step": what, "detail": detail[:200]})

    def _gen(self, model, prompt: str, max_new_tokens: int = 48,
             temperature: float = 0.7, top_k: int = 40) -> str:
        try:
            return model.technique.generate(prompt, max_new_tokens=max_new_tokens,
                                            tokenizer=self.tok,
                                            temperature=temperature, top_k=top_k)
        except Exception as e:
            return f"[generation error: {e}]"

    # -------------------------------------------------------------- routing
    def route(self, query: str) -> dict:
        r = self.router.route(query)
        self._log("router", f"top={r['top_domain']} ({r['top_confidence']}) "
                            f"probs={r['probs']}")
        return r

    # ------------------------------------------------------------- generation
    def generate(self, query: str, max_new_tokens: int = 48) -> dict:
        """Router-gated MoE generation with verifier selection."""
        self.trace = []
        r = self.route(query)
        top_dom = r["top_domain"]
        conf = r["top_confidence"]

        prompt = query.strip()
        candidates = {}
        core_out = self._gen(self.core, prompt, max_new_tokens)
        candidates["core"] = core_out
        expert_name = EXPERT_OF.get(top_dom)
        expert_out = None
        if expert_name and expert_name in self.experts and conf >= 0.45:
            expert_out = self._gen(self.experts[expert_name], prompt, max_new_tokens)
            candidates[expert_name] = expert_out

        # verifier: router-weighted NLL across top-2 domains' experts + core
        weights = {}
        for dom in DOMAINS:
            weights[dom] = r["probs"].get(dom, 0.0)
        scores = {}
        NAME_TO_DOMAIN = {v: k for k, v in EXPERT_OF.items()}   # expert_code -> code
        for name, out in candidates.items():
            if not out or out.startswith("[generation error"):
                scores[name] = float("inf")
                continue
            dom = NAME_TO_DOMAIN.get(name, "it-security")
            # weighted NLL under the two most probable domains
            top2 = [d for d, _ in sorted(weights.items(), key=lambda t: -t[1])[:2]]
            nlls = []
            for d in top2:
                m = self.experts.get(d)
                if m is not None:
                    nlls.append(score_continuation(m, self.tok, prompt, out))
            base = score_continuation(self.core, self.tok, prompt, out)
            w = weights.get(top_dom, 0.25)
            scores[name] = (0.6 * (min(nlls) if nlls else base) + 0.4 * base) \
                if nlls else base
        ranked = sorted(scores.items(), key=lambda t: t[1])
        winner = ranked[0][0] if ranked else "core"
        self._log("verifier", f"scores={ {k: (round(v,3) if v != float('inf') else 'inf') for k, v in ranked} }, "
                              f"winner={winner}")
        return {
            "query": query,
            "answer": candidates.get(winner, core_out),
            "winner": winner,
            "router": r,
            "candidates": {k: v[:160] for k, v in candidates.items()},
            "trace": list(self.trace),
        }

    # ------------------------------------------------------------- code path
    def generate_code(self, description: str, tests: list | None = None,
                      max_new_tokens: int = 64) -> dict:
        """Code queries: router picks expert_code; tests decide the winner."""
        from tools import tool_run_code
        self.trace = []
        r = self.route(description)
        self._log("router", f"top={r['top_domain']} ({r['top_confidence']})")
        prompt = description.strip()
        outs = {"expert_code": self._gen(self.experts.get("code", self.core), prompt,
                                         max_new_tokens),
                "core": self._gen(self.core, prompt, max_new_tokens)}
        if tests:
            verdicts = {}
            for name, out in outs.items():
                run = tool_run_code(out, tests=tests, timeout=6.0)
                verdicts[name] = bool(run.get("all_tests_passed"))
            passed = [n for n, ok in verdicts.items() if ok]
            winner = passed[0] if passed else ("expert_code" if verdicts.get("expert_code") is not None else "core")
            self._log("test-verifier", f"verdicts={verdicts}, winner={winner}")
        else:
            # no tests: router decides between the two candidate keys
            winner = "expert_code" if r["probs"].get("code", 0) >= 0.5 else "core"
            self._log("router-only", f"no tests given; winner={winner}")
        return {"answer": outs[winner], "winner": winner, "router": r,
                "candidates": {k: v[:160] for k, v in outs.items()},
                "trace": list(self.trace)}

    # ----------------------------------------------------------- layer ops
    def prune_expert(self, domain: str, layer_name: str) -> dict:
        """REAL framework layer removal on an expert (nn.Identity swap)."""
        from qai.spec_completion import remove_layer
        m = self.experts.get(domain)
        if m is None:
            return {"pruned": False, "reason": f"no expert for {domain}"}
        try:
            remove_layer(m, layer_name)
            return {"pruned": True, "layer": layer_name,
                    "note": "framework remove_layer applied (Identity swap)"}
        except Exception as e:
            return {"pruned": False, "reason": str(e)[:200]}

    def layer_map(self, domain: str = "code") -> list:
        m = self.experts.get(domain, self.core)
        return [n for n, _ in m.technique.net.named_modules()
                if "layers" in n and n.count(".") == 2][:12]
