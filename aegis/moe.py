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

FRAMEWORK_DIR = (os.environ.get("AEGIS_ROOT") + "/qai-framework"
             if os.environ.get("AEGIS_ROOT")
             else os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               "..", "qai-framework"))
if FRAMEWORK_DIR not in sys.path:
    sys.path.insert(0, FRAMEWORK_DIR)

# torch is OPTIONAL: the cloud site runs the BM25-grounded brain without it
try:
    import torch
    torch.set_num_threads(2)
except Exception:  # no torch (cloud package limit) -> knowledge-only brain
    torch = None

from qai.tokenizers import WordTokenizer

AEGIS_DIR = (os.environ.get("AEGIS_ROOT") + "/aegis"
             if os.environ.get("AEGIS_ROOT")
             else os.path.dirname(os.path.abspath(__file__)))
CORPUS_DIR = os.path.join(AEGIS_DIR, "corpus")

# Weights directory selection, with automatic rollback: a broken/absent
# artifact must never brick the brain. Newer generations are picked ONLY when
# their round report proves the benchmark gates passed (merge-on-proof):
#   v8 (GB-scale, gates in V8_ROUND_REPORT.json accepted=true)
#     > v4 (promotion manifest) > v3 > v2 (tokenizer-only fallback).
def _report_accepted(dirpath: str, report_name: str) -> bool:
    try:
        rep = json.load(open(os.path.join(dirpath, report_name)))
        models = rep.get("models", {})
        if not models:
            return False
        core = models.get("core") or {}
        return bool(core.get("accepted"))
    except Exception:
        return False

def _pick_artifacts_dir() -> str:
    v8 = os.path.join(AEGIS_DIR, "artifacts", "v8-kaggle")
    if os.path.exists(os.path.join(v8, "core.qmodel")) and \
            _report_accepted(v8, "V8_ROUND_REPORT.json"):
        return v8
    v4 = os.path.join(AEGIS_DIR, "artifacts", "v4")
    if os.path.exists(os.path.join(v4, "core.qmodel")) and \
            os.path.exists(os.path.join(v4, "manifest_v4_promotion.json")):
        return v4
    v3 = os.path.join(AEGIS_DIR, "artifacts", "v3")
    if os.path.exists(os.path.join(v3, "core.qmodel")):
        return v3
    # no champion qmodels (cloud knowledge-only deploy): still pick a dir
    # that carries the tokenizer so the brain boots without models.
    for d in (v8, v4, v3):
        if os.path.exists(os.path.join(d, "core_tokenizer.json")):
            return d
    return os.path.join(AEGIS_DIR, "artifacts", "v2")

ARTIFACTS_DIR = _pick_artifacts_dir()


def _default_router_data() -> str:
    v4 = os.path.join(CORPUS_DIR, "router_data_v4.jsonl")
    if os.path.exists(v4):
        return v4
    v31 = os.path.join(CORPUS_DIR, "router_data_v3_1.jsonl")
    if os.path.exists(v31):
        return v31
    v3 = os.path.join(CORPUS_DIR, "router_data_v3.jsonl")
    if os.path.exists(v3):
        return v3
    return os.path.join(CORPUS_DIR, "router_data.jsonl")

DOMAINS = ["code", "chat", "plan", "it-security", "tool-use"]
# NOTE: filenames must match what train_v3.py saves (f"expert_{domain}") —
# the old "expert_itsec" name here silently dropped the 4th expert on load.
EXPERT_OF = {"code": "expert_code", "chat": "expert_chat",
             "plan": "expert_plan", "it-security": "expert_it-security",
             "tool-use": "expert_tool-use"}


class Router:
    """Learned router: TF-IDF text -> domain probabilities.

    Two engines:
      * sklearn pipeline (default when available — exact behaviour),
      * numpy fallback loading corpus/router_model.json (exported from the
        fitted pipeline) so the cloud brain runs without sklearn/scipy.
    """

    TOKEN_RE = re.compile(r"(?u)\b\w\w+\b")

    def __init__(self, data_path: str | None = None):
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.linear_model import LogisticRegression
            from sklearn.pipeline import make_pipeline
            data_path = data_path or _default_router_data()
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
            self._np = None
        except Exception:
            # numpy-only fallback: exported router weights
            import base64
            import numpy as np
            model_path = os.path.join(AEGIS_DIR, "corpus", "router_model.json")
            with open(model_path, encoding="utf-8") as f:
                m = json.load(f)
            self.classes = m["classes"]
            self._np = {
                "vocab": m["vocab"],
                "idf": np.frombuffer(base64.b64decode(m["idf_b64"]),
                                     dtype=np.float32),
                "W": np.frombuffer(base64.b64decode(m["W_b64"]),
                                   dtype=np.float32).reshape(m["W_shape"]),
                "b": np.frombuffer(base64.b64decode(m["b_b64"]),
                                   dtype=np.float32),
            }
            self.train_accuracy = m.get("train_accuracy", None)

    @classmethod
    def _grams(cls, text: str) -> list[str]:
        """Mirror TfidfVectorizer(analyzer='word', ngram_range=(1,2))."""
        words = cls.TOKEN_RE.findall(text.lower())
        return words + [f"{w1} {w2}" for w1, w2 in zip(words, words[1:])]

    def _route_np(self, query: str) -> dict:
        import numpy as np
        np_cfg = self._np
        vocab, idf = np_cfg["vocab"], np_cfg["idf"]
        grams = self._grams(query[:2000])
        counts: dict[int, float] = {}
        for g in grams:
            idx = vocab.get(g)
            if idx is not None:
                counts[idx] = counts.get(idx, 0.0) + 1.0
        n_feat = len(idf)
        x = np.zeros(n_feat, dtype=np.float32)
        for idx, tf in counts.items():
            x[idx] = (1.0 + math.log(tf)) if tf > 1 else 1.0   # sublinear tf
        x *= idf
        norm = float(np.linalg.norm(x))
        if norm > 0:
            x /= norm
        z = self._np["W"] @ x + self._np["b"]
        e = np.exp(z - z.max())
        proba = e / e.sum()
        pairs = sorted(zip(self.classes, proba), key=lambda t: -t[1])
        return {"probs": {str(c): round(float(p), 4) for c, p in pairs},
                "top_domain": str(pairs[0][0]),
                "top_confidence": round(float(pairs[0][1]), 4)}

    def route(self, query: str) -> dict:
        if self._np is not None:
            return self._route_np(query)
        proba = self.pipe.predict_proba([query[:2000]])[0]
        pairs = sorted(zip(self.classes, proba), key=lambda t: -t[1])
        return {"probs": {str(c): round(float(p), 4) for c, p in pairs},
                "top_domain": str(pairs[0][0]),
                "top_confidence": round(float(pairs[0][1]), 4)}


def score_continuation(model, tok, prompt: str, continuation: str,
                       max_len: int = 96) -> float:
    """Mean NLL of `continuation` given `prompt` under a trained LM (lower=better)."""
    if torch is None:
        return float("inf")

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
        self.tok = None
        if os.path.exists(tok_path):
            # BaseTokenizer.load is a CLASSMETHOD: it builds and returns a new
            # tokenizer. Calling it as an instance method and ignoring the
            # return value (the old code) left self.tok unfitted -> every
            # generation died with "encode() called before fit()".
            # v7+: dispatch on the saved format — BPE-fast (Rust, 32k vocab)
            # vs the legacy WordTokenizer JSON.
            _head = open(tok_path, encoding="utf-8").read(64)
            if '"bpe_fast"' in _head:
                from qai.tokenizers.bpe_fast import BPETokenizerFast
                self.tok = BPETokenizerFast.load(tok_path)
            else:
                self.tok = WordTokenizer.load(tok_path)
        if self.tok is None:
            # cold start: fit from the corpus (same recipe as the trainer)
            corpus_file = os.path.join(CORPUS_DIR, "corpus_v3.jsonl")
            if not os.path.exists(corpus_file):
                corpus_file = os.path.join(CORPUS_DIR, "corpus_v2.jsonl")
            self.tok = WordTokenizer(lowercase=True, min_freq=2, max_vocab=12000)
            if os.path.exists(corpus_file):
                texts = [json.loads(ln)["text"] for ln in open(corpus_file,
                                                               encoding="utf-8")]
                self.tok.fit(texts)
            else:
                # last resort (cloud deploy): fit on a few knowledge chunks
                chunks = os.path.join(CORPUS_DIR, "chunks_v3.jsonl")
                if os.path.exists(chunks):
                    texts = [json.loads(ln)["text"] for ln in open(chunks,
                                                                   encoding="utf-8")][:4000]
                    self.tok.fit(texts)
                else:
                    self.tok.fit(["aegis defensive it security agent firewall "
                                  "malware phishing incident response "])  # minimal
        self.snippet_library = self._load_library()
        self.library_hits = 0
        self.core = None
        self.experts = {}
        self.expert_files = {}
        if torch is None:
            # cloud/no-torch mode: router + BM25 + verifier still work;
            # generative experts are simply absent.
            print("[moe] torch unavailable -> knowledge-only brain "
                  "(BM25 + router + verifier, no generative experts)",
                  flush=True)
            self.router = Router()
            self.trace = []
            self._math_analogy = None
            self.prove_last = None
            return
        try:
            self.core = qai.load_model(os.path.join(ARTIFACTS_DIR, "core.qmodel"))
        except Exception as e:
            # champion qmodels absent (cloud knowledge-only deploy): fall back
            # to the BM25-grounded brain instead of dying at import time.
            print(f"[moe] no core model ({e}) -> knowledge-only brain",
                  flush=True)
            self.router = Router()
            self.trace = []
            self._math_analogy = None
            self.prove_last = None
            return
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
        # ConnectionEngine for math (lazy-loaded on first math query)
        self._math_analogy = None
        self.prove_last = None      # last PROVE-stage record (for ThoughtLog)

    # ------------------------------------------------------------------ util
    @staticmethod
    def _load_library() -> dict:
        """Verified snippet library (sandbox-proven MBPP templates, maintained
        by the improver). Shared state in artifacts/v2/."""
        lib_path = os.path.join(AEGIS_DIR, "artifacts", "v2",
                                "snippet_library.json")
        if os.path.exists(lib_path):
            try:
                return json.load(open(lib_path))
            except Exception:
                return {}
        return {}

    def _library_code(self, description: str, relaxed: bool = False) -> str | None:
        """Retrieval-augmented code reuse: find the best-matching VERIFIED
        template, rename its entry point, re-prove it in the sandbox against
        its own tests. Only sandbox-passing code ever leaves this path.
        relaxed=True (caller supplies real tests that will judge the answer)
        lowers the keyword threshold to 2; otherwise 3 is required."""
        import re as _re
        from tools import tool_run_code
        entry_m = _re.search(r"def\s+(\w+)\s*\(", description)
        if not entry_m or not self.snippet_library:
            return None
        entry = entry_m.group(1)
        kws = set(_re.findall(r"[a-z]{4,}", description.lower()))
        best, best_ov = None, 0
        for snip in self.snippet_library.values():
            ov = len(kws & set(snip.get("keywords", [])))
            if ov > best_ov:
                best, best_ov = snip, ov
        min_ov = 2 if relaxed else 3
        if best is None or best_ov < min_ov:
            return None
        code = best["code"]
        m = _re.search(r"def\s+(\w+)\s*\(", code)
        if m and m.group(1) != entry:
            code = _re.sub(rf"\b{re.escape(m.group(1))}\b", entry, code)
        tests = best.get("tests", [])
        if tests:
            run = tool_run_code(code, tests=tests, timeout=6.0)
            if not run.get("all_tests_passed"):
                return None
        self.library_hits += 1
        self._log("library", f"matched {best.get('description','?')[:60]!r} "
                             f"(overlap {best_ov})")
        return code

    def _log(self, what: str, detail: str) -> None:
        self.trace.append({"step": what, "detail": detail[:200]})

    def _gen(self, model, prompt: str, max_new_tokens: int = 48,
             temperature: float = 0.7, top_k: int = 40,
             fluent: bool = False) -> str:
        try:
            kwargs = {}
            if fluent:
                # v2.8.0 fluency: framework-level repetition penalty + n-gram
                # blocking make chat answers visibly smoother (long loops
                # killed at the sampler, not after the fact).
                kwargs["repetition_penalty"] = 1.25
                kwargs["no_repeat_ngram_size"] = 3
            try:
                out = model.technique.generate(prompt,
                                               max_new_tokens=max_new_tokens,
                                               tokenizer=self.tok,
                                               temperature=temperature,
                                               top_k=top_k, **kwargs)
            except TypeError:
                # framework generate() without fluency kwargs (v1.8.30):
                # fall back to the supported sampler args instead of failing
                # the whole chat path (this killed every fluent answer).
                kwargs.clear()
                out = model.technique.generate(prompt,
                                               max_new_tokens=max_new_tokens,
                                               tokenizer=self.tok,
                                               temperature=temperature,
                                               top_k=top_k)
        except Exception as e:
            return f"[generation error: {e}]"
        # NOTE: technique.generate() returns the FULL text including the prompt
        # echo. We KEEP the echo here — completion-style tasks (HumanEval) need
        # the prompt (function signature) in the returned text. The verifier
        # strips the echo itself when scoring continuations.
        return out

    @staticmethod
    def _strip_echo(prompt: str, out: str) -> str:
        pl = prompt.lower()
        if out.lower().startswith(pl):
            return out[len(pl):].strip()
        return out

    # -------------------------------------------------------------- routing
    def route(self, query: str) -> dict:
        r = self.router.route(query)
        self._log("router", f"top={r['top_domain']} ({r['top_confidence']}) "
                            f"probs={r['probs']}")
        return r

    # ------------------------------------------------------------- generation
    def generate(self, query: str, max_new_tokens: int = 48,
                 temperature: float | None = None) -> dict:
        """Router-gated MoE generation with verifier selection."""
        self.trace = []
        r = self.route(query)
        if self.core is None or torch is None:
            # no-torch brain: report honestly, caller falls back to the
            # BM25-grounded composer + honesty gate.
            return {"winner": "knowledge-fallback", "answer": "",
                    "candidates": [], "router": r, "trace": self.trace}
        top_dom = r["top_domain"]
        conf = r["top_confidence"]

        prompt = query.strip()
        temp = temperature if temperature is not None else 0.7
        candidates = {}
        fluent = (r["top_domain"] == "chat")
        core_out = self._gen(self.core, prompt, max_new_tokens, temperature=temp,
                             fluent=fluent)
        candidates["core"] = core_out
        # BUG FIX (was: expert_name in self.experts): EXPERT_OF maps domains to
        # FILE names ("plan" -> "expert_plan"), but self.experts is keyed by
        # DOMAIN. The old check never matched, so experts were silently never
        # consulted in generate() — every answer since v2 was core-only.
        if top_dom in self.experts and conf >= 0.45:
            expert_out = self._gen(self.experts[top_dom], prompt, max_new_tokens,
                                   temperature=temp, fluent=fluent)
            candidates[EXPERT_OF.get(top_dom, top_dom)] = expert_out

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
            # score only the ACTUAL continuation (echoing the prompt must not
            # lower a candidate's NLL — prompt text is trivially predictable)
            cont = self._strip_echo(prompt, out)
            if not cont:
                scores[name] = float("inf")
                continue
            dom = NAME_TO_DOMAIN.get(name, "it-security")
            # weighted NLL under the two most probable domains
            top2 = [d for d, _ in sorted(weights.items(), key=lambda t: -t[1])[:2]]
            nlls = []
            for d in top2:
                m = self.experts.get(d)
                if m is not None:
                    nlls.append(score_continuation(m, self.tok, prompt, cont))
            base = score_continuation(self.core, self.tok, prompt, cont)
            w = weights.get(top_dom, 0.25)
            scores[name] = (0.6 * (min(nlls) if nlls else base) + 0.4 * base) \
                if nlls else base
        ranked = sorted(scores.items(), key=lambda t: t[1])
        winner = ranked[0][0] if ranked else "core"
        self._log("verifier", f"scores={ {k: (round(v,3) if v != float('inf') else 'inf') for k, v in ranked} }, "
                              f"winner={winner}")
        answer = candidates.get(winner, core_out)
        # PROVE stage (ConsciousLoop): math queries get their reasoning
        # executed in the sandbox; the connection engine first tries
        # "this is similar to this — can it work? let me prove".
        if self.looks_like_math(prompt):
            answer = self._prove_stage(prompt, answer, winner)
        # v8: tools_runtime bridge — the model can ACT, not just answer.
        # If the winning continuation contains a TOOL_CALL line, dispatch it
        # through the real sandboxed AEGIS tools (registered with
        # qai.tools_runtime via aegis.toolbridge) and append the observation.
        try:
            import toolbridge
            obs = toolbridge.parse_and_dispatch(answer)
            if obs:
                self._log("tool-call",
                          f"{obs['tool']}({json.dumps(obs['args'], default=str)[:120]}) "
                          f"-> {json.dumps(obs['result'], default=str)[:200]}")
                answer = (answer.split("TOOL_CALL:")[0].rstrip()
                          + "\n[tool " + obs["tool"] + " result]\n"
                          + json.dumps(obs["result"], default=str)[:600])
        except Exception as _te:      # never let the bridge kill generation
            self._log("tool-call-error", f"{type(_te).__name__}: {_te}")
        return {
            "query": query,
            "answer": answer,
            "winner": winner,
            "router": r,
            "candidates": {k: v[:160] for k, v in candidates.items()},
            "trace": list(self.trace),
        }

    # ------------------------------------------------------------- prove stage
    # v2.8.0: math-shape detection upgraded. The old detector missed plain
    # word problems without "how many/how much" in the first 120 chars, so
    # arithmetic never reached the PROVE stage. Now: digit presence + numeric
    # question vocabulary + arithmetic operators all count as math signals.
    _MATH_WORDS = ("how many", "how much", "how long", "total", "altogether",
                   "in total", "left with", "left over", "does he have",
                   "does she have", "do they have", "will he earn",
                   "will she earn", "does it cost", "did he spend",
                   "did she spend", "how old", "how far", "what percent",
                   "calculate", "compute")

    @staticmethod
    def looks_like_math(prompt: str) -> bool:
        """Shared math-shape detector (also used by agent.ask to bypass the
        BM25 extractive path — 2.7.1#1: retrieved gsm8k CHUNKS were answering
        math questions instead of the plan expert + PROVE)."""
        p = prompt.strip().lower()
        if p.startswith("q:") or "answer: <number>" in p:
            return True
        has_digits = bool(re.search(r"\d", p[:400]))
        words_hit = any(w in p[:300] for w in AEGISMoE._MATH_WORDS)
        ops = bool(re.search(r"\d\s*[+\-*/x×÷]\s*\d", p))
        return (has_digits and words_hit) or ops

    def _math_engine(self):
        if self._math_analogy is None:
            try:
                from math_analogy import MathAnalogy
                corpus = os.path.join(CORPUS_DIR, "corpus_v4.jsonl")
                if not os.path.exists(corpus):
                    corpus = os.path.join(CORPUS_DIR, "corpus_v3_1.jsonl")
                if not os.path.exists(corpus):
                    corpus = os.path.join(CORPUS_DIR, "corpus_v3.jsonl")
                self._math_analogy = MathAnalogy(corpus)
            except Exception as e:
                self._log("connection", f"math analogy engine unavailable: {e}")
                self._math_analogy = False
        return self._math_analogy or None

    def _prove_stage(self, prompt: str, answer: str, winner: str) -> str:
        """ConsciousLoop PROVE: (1) connection — retrieve a similar solved
        problem, transfer its chain, execute with the new numbers;
        (2) proof — recompute every arithmetic step in the model's own
        reasoning with exact sandbox arithmetic; (3) v2.8.0 PICK — a consensus
        rule over the three independent paths (stated / proven / analogy)
        decides the final answer, and the decision is VISIBLE."""
        try:
            from calc_prove import prove_math, answer_str
        except Exception:
            return answer
        record = {"connection": None, "proof": None, "pick": None}
        # ---- connection attempt
        engine = self._math_engine()
        if engine:
            try:
                q_only = prompt.strip()
                if q_only.lower().startswith("q:"):
                    q_only = q_only[2:].strip()
                q_only = re.split(r"\n\n|think step by step", q_only,
                                  flags=re.I)[0]
                ans_a, tr = engine.solve(q_only)
                if ans_a is not None and tr["score"] >= 0.35:
                    record["connection"] = {
                        "similar_to": tr["retrieved"], "score": tr["score"],
                        "chain": tr["chain"], "proven": ans_a}
                    self._log("connection",
                              f"similar problem (score {tr['score']}): "
                              f"{str(tr['retrieved'])[:60]} -> chain "
                              f"{len(tr['chain'])} steps, proven {ans_a}")
            except Exception as e:
                self._log("connection", f"failed: {str(e)[:80]}")
        # ---- proof of the model's own reasoning
        stated = None
        try:
            fixed, proof, prov_ans = prove_math(answer)
            record["proof"] = {"n_steps": proof["n_steps"],
                               "correct": proof["correct"],
                               "fixed": proof["fixed"],
                               "proven": prov_ans}
            m = re.search(r"answer\s*[:is]*\s*(-?[\d,\.]+)", answer.lower())
            if m:
                try:
                    stated = float(m.group(1).replace(",", ""))
                except ValueError:
                    stated = None
            if proof["n_steps"]:
                self._log("prove", f"{proof['n_steps']} steps executed, "
                                   f"{proof['correct']} correct, "
                                   f"{proof['fixed']} corrected -> "
                                   f"{answer_str(prov_ans)}")
        except Exception as e:
            self._log("prove", f"failed: {str(e)[:80]}")
        # ---- v2.8.0 PICK: consensus over independent paths (visible)
        conn = record.get("connection")
        prf = record.get("proof")
        proven = prf.get("proven") if prf else None
        analogy = conn.get("proven") if conn else None
        steps_n = prf.get("n_steps", 0) if prf else 0
        all_correct = bool(prf and prf["n_steps"] and prf["fixed"] == 0)
        picked, why = None, "no-paths"
        if analogy is not None and proven is not None and \
                abs(float(analogy) - float(proven)) < 1e-6:
            picked, why = analogy, "consensus: analogy == exact proof"
        elif analogy is not None and conn.get("score", 0) >= 0.5:
            picked, why = analogy, (f"analogy path, similarity "
                                    f"{conn['score']}")
        elif steps_n and proven is not None:
            picked = proven
            why = ("exact execution of my own steps"
                   + (", all steps already correct" if all_correct else ""))
        elif stated is not None:
            picked, why = stated, "model's stated answer (no steps parsed)"
        record["pick"] = {"value": picked, "why": why}
        if picked is not None:
            self._log("pick", f"{why} -> {answer_str(picked)}")
        self.prove_last = record
        # ---- compose visible epilogue; the LAST 'Answer:' line is the pick
        lines = [answer]
        if conn:
            lines.append(f"[CONNECTION] this is similar to: "
                         f"{str(conn['similar_to'])[:100]}... "
                         f"(similarity {conn['score']})")
            for st in conn["chain"]:
                lines.append(f"  prove: {st}")
            lines.append(f"  proven answer by analogy: {conn['proven']}")
        if prf and prf["n_steps"]:
            lines.append(f"[PROVE] sandbox executed {prf['n_steps']} "
                         f"arithmetic steps: {prf['correct']} correct, "
                         f"{prf['fixed']} corrected -> "
                         f"{answer_str(prf['proven'])}")
        if picked is not None:
            lines.append(f"[PICK] {why}")
            lines.append(answer_str(picked))
        return "\n".join(lines)

    # ------------------------------------------------------------- code path
    def generate_code(self, description: str, tests: list | None = None,
                      max_new_tokens: int = 96) -> dict:
        """Code queries: verified-library first (sandbox-proven reuse), then
        router picks expert_code at low temperature; tests decide the winner."""
        from tools import tool_run_code
        self.trace = []
        r = self.route(description)
        self._log("router", f"top={r['top_domain']} ({r['top_confidence']})")
        prompt = description.strip()

        # honest capability lever: reuse only sandbox-VERIFIED templates
        lib_code = self._library_code(prompt, relaxed=tests is not None)
        if lib_code:
            if tests:
                run = tool_run_code(lib_code, tests=tests, timeout=6.0)
                if run.get("all_tests_passed"):
                    self._log("library-proved", "template passed the given tests")
                    return {"answer": lib_code, "winner": "library",
                            "router": r, "candidates": {"library": lib_code[:160]},
                            "trace": list(self.trace)}
            else:
                return {"answer": lib_code, "winner": "library",
                        "router": r, "candidates": {"library": lib_code[:160]},
                        "trace": list(self.trace)}

        outs = {"expert_code": self._gen(self.experts.get("code", self.core), prompt,
                                         max_new_tokens, temperature=0.25),
                "core": self._gen(self.core, prompt, max_new_tokens,
                                  temperature=0.25)}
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
