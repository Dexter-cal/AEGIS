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
CORPUS_DIR = os.path.join(AEGIS_DIR, "corpus")

# v3 weights directory, with automatic rollback to v2 when v3 is missing
# (a broken/absent v3 artifact must never brick the brain).
def _pick_artifacts_dir() -> str:
    v3 = os.path.join(AEGIS_DIR, "artifacts", "v3")
    if os.path.exists(os.path.join(v3, "core.qmodel")):
        return v3
    return os.path.join(AEGIS_DIR, "artifacts", "v2")

ARTIFACTS_DIR = _pick_artifacts_dir()


def _default_router_data() -> str:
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
    """Learned router: TF-IDF text -> domain probabilities."""

    def __init__(self, data_path: str | None = None):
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
        self.last_raw_query = ""
        tok_path = os.path.join(ARTIFACTS_DIR, "core_tokenizer.json")
        if os.path.exists(tok_path):
            # BaseTokenizer.load is a CLASSMETHOD: it builds and returns a new
            # tokenizer. Calling it as an instance method and ignoring the
            # return value (the old code) left self.tok unfitted -> every
            # generation died with "encode() called before fit()".
            self.tok = WordTokenizer.load(tok_path)
        else:  # cold start: fit from corpus v3 (same recipe as the trainer)
            corpus_file = os.path.join(CORPUS_DIR, "corpus_v3.jsonl")
            if not os.path.exists(corpus_file):
                corpus_file = os.path.join(CORPUS_DIR, "corpus_v2.jsonl")
            self.tok = WordTokenizer(lowercase=True, min_freq=2, max_vocab=12000)
            texts = [json.loads(ln)["text"] for ln in open(corpus_file,
                                                           encoding="utf-8")]
            self.tok.fit(texts)
        self.snippet_library = self._load_library()
        self.library_hits = 0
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
             temperature: float = 0.7, top_k: int = 40) -> str:
        try:
            out = model.technique.generate(prompt, max_new_tokens=max_new_tokens,
                                           tokenizer=self.tok,
                                           temperature=temperature, top_k=top_k)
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

    # -------------------------------------------------------------- v9 bridge
    def _v9_chat(self, prompt: str, max_new_tokens: int,
                 temperature: float) -> str | None:
        """Accepted v9 chat expert, kernel-exact protocol (BPE 32k, temp 0.75).
        Returns None when the bridge is unavailable OR the draft fails the
        runtime fluency / router gates — the MoE then keeps its verifier
        winner. Never raises: a broken bridge must not brick the brain."""
        try:
            from v9_bridge import available, chat_gate, fluent, generate
            if not available():
                return None
            draft = generate(prompt, max_new_tokens=max(60, max_new_tokens))
            gated = chat_gate(draft)
            if gated is None or not fluent(gated):
                self._log("v9_bridge", "draft rejected by chat/fluency gate — "
                          "falling back to verifier winner")
                return None
            return gated.strip()
        except Exception as e:
            self._log("v9_bridge", f"error: {str(e)[:80]} — bridge skipped")
            return None

    # -------------------------------------------------------------- v10
    def _v10_tooluse(self, prompt: str, max_new_tokens: int,
                     temperature: float) -> str | None:
        """Accepted v10-round-3 tool-use expert, kernel-exact protocol
        (BPE 32k, temp 0.75, SYSTEM/USER template). Best-of-3 sampled
        drafts (draft_score picks the strongest). Returns None when the
        bridge is unavailable OR no draft passes the tool/fluency gates —
        the MoE then keeps its verifier winner. Never raises."""
        try:
            from v10_bridge import available, generate_best
            if not available():
                return None
            # raw user query (the bridge scores topical overlap against it)
            raw = self.last_raw_query or prompt
            draft = generate_best(prompt,
                                  max_new_tokens=max(90, max_new_tokens),
                                  n=3, raw_query=raw)
            if draft is None:
                self._log("v10_bridge", "all 3 drafts rejected by tool/"
                          "fluency gates — falling back to verifier winner")
                return None
            return draft.strip()
        except Exception as e:
            self._log("v10_bridge", f"error: {str(e)[:80]} — bridge skipped")
            return None

    # -------------------------------------------------------------- routing
    def route(self, query: str) -> dict:
        r = self.router.route(query)
        self._log("router", f"top={r['top_domain']} ({r['top_confidence']}) "
                            f"probs={r['probs']}")
        return r

    # ------------------------------------------------------------- bleed guard
    _TOOL_MARKER = re.compile(r"<\s*/?\s*tool_call\s*>", re.I)
    _JSON_FRAG = re.compile(r'\{[^{}]{0,120}"":[^{}]{0,160}\}')
    # tool-schema JSON leak (2026-12-20): tool-use formatting bleeds as
    # {"name": "get_random_joke", ...} WITHOUT the aegis: prefix — cut any
    # JSON object carrying tool-schema keys for non-tool-use winners
    _TOOL_JSON = re.compile(r'\{[^{}]{0,80}"(?:name|arguments|parameters)"\s*:', re.I)
    _ROLE_JSON = re.compile(r"\baegis:\s*(?=[{\"])")
    _NOISE_RUN = re.compile(r'[\s"]*[{}()\[\]:;,."]{2,}[\s"]*')
    # fabricated-turn marker (2026-12-20 fix): MoE drafts trained on the
    # "user: ...\naegis:" template sometimes CONTINUE the dialogue by
    # inventing the next turn ("...the world? aegis: oh! aegis: i am").
    # Same protocol as v9_bridge's fabricated-turn cut: any inline
    # user:/aegis: marker ENDS the answer. Tool-use winners untouched.
    _TURN_MARKER = re.compile(r"\b(?:user|aegis|system|human|assistant)\s*:", re.I)

    @classmethod
    def _sanitize_toolbleed(cls, text: str) -> str:
        """Domain-format bleed guard (fluency fix, 2026-12-19).

        The tool-use expert (held-out ppl 5.2) is SO good at tool-call
        format that its template leaks into chat/core generations —
        greetings came back as `hello! ... < / tool_call >{" name":""`.
        For every winner whose domain is NOT tool-use, cut the answer at
        the first tool-call marker, drop empty-key JSON fragments and
        role-prefixed JSON, then collapse quote/brace noise runs.
        Tool-use winners keep their format untouched.
        """
        if not text:
            return text
        out = cls._TOOL_MARKER.split(text)[0]
        out = cls._TURN_MARKER.split(out)[0]     # fabricated-turn cut
        out = cls._TOOL_JSON.split(out)[0]       # tool-schema JSON cut
        out = cls._ROLE_JSON.sub(" ", out)
        out = cls._JSON_FRAG.sub(" ", out)
        out = cls._NOISE_RUN.sub(" ", out)
        out = re.sub(r"\s{2,}", " ", out).strip(" \"',;:")
        # trailing bare role word: a fabricated turn cut off mid-token
        # ("tell me a joke! aegis")
        out = re.sub(r"\s*\b(?:user|aegis|system|human|assistant)\s*$",
                     "", out, flags=re.I).strip(" \"',;:")
        return out

    # ------------------------------------------------------------- generation
    def generate(self, query: str, max_new_tokens: int = 48,
                 temperature: float | None = None) -> dict:
        """Router-gated MoE generation with verifier selection."""
        self.trace = []
        self.last_raw_query = query          # for v10 bridge topical scoring
        r = self.route(query)
        top_dom = r["top_domain"]
        conf = r["top_confidence"]

        prompt = query.strip()
        temp = temperature if temperature is not None else 0.7
        candidates = {}
        core_out = self._gen(self.core, prompt, max_new_tokens, temperature=temp)
        candidates["core"] = core_out
        # BUG FIX (was: expert_name in self.experts): EXPERT_OF maps domains to
        # FILE names ("plan" -> "expert_plan"), but self.experts is keyed by
        # DOMAIN. The old check never matched, so experts were silently never
        # consulted in generate() — every answer since v2 was core-only.
        if top_dom in self.experts and conf >= 0.45:
            expert_out = self._gen(self.experts[top_dom], prompt, max_new_tokens,
                                   temperature=temp)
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
            # verifier structural penalty (2026-12-20): NLL alone lets a
            # 3-token degenerate echo ("the? aegis") win because short
            # sequences accumulate less error. Drafts that fail the same
            # fluency gates the runtime bridge applies get a fixed
            # penalty so fluent candidates outrank them.
            cw = re.findall(r"[A-Za-z']+", cont)
            c_uniq = len(set(x.lower() for x in cw)) / max(len(cw), 1)
            if len(cw) < 6 or c_uniq <= 0.5 \
                    or self._TOOL_MARKER.search(cont) \
                    or self._TURN_MARKER.search(cont):
                scores[name] += 2.0
        ranked = sorted(scores.items(), key=lambda t: t[1])
        winner = ranked[0][0] if ranked else "core"
        self._log("verifier", f"scores={ {k: (round(v,3) if v != float('inf') else 'inf') for k, v in ranked} }, "
                              f"winner={winner}")
        answer = candidates.get(winner, core_out)
        # ------------------------------------------------------------- v9
        # V9 CHAT-FIRST POLICY: the accepted v9 chat expert (Kaggle round:
        # ppl 7.26, all gates pass, trained on 238M chat + 9.9M dictionary
        # tokens with its own 32k BPE tokenizer) outranks the v3-era brain on
        # conversational traffic. The verifier above cannot compare it fairly
        # (different tokenizer => incomparable NLL scales), so when the ROUTER
        # says chat, the v9 draft wins by default — but ONLY after passing
        # the runtime fluency + router gates; a failing draft falls back to
        # the verifier winner ("no mercy" gates, no silent downgrades).
        if top_dom == "chat" or r["probs"].get("chat", 0.0) >= 0.30:
            v9_answer = self._v9_chat(prompt, max_new_tokens, temp)
            if v9_answer is not None:
                answer = v9_answer
                winner = "v9_chat"
                candidates["v9_chat"] = v9_answer
                self._log("v9_bridge", "chat-first policy engaged — "
                          "params 23.2M ppl 7.26 (gates PASS)")
        # ------------------------------------------------------------- v10
        # V10 TOOL-USE-FIRST POLICY (2026-12-20): the v10 round-3 kernel
        # produced the first tool-use expert ever to pass the gates
        # (23.2M params BPE-32k, held-out ppl 6.01, coherence PASS — the
        # v3 expert is 2.8M params word-level). Same policy family as the
        # v9 chat-first rule: when the ROUTER says tool-use, the v10 draft
        # wins by default — but ONLY after the tool gate + fluency gate;
        # a failing draft falls back to the verifier winner.
        if (winner != "v9_chat"
                and (top_dom == "tool-use"
                     or r["probs"].get("tool-use", 0.0) >= 0.30)):
            v10_answer = self._v10_tooluse(prompt, max_new_tokens, temp)
            if v10_answer is not None:
                answer = v10_answer
                winner = "v10_tool-use"
                candidates["v10_tool-use"] = v10_answer
                self._log("v10_bridge", "tool-use-first policy engaged — "
                          "params 23.2M ppl 6.01 (gates PASS)")
        # domain-format bleed guard: only tool-use answers may contain
        # tool-call markup; every other winner gets sanitized
        # bridge winners map to their true domains: "v10_tool-use" IS a
        # tool-use winner (its tool-call JSON must NOT be sanitized away),
        # "v9_chat" is a chat winner (sanitize applies).
        wdom = ("tool-use" if winner == "v10_tool-use"
                else "chat" if winner == "v9_chat"
                else NAME_TO_DOMAIN.get(winner))
        if wdom != "tool-use":
            answer = self._sanitize_toolbleed(answer)
            # leading echo strip (2026-12-20): drafts repeat the question
            # before answering ("what is a firewall? aegis: ..."); after the
            # fabricated-turn cut the echo is all that remains. The answer
            # must be new words, not the question played back.
            qn = re.sub(r"[^a-z0-9 ]", "", prompt.lower()).strip()
            an = re.sub(r"[^a-z0-9 ]", "", (answer or "").lower()).strip()
            if qn and an.startswith(qn):
                answer = answer[len(prompt):].strip(" ?.!\"'") \
                    if len(answer) > len(prompt) else ""
            # degenerate-residue guard (2026-12-20, fluency probe finding):
            # the strips can leave junk fragments ('=" hello answer -',
            # 'what are you better') that are NOT answers but are non-empty,
            # so the old `if not answer` fallback never fired. A residue
            # below 6 words (or without 3 consecutive letters) is no answer
            # at all -> honest fallback instead of shipping junk.
            if answer and wdom != "tool-use":
                _res_words = [w for w in re.findall(r"[a-zA-Z']{2,}", answer)]
                if len(_res_words) < 6 or not re.search(r"[a-z]{3}", answer):
                    self._log("sanitizer", f"degenerate residue "
                              f"{answer[:40]!r} -> honest fallback")
                    answer = ""
            if not answer:
                answer = "I don't know what to say to that yet." \
                    if wdom != "tool-use" else answer
        # PROVE stage (ConsciousLoop): math queries get their reasoning
        # executed in the sandbox; the connection engine first tries
        # "this is similar to this — can it work? let me prove".
        if (self._looks_like_math(prompt)
                or self._ARITH_RE.search(prompt.strip().rstrip("?.! "))):
            direct = self._direct_math(prompt)
            if direct is not None:
                # plain arithmetic never goes through a language draft:
                # the sandbox computes it and the answer IS the proof.
                answer, winner = direct
                candidates["sandbox-math"] = answer
            else:
                answer = self._prove_stage(prompt, answer, winner)
        return {
            "query": query,
            "answer": answer,
            "winner": winner,
            "router": r,
            "candidates": {k: v[:160] for k, v in candidates.items()},
            "trace": list(self.trace),
        }

    # ------------------------------------------------------------- prove stage
    @staticmethod
    def _looks_like_math(prompt: str) -> bool:
        p = prompt.strip().lower()
        return (p.startswith("q:") or "answer: <number>" in p
                or "how many" in p[:120] or "how much" in p[:120])

    _ARITH_RE = re.compile(
        r"(-?\d+(?:\.\d+)?)\s*"
        r"(\+|-|x|\*|/|plus|minus|times|multiplied\s+by|divided\s+by|over)\s*"
        r"(-?\d+(?:\.\d+)?)\s*(?:=|\?)?\s*$", re.I)
    _OP_SYM = {"plus": "+", "minus": "-", "times": "*", "x": "*",
               "multiplied by": "*", "divided by": "/", "over": "/"}

    def try_sandbox_math(self, prompt: str) -> str | None:
        """Public gate: plain-arithmetic questions NEVER depend on the router
        or on any language draft. The sandbox computes; the answer IS the
        proof. Returns the verified answer string, or None when the prompt is
        not simple arithmetic (word problems keep the PROVE/connection path)."""
        try:
            from calc_prove import _fmt, safe_eval
        except Exception:
            return None
        p = prompt.strip().rstrip("?").strip()
        m = self._ARITH_RE.search(p)
        if not m:
            return None
        # reject when the text around the match is long prose (word problems
        # belong to the PROVE/connection path, not the direct evaluator)
        if len(p[:m.start()].strip()) > 40:
            return None
        a, op, b = m.group(1), m.group(2).strip().lower(), m.group(3)
        sym = self._OP_SYM.get(op, op if op in "+-*/" else None)
        if sym is None:
            return None
        expr = f"{a} {sym} {b}" if sym != "/" else f"({a}) / ({b})"
        try:
            val = safe_eval(expr)
        except Exception:
            return None
        if val is None:
            return None
        self.prove_last = {"connection": None, "proof": {
            "n_steps": 1, "correct": 1, "fixed": 0, "propagated": 0,
            "details": [{"expr": expr, "computed": val, "status": "proven"}],
            "source": "direct-arithmetic"}}
        self._log("sandbox-math", f"{expr} = {_fmt(val)} — computed in "
                  "sandbox, zero model draft")
        return (f"{a.strip()} {sym} {b.strip()} = {_fmt(val)} "
                f"(computed in my sandbox — verified, not guessed)")

    def _direct_math(self, prompt: str) -> tuple | None:
        """generate()-internal wrapper: (answer, winner) for the arithmetic
        fast path, or None to keep the normal draft/verify pipeline."""
        ans = self.try_sandbox_math(prompt)
        if ans is None:
            return None
        return (ans, "sandbox-math")


    def _math_engine(self):
        if self._math_analogy is None:
            try:
                from math_analogy import MathAnalogy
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
        reasoning with exact sandbox arithmetic. Everything is visible."""
        try:
            from calc_prove import prove_math, answer_str
        except Exception:
            return answer
        record = {"connection": None, "proof": None}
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
        try:
            fixed, proof, prov_ans = prove_math(answer)
            record["proof"] = {"n_steps": proof["n_steps"],
                               "correct": proof["correct"],
                               "fixed": proof["fixed"],
                               "proven": prov_ans}
            if proof["n_steps"]:
                self._log("prove", f"{proof['n_steps']} steps executed, "
                                   f"{proof['correct']} correct, "
                                   f"{proof['fixed']} corrected -> "
                                   f"{answer_str(prov_ans)}")
        except Exception as e:
            self._log("prove", f"failed: {str(e)[:80]}")
        self.prove_last = record
        # ---- compose visible epilogue (honest: shows which path won)
        lines = [answer]
        conn = record.get("connection")
        prf = record.get("proof")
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
