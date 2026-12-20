#!/usr/bin/env python3
"""
v10_bridge.py — wire the ACCEPTED v10-round-3 tool-use expert into the local
AEGIS brain.

Provenance (aegis/artifacts/v10/expert_tool-use_report.json, Kaggle kernel
`aegis-v10-round-3`, run completed 2026-12-20):
    expert_tool-use: 23,221,248 params (d384/6L/6H, 32k BPE), held-out ppl
    6.014 (sft variant), gates: ppl PASS, coherence PASS -> ACCEPTED.
    First tool-use expert ever to pass the "no mercy" gates (v9's deadline
    killed tool-use before epoch 1; v3's expert is 2.8M params word-level).

This module mirrors v9_bridge.py and is the ONLY place that knows the
kernel-exact generation protocol for this expert:
    - template:  "SYSTEM: You can call functions to answer questions.\\nUSER: {q}\\n"
                 (the exact kernel probe shape from train_v10_kernel.py)
    - sampling:  temperature 0.75, multinomial, EOS-aware, block 512
    - scoring:   mean per-token NLL over the continuation
Everything else (router, verifier, sanitizers) stays in moe.py.
"""

import json
import os
import re
import sys

FRAMEWORK_DIR = "/home/z/my-project/qai-framework"
AEGIS_DIR = "/home/z/my-project/aegis"
for p in (FRAMEWORK_DIR, AEGIS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

V10_DIR = os.path.join(AEGIS_DIR, "artifacts", "v10")
TU_MODEL = os.path.join(V10_DIR, "expert_tool-use.qmodel")
TOK_PATH = os.path.join(V10_DIR, "core_tokenizer.json")
REPORT = os.path.join(V10_DIR, "expert_tool-use_report.json")

BLOCK = 512
EOS = 3
TEMP = 0.75

state = {"model": None, "tok": None, "eos": EOS, "loaded": False,
         "error": None, "report": None}


def _load_report() -> dict:
    if state["report"] is None and os.path.exists(REPORT):
        try:
            state["report"] = json.load(open(REPORT))
        except Exception:
            state["report"] = {}
    return state["report"] or {}


def available() -> bool:
    """True when the accepted v10 tool-use expert artifacts exist on disk."""
    return os.path.exists(TU_MODEL) and os.path.exists(TOK_PATH)


def get():
    """Lazy-load (model, tokenizer). Returns (None, None) on any failure —
    the MoE then never consults v10, exactly like a missing v3 expert."""
    if state["loaded"]:
        return state["model"], state["tok"]
    state["loaded"] = True
    if not available():
        state["error"] = "artifacts missing"
        return None, None
    try:
        import torch
        import qai
        from qai.tokenizers.bpe_fast import BPETokenizerFast
        model = qai.load_model(TU_MODEL)
        net = model.technique.net.to("cpu").eval()
        model.technique.net = net
        model.technique.device = "cpu"
        tok = BPETokenizerFast.load(TOK_PATH)
        eos = None
        for attr_path in ("eos_token_id", "eos"):
            v = getattr(tok._tok, attr_path, None) if hasattr(tok, "_tok") else None
            if v is not None:
                eos = int(v)
                break
        state["model"], state["tok"] = model, tok
        state["eos"] = eos if eos is not None else EOS
        state["torch"] = torch
    except Exception as e:
        state["error"] = f"{type(e).__name__}: {e}"
        state["model"], state["tok"] = None, None
    return state["model"], state["tok"]


def info() -> dict:
    rep = _load_report()
    g = rep.get("gates", {})
    return {
        "params": rep.get("params"),
        "ppl": rep.get("heldout_ppl_final"),
        "accepted": rep.get("accepted"),
        "gates": {k: v.get("pass") for k, v in g.items()},
        "variant": rep.get("variant"),
        "load_error": state["error"],
    }


# ------------------------------------------------------------- generation
def template(query: str) -> str:
    """Wrap a bare query in the exact kernel tool-use probe shape."""
    q = query.strip()
    if q.lower().startswith("system:") or "\nuser:" in q.lower():
        return q
    return (f"SYSTEM: You can call functions to answer questions.\n"
            f"USER: {q}\n")


_NEXT_TURN_RE = re.compile(
    r"(?:(?<=\n)|(?<=\s))(user|system|assistant)\s*:\s*", re.I)
_ASSISTANT_PREFIX_RE = re.compile(r"^\s*assistant\s*:\s*", re.I)


def generate(prompt: str, max_new_tokens: int = 90,
             temperature: float = TEMP) -> str:
    """Kernel-exact sampling loop on the v10 tool-use expert. Output shape:
    the model writes its own '\\nASSISTANT: ...' turn opener (the kernel
    probe showed exactly that), so the ASSISTANT prefix is STRIPPED FIRST,
    then any fabricated NEXT turn (a second ASSISTANT:/USER:/SYSTEM:)
    ends the answer."""
    full = template(prompt)
    text = _sample(full, max_new_tokens, temperature)
    text = _ASSISTANT_PREFIX_RE.sub("", text)
    m = _NEXT_TURN_RE.search(text)
    if m:
        text = text[:m.start()]
    return text.strip()


def _sample(full_prompt: str, max_new_tokens: int = 90,
            temperature: float = TEMP) -> str:
    model, tok = get()
    if model is None:
        return ""
    torch = state["torch"]
    tech = model.technique
    ids = tok.encode(full_prompt)[:BLOCK - max_new_tokens]
    x = torch.tensor([ids], dtype=torch.long)
    out_ids = []
    for _ in range(max_new_tokens):
        with torch.no_grad():
            logits = tech.net(x[:, -BLOCK:])[0][-1].float()
        probs = torch.softmax(logits / temperature, -1)
        nid = int(torch.multinomial(probs, 1))
        if nid == state["eos"]:
            break
        out_ids.append(nid)
        x = torch.cat([x, torch.tensor([[nid]], dtype=torch.long)], 1)
        if x.shape[1] >= BLOCK:
            break
    return tok.decode(out_ids)


def nll(prompt: str, continuation: str) -> float | None:
    """Mean per-token NLL (kernel protocol) for verifier comparisons."""
    model, tok = get()
    if model is None or not continuation.strip():
        return None
    torch = state["torch"]
    import math
    tech = model.technique
    ids = tok.encode(prompt + continuation)
    plen = len(tok.encode(prompt))
    if len(ids) <= plen or len(ids) > BLOCK:
        return None
    x = torch.tensor([ids], dtype=torch.long)
    with torch.no_grad():
        logp = torch.log_softmax(tech.net(x[:, :-1]).float(), -1)
    tgt = x[0, 1:]
    nll_sum = -logp[0, torch.arange(plen - 1, len(tgt)), tgt[plen - 1:]].sum().item()
    return math.exp(nll_sum / max(len(tgt) - plen + 1, 1))


# ------------------------------------------------------------- tool gate
_TOOL_CALL_RE = re.compile(r'\{[^{}]{0,120}"(?:name|function|tool)"\s*:', re.I)
_ROLE_ECHO_RE = re.compile(r"(?:(?<=\n)|(?<=\s))(user|system)\s*:", re.I)
_CODE_MARKUP_RE = re.compile(r"\b(def|import|class)\s+\w|#\s*\w+|include\s*<")

def draft_score(text: str, query: str) -> float:
    """Structural score for best-of-n selection: fluency + topical overlap.
    Tool-call JSON gets a fixed strong score (it IS the domain format)."""
    if _TOOL_CALL_RE.search(text):
        return 10.0
    words = re.findall(r"[A-Za-z']{2,}", text)
    if len(words) < 4:
        return -1e9
    distinct = len({w.lower() for w in words}) / len(words)
    qw = {w.lower() for w in re.findall(r"[A-Za-z']{4,}", query)} - \
        set("what is the are you please can could with and for from this that".split())
    aw = {w.lower() for w in re.findall(r"[A-Za-z']{4,}", text)}
    overlap = (len(qw & aw) / len(qw)) if qw else 0.5
    tri = [text[i:i+3].lower() for i in range(max(len(text) - 2, 1))]
    rep = 1.0 - len(set(tri)) / max(len(tri), 1)
    codeleak = 2.0 if _CODE_MARKUP_RE.search(text) else 0.0
    return 3.0 * min(distinct / 0.7, 1.0) + 4.0 * min(overlap, 1.0) \
        - 3.0 * min(rep / 0.3, 1.0) - codeleak


def tool_gate(text: str, query: str = "") -> str | None:
    """Tool-use drafts may carry tool-call JSON (that IS the domain format),
    but never a fabricated user:/system: echo, never code-markup salad
    (the round-3 signature: 'soup = Beautiful Soup(apike)'), never
    emptiness."""
    if not text or not text.strip():
        return None
    if _ROLE_ECHO_RE.search(text):
        return None
    if not _TOOL_CALL_RE.search(text) and _CODE_MARKUP_RE.search(text):
        return None
    if len(re.findall(r"[A-Za-z']{2,}", text)) < 3 and not _TOOL_CALL_RE.search(text):
        return None
    return text


def generate_best(prompt: str, max_new_tokens: int = 90, n: int = 3,
                  temperature: float = TEMP,
                  raw_query: str = "") -> str | None:
    """Sample n drafts (CPU-cheap), return the highest-scoring one that
    passes tool_gate + fluent. None when every draft fails — the MoE then
    keeps its verifier winner (no silent downgrades)."""
    best, best_score = None, -1e9
    for _ in range(n):
        d = generate(prompt, max_new_tokens=max_new_tokens,
                     temperature=temperature)
        g = tool_gate(d, query=raw_query)
        if g is None or not fluent(g):
            continue
        s = draft_score(g, raw_query or prompt)
        if s > best_score:
            best, best_score = g, s
    return best


def fluent(text: str) -> bool:
    """Structural fluency (same family as kernel coherence_score), but a
    tool-call JSON counts as valid output."""
    if not text:
        return False
    if _TOOL_CALL_RE.search(text):
        return True
    words = re.findall(r"[A-Za-z']{2,}", text)
    if len(words) < 4:
        return False
    distinct = len({w.lower() for w in words})
    if distinct / max(len(words), 1) < 0.4:
        return False
    return True


def describe() -> str:
    i = info()
    return (f"v10 expert_tool-use params={i['params']:,} ppl={i['ppl']} "
            f"gates={i['gates']} (ACCEPTED)" if i.get("params")
            else f"v10 bridge unavailable: {i['load_error']}")
