#!/usr/bin/env python3
"""
v9_bridge.py — wire the ACCEPTED v9 Kaggle model into the local AEGIS brain.

Provenance (V9_ROUND_REPORT.json, Kaggle kernel
`aegis-v9-dictionary-fluency-wider-models`, run completed 2026-12-19):
    expert_chat: 23,221,248 params, held-out ppl 7.257 (sft variant),
    gates: ppl PASS (target 85), coherence PASS, dict_recall PASS -> ACCEPTED.
    Trained on 238.2M chat tokens + 9.9M dictionary-definition tokens
    (WordNet-style), 32k BPE tokenizer (aegis-v5-pretrain).

This module is the ONLY place that knows the v9 generation protocol:
    - tokenizer: BPETokenizerFast (core_tokenizer.json saved by the kernel)
    - sampling:  temperature 0.75, multinomial, EOS-aware, block 512
    - scoring:   mean per-token NLL over the continuation (kernel heldout ppl)
Everything else (router, verifier, sanitizers) stays in moe.py.

V9 ROUTER-GATE (fluency fix): chat-domain answers may never contain
tool-call markup; the bridge refuses such drafts so the MoE falls back.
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

V9_DIR = os.path.join(AEGIS_DIR, "artifacts", "v9")
CHAT_MODEL = os.path.join(V9_DIR, "expert_chat.qmodel")
TOK_PATH = os.path.join(V9_DIR, "core_tokenizer.json")
REPORT = os.path.join(V9_DIR, "V9_ROUND_REPORT.json")

BLOCK = 512
EOS = 3                      # kernel EOS id (same tokenizer as v5 pretrain)
TEMP = 0.75                  # kernel probe temperature

state = {"model": None, "tok": None, "eos": EOS, "loaded": False,
         "error": None, "report": None}


def _load_report() -> dict:
    if state["report"] is None and os.path.exists(REPORT):
        try:
            state["report"] = json.load(open(REPORT)).get("models", {}).get(
                "expert_chat", {})
        except Exception:
            state["report"] = {}
    return state["report"] or {}


def available() -> bool:
    """True when the accepted v9 chat expert artifacts exist on disk."""
    return os.path.exists(CHAT_MODEL) and os.path.exists(TOK_PATH)


def get():
    """Lazy-load (model, tokenizer). Returns (None, None) on any failure —
    the MoE then just never consults v9, exactly like a missing v3 expert."""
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
        model = qai.load_model(CHAT_MODEL)          # BUG-017a-safe loader
        net = model.technique.net
        net = net.to("cpu").eval()
        model.technique.net = net
        model.technique.device = "cpu"
        tok = BPETokenizerFast.load(TOK_PATH)
        eos = None
        rep = _load_report()
        # prefer the tokenizer's own EOS if exposed
        for attr_path in ("eos_token_id", "eos"):
            v = getattr(tok._tok, attr_path, None) if hasattr(tok, "_tok") else None
            if v is not None:
                eos = int(v)
                break
        state["model"], state["tok"] = model, tok
        state["eos"] = eos if eos is not None else EOS
        state["torch"] = torch
    except Exception as e:                          # never brick the brain
        state["error"] = f"{type(e).__name__}: {e}"
        state["model"], state["tok"] = None, None
    return state["model"], state["tok"]


def info() -> dict:
    """Provenance card for the ThoughtLog."""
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
    """Wrap a bare user query in the v9 chat template. The v9 chat expert was
    trained on `user: ...\naegis:` dialogue turns (that is also how the kernel
    probed it) — feeding it a bare query makes it free-associate and fabricate
    its own dialogue turns."""
    q = query.strip()
    if "\naegis:" in q or q.lower().startswith("user:"):
        return q                     # already templated (kernel-style prompt)
    return f"user: {q}\naegis:"


_NEXT_TURN_RE = re.compile(r"(?:(?<=\n)|(?<=\s))(user|system|assistant|aegis)\s*:\s*", re.I)


def generate(prompt: str, max_new_tokens: int = 60,
             temperature: float = TEMP) -> str:
    """Kernel-exact sampling loop (train_v9_kernel.probe) on the v9 expert.
    Prompt is templated into the chat format, and the decoded text is cut at
    the first fabricated next-turn marker (the dialogue model keeps writing
    new `user:` turns when unconstrained — same as the kernel's raw probes)."""
    full = template(prompt)
    text = _sample(full, max_new_tokens, temperature)
    # cut fabricated dialogue turns: any role marker ANYWHERE in the
    # continuation is a fabricated next turn (inline `aegis:` happens when
    # the model replays training-doc turn boundaries mid-answer)
    m = _NEXT_TURN_RE.search(text)
    if m:
        text = text[:m.start()]
    text = re.sub(r"^\s*aegis\s*:\s*", "", text)
    return text.strip()


def _sample(full_prompt: str, max_new_tokens: int = 60,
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
    """Mean per-token NLL of `continuation` given `prompt` (kernel heldout
    protocol). Used by the MoE verifier when comparing drafts."""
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


# --------------------------------------------------------- router gate fix
_TOOL_RE = re.compile(r"<tool_call|</tool_call|\"name\"\s*:|aegis:\s*\{")


def chat_gate(text: str) -> str | None:
    """V9 router-gate: chat drafts carrying tool-call markup are REJECTED
    (None) so the MoE falls back — this is the cross-domain bleed fix that
    v9 trained against, kept as a runtime belt-and-braces check."""
    if not text or not text.strip():
        return None
    if _TOOL_RE.search(text):
        return None
    if re.search(r"(?:(?<=\n)|(?<=\s))(user|system|assistant|aegis)\s*:", text, re.I):
        return None                  # fabricated dialogue-turn leftover
    return text


def fluent(text: str) -> bool:
    """Same fluency heuristic family as the kernel's coherence_score():
    enough real words, not a char-spam loop, mostly prose characters."""
    if not text:
        return False
    words = re.findall(r"[A-Za-z']{2,}", text)
    if len(words) < 6:
        return False
    distinct = len({w.lower() for w in words})
    if distinct / max(len(words), 1) < 0.45:
        return False
    alpha = sum(c.isalpha() or c in " .,!?'\n-" for c in text) / len(text)
    if alpha < 0.85:
        return False
    tri = [text[i:i + 3].lower() for i in range(max(len(text) - 2, 1))]
    if 1.0 - len(set(tri)) / max(len(tri), 1) > 0.45:
        return False
    return True


def describe() -> str:
    i = info()
    return (f"v9 expert_chat params={i['params']:,} ppl={i['ppl']} "
            f"gates={i['gates']} (ACCEPTED)" if i.get("params")
            else f"v9 bridge unavailable: {i['load_error']}")
