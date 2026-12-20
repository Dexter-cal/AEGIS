#!/usr/bin/env python3
"""
AEGIS persistent asking — the retry loop Henry asked for.

"models shouldn't give up after one try — let it try repeatedly, the
number of tries the user decides."

ask_persistent(agent, question, attempts=N) escalates through strategies
instead of repeating the same failure:

  1 direct       the normal ask() path (router + knowledge + honesty)
  2 warm         chat expert regenerates at higher temperature
  3 guided       question is rewritten into a clearer form first
  4 shelf        consult the specialist brain library (if any brain
                 overlaps the topic)
  5 consistency  answer twice independently; agreement raises
                 confidence, divergence -> honest hedge instead of a
                 bluff

Every attempt is validated structurally (length, uniqueness, no tool
markup, no role markers). Failed attempts are kept as honest history.
If ALL attempts fail the agent says "I'm not sure" — and lists what it
tried. Never a silent give-up, never a fake answer.
"""
from __future__ import annotations

import json
import os
import re
import sys
import time

AEGIS_DIR = "/home/z/my-project/aegis"
if AEGIS_DIR not in sys.path:
    sys.path.insert(0, AEGIS_DIR)

from thoughts import repetition_ratio

import journal

TOOL_MARKUP = re.compile(
    r"\{\\\"|```json|<tool|<\|notify_update|\"name\":\s*\"|"
    r"\b(?:SELECT|INSERT)\b.*\bFROM\b|</s>|\[INST\]", re.I)
ROLE_MARKER = re.compile(r"\buser:\s|\baegis:\s|\bassistant:\s", re.I)
# strategy-wrapper echo (2026-12-20 fix): the guided strategy wraps the
# question in an instruction; weak drafts ECHO the wrapper instead of
# answering ("answer this question clearly and in plain english. question:
# what does mean? aegis: ..."). A draft that repeats the wrapper is a
# failed draft, not an answer.
WRAPPER_ECHO = re.compile(
    r"answer this question|question:\s*$|in plain english", re.I)


def structural_score(text: str) -> dict:
    words = re.findall(r"[A-Za-z']+", text or "")
    uniq = len(set(w.lower() for w in words)) / max(len(words), 1)
    return {
        "words": len(words),
        "unique_ratio": round(uniq, 2),
        "tool_garbage": bool(text and TOOL_MARKUP.search(text)),
        "role_leak": bool(text and ROLE_MARKER.search(text)),
        "repetition": repetition_ratio(text or ""),
    }


def acceptable(text: str, question: str | None = None) -> bool:
    s = structural_score(text)
    if s["words"] < 6 or s["unique_ratio"] <= 0.5 or s["tool_garbage"] \
            or s["role_leak"] or s["repetition"] < 0.55:
        return False
    # code questions get a SYNTAX gate (2026-12-20): a draft that looks
    # like Python but doesn't parse is a failed draft, no matter how
    # confident it sounds ("def( string # loop" shipped once as an answer)
    if question and re.search(
            r"\b(code|function|python|script|program|def )\b", question.lower()) \
            and re.search(r"\bdef\b|\breturn\b|=\s*\w+\(", text or ""):
        import ast as _ast
        for block in re.split(r"\n\s*\n", text):
            block = block.strip()
            if not block or not re.search(r"\bdef\b|\breturn\b", block):
                continue
            try:
                _ast.parse(block)
            except SyntaxError:
                return False
    # wrapper echo: the draft repeats the retry-loop instruction instead
    # of answering (guided-strategy failure mode)
    if WRAPPER_ECHO.search(text or ""):
        return False
    # weak-draft tell: the answer just echoes the question back
    # (v2.7 regression pattern: echo + fluent word salad)
    if question:
        q = re.sub(r"[^a-z0-9 ]", "", question.lower()).strip()
        a = re.sub(r"[^a-z0-9 ]", "", (text or "").lower()).strip()
        if q and a.startswith(q):
            return False
    return True


def _word_overlap(a: str, b: str) -> float:
    wa = set(re.findall(r"[a-z]{3,}", (a or "").lower()))
    wb = set(re.findall(r"[a-z]{3,}", (b or "").lower()))
    if not wa or not wb:
        return 0.0
    return len(wa & wb) / max(3, min(len(wa), len(wb)))


STRATEGY_ORDER = ["direct", "evidence", "warm", "guided", "shelf",
                  "consistency"]


def ask_persistent(agent, question: str, attempts: int = 3,
                   log: bool = True) -> str:
    """Retry loop. attempts is the USER's knob (1..5; capped by the
    strategy table). Returns the first acceptable answer; otherwise the
    best-of-round with honest uncertainty, or a plain 'not sure'."""
    attempts = max(1, min(int(attempts), len(STRATEGY_ORDER)))
    history = []
    best_text, best_score = "", -1.0

    for n in range(attempts):
        strategy = STRATEGY_ORDER[n]
        text, note = _run_strategy(agent, question, strategy)
        s = structural_score(text)
        ok = acceptable(text, question)
        score = min(s["words"] / 40.0, 1.0) * 0.4 + s["unique_ratio"] * 0.4 \
            + s["repetition"] * 0.2
        if s["tool_garbage"] or s["role_leak"]:
            score = 0.0
        history.append({"n": n + 1, "strategy": strategy, "passed": ok,
                        "score": round(score, 2),
                        "head": (text or "")[:110], "note": note})
        if score > best_score:
            best_text, best_score = text, score
        if ok:
            if log:
                journal.log_event("probe", what="persistent-ask",
                                  strategy=strategy, attempt=n + 1,
                                  attempts=attempts, passed=True)
            return _finish_ok(agent, question, text, strategy, history)

    # nothing fully acceptable: honest fallback, never a bluff
    unsure = (
        "I'm not sure after "
        f"{attempts} attempt{'s' if attempts > 1 else ''}. "
        "What I tried: " +
        "; ".join(f"{h['strategy']} ({h['note'][:40]})"
                  for h in history) + ".")
    if best_text and best_score > 0.4:
        unsure += f"\n\nClosest draft (low confidence): {best_text[:200]}"
    if log:
        journal.log_event("probe", what="persistent-ask",
                          attempts=attempts, passed=False)
    return unsure


def _run_strategy(agent, question: str, strategy: str) -> tuple:
    """Each strategy attacks the question differently. Returns
    (text, note)."""
    try:
        if strategy == "direct":
            out = agent.ask(question)
            # validate the ANSWER, not the report furniture
            for marker in ("\n\nAEGIS report", "\nTHOUGHT LOG"):
                if marker in out:
                    out = out.split(marker, 1)[0].strip()
            return out, "standard path"
        if strategy == "evidence":
            # knowledge-shaped questions: answer extractively from the
            # verified BM25 index instead of trusting a generative draft
            from knowledge import compose_answer
            hits = agent.index.search(question, k=5)
            body, sources = compose_answer(question, hits)
            if not body:
                return "", "no extractive evidence found"
            return body, f"extractive evidence ({len(sources)} sources)"
        if strategy == "warm":
            gen = agent.moe.generate(question, max_new_tokens=64)
            return (gen.get("answer") or "").strip(), \
                f"chat expert warm regen (winner={gen.get('winner')})"
        if strategy == "guided":
            gq = ("Answer this question clearly and helpfully in plain "
                  f"English.\n\nQuestion: {question}")
            gen = agent.moe.generate(gq, max_new_tokens=72)
            return (gen.get("answer") or "").strip(), "guided rewrite"
        if strategy == "shelf":
            from learnbrain import LearnBrain
            res = LearnBrain().consult(question)
            if res.get("ok"):
                body = res.get("text") or json.dumps(
                    res.get("ranked", [])[:2])
                return body, f"specialist brain: {res.get('brain')}"
            return "", "no brain overlaps this topic"
        if strategy == "consistency":
            g1 = (agent.moe.generate(question, max_new_tokens=56)
                  .get("answer") or "").strip()
            g2 = (agent.moe.generate(question, max_new_tokens=56)
                  .get("answer") or "").strip()
            ov = _word_overlap(g1, g2)
            if ov >= 0.55 and acceptable(g1):
                return g1, f"two independent drafts agree ({ov:.0%})"
            return (g1 or g2), \
                f"drafts diverge ({ov:.0%}) — treat as low confidence"
    except Exception as e:
        return "", f"{type(e).__name__}: {str(e)[:80]}"
    return "", "strategy unavailable"


def _finish_ok(agent, question, text, strategy, history) -> str:
    suffix = ""
    if len(history) > 1:
        suffix = ("\n\n(honest trail: this answer came from the "
                  f"'{strategy}' attempt after "
                  f"{len(history) - 1} earlier attempt(s) did not pass "
                  "quality checks)")
    return text + suffix


if __name__ == "__main__":
    from agent_v2 import AEGIS2
    a = AEGIS2()
    q = sys.argv[1] if len(sys.argv) > 1 else "what is a firewall?"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    t0 = time.time()
    print(ask_persistent(a, q, attempts=n))
    print(f"\n[{time.time() - t0:.1f}s, attempts={n}]")
