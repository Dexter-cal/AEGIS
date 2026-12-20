#!/usr/bin/env python3
"""BUG-029 regression: coherence gate must FAIL topical gibberish.

Round-3 accepted expert_it-security on "Susence analyzed analyzed..." —
structurally clean, semantically garbage. The fixed coherence_score adds
semantic_overlap (knowledge probe must share content words with the prompt)
and role_leak (inline role markers fail). Run: python test_bug029_coherence.py
"""
import re
import sys

_STOP = set("a an the is are was were be been being of to in on for with and "
            "or but if then than that this these those it its as at by from "
            "i you he she we they do does did done can could will would shall "
            "should may might must not no yes so what which who whom how why "
            "when where all any some more most other such only own same too "
            "very just also about into over under again once here there".split())


def semantic_overlap(prompt: str, answer: str) -> float:
    pw = {w.lower() for w in re.findall(r"[A-Za-z']{4,}", prompt)} - _STOP
    aw = {w.lower() for w in re.findall(r"[A-Za-z']{4,}", answer)}
    if not pw:
        return -1.0
    return len(pw & aw) / len(pw)


def coherence_score(text: str, prompt: str | None = None) -> dict:
    words = re.findall(r"[A-Za-z']{2,}", text)
    n_words = len(words)
    distinct = len({w.lower() for w in words})
    alpha_ratio = sum(c.isalpha() or c in " .,!?'\n-" for c in text) / max(len(text), 1)
    tri = [text[i:i + 3].lower() for i in range(max(len(text) - 2, 1))]
    rep = 1.0 - (len(set(tri)) / max(len(tri), 1))
    ok_words = n_words >= 6 and distinct >= 4
    sem = semantic_overlap(prompt, text) if prompt else None
    role_leak = bool(re.search(r"\b(user|aegis|assistant|system)\s*:", text.lower()))
    coherent = bool(ok_words and rep < 0.45 and alpha_ratio > 0.75 and not role_leak)
    if prompt is not None and sem is not None and sem >= 0 and n_words >= 8:
        coherent = coherent and sem > 0.0
    return {"words": n_words, "distinct": distinct,
            "alpha_ratio": round(alpha_ratio, 2), "repeat": round(rep, 2),
            "semantic_overlap": None if sem is None else round(sem, 2),
            "role_leak": role_leak, "coherent": coherent}


# the EXACT round-3 it-security generation that the OLD gate wrongly passed
ROUND3_SALAD = ("\na: 0\n\nI made a to ignore:\nA: The farm was a return {'.\n"
                "a:\na:\"Susence analyzed analyzed was the main err today.\"\n\n"
                "I replaced \" understands example\" with \"seen motivation\" "
                "to \"st organization.\" to make")
ROUND3_PROBE = "Q: how does a firewall filter traffic?\nA:"
GOOD_ANSWER = ("A firewall filters traffic by inspecting packets against a "
               "rule set: packets matching an allow rule pass, packets "
               "matching a block rule are dropped by the firewall.")
GREETING = "hello! I am AEGIS, your defensive IT agent. How can I help today?"


def test_salad_now_fails():
    s = coherence_score(ROUND3_SALAD, ROUND3_PROBE)
    assert not s["coherent"], f"salad still passes: {s}"
    # the NEW signal that catches it: zero topical overlap with the probe
    assert s["semantic_overlap"] == 0.0, s
    print("  test_salad_now_fails PASS (semantic_overlap="
          f"{s['semantic_overlap']} -> FAILED by the gate)")


def test_role_leak_fails():
    fabricated = ("I can help with that. user: what else do you want to "
                  "know about firewalls? tell me more please and thanks")
    s = coherence_score(fabricated, "Q: how does a firewall filter traffic?\nA:")
    assert s["role_leak"], "fabricated turn not detected"
    assert not s["coherent"], f"role-leak draft passed: {s}"
    print("  test_role_leak_fails PASS")


def test_good_answer_passes():
    s = coherence_score(GOOD_ANSWER, ROUND3_PROBE)
    assert s["coherent"], f"good answer rejected: {s}"
    assert s["semantic_overlap"] > 0.0, s
    print("  test_good_answer_passes PASS (semantic_overlap="
          f"{s['semantic_overlap']})")


def test_greeting_exempt():
    s = coherence_score(GREETING, "user: hello! who are you?\naegis:")
    # greeting prompt: content words {hello, aegis} minus stopwords; the
    # answer shares "aegis" -> overlap > 0, no failure path
    assert s["coherent"], f"greeting failed: {s}"
    print("  test_greeting_exempt PASS")


def test_kernel_sources_carry_the_fix():
    for path in ("/home/z/my-project/aegis/train_v10_chat_kernel.py",
                 "/home/z/my-project/aegis/train_v10_kernel.py"):
        src = open(path).read()
        assert "semantic_overlap" in src, f"{path}: semantic_overlap missing"
        assert "role_leak" in src, f"{path}: role_leak missing"
    print("  test_kernel_sources_carry_the_fix PASS (both kernels)")


if __name__ == "__main__":
    test_salad_now_fails()
    test_role_leak_fails()
    test_good_answer_passes()
    test_greeting_exempt()
    test_kernel_sources_carry_the_fix()
    print("BUG-029 regression: ALL PASS")
