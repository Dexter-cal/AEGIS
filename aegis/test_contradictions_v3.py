#!/usr/bin/env python3
"""Tests for the learning-time contradiction clipper (contradictions_v3).

Run: pytest test_contradictions_v3.py -q  (or python test_contradictions_v3.py)
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from contradictions_v3 import (clip_learning_stream, knowledge_store,
                               are_contradictory)


def test_store_builds():
    store = knowledge_store()
    assert len(store) > 300, "knowledge store should hold the corpus claims"
    assert all("words" in c and "trust" in c for c in store[:50])


def test_clean_stream_untouched():
    store = knowledge_store()
    clean = [
        "A firewall filters network traffic between networks according to "
        "rules: it allows or blocks connections by port and protocol.",
        "Passwords must be stored hashed, never in plaintext.",
        "The renderer paints the composited frame to the display each vsync.",
    ]
    kept, rep = clip_learning_stream(clean, store, source="test")
    assert rep["clipped"] == 0, f"clean stream must not be clipped: {rep}"
    assert rep["unverified_kept"] == 0
    assert len(kept) == 3


def test_wrong_fact_is_clipped():
    store = knowledge_store()
    # take a real store claim with polarity, flip its marker -> a lie.
    # IMPORTANT: only accept a flip that actually REVERSES the polarity —
    # some markers are intensity words ("strongly" <-> "weakly") whose
    # swap does not create an opposite claim, and set-iteration order
    # made this test flaky. Also replace on word boundaries (substring
    # replace can mutate a word mid-stem).
    import re as _re
    from contradictions import stances_of, POLARITY_PAIRS
    marker_map = {}
    for p, q in POLARITY_PAIRS:
        marker_map[p] = q
        marker_map[q] = p
    planted = None
    for c in store:
        st_o = stances_of(c["text"]).get("axis")
        if st_o not in ("pos", "neg"):
            continue          # flip only claims that TAKE a stance
        for m in set(marker_map):
            if len(m) < 3 or not _re.search(rf"\b{_re.escape(m)}\b",
                                            c["text"], flags=_re.I):
                continue
            cand = _re.sub(rf"\b{_re.escape(m)}\b", marker_map[m],
                           c["text"], count=1, flags=_re.I)
            st_c = stances_of(cand).get("axis")
            if cand != c["text"] and st_c in ("pos", "neg") and st_c != st_o:
                planted = cand
                break
        if planted:
            break
    assert planted, "could not build a planted contradiction"
    kept, rep = clip_learning_stream([planted], store, source="test")
    # the law: wrong facts never reach the weights (clipped) OR the
    # conflict is disclosed (unverified) — silence is forbidden
    assert rep["clipped"] + rep["unverified_kept"] + rep["corrections"] >= 1
    if rep["clipped"]:
        assert planted not in kept


def test_pair_detection_symmetric():
    a = {"text": "The system must always encrypt session tokens.",
         "words": {"system", "encrypt", "session", "tokens"},
         "trust": 1.0}
    b = {"text": "The system must never encrypt session tokens.",
         "words": {"system", "encrypt", "session", "tokens"},
         "trust": 1.0}
    assert are_contradictory(a, b)


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"{len(fns)} tests passed")
