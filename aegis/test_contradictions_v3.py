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
    # take a real store claim with polarity, flip its marker -> a lie
    from contradictions import polarity_of, POLARITY_PAIRS
    marker_map = {}
    for p, q in POLARITY_PAIRS:
        marker_map[p] = q
        marker_map[q] = p
    planted = None
    for c in store:
        present = [m for m in set(marker_map)
                   if len(m) >= 3 and m in c["text"].lower()]
        if present:
            m = present[0]
            cand = c["text"].replace(m, marker_map[m], 1)
            if cand != c["text"]:
                planted = cand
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
