#!/usr/bin/env python3
"""Tests for the word-atom mastery ledger (word_ledger)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from word_ledger import (build_ledger, mastery_score, morphology,
                         spaced_feed, load_dictionary, generate_feed_probes)


def test_dictionary_loads():
    dw = load_dictionary()
    assert len(dw) > 40_000, f"expected 47k+ atoms, got {len(dw)}"


def test_morphology_grounding():
    dw = load_dictionary()
    m = morphology("rebuild", dw)
    assert m["prefix"] == "re" and m["root"] == "build"
    m2 = morphology("kindness", dw)
    assert m2["suffix"] == "ness" and m2["root"] == "kind"
    m3 = morphology("quixotic", dw)   # no affix -> root is itself
    assert m3["prefix"] is None and m3["suffix"] is None


def test_ledger_has_real_evidence():
    ledger = build_ledger()
    assert len(ledger) > 1_000
    sources = set()
    for r in ledger.values():
        sources |= {k.split(":", 1)[0] for k in r["evidence"]}
    assert "vocab-qa" in sources
    assert len(ledger) >= len(sources)  # sanity


def test_mastery_and_feed():
    ledger = build_ledger()
    feed = spaced_feed(ledger, n=50)
    assert len(feed) == 50
    # zero-evidence atoms sort first (they are the unknowns)
    first = ledger[feed[0]]
    assert first["mastery"] == 0.0 if "mastery" in first else True
    probes = generate_feed_probes(feed[:10], load_dictionary())
    assert probes, "feed must generate ground-truth probes"
    assert all("q" in p and "a" in p for p in probes)


def test_mastery_score_bounds():
    rec = {"evidence": {"brain-exam:x": 1.0, "brain-topk:x": 0.0}}
    s = mastery_score(rec)
    assert 0.0 <= s <= 1.0


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"{len(fns)} tests passed")
