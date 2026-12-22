#!/usr/bin/env python3
"""Tests for the word-atom mastery ledger (word_ledger)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from word_ledger import (build_ledger, mastery_score, morphology,
                         spaced_feed, load_dictionary, generate_feed_probes,
                         is_due)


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


def test_bug031_rebuild_preserves_live_evidence(tmpdir=None):
    """BUG-031: build_ledger() used to clobber micro-quiz (live-model)
    evidence written back by microquiz._write_back_evidence. A rebuild
    must MERGE non-recomputable evidence, not discard it."""
    import json
    import tempfile
    import word_ledger as wl

    tmp = tempfile.mkdtemp()
    orig_ledger_path = wl.LEDGER_PATH
    wl.LEDGER_PATH = os.path.join(tmp, "word_ledger.jsonl")
    try:
        # seed a prior ledger containing ONLY live-model evidence
        prior = {"word": "zzz-testword", "zipf": 3.0, "senses": 1,
                 "synonyms": [], "morphology": morphology("zzz-testword",
                                                          load_dictionary()),
                 "evidence": {"micro-quiz:2026-12-21": 1.0},
                 "attempts": 2, "last_probed": "micro-quiz@2026-12-21",
                 "status": "unprobed"}
        with open(wl.LEDGER_PATH, "w", encoding="utf-8") as f:
            f.write(json.dumps(prior) + "\n")
        rebuilt = build_ledger()
        rec = rebuilt.get("zzz-testword")
        assert rec is not None, "micro-quiz-only atom lost on rebuild"
        assert rec["evidence"].get("micro-quiz:2026-12-21") == 1.0, \
            "live-model evidence clobbered by rebuild (BUG-031)"
    finally:
        wl.LEDGER_PATH = orig_ledger_path


def test_spaced_repetition_intervals():
    """Due logic: fresh evidence delays re-probe; interval grows with
    mastery. today = no due; 2-day-old evidence on a weak atom = due."""
    import time as _t
    today = _t.strftime("%Y-%m-%d")
    fresh_mastered = {"word": "w1",
                      "evidence": {f"micro-quiz:{today}": 1.0},
                      "mastery": 0.8}
    assert not is_due(fresh_mastered), \
        "mastered atom probed today must NOT be due (7d interval)"
    stale_weak = {"word": "w2",
                  "evidence": {"micro-quiz:2026-12-01": 0.0},
                  "mastery": 0.1}
    assert is_due(stale_weak), "weak atom with old evidence must be due"
    unprobed = {"word": "w3", "evidence": {}}
    assert is_due(unprobed), "unprobed atoms are always due"


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"{len(fns)} tests passed")
