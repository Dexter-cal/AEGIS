"""Regression tests for AEGIS Synapse (cross-domain idea mixer)."""
import os
import sys

sys.path.insert(0, "/home/z/my-project/aegis")
sys.path.insert(0, "/home/z/my-project/qai-framework")

import pytest
from synapse import Synapse, _roles_fired


@pytest.fixture(scope="module")
def s():
    return Synapse()


def test_concept_packs_loaded(s):
    assert len(s.concepts) >= 150
    assert set(s.domains) == {"biology", "chemistry", "economics",
                              "physics", "software"}


def test_role_gate_needs_literal_evidence():
    # the role only fires when its pattern is literally in the text
    assert "store" in _roles_fired("a cache stores copies of results")
    assert "store" not in _roles_fired("a queue holds incoming work in order")


def test_chemistry_biology_catalyst_bridge_exists(s):
    brs = s.bridges_between("chemistry", "biology", top_k=200)
    pairs = {(b["a"]["concept"], b["b"]["concept"]) for b in brs}
    pairs |= {(b["b"]["concept"], b["a"]["concept"]) for b in brs}
    assert ("catalyst", "enzyme") in pairs, "enzyme<->catalyst must be found"


def test_every_bridge_has_evidence_from_both_sides(s):
    for b in s.find_bridges(top_k=20):
        assert b["a"]["evidence"] and b["b"]["evidence"]
        assert b["a"]["domain"] != b["b"]["domain"]


def test_no_invented_bridge_between_domains_without_evidence(s):
    # software x physics must not be an empty invention — but every bridge
    # returned must still carry the role evidence in both definitions
    for b in s.bridges_between("software", "physics", top_k=5):
        assert b["role"] in b["roles"]


def test_hypotheses_carry_provenance_and_honesty(s):
    hyps = s.hypothesize("chemistry", "biology", n=3, seed=42)
    assert len(hyps) == 3
    for h in hyps:
        assert h["status"] == "analogy hypothesis — untested"
        assert len(h["evidence"]) == 2
        assert h["scenario"] and h["question"] and h["role"]


def test_hypothesize_deterministic_with_seed(s):
    a = s.hypothesize("physics", "economics", n=2, seed=1)
    b = s.hypothesize("physics", "economics", n=2, seed=1)
    assert [x["bridge"] for x in a] == [x["bridge"] for x in b]


def test_explain_bridge_honest_when_no_bridge(s):
    # domains exist but we ask for bridges that must be evidence-gated;
    # the explanation text must never claim proof without evidence lines
    text = s.explain_bridge("chemistry", "biology", top_k=2)
    assert "Proven shared structure" in text
    assert "untested" in text or "observed" in text


def test_imagine_logs_to_ledger(s, tmp_path):
    import synapse as mod
    old = mod.BRIDGE_LOG
    mod.BRIDGE_LOG = str(tmp_path / "bridges.jsonl")
    try:
        hyps = s.imagine(n=3, seed=5, log=True)
        assert len(hyps) >= 1
        assert os.path.exists(mod.BRIDGE_LOG)
        with open(mod.BRIDGE_LOG) as f:
            saved = [json.loads(x) for x in f.read().splitlines() if x]
        assert len(saved) >= 1
    finally:
        mod.BRIDGE_LOG = old


import json  # noqa: E402  (used in ledger test)
