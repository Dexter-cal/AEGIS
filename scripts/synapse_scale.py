#!/usr/bin/env python3
"""
Synapse scale-up: grow the concept pack from the 47,876-word dictionary.

The first synapse pack was 155 hand-written textbook concepts -> 2
bridges. This script adds dictionary-sourced concepts (grounded
definitions, zipf-ranked commonness), pre-filtered to words whose
definition already carries an abstract-role keyword — so every added
concept can genuinely participate in evidence-backed bridges. Then it
mixes across ALL domain pairs and logs the ideas.
"""
import json
import os
import sys

AEGIS_DIR = "/home/z/my-project/aegis"
sys.path.insert(0, AEGIS_DIR)
sys.path.insert(0, "/home/z/my-project/qai-framework")

from synapse import Synapse, ROLES, BRIDGE_LOG  # noqa: E402
import journal  # noqa: E402

DICT_PATH = os.path.join(AEGIS_DIR, "artifacts", "dictionary.json")
COMBINED = os.path.join(AEGIS_DIR, "synapse_data", "concepts_combined.jsonl")

SHELF_RULES = [
    ("technology", r"machine|device|engine|electr|comput|network|software|"
                   r"battery|circuit|robot|tool|signal|data|screen|sensor"),
    ("science", r"chemi|biology|physic|cell|gene|atom|organ|molecule|"
                r"energy|force|particle|plant|animal|medicine|immune"),
    ("business", r"market|econom|finance|money|trade|company|labor|"
                 r"price|payment|commercial"),
    ("culture", r"art|music|literat|language|history|social|people|"
                r"law|moral|religion"),
    ("mathematics", r"number|mathemat|geometr|algebra|calcul|probabil|"
                    r"statistic|measure"),
]

ROLE_PAT = "|".join(ROLES.values())


def classify(word: str, definition: str) -> str | None:
    text = f"{word} {definition}".lower()
    for shelf, pat in SHELF_RULES:
        if any(x in text for x in pat.split("|")):
            return shelf
    return None


def build_pack(max_per_domain: int = 260) -> list:
    base = [json.loads(l) for l in open(
        os.path.join(AEGIS_DIR, "synapse_data", "concepts.jsonl"),
        encoding="utf-8") if l.strip()]
    have = {(c["domain"], c["concept"]) for c in base}
    d = json.load(open(DICT_PATH))
    words = d.get("words", d)
    added: dict = {}
    for w, rec in words.items():
        if not isinstance(rec, dict) or not isinstance(rec.get("pos"), dict):
            continue
        if (rec.get("zipf") or 0) < 2.8:      # too rare to matter
            continue
        defs = [dd for v in rec["pos"].values() if isinstance(v, list)
                for dd in v[:1]]
        if not defs or len(defs[0]) < 25:
            continue
        definition = defs[0]
        import re as _re
        if not _re.search(ROLE_PAT, definition.lower()):
            continue                           # cannot carry a bridge
        dom = classify(w, definition)
        if dom is None:
            continue
        if (dom, w) in have or sum(1 for c in added.values()
                                   if c["domain"] == dom) >= max_per_domain:
            continue
        added[w] = {"domain": dom, "concept": w, "def": definition}
    combined = base + list(added.values())
    with open(COMBINED, "w", encoding="utf-8") as f:
        for c in combined:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(f"pack: {len(base)} curated + {len(added)} dictionary-derived "
          f"= {len(combined)} concepts")
    return combined


def main() -> dict:
    build_pack()
    s = Synapse(concepts_path=COMBINED)
    bridges = s.find_bridges(top_k=600)
    dom_pairs = [(a, b) for i, a in enumerate(s.domains)
                 for b in s.domains[i + 1:]]
    print(f"domains: {s.domains}; domain pairs: {len(dom_pairs)}")
    print(f"evidence-backed bridges: {len(bridges)}")
    # one hypothesis per domain pair, round-robin over the strongest
    hyps = []
    for da, db in dom_pairs:
        got = s.hypothesize(da, db, n=2, seed=11)
        hyps.extend(got)
    with open(BRIDGE_LOG, "a", encoding="utf-8") as f:
        for h in hyps:
            f.write(json.dumps(h, ensure_ascii=False) + "\n")
    journal.log_event("bridge", what="synapse-scale",
                      concepts=len(s.concepts), bridges=len(bridges),
                      hypotheses=len(hyps))
    report = {"concepts": len(s.concepts), "domains": s.domains,
              "bridges": len(bridges), "hypotheses": len(hyps),
              "top_bridges": [
                  {"bridge": f"{b['a']['concept']}({b['a']['domain']}) <-> "
                             f"{b['b']['concept']}({b['b']['domain']})",
                   "role": b["role"], "sim": b["sim"]}
                  for b in bridges[:25]]}
    out = os.path.join(AEGIS_DIR, "artifacts", "synapse_scaled_report.json")
    json.dump(report, open(out, "w"), indent=2)
    for b in bridges[:10]:
        print(f"  {b['a']['concept']}({b['a']['domain']}) <-> "
              f"{b['b']['concept']}({b['b']['domain']}) role={b['role']} "
              f"sim={b['sim']}")
    print(f"hypotheses appended: {len(hyps)} -> {BRIDGE_LOG}")
    print(f"report -> {out}")
    return report


if __name__ == "__main__":
    main()
