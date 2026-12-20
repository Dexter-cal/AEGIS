#!/usr/bin/env python3
"""
AEGIS contradiction engine v3 — the LEARNING-TIME clipper.

Henry's law, verbatim: "when it's learning, it sees something it knows
but it's different — that's a contradiction. So it has to find out that
is right or wrong. If wrong, it clips that weight out."

Weight-level surgery on a tiny transformer is not possible, so the clip
happens where it is mathematically equivalent: a fact that never enters
the training stream can never enter the weights. This module sits in
the learning pipeline BEFORE the train/hold split:

  1. STORE     the agent's known claims (cleaned corpus index, curated
               identity facts). Every claim carries a trust weight:
               curated 3.0 > github-docs 2.0 > streamed web/hf 1.0.
  2. DETECT    each incoming learning sentence is paired against known
               claims: opposite polarity (always/never, allow/block,
               encrypt/plaintext, prevent/cause ...) or conflicting
               numbers for the same measured fact. Subject overlap uses
               SYNONYM EXPANSION from the 47,876-word dictionary, so
               "inhibitor jams the site" vs "blocker seals the pocket"
               still meet. Threshold relaxed 0.6 -> 0.45 (v2 found 1
               pair in 5,839 chunks — too strict; no mercy on wrong
               facts, but also no silence about real conflicts).
  3. VERIFY    independent evidence counted for each side across the
               store, weighted by trust. Ties (< 0.75 gap) stay
               unresolved and are DISCLOSED, never silently resolved.
  4. CLIP      the losing sentence is REMOVED from the learning stream
               (weights never see it) and logged in clip_log.jsonl.
               If the OLD known claim loses, the sentence stays, the
               old claim is written to poison_recommendations.jsonl as
               a correction, and the stream keeps the truth.
  5. WATCH     cross-corroboration: every active brain's exam facts are
               6-gram checked against the whole clean corpus, so each
               brain gets an honest corpus_corroboration_rate in the
               registry — facts one brain learned that the wider
               knowledge base agrees with.
"""
from __future__ import annotations

import itertools
import json
import os
import re
import sys

AEGIS_DIR = "/home/z/my-project/aegis"
CORPUS_DIR = os.path.join(AEGIS_DIR, "corpus")
ART_DIR = os.path.join(AEGIS_DIR, "artifacts")
if AEGIS_DIR not in sys.path:
    sys.path.insert(0, AEGIS_DIR)

from contradictions import (POLARITY_PAIRS, MARKER_WORDS, _WORD, _STOP,
                            content_words, trust_of, polarity_of,
                            stances_of, stem, stem_set, numeric_conflict)
import journal

CLAIMS_CACHE = os.path.join(ART_DIR, "knowledge_claims_v3.json")


def _freeze(claims: list) -> list:
    out = []
    for c in claims:
        c = dict(c)
        c["words"] = sorted(c["words"])
        out.append(c)
    return out


def _thaw(claims: list) -> list:
    for c in claims:
        c["words"] = set(c["words"])
    return claims
CLIP_LOG = os.path.join(CORPUS_DIR, "clip_log.jsonl")
POISON_REC = os.path.join(CORPUS_DIR, "poison_recommendations.jsonl")
MIN_OVERLAP = 0.45            # v2 used 0.60 and went nearly blind
VERIFY_GAP = 0.40             # stream-level clip: one sentence, reversible
# (the v2 chunk-poisoning pass keeps its conservative 0.75 gap — poisoning
# deletes whole chunks from the index, a much bigger hammer)


# --------------------------------------------------------------------------
# the knowledge store
# --------------------------------------------------------------------------
def knowledge_store(force: bool = False) -> list:
    """Known claims from the cleaned corpus index (+ curated identity
    facts). Cached: extraction over 5.8k chunks takes seconds, and every
    learning run reuses the same store."""
    if os.path.exists(CLAIMS_CACHE) and not force:
        return _thaw(json.load(open(CLAIMS_CACHE)))
    from contradictions import extract_claims
    chunks_path = os.path.join(CORPUS_DIR, "chunks_v2_clean.jsonl")
    claims = []
    with open(chunks_path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            c = json.loads(line)
            c["idx"] = 100_000 + i          # store ids start at 100k
            claims.extend(extract_claims(c))
    # curated facts: provenance-recorded, maximal trust (creator identity)
    try:
        from selfprompt import IDENTITY
        creator = getattr(IDENTITY, "creator", None) or \
            (IDENTITY.get("creator") if isinstance(IDENTITY, dict) else None)
        if creator:
            claims.append({
                "text": f"AEGIS was created by {creator}.", "chunk_idx": -1,
                "source": "curated-identity", "trust": 3.0, "domain": "self",
                "words": content_words(f"aegis created by {creator}")})
    except Exception:
        pass
    json.dump(_freeze(claims), open(CLAIMS_CACHE, "w"))
    return claims


# --------------------------------------------------------------------------
# synonym expansion (dictionary-grounded, no hand synonym lists)
# --------------------------------------------------------------------------
_SYN: dict | None = None


def _synonyms() -> dict:
    global _SYN
    if _SYN is None:
        try:
            d = json.load(open(os.path.join(ART_DIR, "dictionary.json")))
            meta = d.get("words", d if isinstance(d, dict) else {})
            _SYN = {}
            for w, rec in meta.items():
                if not isinstance(rec, dict):
                    continue
                syns = rec.get("synonyms") or []
                if isinstance(syns, list) and syns:
                    _SYN[w] = {s for s in syns if isinstance(s, str)}
        except Exception:
            _SYN = {}
    return _SYN


def expanded_words(words: set) -> set:
    syn = _synonyms()
    out = set(words)
    for w in words:
        out |= syn.get(w, set())
    return out


def _match_set(claim: dict) -> set:
    """Raw words + stems: the set used for bucketing and overlap so
    'firewalls' meets 'firewall' and 'storing' meets 'stored'."""
    return set(claim["words"]) | set(claim.get("stems") or stem_set(
        claim["words"]))


def subjects_overlap(a: dict, b: dict) -> float:
    wa, wb = expanded_words(_match_set(a)), expanded_words(_match_set(b))
    if not wa or not wb:
        return 0.0
    inter = len(wa & wb)
    return inter / max(3, min(len(wa), len(wb)))


def are_contradictory(a: dict, b: dict) -> bool:
    """OPPOSITE stances on the security axis + subject overlap
    (negation-aware axis, v3 recall upgrade)."""
    sa, sb = stances_of(a["text"]), stances_of(b["text"])
    aa, ab = sa.get("axis"), sb.get("axis")
    if aa and ab and aa in ("pos", "neg") and ab in ("pos", "neg") \
            and aa != ab:
        return subjects_overlap(a, b) >= MIN_OVERLAP
    return False


# --------------------------------------------------------------------------
# detection + verification
# --------------------------------------------------------------------------
def _bucket_store(store: list) -> dict:
    """Inverted index content-word (and its stem) -> store claims, capped
    per word so common words don't explode the candidate lists."""
    idx: dict = {}
    for c in store:
        ws = _match_set(c)
        # sorted slice: set order is hash-randomized per process, and an
        # unsorted cap made the SAME store produce different candidate
        # lists (and different verdicts) run to run
        for w in sorted(ws)[:20]:
            lst = idx.setdefault(w, [])
            if len(lst) < 60:
                lst.append(c)
    return idx


def find_conflict(new: dict, store_idx: dict) -> dict | None:
    """First store claim that genuinely contradicts `new`, with the
    evidence weighed both sides."""
    cand: dict = {}
    for w in sorted(expanded_words(_match_set(new))):
        for c in store_idx.get(w, []):
            cand[c["chunk_idx"]] = c
    best = None
    for old in cand.values():
        if are_contradictory(new, old) or numeric_conflict(new, old):
            gap = verify(new, old, store_idx)
            if best is None or gap["margin"] > best["margin"]:
                best = {**gap, "old": old}
    return best


def verify(a: dict, b: dict, store_idx: dict) -> dict:
    """Independent supporting evidence for each side (trust-weighted).
    Voting: a store claim votes for the side whose AXIS stance it shares
    (claims with no axis or mixed axis abstain)."""
    subj = expanded_words(_match_set(a)) & expanded_words(_match_set(b))
    if not subj:
        return {"sa": 0.0, "sb": 0.0, "margin": 0.0}
    st_a, st_b = stances_of(a["text"]), stances_of(b["text"])
    aa, ab = st_a.get("axis"), st_b.get("axis")
    sa = sb = 0.0
    seen = set()
    for w in sorted(subj)[:12]:
        for c in store_idx.get(w, []):
            key = c["chunk_idx"]
            if key in seen or len(c["words"] & subj) < max(
                    2, int(0.4 * len(subj))):
                continue
            seen.add(key)
            ac = stances_of(c["text"]).get("axis")
            if ac in ("pos", "neg"):
                if ac == aa and ac != ab:
                    sa += c["trust"]
                elif ac == ab and ac != aa:
                    sb += c["trust"]
    sa += a["trust"] * 0.5
    sb += b["trust"] * 0.5
    return {"sa": round(sa, 2), "sb": round(sb, 2),
            "margin": round(abs(sa - sb), 2)}


# --------------------------------------------------------------------------
# THE CLIPPER — the function the learning pipeline calls
# --------------------------------------------------------------------------
def clip_learning_stream(sents: list, store: list | None = None,
                         source: str = "hf", domain: str = "?",
                         trust: float | None = None) -> tuple:
    """Henry's law, applied: returns (kept_sents, report).

    A learning sentence that contradicts known knowledge is verified:
      - wrong (loses on evidence)  -> CLIPPED, weights never see it
      - right (wins)               -> kept; old claim flagged for poison
      - unverifiable               -> kept but flagged, disclosed
    Sentences with no conflict pass untouched. Cheap path: only
    marker-bearing assertion sentences are even checked (~12% of text).
    """
    from contradictions import extract_claims
    store = store if store is not None else knowledge_store()
    store_idx = _bucket_store(store)
    trust = trust if trust is not None else trust_of(source)
    kept, clipped, corrections, flagged = [], [], [], []
    for s in sents:
        chunk = {"text": s, "idx": -2, "source": source, "domain": domain}
        claims = extract_claims(chunk)
        verdict_for_this_sent = None
        for cl in claims:
            hit = find_conflict(cl, store_idx)
            if hit is None:
                continue
            old = hit["old"]
            if hit["margin"] < VERIFY_GAP:
                verdict_for_this_sent = ("kept-unverified-conflict",
                                         old, hit)
                break
            if hit["sb"] > hit["sa"]:
                # the KNOWN side wins -> the new sentence is the lie
                verdict_for_this_sent = ("clip-out", old, hit)
                break
            # the NEW side wins -> the old knowledge was wrong
            verdict_for_this_sent = ("correction", old, hit)
            break
        if verdict_for_this_sent is None:
            kept.append(s)
            continue
        verdict, old, hit = verdict_for_this_sent
        if verdict == "clip-out":
            clipped.append({"sentence": s[:220], "against": old["text"][:220],
                            "evidence_new": hit["sa"], "evidence_known": hit["sb"],
                            "source": source})
            journal.log_event("clip-out", sentence=s[:120],
                              against=old["text"][:120], source=source,
                              evidence_known=hit["sb"], evidence_new=hit["sa"])
        elif verdict == "correction":
            kept.append(s)
            corrections.append({"new_sentence": s[:220],
                                "old_claim": old["text"][:220],
                                "old_chunk": old["chunk_idx"],
                                "evidence_new": hit["sa"],
                                "evidence_old": hit["sb"]})
            journal.log_event("correction", new=s[:120], old=old["text"][:120],
                              old_chunk=old["chunk_idx"])
        else:
            kept.append(s)
            flagged.append({"sentence": s[:220], "against": old["text"][:220],
                            "evidence_new": hit["sa"],
                            "evidence_known": hit["sb"]})
    report = {"sents_in": len(sents), "kept": len(kept),
              "clipped": len(clipped), "corrections": len(corrections),
              "unverified_kept": len(flagged),
              "clip_rate": round(len(clipped) / max(len(sents), 1), 4),
              "detail_clipped": clipped[:40],
              "detail_flagged": flagged[:20]}
    if clipped:
        with open(CLIP_LOG, "a", encoding="utf-8") as f:
            for c in clipped:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")
    if corrections:
        with open(POISON_REC, "a", encoding="utf-8") as f:
            for c in corrections:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")
    return kept, report


# --------------------------------------------------------------------------
# cross-corroboration: brains vs the whole knowledge base
# --------------------------------------------------------------------------
def cross_corroborate_brains() -> list:
    """For each active brain's exam facts, check 6-gram agreement with TWO
    references, reported separately:
      - study_corpus.jsonl in the brain dir (what it actually read):
        measures INTERNAL consistency — did exam facts come from real
        studied text, or are they synthetic noise?
      - chunks_v2_clean.jsonl (the agent's wider knowledge base):
        measures EXTERNAL agreement — facts the wider base corroborates.
    Honest: a brain whose study corpus was never persisted checks only
    against the main corpus and says so."""
    import numpy as np
    main_blob = open(os.path.join(CORPUS_DIR, "chunks_v2_clean.jsonl"),
                     encoding="utf-8").read().lower()
    reg_path = os.path.join(AEGIS_DIR, "brains", "registry.json")
    reg = json.load(open(reg_path))
    out = []
    for slug, r in reg.items():
        if r.get("state") not in ("active", "decaying"):
            continue
        rep_path = os.path.join(r["dir"], "report.json")
        if not os.path.exists(rep_path):
            continue
        rep = json.load(open(rep_path))
        rows = rep.get("quiz") or []
        if not rows:
            continue
        study_path = os.path.join(r["dir"], "study_corpus.jsonl")
        study_blob = ""
        refs = ["main-corpus"]
        if os.path.exists(study_path):
            study_blob = open(study_path, encoding="utf-8").read().lower()
            refs.insert(0, "own-study")

        def _ok(blob: str, row: dict) -> bool:
            words = re.findall(r"[a-z0-9]+", row.get("sentence", "").lower()) \
                or re.findall(r"[a-z0-9]+", row.get("prefix", "").lower())
            grams = [" ".join(words[i:i + 6])
                     for i in range(max(len(words) - 6, 0))][:40]
            return any(g in blob for g in grams if len(g) > 20)

        n_study = n_main = 0
        for row in rows:
            if study_blob and _ok(study_blob, row):
                n_study += 1
            if _ok(main_blob, row):
                n_main += 1
        rate_study = round(n_study / len(rows), 2) if study_blob else None
        rate_main = round(n_main / len(rows), 2)
        r["corpus_corroboration_rate"] = rate_study if rate_study is not None \
            else rate_main          # back-compat: best available number
        r["corroboration"] = {"refs": refs,
                              "own_study": rate_study,
                              "main_corpus": rate_main,
                              "ts": time.strftime("%Y-%m-%d %H:%M:%S")}
        out.append({"slug": slug, "quiz_items": len(rows),
                    "own_study": rate_study, "main_corpus": rate_main})
        journal.log_event("probe", what="corpus-corroboration", brain=slug,
                          own_study=rate_study, main_corpus=rate_main)
    json.dump(reg, open(reg_path, "w"), indent=1)
    return out


import time  # noqa: E402  (used by cross_corroborate_brains)


# --------------------------------------------------------------------------
# demo / self-test: the law proven end to end on real + planted data
# --------------------------------------------------------------------------
if __name__ == "__main__":
    store = knowledge_store()
    print(f"[v3] knowledge store: {len(store)} known claims "
          f"(synonym lexicon: {len(_synonyms())} words)")

    # real stream: actual corpus sentences must pass untouched
    real = [json.loads(l)["text"] for l in
            open(os.path.join(CORPUS_DIR, "chunks_v2_clean.jsonl"),
                 encoding="utf-8")][:300]
    kept_real, rep_real = clip_learning_stream(real, store, source="hf",
                                               domain="it-security")
    print(f"[v3] real stream: {rep_real}")

    # planted law test: take real claims and flip the marker that is
    # actually IN the text (always -> never, allow -> block, ...)
    planted = []
    rng = __import__("random").Random(7)
    polar_store = [c for c in store if polarity_of(c["text"])]
    marker_map = {}
    for p, q in POLARITY_PAIRS:
        marker_map[p] = q
        marker_map[q] = p
    for c in rng.sample(polar_store, min(12, len(polar_store))):
        present = [m for m in set(marker_map)
                   if len(m) >= 3 and re.search(rf"\b{re.escape(m)}\b",
                                                c["text"], flags=re.I)]
        if not present:
            continue
        m = present[0]
        flipped = re.sub(rf"\b{re.escape(m)}\b", marker_map[m], c["text"],
                         count=1, flags=re.I)
        if flipped != c["text"]:
            planted.append(flipped)
    print(f"[v3] planted contradictions: {len(planted)}")
    for p_ in planted[:3]:
        print("     planted:", p_[:110])
    kept_planted, rep_planted = clip_learning_stream(planted, store,
                                                     source="hf",
                                                     domain="planted-test")
    print(f"[v3] planted stream: clipped={rep_planted['clipped']} "
          f"kept={rep_planted['kept']} corrections={rep_planted['corrections']} "
          f"unverified={rep_planted['unverified_kept']}")

    # cross-corroboration of the living brains
    corr = cross_corroborate_brains()
    print("[v3] corpus corroboration:",
          json.dumps(corr, indent=1))

    report = {"store_claims": len(store), "real_stream": rep_real,
              "planted_stream": rep_planted, "corroboration": corr}
    with open(os.path.join(ART_DIR, "contradiction_v3_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    print("report -> artifacts/contradiction_v3_report.json")
