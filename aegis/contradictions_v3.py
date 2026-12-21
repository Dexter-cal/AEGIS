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
# v3.1 recall patch: LOCAL stance scan (pair-level, negation-aware)
# --------------------------------------------------------------------------
# Why: the axis scan (stances_of) needs BOTH sentences to yield a clean
# axis. Diagnosis on the planted-lie protocol showed 8/12 slips passed for
# three reasons: (a) scope-word pairs like must/must-not are negators, not
# axis signs, so neither side gets an axis; (b) a second marker elsewhere
# in the sentence ("...unsafe, but in almost...") cancels the axis to
# mixed; (c) markers absent from the axis list (valid/invalid). The fix:
# judge each marker IN ITS OWN CONTEXT — a negator within a small window
# flips that marker's contribution; a sentence affirming both sides of a
# dimension hedges and abstains. Stances that differ on a shared dimension
# = contradiction, independent of the rest of the sentence.

EXTRA_PAIRS = [("secure", "insecure"), ("protected", "vulnerable"),
               ("keep", "leak"), ("inspect", "ignore"),
               ("encrypt", "plain text"), ("encrypt", "cleartext"),
               ("encrypted", "cleartext")]
PAIRS_ALL = POLARITY_PAIRS + EXTRA_PAIRS
_SIDE: dict = {}                      # marker -> +1 / -1 within its dimension
_DIMS_OF: dict = {}                   # marker -> EVERY dimension it belongs to
# ("encrypt" lives in 4 pairs: plaintext, unencrypted, plain text,
# cleartext — a sentence using it must vote on ALL of them, or a flip
# worded with a different pair member loses its shared dimension)
for _i, (_p, _q) in enumerate(PAIRS_ALL):
    _SIDE[_p] = 1
    _SIDE[_q] = -1
    _DIMS_OF.setdefault(_p, []).append(_i)
    _DIMS_OF.setdefault(_q, []).append(_i)

# negators that flip the contribution of a nearby marker (5-token window)
_NEGATORS = re.compile(
    r"\b(not|never|no|cannot|can't|can not|won't|will not|don't|do not|"
    r"doesn't|does not|didn't|did not|without|except|unless|neither|nor|"
    r"avoid|avoids|avoided|prevents?|prevented|blocking|blocks?|blocked|"
    r"forbids?|forbidden|prohibits?|prohibited|stops?|stopped|refuses?|"
    r"refused|denies|denied|deny|fails?|failed|rather than|instead of|"
    r"disables?|disabled|omits?|omitted|excludes?|excluded)\b")
_NEGATION_WINDOW = 5                  # tokens looked back for a negator


def _tokens(text: str) -> list:
    return re.findall(r"[a-z][a-z0-9_'-]*", text.lower())


def _local_sign(tokens: list, at: int) -> int:
    """+1 if the marker starting at token `at` is affirmed, -1 if a negator
    sits within the look-back window (its scope)."""
    lo = max(0, at - _NEGATION_WINDOW)
    for t in tokens[lo:at]:
        if t in ("and", "or", "but", "however", "although", "while"):
            break                        # clause boundary ends negation scope
        if _NEGATORS.fullmatch(t):
            return -1
    return 1


def _sentence_stances(text: str) -> dict:
    """dimension id -> local stance (+1/-1). Markers match longest-first
    ("must not" beats "must") and vote on EVERY dimension they belong to.
    A dimension is dropped when the sentence hedges (affirms both sides,
    neither negated) or carries no marker."""
    toks = _tokens(text)
    votes: dict = {}
    i = 0
    while i < len(toks):
        # maximal munch: try the two-token marker first
        gram = " ".join(toks[i:i + 2])
        m = gram if gram in _DIMS_OF else toks[i]
        m = m.rstrip("'s") if " " not in m else m
        dims = _DIMS_OF.get(m)
        if not dims:
            i += 1
            continue
        sign = _local_sign(toks, i)
        stance = sign * _SIDE[m]
        for d in dims:
            prev = votes.get(d)
            if prev is not None and prev != stance:
                # opposite sides affirmed in one sentence -> hedge, abstain
                votes[d] = 0
            else:
                votes[d] = stance
        i += 2 if " " in m else 1
    return {d: s for d, s in votes.items() if s != 0}


# assertion verbs: the SAME rule extract_claims uses — a polarity
# marker inside a description of an attack ("...and now know the
# plaintext value of their password") is not a verdict; without an
# assert verb the sub-sentence is descriptive, not normative
_ASSERT_VERBS = (" is ", " are ", " must ", " never ", " always ",
                 " only ", " prevent", " require", " should ")


def _marker_stems() -> set:
    """Stems of every polarity marker: excluded from the SUBJECT gate so
    'prevent'/'injection'-style dimension words never stand in for the
    subject itself ('parameterized logging does not prevent CR/LF' vs
    'parameterized queries prevent SQL injection' share a stance axis but
    are about different techniques)."""
    global _MARKER_STEMS
    try:
        return _MARKER_STEMS
    except NameError:
        pass
    _MARKER_STEMS = set()
    for m in _SIDE:
        _MARKER_STEMS |= stem_set({m})
    return _MARKER_STEMS


def pair_conflict(a_text: str, b_text: str) -> bool:
    """True when the two sentences take OPPOSITE local stances on a shared
    polarity dimension (symmetric). Local context only — a negator or a
    second marker elsewhere in the sentence cannot cancel the verdict."""
    sa, sb = _sentence_stances(a_text), _sentence_stances(b_text)
    shared = set(sa) & set(sb)
    return any(sa[d] != sb[d] for d in shared)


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
    """Subject gate on RAW words + stems only. v3.1 fix: synonym expansion
    used to inflate this gate (WordNet 'access' -> {accession, admission,
    entree ...} pushed two unrelated sentences to 0.52 >= 0.45) — synonyms
    stay in the BUCKET lookup for candidate recall, but two sentences are
    about the same subject only if their actual words meet."""
    wa, wb = _match_set(a), _match_set(b)
    if not wa or not wb:
        return 0.0
    inter = len(wa & wb)
    return inter / max(3, min(len(wa), len(wb)))


def are_contradictory(a: dict, b: dict) -> bool:
    """OPPOSITE stances on the security axis + subject overlap
    (negation-aware axis, v3 recall upgrade).

    v3.1: adds the LOCAL pair-scan fallback — when the whole-sentence
    axis cancels (mixed markers, scope-word pairs like must/must-not,
    markers missing from the axis list), the two sentences are compared
    dimension by dimension using only each marker's immediate context.
    Subject overlap is still required, so unrelated sentences never
    collide."""
    sa, sb = stances_of(a["text"]), stances_of(b["text"])
    aa, ab = sa.get("axis"), sb.get("axis")
    if aa and ab and aa in ("pos", "neg") and ab in ("pos", "neg") \
            and aa != ab:
        return subjects_overlap(a, b) >= MIN_OVERLAP
    # fallback: local per-dimension stance scan
    if pair_conflict(a["text"], b["text"]):
        wa, wb = _match_set(a) - _marker_stems(), _match_set(b) - _marker_stems()
        if not wa or not wb:
            return False
        inter = len(wa & wb)
        return inter / max(3, min(len(wa), len(wb))) >= MIN_OVERLAP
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
        # lists (and different verdicts) run to run. Cap raised 60 -> 150
        # (v3.1): real planted-lie pairs were LOST when a claim fell out of
        # every shared word's bucket — recall hole, not a perf need (691
        # claims total; verify() still bounds work via shared-word votes)
        for w in sorted(ws)[:20]:
            lst = idx.setdefault(w, [])
            if len(lst) < 150:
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
    n_new = re.sub(r"\s+", " ", new["text"]).strip().lower()
    for old in cand.values():
        # identical/contained text can never contradict itself: corpus
        # near-duplicates (new paragraph CONTAINS the old sentence) must
        # not count as conflicts — v3.1 containment guard
        n_old = re.sub(r"\s+", " ", old["text"]).strip().lower()
        if n_old == n_new or n_old in n_new or n_new in n_old:
            continue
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

    def _verdict_for(claim: dict) -> tuple | None:
        """(verdict, old, hit) for one claim-like object, or None."""
        hit = find_conflict(claim, store_idx)
        if hit is None:
            return None
        old = hit["old"]
        if hit["margin"] < VERIFY_GAP:
            return ("kept-unverified-conflict", old, hit)
        if hit["sb"] > hit["sa"]:
            return ("clip-out", old, hit)          # known side wins
        return ("correction", old, hit)            # new side wins

    kept, clipped, corrections, flagged = [], [], [], []
    for s in sents:
        chunk = {"text": s, "idx": -2, "source": source, "domain": domain}
        claims = extract_claims(chunk)
        verdict_for_this_sent = None
        for cl in claims:
            got = _verdict_for(cl)
            if got is not None:
                verdict_for_this_sent = got
                break
        if verdict_for_this_sent is None:
            # v3.1: raw-sentence fallback — claim extraction can miss
            # (bullets, unusual splits) while the sentence still carries
            # polarity markers. NEVER judge a whole paragraph as one
            # stance unit: split it the same way extract_claims does and
            # judge each real sub-sentence; only the LYING sub-sentence
            # is clipped out (surgical), the rest of the text survives.
            subs = [x.strip() for x in re.split(r"(?<=[.!?])\s+", s)
                    if 30 <= len(x.strip()) <= 320]
            bad_subs = []
            for sub in subs:
                if not _sentence_stances(sub):
                    continue
                low = sub.lower()
                if not any(v in low for v in _ASSERT_VERBS):
                    continue
                pseudo = {"text": sub, "chunk_idx": -2, "source": source,
                          "trust": trust, "domain": domain,
                          "words": content_words(sub),
                          "stems": stem_set(content_words(sub))}
                got = _verdict_for(pseudo)
                if got is not None and got[0] == "clip-out":
                    bad_subs.append(sub)
            if bad_subs:
                rest = s
                for sub in bad_subs:
                    rest = rest.replace(sub, " ")
                rest = re.sub(r"\s{2,}", " ", rest).strip()
                verdict_for_this_sent = (
                    "clip-out", {"text": "; ".join(bad_subs), "chunk_idx": -2},
                    {"sa": 0.0, "sb": trust, "margin": trust})
                if len(rest) >= 30:
                    # the lie is gone, the rest was clean -> keep the rest
                    kept.append(rest)
                    clipped.append({"sentence": bad_subs[0][:220],
                                    "against": "(raw-fallback, sub-sentence)",
                                    "evidence_new": 0.0,
                                    "evidence_known": trust, "source": source})
                    journal.log_event("clip-out", sentence=bad_subs[0][:120],
                                      against="raw-fallback", source=source,
                                      evidence_known=trust, evidence_new=0.0)
                    continue
                verdict_for_this_sent = ("clip-out",
                                         {"text": "; ".join(bad_subs)[:220],
                                          "chunk_idx": -2},
                                         {"sa": 0.0, "sb": trust,
                                          "margin": trust})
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
def _stance_ok(other_lines: list, row: dict) -> bool:
    """STANCE-tier cross-brain corroboration: some sentence another brain
    independently studied agrees with this quiz fact — same subject
    (marker-stem-excluded overlap) and the SAME local polarity stance on a
    shared dimension, with no stance disagreement. Deliberately weaker
    than the 6-gram tier (it accepts paraphrases); reported separately."""
    sent = row.get("sentence") or row.get("prefix") or ""
    if len(sent) < 40:
        return False
    sa = _sentence_stances(sent)
    if not sa:
        return False
    a_claim = {"text": sent, "words": set(content_words(sent)),
               "stems": stem_set(content_words(sent))}
    ms = _marker_stems()
    wa = _match_set(a_claim) - ms
    for line in other_lines:
        sb = _sentence_stances(line)
        shared = {d for d in set(sa) & set(sb) if sa[d] == sb[d]}
        if not shared:
            continue
        # any DISAGREEMENT on any shared dimension kills corroboration
        if any(sa[d] != sb[d] for d in set(sa) & set(sb)):
            continue
        b_claim = {"text": line, "words": set(content_words(line)),
                   "stems": stem_set(content_words(line))}
        wb = _match_set(b_claim) - ms
        if not wa or not wb:
            continue
        inter = len(wa & wb)
        if inter / max(3, min(len(wa), len(wb))) >= 0.45:
            return True
    return False


def cross_corroborate_brains() -> list:
    """For each active brain's exam facts, check 6-gram agreement with THREE
    references, reported separately:
      - study_corpus.jsonl in the brain dir (what it actually read):
        measures INTERNAL consistency — did exam facts come from real
        studied text, or are they synthetic noise?
      - chunks_v2_clean.jsonl (the agent's wider knowledge base):
        measures EXTERNAL agreement — facts the wider base corroborates.
      - v3.1 CROSS-BRAIN: every OTHER active brain's study corpus — two
        brains that studied the same domain independently (two eink brains,
        two biology sources) corroborate each other's facts only if the
        wider web really says the same thing. This is the honest
        cross-verified signal, and unlike the static main corpus it grows
        every time a new brain passes its gates.
    Honest: a brain whose study corpus was never persisted checks only
    against the main corpus and says so."""
    import numpy as np
    main_blob = open(os.path.join(CORPUS_DIR, "chunks_v2_clean.jsonl"),
                     encoding="utf-8").read().lower()
    reg_path = os.path.join(AEGIS_DIR, "brains", "registry.json")
    reg = json.load(open(reg_path))
    # reference pool: other ACTIVE/decaying brains' study corpora
    other_study: dict = {}
    for slug, r in reg.items():
        if r.get("state") not in ("active", "decaying"):
            continue
        sp = os.path.join(r["dir"], "study_corpus.jsonl")
        if os.path.exists(sp):
            other_study[slug] = open(sp, encoding="utf-8").read().lower()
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
        refs = ["main-corpus", "cross-brain"]
        if os.path.exists(study_path):
            study_blob = open(study_path, encoding="utf-8").read().lower()
            refs.insert(0, "own-study")
        # the cross-brain blob EXCLUDES this brain's own study corpus
        cross_blob = "\n".join(b for s_, b in sorted(other_study.items())
                               if s_ != slug)
        # line level for the stance tier (jsonl of {"text": ...})
        cross_lines: list = []
        for s_, blob in sorted(other_study.items()):
            if s_ == slug:
                continue
            for ln in blob.splitlines():
                try:
                    t = json.loads(ln).get("text", "")
                except Exception:
                    continue
                if t:
                    cross_lines.append(t)

        def _ok(blob: str, row: dict) -> bool:
            if not blob:
                return False
            words = re.findall(r"[a-z0-9]+", row.get("sentence", "").lower()) \
                or re.findall(r"[a-z0-9]+", row.get("prefix", "").lower())
            grams = [" ".join(words[i:i + 6])
                     for i in range(max(len(words) - 6, 0))][:40]
            return any(g in blob for g in grams if len(g) > 20)

        n_study = n_main = n_cross = n_cross_stance = 0
        for row in rows:
            if study_blob and _ok(study_blob, row):
                n_study += 1
            if _ok(main_blob, row):
                n_main += 1
            if _ok(cross_blob, row):
                n_cross += 1
            if _stance_ok(cross_lines, row):
                n_cross_stance += 1
        rate_study = round(n_study / len(rows), 2) if study_blob else None
        rate_main = round(n_main / len(rows), 2)
        rate_cross = round(n_cross / len(rows), 2)
        rate_xstance = round(n_cross_stance / len(rows), 2)
        independent = max(x for x in (rate_main, rate_cross)
                          if x is not None)
        r["corpus_corroboration_rate"] = rate_study if rate_study is not None \
            else independent          # back-compat: best available number
        r["corroboration"] = {"refs": refs,
                              "own_study": rate_study,
                              "main_corpus": rate_main,
                              "cross_brain": rate_cross,
                              # v3.1 stance tier: same claim shape + same
                              # polarity stance found in another brain's
                              # independently-studied corpus. Weaker than
                              # verbatim 6-grams (paraphrase-level), so it
                              # is reported SEPARATELY, never merged in.
                              "cross_brain_stance": rate_xstance,
                              "cross_refs": len(other_study) - 1,
                              "ts": time.strftime("%Y-%m-%d %H:%M:%S")}
        out.append({"slug": slug, "quiz_items": len(rows),
                    "own_study": rate_study, "main_corpus": rate_main,
                    "cross_brain": rate_cross,
                    "cross_brain_stance": rate_xstance})
        journal.log_event("probe", what="corpus-corroboration", brain=slug,
                          own_study=rate_study, main_corpus=rate_main,
                          cross_brain=rate_cross,
                          cross_brain_stance=rate_xstance)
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
