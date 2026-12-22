#!/usr/bin/env python3
"""
AEGIS Word Ledger — micro-learning made measurable.

Henry's philosophy: "models should not learn only topics — even small
things like words. It should try to understand something WELL, not just
focus on bigger things." This module is that philosophy as a system:

  - every WORD is a knowledge atom with an identity card:
      morphology (prefix/suffix -> root guess, grounded if the root is
      in the 47,876-word dictionary), senses, synonyms
  - every probe/exam ever taken on that atom is recorded as mastery
      evidence, WITH ITS SOURCE (dictionary-artifact ground truth,
      brain exam, live model probe) — no evidence, no mastery claim
  - spaced re-feed: the atoms with the weakest evidence, weighted by
      how common the word is (zipf), are queued for the next study
      round -> artifacts/vocab_feed_next.jsonl (the v11 dictionary
      stream feeds from THIS queue, so study follows weakness)

Nothing here guesses: an atom without exam evidence is "unprobed",
never "known".
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from collections import defaultdict

AEGIS_DIR = "/home/z/my-project/aegis"
ART_DIR = os.path.join(AEGIS_DIR, "artifacts")
DICT_PATH = os.path.join(ART_DIR, "dictionary.json")
VOCAB_QA = os.path.join(ART_DIR, "vocab_qa.jsonl")
LEDGER_PATH = os.path.join(ART_DIR, "word_ledger.jsonl")
FEED_PATH = os.path.join(ART_DIR, "vocab_feed_next.jsonl")
BRAINS_DIR = os.path.join(AEGIS_DIR, "brains")

import journal

PREFIXES = ["un", "re", "in", "dis", "pre", "mis", "over", "under", "non",
            "sub", "super", "inter", "trans", "anti", "de", "im", "ir"]
SUFFIXES = ["tion", "sion", "ness", "ment", "able", "ible", "ly", "er",
            "or", "ist", "ing", "ed", "ize", "ise", "al", "ous", "ful",
            "less", "ive", "ity", "ism", "ant", "ent", "ance", "ence"]


def load_dictionary() -> dict:
    d = json.load(open(DICT_PATH))
    return d.get("words", d)


def morphology(word: str, dict_words: dict) -> dict:
    """prefix/suffix -> root guess; grounded when the root is a real
    dictionary atom. Honest: 'root_known': false means not verified."""
    out = {"prefix": None, "suffix": None, "root": word, "root_known": False}
    for p in PREFIXES:
        if word.startswith(p) and len(word) - len(p) >= 3:
            root = word[len(p):]
            out.update({"prefix": p, "root": root,
                        "root_known": root in dict_words})
            break
    for s in SUFFIXES:
        if word.endswith(s) and len(word) - len(s) >= 3:
            stem = word[:-len(s)]
            out.update({"suffix": s, "root": stem,
                        "root_known": stem in dict_words})
            break
    return out


def _evidence_key(src: str, kind: str) -> str:
    return f"{src}:{kind}"


def build_ledger() -> dict:
    """One record per probed word, with all evidence so far."""
    dict_words = load_dictionary()
    ledger: dict = {}

    def rec(word: str) -> dict:
        if word not in ledger:
            meta = dict_words.get(word, {})
            ledger[word] = {
                "word": word,
                "zipf": meta.get("zipf"),
                "senses": sum(len(v) for v in (meta.get("pos") or {}).values())
                if isinstance(meta.get("pos"), dict) else 0,
                "synonyms": (meta.get("synonyms") or [])[:6],
                "morphology": morphology(word, dict_words),
                "evidence": {},          # "src:kind" -> score 0..1
                "attempts": 0,
                "last_probed": None,
                "status": "unprobed",
            }
        return ledger[word]

    # evidence source 1: generated vocab QA (definition/synonym/reverse)
    # parsing rule: the quoted span must be a real WORD — no spaces, no
    # backticks, bounded by non-word chars (lesson from the first build:
    # WordNet definitions like "(`relationship' is often used where
    # `relation' would serve") leaked phrase fragments in as "words"),
    # and the word must exist in the 47,876-entry dictionary.
    _WORD_RE = re.compile(r"(?<![\w`])'([A-Za-z][A-Za-z\-]{0,29})'(?![\w])")
    if os.path.exists(VOCAB_QA):
        by_word = defaultdict(list)
        for line in open(VOCAB_QA, encoding="utf-8"):
            d = json.loads(line)
            q = d.get("q", "")
            m = _WORD_RE.search(q)
            if m and m.group(1).lower() in dict_words:
                by_word[m.group(1).lower()].append(d)
        for w, items in by_word.items():
            r = rec(w)
            kinds = defaultdict(int)
            for it in items:
                kinds[it.get("type", "definition")] += 1
            for kind, n in kinds.items():
                r["evidence"][_evidence_key("vocab-qa", kind)] = \
                    round(min(n / 3, 1.0), 2)   # 3+ probes of a kind = full
                r["attempts"] += n
            r["last_probed"] = "vocab-qa"

    # BUG-031 fix: a rebuild used to CLOBBER the live-model evidence
    # family (micro-quiz write-backs) because build_ledger only ever
    # recomputed vocab-qa + brain-exam sources. Merge prior records
    # back in: every non-recomputable evidence key survives a rebuild,
    # and micro-quiz-only words keep their identity card at all.
    if os.path.exists(LEDGER_PATH):
        try:
            for line in open(LEDGER_PATH, encoding="utf-8"):
                old = json.loads(line)
                w = old.get("word")
                if not w:
                    continue
                old_ev = {k: v for k, v in (old.get("evidence") or {}).items()
                          if not k.startswith("vocab-qa")}
                if not old_ev:
                    continue
                if w in ledger:
                    for k, v in old_ev.items():
                        ledger[w]["evidence"].setdefault(k, v)
                    ledger[w]["attempts"] += len(old_ev)
                else:
                    old["evidence"] = old_ev
                    old.setdefault("morphology", morphology(w, dict_words))
                    ledger[w] = old
        except (json.JSONDecodeError, OSError):
            journal.log_event("word-mastery", note="ledger merge failed")
    return ledger


def write_back_brain_exams(ledger: dict) -> int:
    """Evidence source 2: REAL exams. Every quiz target word of every
    registered brain records whether the brain beat its control on that
    atom — mastery with a source and a timestamp, never guessed."""
    n_words = 0
    for slug, r in _active_registry().items():
        rep_path = os.path.join(r["dir"], "report.json")
        if not os.path.exists(rep_path):
            continue
        rep = json.load(open(rep_path))
        rows = rep.get("quiz") or []
        ts = rep.get("ts") or r.get("ts")
        for row in rows:
            w = row.get("target")
            if not w:
                continue
            meta = load_dictionary().get(w, {}) if w not in ledger else {}
            if w not in ledger:
                ledger[w] = {
                    "word": w, "zipf": meta.get("zipf"), "senses": 0,
                    "synonyms": (meta.get("synonyms") or [])[:6],
                    "morphology": morphology(w, load_dictionary()),
                    "evidence": {}, "attempts": 0, "last_probed": None,
                    "status": "unprobed"}
            rec_ = ledger[w]
            rec_["evidence"][f"brain-exam:{slug}"] = 1.0 if row.get("win") \
                else 0.0
            rec_["evidence"][f"brain-topk:{slug}"] = 1.0 if row.get(
                "topk_hit") else 0.0
            rec_["attempts"] += 1
            rec_["last_probed"] = ts
            n_words += 1
        journal.log_event("word-mastery", brain=slug, atoms=len(rows))
    return n_words


def _active_registry() -> dict:
    reg_path = os.path.join(BRAINS_DIR, "registry.json")
    if not os.path.exists(reg_path):
        return {}
    return {s: r for s, r in json.load(open(reg_path)).items()
            if r.get("state") == "active" and os.path.isdir(r.get("dir", ""))}


def mastery_score(rec: dict) -> float:
    """0..1 across all evidence for one atom (mean of best evidence per
    source family)."""
    fams = defaultdict(list)
    for k, v in rec.get("evidence", {}).items():
        fams[k.split(":", 1)[0]].append(v)
    if not fams:
        return 0.0
    return round(sum(max(v) for v in fams.values()) / len(fams), 2)


# spaced repetition: how many days after the last probe an atom is DUE
# again, growing with mastery (Anki-style expanding intervals). Weak
# atoms come back in 1 day, mid atoms in 3, mastered atoms in 7.
REP_INTERVALS = [(0.5, 7), (0.25, 3), (0.0, 1)]


def is_due(rec: dict) -> bool:
    """True when the atom's newest evidence is older than its mastery
    interval (or it was never probed). Unprobed atoms are ALWAYS due.
    Dates are read from last_probed AND from evidence keys that embed
    one (e.g. 'micro-quiz:2026-12-21')."""
    ev = rec.get("evidence") or {}
    if not ev:
        return True
    ms = rec.get("mastery") if "mastery" in rec else mastery_score(rec)
    interval = 1
    for threshold, days in REP_INTERVALS:
        if ms >= threshold:
            interval = days
            break
    candidates = [rec.get("last_probed")] + list(ev.keys())
    newest = None
    for cand in candidates:
        if not cand:
            continue
        m = re.search(r"(\d{4}-\d{2}-\d{2})", str(cand))
        if not m:
            continue
        try:
            then = time.mktime(time.strptime(m.group(1), "%Y-%m-%d"))
        except ValueError:
            continue
        days = (time.time() - then) / 86400.0
        if newest is None or days < newest:
            newest = days
    if newest is None:
        # no parseable date: treat as due (honest — never claim fresh
        # evidence when the timestamp is unusable)
        return True
    return newest >= interval


def spaced_feed(ledger: dict, n: int = 400) -> list:
    """The study queue, now truly SPACED: due atoms (evidence older than
    their mastery interval, or never probed) come first, then everything
    else by weakness. This is what the next dictionary stream studies."""
    scored = []
    for w, r in ledger.items():
        z = r.get("zipf") or 0.0
        scored.append((0 if is_due(r) else 1, mastery_score(r), -z,
                       r["attempts"], w))
    scored.sort()
    return [w for _, _, _, _, w in scored[:n]]


def generate_feed_probes(words: list, dict_words: dict) -> list:
    """Build definition / synonym / reverse probes for the feed words
    from the dictionary artifact itself (ground truth, no invention)."""
    out = []
    for w in words:
        meta = dict_words.get(w, {})
        pos = meta.get("pos") or {}
        defs = [d for v in pos.values() if isinstance(v, list)
                for d in v[:2]]
        syns = meta.get("synonyms") or []
        for d in defs[:1]:
            out.append({"type": "definition", "word": w,
                        "q": f"What does '{w}' mean?",
                        "a": f"'{w}' means: {d}"})
        if syns:
            out.append({"type": "synonym", "word": w,
                        "q": f"Give a synonym for '{w}'.",
                        "a": f"A synonym for '{w}' is '{syns[0]}'."})
    return out


def main() -> dict:
    ledger = build_ledger()
    n_exam = write_back_brain_exams(ledger)
    dict_words = load_dictionary()
    feed = spaced_feed(ledger, n=400)
    probes = generate_feed_probes(feed, dict_words)
    with open(LEDGER_PATH, "w", encoding="utf-8") as f:
        for w, r in sorted(ledger.items()):
            r["mastery"] = mastery_score(r)
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(FEED_PATH, "w", encoding="utf-8") as f:
        for p in probes:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    # summary
    probed = [r for r in ledger.values() if r["evidence"]]
    mastered = [r for r in probed if r["mastery"] >= 0.5]
    failed = [r for r in probed if r["mastery"] < 0.5]
    due = [r for r in ledger.values() if is_due(r)]
    summary = {
        "atoms_total": len(ledger),
        "atoms_with_evidence": len(probed),
        "mastered(>=0.5)": len(mastered),
        "weak(<0.5)": len(failed),
        "due_for_reprobe": len(due),
        "brain_exam_atoms_written_back": n_exam,
        "feed_words": len(feed),
        "feed_probes": len(probes),
        "sample_weak": sorted([(r["word"], r["mastery"])
                               for r in failed], key=lambda x: x[1])[:8],
    }
    journal.log_event("probe", what="word-ledger-rebuild", **{
        k: v for k, v in summary.items() if k != "sample_weak"})
    print(json.dumps(summary, indent=1))
    return summary


if __name__ == "__main__":
    main()
