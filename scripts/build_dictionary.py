#!/usr/bin/env python3
"""
AEGIS dictionary builder — teach the agent English vocabulary, grounded.

Sources (both free, no scraping):
  - wordfreq (zipf frequency over huge English corpora) -> pick the words
    a speaker actually meets, ranked by real usage.
  - NLTK WordNet 3.1 -> definitions, POS, synonyms, example sentences.

Output:
  aegis/artifacts/dictionary.json   {word: {zipf, pos, synonyms, example}}
  aegis/artifacts/vocab_qa.jsonl    first 2000 curriculum rows (preview;
                                    the v9 kernel generates the GB-scale
                                    version from the same recipe)

The dictionary.json is a TOOL artifact: tool_lookup_word() serves exact +
fuzzy lookup, the agent answers definition questions from it verbatim
(zero hallucination), and the web UI gets a /define endpoint on it.
"""
import json
import os
import sys

from nltk.corpus import wordnet as wn
from wordfreq import zipf_frequency

POS_MAP = {"n": "noun", "v": "verb", "a": "adjective",
           "s": "adjective", "r": "adverb"}
ORDER = ["noun", "verb", "adjective", "adverb"]

TOP_N = 48_000          # zipf >= 1.5 floor -> ~1 word in 30M coverage
ZIPF_FLOOR = 1.5
ROOT = "/home/z/my-project"


def build_word(word: str, zipf: float) -> dict | None:
    """Compact record for one word, or None if WordNet has nothing useful."""
    pos_defs: dict[str, list[str]] = {}
    example = None
    synonyms: list[str] = []
    for syn in wn.synsets(word):
        pos = POS_MAP.get(syn.pos())
        if pos is None:
            continue
        d = syn.definition().strip()
        if d and len(pos_defs.get(pos, [])) < 2:
            pos_defs.setdefault(pos, []).append(d)
            if example is None and syn.examples():
                example = syn.examples()[0].strip()
            if not synonyms:
                synonyms = [l.replace("_", " ") for l in syn.lemma_names()
                            if l != word][:6]
    if not pos_defs:
        return None
    pos_ordered = {p: pos_defs[p] for p in ORDER if p in pos_defs}
    # anything outside canonical order (rare) keeps insertion order
    for p, ds in pos_defs.items():
        pos_ordered.setdefault(p, ds)
    rec = {"zipf": round(zipf, 2), "pos": pos_ordered}
    if synonyms:
        rec["synonyms"] = synonyms
    if example:
        rec["example"] = example
    return rec


def main() -> None:
    # candidate stream: WordNet lemmas scored by real-world frequency,
    # single words only (multi-word lemmas pollute a lookup tool)
    scored = {}
    for syn in wn.all_synsets():
        for lemma in syn.lemma_names():
            if "_" in lemma or not lemma.isalpha():
                continue
            w = lemma.lower()
            if w not in scored:
                scored[w] = zipf_frequency(w, "en")
    print(f"[dict] {len(scored):,} single-word lemmas scored by zipf")

    ranked = sorted(scored.items(), key=lambda kv: -kv[1])
    words: dict[str, dict] = {}
    skipped = 0
    for w, z in ranked:
        if len(words) >= TOP_N:
            break
        if z < ZIPF_FLOOR:   # below ~1-in-30M words: not worth teaching
            skipped += 1
            continue
        rec = build_word(w, z)
        if rec:
            words[w] = rec
    print(f"[dict] kept {len(words):,} words (skipped {skipped:,} rare/unlisted)")

    out = {"meta": {
        "source": "WordNet 3.1 definitions, wordfreq zipf ranking",
        "words": len(words), "built": "2026-12-19",
        "purpose": "AEGIS grounded vocabulary tool (tool_lookup_word)"},
        "words": words}
    os.makedirs(f"{ROOT}/aegis/artifacts", exist_ok=True)
    path = f"{ROOT}/aegis/artifacts/dictionary.json"
    with open(path, "w") as f:
        json.dump(out, f, separators=(",", ":"))
    print(f"[dict] wrote {path} ({os.path.getsize(path)/1e6:.1f} MB)")

    # curriculum preview: the exact row recipe the v9 kernel scales to ~25M
    # tokens. Four drill types: definition QA, synonym QA, reverse QA
    # (word-from-gloss), usage completion.
    rows = []
    for w, rec in words.items():
        if len(rows) >= 2000:
            break
        defs = rec["pos"].get("noun") or rec["pos"].get("verb") \
            or next(iter(rec["pos"].values()))
        d0 = defs[0]
        kind = len(rows) % 4
        if kind == 0:
            rows.append({"type": "definition",
                         "q": f"What does '{w}' mean?",
                         "a": f"'{w}' means: {d0}"})
        elif kind == 1 and rec.get("synonyms"):
            rows.append({"type": "synonym",
                         "q": f"Give a synonym for '{w}'.",
                         "a": f"A synonym for '{w}' is "
                              f"'{rec['synonyms'][0]}'."})
        elif kind == 2:
            rows.append({"type": "reverse",
                         "q": f"Which word means: {d0}?",
                         "a": f"That is '{w}'."})
        else:
            sent = rec.get("example") or f"He used the word '{w}' in a sentence."
            rows.append({"type": "usage",
                         "q": f"Use '{w}' in a sentence.",
                         "a": sent})
    qa_path = f"{ROOT}/aegis/artifacts/vocab_qa.jsonl"
    with open(qa_path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"[dict] wrote {qa_path} ({len(rows)} preview rows)")
    print("[dict] sample:", json.dumps(rows[0])[:160])


if __name__ == "__main__":
    sys.exit(main())
