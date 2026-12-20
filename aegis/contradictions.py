#!/usr/bin/env python3
"""
AEGIS contradiction engine (v2) — the brain checking itself.

"The model should get contradictions in its brain, test them out, verify the
real correct thing and kill the bad clips."

Pipeline:
  1. EXTRACT   atomic claims (assertion sentences) from every knowledge chunk.
  2. PAIR      claims that talk about the same subject but with opposing
               polarity (always/never, must/must-not, allow/block, safe/unsafe,
               encrypt/plain, prevent/cause, hot/cold ...) or conflicting
               numbers for the same measured fact.
  3. VERIFY    for each pair, count independent supporting evidence across the
               corpus with TRUST WEIGHTS (curated facts > official docs >
               streamed web text) and a subject-overlap requirement.
  4. VERDICT   the better-supported side is kept; chunks carrying the losing
               claim are poisoned and REMOVED from the knowledge index.
               Unverifiable pairs are flagged, not killed.
  5. REPORT    artifacts/contradiction_report_v2.json + poison log.

The cleaned chunks file (chunks_v2_clean.jsonl) is what the retrieval index
loads afterwards.
"""

import itertools
import json
import os
import re
import sys
from collections import Counter, defaultdict

AEGIS_DIR = "/home/z/my-project/aegis"
CORPUS_DIR = os.path.join(AEGIS_DIR, "corpus")
ARTIFACTS_DIR = os.path.join(AEGIS_DIR, "artifacts", "v2")
os.makedirs(ARTIFACTS_DIR, exist_ok=True)

# ---------------------------------------------------------------- polarity
# v3 recall upgrade: markers are grouped into DIMENSIONS with canonical
# sides. "always X", "must X", "should X" are the same side of the same
# dimension — the old marker-pair matching could never pair ("always" vs
# "must not") even though they are exact opposites, which is how planted
# lies like "passwords should always be stored in plaintext" slipped past
# a store that says passwords "must be protected using hashing".
POLARITY_DIMENSIONS = {
    "obligation": (["always", "must", "required", "requires", "shall"],
                   ["never", "must not", "should not", "forbidden",
                    "prohibited", "shall not"]),
    "permission": (["allow", "allowed", "permit", "permitted", "accept"],
                   ["block", "blocked", "deny", "denied", "reject",
                    "forbid"]),
    "confidentiality": (["encrypt", "encrypted", "encrypts", "hash",
                         "hashed", "hashing"],
                        ["plaintext", "unencrypted", "cleartext",
                         "plain text"]),
    "safety": (["safe", "secure", "protected"],
               ["dangerous", "unsafe", "insecure", "vulnerable"]),
    "necessity": (["require", "requires", "essential", "mandatory"],
                  ["optional", "unnecessary", "unneeded"]),
    "direction": (["enable", "enabled", "increase", "increased"],
                  ["disable", "disabled", "decrease", "decreased"]),
    "speed": (["faster", "accelerat"], ["slower", "decelerat"]),
    "advice": (["recommended", "prefer", "preferred"],
               ["discouraged", "avoid", "warn against"]),
    "quality": (["strong", "valid", "robust"], ["weak", "invalid",
                                                "broken"]),
}
# flat pairs kept for the planted-flip self-test (marker -> its opposite)
POLARITY_PAIRS = [
    ("always", "never"), ("must", "must not"), ("allow", "block"),
    ("allow", "deny"), ("safe", "dangerous"), ("safe", "unsafe"),
    ("encrypt", "plaintext"), ("encrypt", "unencrypted"),
    ("prevent", "cause"), ("require", "optional"), ("enable", "disable"),
    ("increase", "decrease"), ("faster", "slower"),
    ("recommended", "discouraged"), ("strong", "weak"), ("valid", "invalid"),
    ("permit", "forbid"), ("hash", "plaintext"), ("hashed", "plaintext"),
    ("hashing", "plaintext"),
]
MARKER_WORDS = {"always", "never", "must", "allow", "block", "deny", "safe",
                "unsafe", "dangerous", "encrypt", "plaintext", "unencrypted",
                "prevent", "cause", "require", "optional", "enable", "disable",
                "increase", "decrease", "recommended", "discouraged", "valid",
                "invalid", "permit", "forbid", "avoid", "prefer", "hash",
                "hashed", "hashing", "cleartext", "vulnerable", "mandatory",
                "essential"}

_STOP = set("the a an of to in on for with and or is are be been was were it its "
            "that this these those you your they their which when how what can "
            "should would will may might from as at by not no if then than more "
            "most less least use used using".split())
_WORD = re.compile(r"[a-z][a-z0-9_-]{2,}")

# dimension marker patterns, compiled once: longest first so "must not"
# wins over "must" and "unencrypted" over "encrypted" inside the scan
_DIM_RES = []
for _dim, (pos, neg) in POLARITY_DIMENSIONS.items():
    _side = []
    for _sign, _markers in ((1, pos), (-1, neg)):
        for _m in sorted(_markers, key=len, reverse=True):
            _side.append((_sign, re.compile(r"(?<![a-z])" + re.escape(_m)
                                            + r"(?![a-z])")))
    _DIM_RES.append((_dim, _side))


def content_words(text: str) -> set:
    return {w for w in _WORD.findall(text.lower()) if w not in _STOP}


_STEM_SUFFIXES = ("ing", "ed", "es", "s")


def stem(w: str) -> str:
    """Light suffix stripping so 'stored/storing' meets 'storage' and
    'firewalls' meets 'firewall'. Deliberately shallow — this only feeds
    matching, never definitions."""
    for suf in _STEM_SUFFIXES:
        if w.endswith(suf) and len(w) - len(suf) >= 4:
            return w[:-len(suf)]
    return w


def stem_set(words) -> set:
    return {stem(w) for w in words}


TRUST = {"curated": 3.0, "github-docs": 2.0, "hf": 1.0, "learned": 1.0}


def trust_of(source: str) -> float:
    if source.startswith("curated") or source == "curated":
        return TRUST["curated"]
    if source.startswith("hf:"):
        return TRUST["hf"]
    return TRUST.get(source, 1.0)


def stances_of(sentence: str) -> dict:
    """Sentence stance on the single SECURITY-POLICY AXIS, via axis_detail.
    'pos' | 'neg' | 'mixed' (markers on both sides cancel out) | {} (no
    axis markers at all -> sentence carries no verdict)."""
    score, pos, neg = axis_detail(sentence)
    if not pos and not neg:
        return {}
    if score > 0:
        return {"axis": "pos"}
    if score < 0:
        return {"axis": "neg"}
    return {"axis": "mixed"}


# base signs: security-trust markers (+1) vs harm markers (-1). Scope words
# (always/must/never) are NOT axis signs — they act as negators instead.
_AXIS_MARKERS = [
    (1,  "encrypt"), (1, "encrypted"), (1, "hash"), (1, "hashed"),
    (1, "hashing"), (1, "salted"), (1, "secure"), (1, "protected"),
    (1, "inspect"), (1, "filter"), (1, "validate"), (1, "verify"),
    (1, "sandbox"), (1, "authenticate"), (1, "hardened"), (1, "safe"),
    (-1, "plaintext"), (-1, "plain text"), (-1, "unencrypted"),
    (-1, "cleartext"), (-1, "insecure"), (-1, "unsafe"), (-1, "vulnerable"),
    (-1, "backdoor"), (-1, "breach"), (-1, "tamper"), (-1, "dangerous"),
]
_AXIS_RES = [(s, re.compile(r"(?<![a-z])" + re.escape(m) + r"(?![a-z])"))
             for s, m in _AXIS_MARKERS]


def axis_detail(sentence: str) -> tuple:
    """Negation-aware security axis: +1 per trust marker, -1 per harm
    marker, FLIPPED when a negator appears within the 4 words before it
    ("never ... plaintext" is a PRO-security stance). Returns
    (score, pos_hits, neg_hits). score 0 = no verdict or balanced."""
    low = sentence.lower()
    words = re.findall(r"[a-z']+", low)
    score = 0
    pos = neg = 0
    for sign, rx in _AXIS_RES:
        for m in rx.finditer(low):
            wpos = len(re.findall(r"[a-z']+", low[:m.start()]))  # word idx
            window = " ".join(words[max(wpos - 4, 0):wpos])
            wsplit = set(window.split())
            flipped = bool(wsplit & _NEG_WORDS) or \
                any(n in window for n in _NEG_PHRASES)
            eff = -sign if flipped else sign
            if eff > 0:
                pos += 1
            else:
                neg += 1
            score += eff
    return score, pos, neg


def axis_score(sentence: str) -> int:
    return axis_detail(sentence)[0]


_NEG_WORDS = {"never", "not", "no", "don't", "cannot", "can't",
              "shouldn't", "without", "avoid", "prevent", "prohibit",
              "forbid", "refuse", "reject"}
_NEG_PHRASES = ("must not", "should not")


def polarity_of(sentence: str) -> str | None:
    """Canonical primary stance "<dim>:<side>" (first dimension that
    fires). Kept for callers that want one string; contradiction checks
    use stances_of() so every flipped dimension counts."""
    st = stances_of(sentence)
    if not st:
        return None
    d = next(iter(st))
    return f"{d}:{st[d]}"


def extract_claims(chunk: dict) -> list[dict]:
    """Assertion sentences with at least one polarity marker or strong verb.
    Each claim carries CHUNK CONTEXT words (the chunk's topic) so a
    referent sentence ("they must be protected ...") can still be matched
    against a claim about the subject by name ("passwords ...")."""
    claims = []
    topic_words = content_words(str(chunk.get("topic", "")))
    for s in re.split(r"(?<=[.!?])\s+", chunk["text"]):
        s = s.strip()
        if not (40 <= len(s) <= 320):
            continue
        low = s.lower()
        has_marker = bool(MARKER_WORDS & set(_WORD.findall(low)))
        has_assert = any(v in low for v in
                         (" is ", " are ", " must ", " never ", " always ",
                          " only ", " prevent", " require", " should "))
        if has_marker and has_assert:
            claims.append({"text": s, "chunk_idx": chunk["idx"],
                           "source": chunk.get("source", "?"),
                           "trust": trust_of(chunk.get("source", "?")),
                           "domain": chunk.get("domain", "?"),
                           "words": content_words(s) | topic_words,
                           "stems": stem_set(content_words(s) | topic_words)})
    return claims


METRIC_WORDS = {"port", "failures", "minutes", "characters", "bits", "days",
                "seconds", "attempts", "version", "percent", "hours", "requests"}
_NUM = re.compile(r"\b(\d{1,5})\b")


def numeric_conflict(a: dict, b: dict) -> bool:
    """Same subject + same metric word, but different measured numbers.
    e.g. 'block after 5 failures in 10 minutes' vs '3 failures within 10 minutes'."""
    shared_metric = None
    for m in METRIC_WORDS:
        if m in a["text"].lower() and m in b["text"].lower():
            shared_metric = m
            break
    if shared_metric is None:
        return False
    nums_a = {int(n) for n in _NUM.findall(a["text"])}
    nums_b = {int(n) for n in _NUM.findall(b["text"])}
    if not nums_a or not nums_b:
        return False
    diff = nums_a.symmetric_difference(nums_b)
    same = nums_a & nums_b
    # conflicting only if they disagree AND are not just extra context numbers
    return bool(diff) and pair_subjects_overlap(a, b) >= 0.6 and \
        not (len(nums_a) >= 3 and len(nums_b) >= 3 and same)


def pair_subjects_overlap(a: dict, b: dict) -> float:
    if not a["words"] or not b["words"]:
        return 0.0
    inter = len(a["words"] & b["words"])
    return inter / max(3, min(len(a["words"]), len(b["words"])))


def are_contradictory(a: dict, b: dict) -> bool:
    """True when the two claims take OPPOSITE stances on the security axis
    (negation-aware: "never plaintext" is PRO-security, same side as
    "must be hashed") and their subjects overlap. Same-side or no-axis
    pairs are agreement or silence, never contradictions."""
    sa, sb = stances_of(a["text"]), stances_of(b["text"])
    aa, ab = sa.get("axis"), sb.get("axis")
    if aa and ab and aa in ("pos", "neg") and ab in ("pos", "neg") \
            and aa != ab:
        return pair_subjects_overlap(a, b) >= 0.6
    # legacy flat pair (prevent/cause) for sentences with no axis markers
    pa, pb = polarity_of(a["text"]), polarity_of(b["text"])
    if pa and pb:
        ta, tb = pa.split(":", 1)[1], pb.split(":", 1)[1]
        for p, q in (("prevent", "cause"),):
            if (ta == p and tb == q) or (ta == q and tb == p):
                return pair_subjects_overlap(a, b) >= 0.6
    return False


def verify_pair(a: dict, b: dict, corpus_claims: list[dict]) -> dict:
    """Weigh independent evidence for each side."""
    subj = a["words"] & b["words"]
    support_a, support_b = 0.0, 0.0
    voters_a, voters_b = [], []
    for c in corpus_claims:
        if c["chunk_idx"] in (a["chunk_idx"], b["chunk_idx"]):
            continue
        if len(c["words"] & subj) < max(2, int(0.4 * len(subj))):
            continue
        pol = polarity_of(c["text"])
        if pol == polarity_of(a["text"]):
            support_a += c["trust"]
            voters_a.append(c["chunk_idx"])
        elif pol == polarity_of(b["text"]):
            support_b += c["trust"]
            voters_b.append(c["chunk_idx"])
    # direct trust bonus for the claims' own sources
    support_a += a["trust"] * 0.5
    support_b += b["trust"] * 0.5
    return {"support_a": round(support_a, 2), "support_b": round(support_b, 2),
            "voters_a": voters_a[:8], "voters_b": voters_b[:8]}


def main(chunks_path: str | None = None) -> dict:
    chunks_path = chunks_path or os.path.join(CORPUS_DIR, "chunks_v2.jsonl")
    chunks = []
    with open(chunks_path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            c = json.loads(line)
            c["idx"] = i
            chunks.append(c)
    print(f"[contradictions] {len(chunks)} chunks loaded")

    claims = []
    for c in chunks:
        claims.extend(extract_claims(c))
    print(f"[contradictions] {len(claims)} atomic claims extracted")

    # pair candidates: same domain + subject overlap, cheap prefilter
    by_domain = defaultdict(list)
    for cl in claims:
        by_domain[cl["domain"]].append(cl)

    pairs = []
    seen_pair = set()
    for dom, cls in by_domain.items():
        # bucket by rare shared word to avoid O(n^2) over everything
        for a, b in itertools.combinations(cls, 2):
            key = tuple(sorted((a["text"][:120], b["text"][:120])))
            if key in seen_pair:
                continue
            if (are_contradictory(a, b) or numeric_conflict(a, b)) and \
                    pair_subjects_overlap(a, b) >= 0.6:
                seen_pair.add(key)
                pairs.append((a, b))
    print(f"[contradictions] {len(pairs)} candidate contradiction pairs")

    verdicts, poison = [], set()
    for a, b in pairs:
        v = verify_pair(a, b, claims)
        if abs(v["support_a"] - v["support_b"]) < 0.75:
            verdict = "unverifiable-both-flagged"
            loser = None
        elif v["support_a"] > v["support_b"]:
            verdict, loser = "a-kept-b-poisoned", b
        else:
            verdict, loser = "b-kept-a-poisoned", a
        verdicts.append({
            "claim_a": a["text"][:180], "claim_b": b["text"][:180],
            "domain": a["domain"], "verdict": verdict,
            "support": {"a": v["support_a"], "b": v["support_b"]},
            "voters": {"a": v["voters_a"], "b": v["voters_b"]},
            "loser_chunk": loser["chunk_idx"] if loser else None,
        })
        if loser is not None:
            poison.add(loser["chunk_idx"])

    killed = len(poison)
    print(f"[contradictions] verdicts: {len(verdicts)}, chunks poisoned: {killed}")

    # write cleaned chunks (poisoned chunks are REMOVED = the bad clips die)
    clean_path = os.path.join(CORPUS_DIR, "chunks_v2_clean.jsonl")
    kept = 0
    with open(clean_path, "w", encoding="utf-8") as f:
        for c in chunks:
            if c["idx"] not in poison:
                f.write(json.dumps({k: c[k] for k in
                                    ("domain", "topic", "source", "url", "text")},
                                   ensure_ascii=False) + "\n")
                kept += 1

    report = {
        "chunks_scanned": len(chunks),
        "claims_extracted": len(claims),
        "contradiction_pairs": len(verdicts),
        "resolved": sum(1 for v in verdicts if v["verdict"].endswith("poisoned")),
        "unverifiable": sum(1 for v in verdicts if v["verdict"].startswith("unverifiable")),
        "chunks_poisoned": killed,
        "chunks_kept": kept,
        "trust_model": TRUST,
        "verdicts": verdicts[:60],
    }
    with open(os.path.join(ARTIFACTS_DIR, "contradiction_report_v2.json"), "w") as f:
        json.dump(report, f, indent=2)
    with open(os.path.join(CORPUS_DIR, "poison_log.jsonl"), "w") as f:
        for v in verdicts:
            if v["loser_chunk"] is not None:
                f.write(json.dumps(v, ensure_ascii=False) + "\n")
    print(f"[contradictions] clean index -> {clean_path} ({kept} chunks kept)")
    return report


if __name__ == "__main__":
    r = main()
    print(json.dumps({k: v for k, v in r.items() if k != "verdicts"}, indent=2))
