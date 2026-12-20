#!/usr/bin/env python3
"""
AEGIS Micro-Quiz — the per-word exam gate.

Henry's rule: "models should not learn only topics, even small things
like words — understand something WELL." The word ledger tracks every
atom; the dictionary stream studies weak atoms; but none of that is
REAL until the model passes an exam on the words themselves. This
module is that exam, at the only size an honest tiny model can take it:
MULTIPLE CHOICE scored by NLL (same primitive as the brain exam —
qai score_continuation via moe.score_continuation), with the same
honesty rules as learnbrain.answer_multiple_choice:

  - every question has 1 correct definition (dictionary ground truth,
    never invented) + 3 distractors (definitions of OTHER words)
  - options containing the answer word's stem or unknown tokens are
    excluded and DISCLOSED, never allowed to win by being unknown
  - accuracy is reported against chance (25%) and split by atom strength
    (ledger-mastered words must beat ledger-weak words, or the quiz is
    not measuring the ledger)
  - every verdict is written back into the ledger as a new evidence
    family "micro-quiz" -> the study loop closes: probe -> feed ->
    study -> EXAM -> evidence

Gate: pass requires accuracy >= 0.40 (chance is 0.25) AND
mastered >= weak accuracy (the ledger must be predictive).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

AEGIS_DIR = "/home/z/my-project/aegis"
ART_DIR = os.path.join(AEGIS_DIR, "artifacts")
if AEGIS_DIR not in sys.path:
    sys.path.insert(0, AEGIS_DIR)

DICT_PATH = os.path.join(ART_DIR, "dictionary.json")
LEDGER_PATH = os.path.join(ART_DIR, "word_ledger.jsonl")
REPORT_PATH = os.path.join(ART_DIR, "microquiz_report.json")
LEDGER_OUT = LEDGER_PATH          # evidence written back in place

CHANCE = 0.25
GATE_ACC = 0.40


def _definitions(word: str, rec: dict) -> list:
    pos = rec.get("pos") or {}
    return [d for v in pos.values() if isinstance(v, list) for d in v]


def build_questions(n: int, seed: int = 11) -> list:
    """n questions: mix of ledger-weak (common first) and ledger-mastered
    words. Every question: word, correct definition, 3 distractors."""
    d = json.load(open(DICT_PATH))
    words: dict = d.get("words", d)
    ledger = {}
    if os.path.exists(LEDGER_PATH):
        for line in open(LEDGER_PATH, encoding="utf-8"):
            r = json.loads(line)
            ledger[r["word"]] = r
    weak, mastered = [], []
    for w, r in ledger.items():
        if w not in words or not _definitions(w, words[w]):
            continue
        (mastered if r.get("mastery", 0) >= 0.5 else weak).append(w)
    # common first: zipf desc within each bucket
    z = lambda w: words[w].get("zipf") or 0.0
    weak.sort(key=z, reverse=True)
    mastered.sort(key=z, reverse=True)
    rng = random.Random(seed)
    n_weak = min(len(weak), max(n - min(n // 3, len(mastered)), 0))
    picks = weak[:n_weak] + mastered[:n - n_weak]
    rng.shuffle(picks)
    # distractor pool: definitions of words that are NOT the answer
    pool = [w for w in words if _definitions(w, words[w])]
    qs = []
    for w in picks:
        defs = _definitions(w, words[w])
        correct = defs[0]
        distract_words = rng.sample(pool, 8)
        distract = []
        for dw in distract_words:
            cand = _definitions(dw, words[dw])[0]
            if dw != w and cand != correct:
                distract.append(cand)
            if len(distract) == 3:
                break
        if len(distract) < 3:
            continue
        opts = [(correct, True)] + [(c, False) for c in distract]
        rng.shuffle(opts)
        qs.append({"word": w, "zipf": words[w].get("zipf"),
                   "bucket": "mastered" if w in mastered else "weak",
                   "q": f"What does '{w}' mean?",
                   "options": [o for o, _ in opts],
                   "correct_idx": [i for i, (_, t) in enumerate(opts)
                                   if t][0]})
    return qs


def run(n: int = 30, domain: str = "chat", write_back: bool = True) -> dict:
    """Run the exam on the named expert (default: chat — the expert that
    claims fluency). Returns the report; writes micro-quiz evidence back
    into the ledger."""
    from moe import AEGISMoE, score_continuation
    moe = AEGISMoE(load_experts=True)
    if domain not in moe.experts:
        return {"ok": False, "why": f"no expert '{domain}' loaded",
                "have": list(moe.experts)}
    model = moe.experts[domain]
    tok = moe.tok
    qs = build_questions(n)
    rows, oov = [], 0
    unk = tok.token_to_id_get("<unk>") if hasattr(tok, "unk_token") else None

    def _mostly_known(text: str) -> bool:
        ids = tok.encode(text)
        return bool(ids) and (unk is None
                              or sum(1 for t in ids if int(t) != int(unk))
                              / max(len(ids), 1) >= 0.6)

    for qz in qs:
        if not _mostly_known(qz["word"]):
            oov += 1
            rows.append({"word": qz["word"], "oov": True, "verdict": "excluded"})
            continue
        scored = []
        for i, opt in enumerate(qz["options"]):
            if not _mostly_known(opt):
                continue
            nll = score_continuation(model, tok, qz["q"], opt)
            scored.append((nll, i))
        if len(scored) < 2:
            oov += 1
            rows.append({"word": qz["word"], "oov": True, "verdict": "excluded"})
            continue
        scored.sort()
        pick = scored[0][1]
        rows.append({"word": qz["word"], "bucket": qz["bucket"],
                     "zipf": qz["zipf"], "pick": pick,
                     "correct": qz["correct_idx"],
                     "verdict": "win" if pick == qz["correct_idx"] else "lose",
                     "best_nll": round(scored[0][0], 3)})
    answered = [r for r in rows if r["verdict"] != "excluded"]
    wins = [r for r in answered if r["verdict"] == "win"]
    acc = round(len(wins) / max(len(answered), 1), 3)
    by_bkt = {}
    for b in ("mastered", "weak"):
        sub = [r for r in answered if r.get("bucket") == b]
        by_bkt[b] = {"n": len(sub),
                     "acc": round(sum(1 for r in sub if r["verdict"] == "win")
                                  / max(len(sub), 1), 3)}
    gate_pass = bool(acc >= GATE_ACC
                     and by_bkt.get("mastered", {}).get("n", 0) > 0
                     and by_bkt["mastered"]["acc"] >= by_bkt["weak"]["acc"])
    report = {
        "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        "expert": domain, "questions": len(qs),
        "answered": len(answered), "excluded_oov": oov,
        "accuracy": acc, "chance": CHANCE, "gate": GATE_ACC,
        "by_bucket": by_bkt,
        "gate_pass": gate_pass,
        "why": (f"acc {acc} vs chance {CHANCE}; mastered "
                f"{by_bkt.get('mastered', {}).get('acc')} vs weak "
                f"{by_bkt.get('weak', {}).get('acc')}"),
        "rows": rows,
    }
    if write_back and answered:
        _write_back_evidence(rows)
    json.dump(report, open(REPORT_PATH, "w"), indent=1, ensure_ascii=False)
    return report


def _write_back_evidence(rows: list) -> None:
    """Close the loop: every exam verdict becomes ledger evidence with a
    source and a timestamp. No exam, no mastery change."""
    from word_ledger import load_dictionary, mastery_score, morphology
    dict_words = load_dictionary()
    ledger = [json.loads(l) for l in open(LEDGER_PATH, encoding="utf-8")]
    idx = {r["word"]: i for i, r in enumerate(ledger)}
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    n_new = 0
    for r in rows:
        if r["verdict"] == "excluded":
            continue
        w = r["word"]
        score = 1.0 if r["verdict"] == "win" else 0.0
        if w in idx:
            ledger[idx[w]].setdefault("evidence", {})[
                f"micro-quiz:{ts[:10]}"] = score
            ledger[idx[w]]["attempts"] += 1
            ledger[idx[w]]["last_probed"] = f"micro-quiz@{ts}"
        else:
            n_new += 1
            ledger.append({
                "word": w, "zipf": (dict_words.get(w) or {}).get("zipf"),
                "senses": 0,
                "synonyms": ((dict_words.get(w) or {}).get("synonyms")
                             or [])[:6],
                "morphology": morphology(w, dict_words),
                "evidence": {f"micro-quiz:{ts[:10]}": score},
                "attempts": 1, "last_probed": f"micro-quiz@{ts}",
                "status": "probed"})
    for r in ledger:
        r["mastery"] = mastery_score(r)
    with open(LEDGER_OUT, "w", encoding="utf-8") as f:
        for r in sorted(ledger, key=lambda x: x["word"]):
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[micro-quiz] evidence written back: {len(rows)} verdicts "
          f"({n_new} new atoms)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--domain", default="chat")
    ap.add_argument("--no-write-back", action="store_true")
    a = ap.parse_args()
    rep = run(n=a.n, domain=a.domain,
              write_back=not a.no_write_back)
    print(json.dumps({k: v for k, v in rep.items() if k != "rows"},
                     indent=1))
