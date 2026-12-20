#!/usr/bin/env python3
"""
LIVE LearnBrain experiment: the agent learns "electronic ink" from the
real internet, into a dedicated brain, and proves the learning on held-out
facts before anything is merged.

Run:  python /home/z/my-project/scripts/run_learnbrain_experiment.py
"""
import json
import sys
import time

sys.path.insert(0, "/home/z/my-project/aegis")
sys.path.insert(0, "/home/z/my-project/qai-framework")

from learnbrain import LearnBrain

TOPIC = "electronic ink (electrophoretic displays)"
URLS = [
    "https://www.eink.com/tech/index.html",
    "https://blog.eink.com/epaper-module-components",
    "https://blog.eink.com/the-display-you-see-everywhere",
    "https://blog.eink.com/epaper-in-the-workplace",
    "https://www.eink.com/about",
]

DEMO_QUESTIONS = [
    "electrophoretic displays move charged particles inside",
]

# phrased close to the source text (a tiny brain learns surface order,
# not passive-voice reversals — see the honest note in the report)
# Every exam fact below sits in the TRAIN split — verified at runtime and
# labeled, because asking about a held-out fact would test luck, not learning.
MCQ_EXAMS = [
    ("in 2009, prime view acquired",
     ["e ink corporation", "the display market", "its asian suppliers"],
     "prime view"),
    ("flexible backplanes started with e ink",
     ["mobius", "carta", "spectra", "kaleido"],
     "mobius"),
    ("the first display company to set the aggressive goal of reaching",
     ["re100", "the dow jones", "new products", "digital signage"],
     "re100"),
]


def main():
    lb = LearnBrain()
    print("=" * 70)
    print(f"LEARNBRAIN LIVE EXPERIMENT — topic: {TOPIC}")
    print("=" * 70)

    t0 = time.time()
    rep = lb.learn(TOPIC, urls=URLS, max_attempts=3)
    print(f"\n[elapsed {rep.get('elapsed_s')}s]")

    print("\n--- what it fetched (the 'view what it is learning' window) ---")
    for s in rep.get("fetch", {}).get("pages", []):
        print(f"  {s['url']}  ->  {s['chars']} chars  "
              f"(HTTP {s.get('http', '?')}, {s.get('bytes', '?')} bytes)")
    for e in rep.get("fetch", {}).get("errors", []):
        print(f"  FAILED: {e['url']}  ({e['error']})")

    print("\n--- what it kept ---")
    print(" ", rep.get("extract"))

    print("\n--- data audit (QAI quality_report) ---")
    print(" ", rep.get("audit"))
    print("  audit_ok:", rep.get("audit_ok"))

    print("\n--- split ---")
    print(" ", rep.get("split"))

    print("\n--- persistence ---")
    print(" ", rep.get("persistence"))
    print("  attempts used:", rep.get("attempts_used"))
    for a in rep.get("attempts", []):
        print(f"    attempt {a['attempt']} ({a['strategy']}): "
              f"passed={a['passed']} {a.get('detail', '')[:90]}")

    print("\n--- quiz on HELD-OUT facts (trained brain vs untrained control) ---")
    g = rep.get("gate", {})
    print(f"  gate: pass={g.get('pass')}  why: {g.get('why')}")
    print(f"  ppl brain={g.get('ppl_ratio')} (ratio), win_rate={g.get('win_rate')}, "
          f"hit_rate={g.get('hit_rate')} vs control {g.get('control_hit_rate')}")
    for r in rep.get("quiz", [])[:14]:
        print(f"    target='{r['target'][:22]:<22}' trained_nll={r['trained_nll']:>7} "
              f"control_nll={r['control_nll']:>7} win={r['win']} "
              f"topk={r['topk_hit']}/{r['control_topk_hit']}")

    print("\n--- MERGE DECISION ---")
    print("  merged into registry:", rep.get("merged"))
    slug = rep.get("slug", "")
    if rep.get("merged"):
        print("  registry:", json.dumps(lb.registry().get(slug, {}), indent=2)[:600])

    # demo: free generation + the multiple-choice knowledge exam
    if rep.get("merged"):
        slug = rep.get("slug", "")
        print("\n--- free generation from the dedicated brain (tiny model, "
              "topic vocabulary but rough syntax) ---")
        for q in DEMO_QUESTIONS:
            print(f"\n  Q: {q}")
            print("  A:", lb.answer(slug, q, max_new_tokens=30)[:240])

        print("\n--- multiple-choice knowledge exam (NLL ranking; lower = "
              "more expected) ---")
        import os
        import numpy as np
        from qai.tokenizers import WordTokenizer
        from learnbrain import (_untrained_control, fetch_internet,
                                extract_sentences, SENT_MIN, SENT_MAX)
        tok = WordTokenizer.load(os.path.join(
            lb.registry()[slug]["dir"], "tokenizer.json"))
        control = _untrained_control(dict(d_model=128, n_layers=2,
                                          epochs=2), tok)
        # reconstruct the same seed-42 split to label each exam fact as
        # train-side (fair to ask) or held-out (would be zero-shot luck)
        f = fetch_internet(URLS)
        sents, _ = extract_sentences(f["sources"])
        rng = np.random.RandomState(42)
        order = rng.permutation(len(sents))
        n_hold = max(12, int(len(sents) * 0.2))
        held = set(order[:n_hold].tolist())
        mcq_log = []
        for q, opts, fact_word in MCQ_EXAMS:
            side = "HELD-OUT (unfair)"
            for i, s in enumerate(sents):
                if fact_word in s.lower():
                    side = "train-side (learned)" if i not in held else \
                        "HELD-OUT (unfair)"
                    break
            r = lb.answer_multiple_choice(slug, q, opts,
                                          control_model=control)
            r["fact_side"] = side
            print(f"\n  Q: {q} ...   [{side}]")
            for row in r.get("ranked", []):
                print(f"    {row['option']:<20} brain {row['nll']:>7}  "
                      f"control {row.get('control_nll', '-'):>7}  "
                      f"delta {row.get('delta', '-')}")
            for x in r.get("excluded_oov", []):
                print(f"    [excluded OOV] {x['option']}")
            print("    -> brain picks:", r.get("best"))
            mcq_log.append(r)
        rep["mcq_exam"] = mcq_log

    out = {k: v for k, v in rep.items()
           if k not in ("_model", "_control", "quiz", "attempts")}
    with open("/home/z/my-project/aegis/artifacts/learnbrain_experiment.json", "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print("\nsaved: aegis/artifacts/learnbrain_experiment.json")
    print(f"total wall time: {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
