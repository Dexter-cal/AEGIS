# AEGIS v2.9.3 — the law wired live (learning-time contradiction round)

No GPU this round (weekly quota locked until 2026-12-26), so every hour
went into the LEARNING SYSTEM around the weights: Henry's contradiction
law made actually real in the live local pipeline, honest synapse
hypothesis testing, three live study rounds (1 quarantined, 2 merged),
and a fresh eval round proving no regression anywhere.

## Did the model get better? Same probes as the 2.9.2 baseline

| metric | 2.9.2 baseline | 2.9.3 now | verdict |
| --- | --- | --- | --- |
| fluency probes (10, same rules) | 10/10 | **10/10** | unchanged, no regression (`artifacts/` fresh run 2026-12-21) |
| tool-garbage leaks | 0/10 | **0/10** | unchanged |
| math "17 plus 25" | sandbox PASS | **PASS** | unchanged |
| coding (3 invented specs, sandbox) | 0/3 | **0/3** | unchanged — weights-bound; code expert stays correctly quarantined |
| novel-word probes (wugkit/blorptication) | fail | **fail** | unchanged — needs capacity + dictionary lane |
| micro-quiz (30 word probes) | 0.25 (= chance) | **0.233** (n=30) | unchanged within noise; mastered 0.30 > weak 0.20 — ledger still predictive; fix is the chat-rebuild dictionary lane |
| planted-lie clip recall | 4/12 clipped + 2 unverified | **8/12 clipped, 0 unverified** | recall doubled, noise gone; of the 4 kept, >=2 are CORRECT keeps (double negation / broken grammar produce no false claim) -> true-reversal recall ~8/10 |
| clean-stream false clips | 0/300 (axis-only era) | **1/300 (0.33%)** | near-zero precision HELD while recall doubled |
| learning-time clip live in pipeline? | **NO** — BUG-030 dead code path | **YES** — 3 live study rounds through the clipper | the law actually runs now |
| cross-brain corroboration | metric stuck at 0.0, no refs | mechanism live (strict 6-gram + NEW stance tier); own-study internal consistency now real: **0.79 / 0.50** on the two new brains; cross still honest 0.0 | armed, not faked |
| synapse hypotheses | 70 untested, 2 tested | **8 tested this round: 3 CONFIRMED (+26%, +19%, +33%), 4 honest no-transfer** | first positively-tested transfers |
| active brains | 3 | **5** (+2 merged, +1 quarantined today) | 2 of them carry study corpora |

**The honest one-line read:** the WEIGHTS did not move (no GPU — and the
weights-bound holes: coding 0/3, micro-quiz at chance, novel words are
exactly what the queued chat-rebuild kernel attacks). What got strictly
better is the learning system the weights grow through: the
contradiction law went from "ran once in a self-test" to "runs on every
learning round with ~80% true-lie recall and 0.33% false-clip rate",
the corroboration metric became real instead of pinned at zero, and the
synapse engine produced its first CONFIRMED cross-domain transfers.
Two new brains merged into the registry today; one failed its hit gate
and was quarantined — no mercy either way.

## What was built this round

| item | file | proof |
| --- | --- | --- |
| v3.1 clip recall patch: local per-dimension stance scan (negation-aware, hedge-abstaining, multi-dimension markers, phrase markers like "must not") | `contradictions_v3.py` | planted 4/12 -> 8/12; `test_contradictions_v3.py` 4/4 PASS |
| false-positive kills: synonym inflation removed from the subject gate, containment guard, assert-verb rule, marker-stem-excluded overlap, surgical sub-sentence clipping | `contradictions_v3.py` | real-stream clips 56 -> 1 (0.33%) |
| **BUG-030 fixed**: `learnbrain.py` clip stage referenced `report` before it existed — the learning-time clipper NEVER ran in the live pipeline (every learn() crashed at stage 3.5) | `learnbrain.py`, `BUGS.md` | clip evidence now survives into the final report; 3 live runs prove it (`learnbrain_tls*_run.json`) |
| cross-brain corroboration v3.1: per-brain own-study / main-corpus / cross-brain strict (6-gram) / cross-brain STANCE tier (same subject + same polarity stance in another brain's independently-studied corpus), reported separately, never merged | `contradictions_v3.py` | own-study 0.79 and 0.50 on the new brains; cross honestly 0.0 (the two TLS brains read different documents) |
| synapse hypothesis batch tester (recovers missing `domains` field, honest statuses written back) | `scripts/synapse_batch_test.py` | `synapse_test_batch.json`; 3 CONFIRMED / 4 no-transfer |
| live study rounds: transport-layer protection (OWASP TLS+MFA), TLS deployment practice (Apache+Let's Encrypt), HTTPS server config (nginx+MDN) | `artifacts/learnbrain_tls*_run.json` | round 1 quarantined (hit 0.071), rounds 2-3 merged (0.214 hit each, ppl ratios 0.30 / 0.24); clipper saw 241+151+136 sentences, 0 false clips |
| stale cron job deleted (superseded v10 push retry, 204 failed runs) | cron registry | auto-push pair 581328 + 581329 still armed for the Dec 26 quota reset |

## Queued (unchanged, armed)

- **aegis-v10-chat-rebuild** — script ready (`train_v10_chat_kernel.py`),
  mounts round-3 packs (105.7M dialogue-first chat tokens), rebuilds ONLY
  expert_chat with the v9 recipe + dictionary lane (the micro-quiz fix) +
  optional d512 capacity probe. Cron auto-push armed: Dec 26 00:10 UTC
  (job 581328) + fallback 06:10 UTC (job 581329). Push was attempted
  early today — rejected by the quota gate, as expected.
- **v11 dictionary stream** — 765 weak atoms queued in
  `vocab_feed_next.jsonl` for the next dictionary-heavy kernel.
- **BUG-019 rule** — when the kernel completes, weights get fetched into
  the project tree AND uploaded as a Kaggle dataset the same day.
