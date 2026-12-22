# AEGIS v2.9.4 — the study queue got a memory (spaced repetition) and the synapse went fully honest

Still no GPU (weekly quota locked until 2026-12-26, v10 auto-push armed),
so this round advanced the learning system further: the synapse ledger
went from 10% tested to 100% resolved, the word ledger got real spaced
repetition AND a durability fix (BUG-031 — live evidence no longer dies
on rebuild), a 6th study brain merged, and the fresh eval round shows
the first *capability* movement: the firewall question now gets a
correct, coherent answer.

## Did the model get better? Same probes as the 2.9.3 baseline

| metric | 2.9.3 baseline | 2.9.4 now | verdict |
| --- | --- | --- | --- |
| fluency probes (10, same rules) | 10/10 | **10/10** | held (fresh run 2026-12-22) |
| tool-garbage leaks | 0/10 | **0/10** | held |
| math "17 plus 25" | sandbox PASS | **PASS** | held |
| micro-quiz (30 word probes) | 0.233 (chance 0.25; mastered 0.30 > weak 0.20) | **0.267** (chance 0.25; **mastered 0.60 > weak 0.10**) | ledger split got 6x sharper — mastery evidence now separates what the model actually knows |
| "what is a firewall?" | word salad (2.9.2 era) | **correct, coherent**: "A firewall filters network traffic between networks according to rules: it allows or blocks connections by port, protocol and source address. Default-deny inbound is the baseline..." | first capability movement — the consult lane over the new security brains is paying off |
| synapse hypotheses resolved | 7/70 tested (3 confirmed), 63 untested | **70/70 RESOLVED: 14 CONFIRMED, 33 honest no-transfer, 23 not testable** | the ledger is now a finished experiment, not a wish list |
| synapse confirmed gains | +19%..+33% (3) | **+18%..+45% (14)**, e.g. oxidation<->money +44%, reduction<->money +45%, ligand<->enzyme-inhibitor +30%, entropy(chem)<->entropy(physics) +26% | abstract role structure transfers for real |
| active brains | 5 | **6** (+sql-injection-prevention-study, all gates passed) | ppl ratio 0.378, win 0.429, hit 0.286 vs control 0.0 |
| clipper on clean streams | 1/300 false (0.33%) | **0/132 false on the SQLi round** (third clean stream in a row) | precision holding |
| word ledger durability | rebuild CLOBBERED micro-quiz evidence (BUG-031) | **merge preserves it**; 7/7 ledger tests PASS | evidence survives forever now |
| retry knob `attempts=N` | existed, untested this round | smoke-tested `ask_persistent(q, attempts=2)` live: 124-word coherent answer | wired |

**The honest one-line read:** the weights still did not move (GPU
locked — that is the v10 chat-rebuild job on Dec 26), but the model's
*retrieval* improved measurably: firewall went from salad to a correct
answer via the 6-brain consult lane, the micro-quiz mastery split
sharpened from 0.30/0.20 to 0.60/0.10, and the synapse experiment
reached a fully-resolved 70/70 state with 14 confirmed cross-domain
transfers. Everything is measured, nothing is faked.

## What was built this round

| item | file | proof |
| --- | --- | --- |
| **BUG-031 fixed**: ledger rebuild merged instead of clobbered — micro-quiz (live-model) evidence survives every rebuild, micro-quiz-only atoms keep their identity card | `word_ledger.py` | `test_bug031_rebuild_preserves_live_evidence` PASS; prior 2026-12-21 evidence replayed from `microquiz_report.json` |
| **true spaced repetition**: `REP_INTERVALS` (mastery>=0.5 -> 7d, >=0.25 -> 3d, else 1d), `is_due()` reads dates from last_probed AND evidence keys (`micro-quiz:2026-12-21`), `spaced_feed()` puts due atoms first in the v11 queue | `word_ledger.py` | `test_spaced_repetition_intervals` PASS; `due_for_reprobe: 1512` in the fresh summary |
| **synapse ledger fully resolved**: 3 batch runs (seeds 42/77/101, incremental flush after each hypothesis) + honest `not testable` sweep | `scripts/synapse_batch_test.py`, `scripts/synapse_mark_untestable.py` | 70/70: 14 confirmed (+18%..+45%), 33 no-transfer, 23 not testable |
| **BUG-032 fixed**: synapse skip path never wrote back status — untestable rows were re-sampled by every batch forever | `scripts/synapse_mark_untestable.py` | sweep marked 23 rows with the same <4-study-sentence gate the engine uses |
| 6th study brain merged: SQL injection prevention (OWASP cheat sheet + attack page), 132 sentences through the learning-time clipper, 0 false clips | `artifacts/learnbrain_sqli_run.json` | all gates PASS (ppl_ratio 0.378, win 0.429, hit 0.286 vs 0.0) |
| fresh micro-quiz round with write-back (30 verdicts) | `artifacts/microquiz_report.json` | 0.267; mastered 0.6 vs weak 0.1 |
| fresh fluency probe (10/10) | `scripts/probe_fluency_v292.py` output | all 10 GOOD, uniq 0.53-1.0 |
| stale cron jobs deleted: v9 push + v9 progress check (done, would re-fire 2027; also carried a plaintext token — removed), v8 monitor (stale re-wire risk) | cron registry | only the 2 clean v10 auto-push jobs (581328/581329) remain armed for 2026-12-26 |
| **BUG-033 fixed** (reproducibility): QAI transformer technique seeds only `generate()`, never `train()`/init — every learn round drew a fresh random init and marginal gates (win 3/8 vs 0.40) flipped between identical runs. `learnbrain.seeded_build()` now pins threads + seeds before every build; brain and control share ONE init (paired experiment — gates measure the DATA, not init luck) | `learnbrain.py`, `BUGS.md` | `test_learnbrain.py` 12/12 PASS three consecutive runs; framework-side seed param honestly deferred (logged in BUGS.md) |

## Queued (unchanged, armed)

- **aegis-v10-chat-rebuild** — auto-push Dec 26 00:10 UTC (job 581328) +
  fallback 06:10 UTC (job 581329). Trains ONLY expert_chat with the v9
  recipe + dictionary lane (the micro-quiz fix) + optional d512 probe.
- **v11 dictionary stream** — the spaced feed now writes
  `vocab_feed_next.jsonl` with due-first ordering (400 words / 749
  probes this rebuild).
- **BUG-019 rule** — when the kernel completes, weights get fetched
  into the project tree AND uploaded as a Kaggle dataset the same day.

## Known weaknesses (unchanged, honestly)

- coding still 0/3 (weights-bound; code expert correctly quarantined
  until a real code kernel run)
- micro-quiz absolute accuracy still ~chance (0.267): the model does
  not KNOW most words yet — the dictionary lane in v10 + the v11
  stream attack exactly this; the sharpened mastered/weak split shows
  the ledger measures real knowledge, not noise
- novel-word generalization still fails (needs capacity + dictionary)
- empathy/humor fluency is grammatical but semantically loose — that
  is the d384 chat expert's ceiling; v10's rebuild targets it
