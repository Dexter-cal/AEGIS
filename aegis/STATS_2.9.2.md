# AEGIS v2.9.2 — the recovery + wiring round

What happened between 2.9.1 and now: two Kaggle v10 kernels COMPLETED
(aegis-v10-round-2 and round-3, 2026-12-20 morning), the GPU weekly quota
hit its 30h cap, and the local brain gained its first-ever gate-passing
tool-use expert. Local eval: `artifacts/fluency_probe_20261220_v292.json`,
`artifacts/coding_novel_eval_2_9_2.json`.

## v10 round-3 gate ledger (Kaggle, "no mercy")

| model | params | held-out ppl | gates | verdict |
| --- | --- | --- | --- | --- |
| expert_code **d=512** | 41.98M | 5.54 | ppl PASS, coherence PASS, **code_gate 0.13 < 0.4 FAIL** | quarantined (correct) |
| expert_plan | 23.2M | 3.75 | ppl PASS, **gsm8k -1.0 FAIL** | quarantined (correct) |
| **expert_tool-use** | 23.2M | 6.01 | ppl PASS, coherence PASS | **ACCEPTED — first tool-use expert ever** |
| expert_it-security | 23.2M | 1.14 | ppl PASS, heuristic coherence PASSED, generation was salad | accepted by the kernel — OVERRIDDEN locally after BUG-029 review |

In-kernel `clip_events` 274–340 per expert: the learning-time contradiction
clipper ran inside every pretrain loop.

## What was built this round

| item | file | proof |
| --- | --- | --- |
| v10 tool-use bridge (kernel-exact BPE protocol, SYSTEM/USER template) | `v10_bridge.py` | `WINNER: v10_tool-use` on SYSTEM-wrapped tool queries; best-of-3 sampling with `draft_score` |
| tool-use-first policy in the MoE | `moe.py` | router tool-use >= 0.30 -> gated v10 draft wins; verifier fallback preserved |
| BUG-028 fixed: in-kernel audit IndexError (645M+ tokens shipped unaudited since v8) | `train_v10_kernel.py`, `train_v10_chat_kernel.py` | audits now report real stats; `test_bug028_audit.py` ALL PASS |
| BUG-029 fixed: coherence heuristic passed semantic garbage | both kernels | semantic_overlap + role_leak signals; round-3 it-security salad now FAILS its own probe; `test_bug029_coherence.py` ALL PASS |
| degenerate-residue guard | `moe.py` | echo-strip junk ('=" hello answer -') no longer ships as an answer |
| chat-rebuild kernel prepared | `train_v10_chat_kernel.py` | v9 chat recipe (chat-first), mounts round-3 packs, dictionary lane for the micro-quiz, d512 capacity probe, BUG-028/029 fixes baked in |

## Did the model get better? The honest ledger

**Same 10 fluency probes, same rules (local, post-fixes):**

| metric | 2.9.0 baseline | 2.9.2 now |
| --- | --- | --- |
| structurally fluent turns | 10/10 (v9 weights) -> fell to 8/10 after the weight loss | **10/10** (residue guard; v3.1-era weights + fixes) |
| tool-garbage leaks | 0/10 | **0/10** |
| math "17 plus 25" | sandbox PASS | **sandbox PASS** ("17 + 25 = 42, computed in my sandbox — verified") |
| identity | correct | **correct** (30 words, unique_ratio 0.97) |
| tech grounding ("what is a firewall?") | correct, sourced | **correct, sourced, 124 words** |
| tool-use lane | v3 2.8M-param word expert, schema-leak prone | **v10 23.2M-param BPE expert wired, gated, first-ever gate-passer** (semantics still weak — weights, next kernel) |
| coding (3 invented specs, sandbox) | 0/3 | **0/3 unchanged** (v10 code expert correctly quarantined, code_gate 0.13) |
| micro-quiz | 0.208 (< chance) | **0.25 (= chance, still FAIL)**; direction right: mastered 0.333 > weak 0.214 — ledger IS predictive, weights await the dictionary lane |
| contradiction clipper (flip-lie protocol) | clipped | **clipped (1/1)**; free-form paraphrase lies still slip through = the known recall gap |
| word ledger | 1,526 atoms | 1,523 atoms + 765 weak atoms queued (`vocab_feed_next.jsonl`) for the v11 dictionary stream |

**The honest one-line read:** the wiring round recovered the fluency
baseline (10/10) and shipped the first real tool-use expert + two gate
fixes that make every FUTURE round stricter; the semantic holes (chat
weights, coding, word-knowledge) are exactly the holes the queued
chat-rebuild kernel + v11 dictionary stream are built to close.

## What is queued (armed, waiting on Kaggle GPU quota)

- **aegis-v10-chat-rebuild** — script ready (`train_v10_chat_kernel.py`),
  mounts round-3 packs (105.7M dialogue-first chat tokens), rebuilds ONLY
  expert_chat with the proven v9 recipe + dictionary lane (micro-quiz fix)
  + optional d512 capacity probe. Auto-push cron armed for the quota reset
  (2026-12-26 00:10 UTC, job 581328 + fallback 581329).
- **BUG-019 rule honored**: when the kernel completes, weights get fetched
  into the project tree AND uploaded as a Kaggle dataset the same day.
