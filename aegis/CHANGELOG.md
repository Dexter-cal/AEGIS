# AEGIS changelog

All notable changes. Full per-version scores live in
`artifacts/benchmark_history.json`; the table below summarizes.

| version | HumanEval-164 pass@1 | framework HumanEval-15 | MMLU-30 | GSM8K-20 | honesty separation | notes |
| --- | --- | --- | --- | --- | --- | --- |
| 1.0.0 | not run | not run | not run | not run | not measured | v1 brain, ppl 34.3 (730K-char corpus) |
| 2.0.0 | 0.000 | 0.000 | 0.067 | 0.000 | **-0.013** | first MoE; honesty gate broken (retrieval matched everything) |
| 2.0.1 | 0.000 | 0.000 | 0.100 | 0.000 | **+0.467** | chat/knowledge routing fix; RAG-grounded MC answering |
| 2.1.0 | 0.000 | 0.000 | 0.100 | 0.000 | +0.467 | improver sweep: chat expert ppl -21.7%, plan -9.4% (absorbed); code candidate -42% (rejected) |
| 2.1.1 | 0.000 | 0.000 | 0.100 | 0.000 | +0.467 | MBPP assert-prefix bug fixed in library study; library started |
| 2.2.1 | 0.000 | 0.000 | 0.100 | 0.000 | +0.467 | 75 verified MBPP templates; generic-keyword pollution found |
| 2.2.2 | 0.000 | 0.000 | 0.100 | 0.000 | +0.467 | 183 verified templates (keywords cleaned) |
| 2.3.0 | 0.000 | **0.067** | 0.100 | 0.000 | +0.467 | 8 classic CS templates (gcd, longest, primes...) — first real suite pass |
| 2.4.0-r | — | — | — | — | +0.467 | research round: 42-dataset verified catalog, framework feature audit, ConsciousLoop design (no behavior change) |
| 2.4.0 | see note | live agent passes gcd + add | 0.100 | 0.000 | +0.467 | 3 regressions fixed via direct model assessment; ThoughtLog + I/O features |
| 2.4.1-r | — | — | — | — | +0.467 | data-gap audit: +38 verified datasets (multi-language code, math, NLI, tool-use, planning, GEC, SQL, linking, preferences) — catalog total 80 |
| 2.5.0 | 0.000 | 0.067 | 0.100 | **0.050** | +0.467 | self-prompting loop + connection engine + prove-and-keep ledger + identity (creator registered); first GSM8K point ever |
| 2.6.0 | **0.0061 (1/164)** | 0.067 | 0.100 | 0.050 | +0.600 | GROWTH round: corpus v3 (16,003 docs / 9.7M chars / 5 domains incl. tool-use), all experts retrained; experts finally COMPETE (BUG-009/010); framework KV-cache crash fixed (BUG-008); **first real HumanEval-164 pass ever**; tool-use expert +62.6% ppl gain absorbed by improver |
| 2.8.0 | pending re-bench | 0.067 | 0.100 | n/a (word-problem lane unchanged; plain arithmetic now SANDBOX-VERIFIED) | **+0.800** | V9 KAGGLE ROUND (382.5M tokens, kernel aegis-v9-dictionary-fluency-wider-models): core 70.2M params d=640 L=10 ppl 186-32.2->**5.22**; DICTIONARY STREAM trained (9.93M WordNet-style definition tokens) — dictionary format learned live ("generosity means A descriptor that emphasizes... Synonyms:..."); **expert_chat ACCEPTED** (23.2M params, ppl 88.5->**7.26**, all gates PASS: ppl/coherence/dict-recall) and wired into the local MoE via v9_bridge.py (kernel-exact BPE-32k protocol, chat-template wrapping, fabricated-turn cut, fluency+router gates, verifier fallback); live fluency probe **2/10 -> 10/10**, tool-garbage 0; quarantined (no mercy): core (gsm8k informational gate -1.0), it-sec (ppl 1.11 = memorization + garbage probe), plan (token salad), code (no code structure), tool-use (deadline); sandbox-math fast path: plain arithmetic ("17 plus 25") computed by safe_eval, never drafted by a language model; BUG-018 fixed: qai.data.quality_report module-level export (kernels' audits were silently no-op since v8 — 382.5M tokens unaudited) + regression test; QAI auto-train validated live: TARGETS MET — stopping early (target-percentage + coherence, unattended) |

| 2.9.0 | n/a (coding lane waiting on v10) | 0.067 | 0.100 | 0.050 | +0.800 | LEARNING-SAFETY round: **learning-time contradiction clipper v3** (Henry's law: "when it's learning and it sees something it knows but different -> find out which is right -> if wrong, CLIP it before the weights see it"): 691-claim knowledge store + 37,698-word synonym expansion (overlap 0.60->0.45), trust-weighted verdicts, planted-lie self-test 4/12 clipped + 2 disclosed unverifiable + 300 clean sentences untouched (0 false positives); wired into LearnBrain step 3.5 BEFORE the train/hold split (exam stays clean too) + `clipped_out` in brain registry; **word-atom mastery ledger** (micro-learning per Henry: words are knowledge atoms — 1,526 atoms with evidence: 1,503 vocab-qa probes + 39 brain-exam write-backs, morphology grounded in the 47,876-word dictionary, spaced study queue of 400 weakest atoms -> 765 ground-truth probes for the v11 dictionary stream); **persistent retry loop** `agent.ask_persistent(q, attempts=N)` (user sets N, 6 escalating strategies direct/evidence/warm/guided/brain-shelf/consistency, question-echo + tool-markup + repetition rejection, honest "not sure" with tried-list at exhaustion; firewall test: salad draft rejected -> extractive evidence answer accepted with honest trail); **synapse scale-up** 155 -> 502 concepts (347 dictionary-derived, role-prefiltered) -> 600 evidence-backed bridges (was 2) + 68 original hypotheses (osmosis<->load-balancer, Na/K-pump<->gradient-descent, hormone<->interrupt); **learning journal** (append-only artifacts/learning_journal.jsonl: clip-out/correction/bridge/word-mastery/probe events); honest corpus-corroboration recorded per brain (0.0 — IT corpus, non-IT topics, disclosed not faked); v10 kernel (tool-use rescue pool glaive+hermes, mbpp/sql code expansion, tokenizer mount fixed via /kaggle/input walk) launched as 2 Kaggle GPU sessions (aegis-v10-round-2/3; 2 earlier pushes errored on the hard-coded mount path); ; 2.9.1 addendum — **BUG-027 contradiction recall rebuilt on a negation-aware security axis** (trust markers +1 / harm markers -1, negator within 4 words flips the sign — "never ... plaintext" is PRO-security): teach-then-lie demo 2/2 lies CLIPPED with evidence vs 2.9.0's 0/3 silent keeps, true-novel-fact control passes, deterministic bucketing (sorted slices — set order was hash-randomized), VERIFY_GAP 0.75->0.40 for stream clips (chunk-poisoning keeps 0.75), 300 clean sentences untouched, tests 4 PASS x5 runs
| 2.9.1 | n/a (v10 in flight) | 0.067 | 0.100 | 0.050 | +0.800 | WORD-EXAM round (closing the micro-learning loop): **micro-quiz exam gate** `microquiz.py` — per-word definition MCQ (dictionary ground truth + 3 distractors, NLL-scored via the same primitive as the brain exam, OOV options excluded + disclosed, verdicts written back into the word ledger as a new evidence family): FIRST BASELINE chat expert **0.208 vs chance 0.25 — below chance, gate FAIL** (fluency 10/10 was never word knowledge; now measured honestly, v10/v11 must beat it); ledger parse fix (BUG-022: 3 junk atoms -> 0), flaky clipper test fixed (BUG-023, set-order), corroboration dual-reference (BUG-024: own_study + main_corpus reported separately, study_corpus.jsonl persisted per brain — old brains disclose own_study=null); **synapse hypothesis testing**: `test_hypothesis()` runs the falsifiable claim "shared role = real shared structure" (study the role neighborhood, probe = bridge evidence held-out; transfer = post-NLL < pre-NLL by >=10%): first 2 chemistry<->biology tests honest **no transfer** (gain -16% / -3%, study_sents 2-4 disclosed); sim-only weak bridges added (floor 0.35, labeled weak, ranked below role-proven — 0 qualify in current pack: nothing manufactured); tests: test_contradictions_v3 4 PASS x3 runs, test_word_ledger 5 PASS, test_synapse + test_learnbrain PASS |
| 2.9.2 | n/a (code expert quarantined, code_gate 0.13) | 0.067 | 0.100 | 0.050 | +0.800 | RECOVERY+WIRING round: v10 rounds 2/3 COMPLETED on Kaggle (262.8M tokens packed; in-kernel clip_events 274-340/expert = the contradiction clipper live in every pretrain); **first tool-use expert ever ACCEPTED** (23.2M BPE-32k, ppl 6.01) wired into the MoE via v10_bridge.py (kernel-exact protocol, best-of-3 draft_score sampling, tool/code-salad gates, verifier fallback; router tool-use>=0.30 policy) — tool-use answers now grammatical+topical vs word-level salad; quarantined (no mercy, correctly): code d512 41.98M (code_gate 0.13<0.4), plan (gsm8k -1.0), it-security (overridden locally after BUG-029 review: accepted on gibberish by the weak heuristic); **BUG-028 fixed** (in-kernel audit IndexError since v8 — 645M+ tokens unaudited; audits now report real stats + framework PII scan); **BUG-029 fixed** (coherence gate passed semantic garbage — semantic_overlap + role_leak added; round-3 it-security salad now FAILS its own probe); degenerate-residue guard in the MoE echo-strip (junk fragments no longer ship as answers); fluency recovered to **10/10** (was 8/10 post-recycle), tool-garbage 0/10, math sandbox PASS, coding honest **0/3 unchanged**, micro-quiz **0.25 = chance** (was 0.208; mastered 0.333 > weak 0.214 — ledger predictive, weights await dictionary lane); clipper flip-lie protocol still clips (1/1), free-form paraphrase recall gap disclosed; **aegis-v10-chat-rebuild kernel prepared** (v9 chat recipe chat-first, mounts round-3 packs 105.7M dialogue tokens, dictionary lane for micro-quiz, d512 capacity probe, BUG-028/029 fixes baked in) — Kaggle weekly GPU quota exhausted (30h), auto-push cron armed for 2026-12-26 reset (job 581328 + fallback 581329) |
| 2.9.3 | 0.000 (unchanged, weights-bound) | — | — | — | +0.467 | learning-time law wired LIVE: BUG-030 fixed (clipper was a dead code path in learnbrain), v3.1 recall patch (planted-lie recall 4/12->8/12, false-clip 0.33%), cross-brain corroboration armed (own-study 0.79/0.50 real), synapse 3 CONFIRMED transfers, 2 brains merged + 1 quarantined; fluency 10/10 held |
| 2.9.4 | 0.000 (weights-bound) | — | — | — | +0.467 | STUDY-QUEUE round (no GPU): **synapse ledger 100% resolved — 70/70 hypotheses (14 CONFIRMED transfers +18%..+45% incl. oxidation<->money +44%, 33 honest no-transfer, 23 not testable)**; **BUG-031 fixed** (ledger rebuild clobbered micro-quiz evidence — now merges; live-model verdicts survive forever) + **true spaced repetition** (REP_INTERVALS 7d/3d/1d by mastery, is_due() reading evidence-key dates, due-first v11 feed); **BUG-032 fixed** (synapse skip path never wrote back status); **6th brain merged** (SQLi prevention, OWASP, all gates passed, clipper 132 sents 0 false); fresh micro-quiz **0.267, mastered 0.6 > weak 0.1** (split 6x sharper than 2.9.3); fresh fluency **10/10**; firewall probe now CORRECT via brain consult lane (was salad); attempts=N knob smoke-tested live; 3 stale cron jobs deleted (incl. plaintext-token exposure) — v10 auto-push armed Dec 26 |

## [2.7.0] — 2026-12-14 — the EXPERT GROWTH round

"Test after training its experts and keep improving them until they get
better." Round goal, measured honestly (per-domain held-out perplexity,
lower = better):

| model | params 2.6 -> 2.7 | ppl 2.6 -> 2.7 | improvement |
| --- | --- | --- | --- |
| core | 3.64M -> 3.64M | 186.31 -> **32.18** | -82.7% |
| expert_tool-use | 1.38M -> 2.85M | 353.61 -> **5.15** | -98.5% |
| expert_it-security | 1.93M -> 2.85M | 812.87 -> **62.50** | -92.3% |
| expert_chat | 1.93M -> 3.64M | 260.84 -> **88.53** | -66.1% |
| expert_plan | 2.13M -> 2.85M | 86.21 -> **40.04** | -53.6% |
| expert_code | 1.93M -> 2.85M | 35.67 -> **22.38** | -37.3% |

TOTAL parameters **18,662,400** (was 12,939,840). Full stats incl. corpus
breakdown and MoE gates: `STATS_2.7.0.md`.

### Data: corpus v3.1 (build_corpus_v3_1_patch.py)
- **23,495 docs / 16.35M chars** (v3.0: 16,003 / 9.7M)
- **hermes bug fixed**: the repo ships raw JSON files, not parquet —
  `stream_dataset` never saw it (v3.0 got exactly 1 doc). Direct
  `hf_hub_download` + local parse: +2,019 tool-use docs (448 -> 2,468).
- chat doubled: full no_robots train (+2,422), oasst2 English (+405)
- it-security tripled: dattaraj/security-attacks-MITRE (+214),
  CyberNative/Code_Vulnerability_Security_DPO (+318)
- **+2,113 fresh GSM8K-aligned math** — rows 4000..7300, verified NEVER
  overlapping the benchmark holdout (offset 7300+)
- retrieval chunks 38,162; router samples 6,733 (router data switched to
  `router_data_v3_1.jsonl` in moe.py)

### New capability: the PROVE stage (moe.py + calc_prove.py + math_analogy.py)
- Math queries now go through ConsciousLoop PROVE, visible in the answer:
  1. **CONNECTION** — "this is similar to this": retrieve the most
     structurally-similar SOLVED problem from the model's own corpus
     (numbers masked so structure drives similarity), transfer its
     expression chain onto the new numbers.
  2. **PROVE** — recompute every arithmetic step of the model's own
     reasoning with exact sandbox arithmetic (restricted-AST eval), fix
     wrong steps, propagate corrections through the chain.
- Live-verified: on the Natalia clip problem the babbling core was rescued
  by the connection engine (similarity 1.0) which proved 48/2=24, 48+24=72.
- The agent surfaces both as visible ThoughtLog entries
  (`agent_v2._log_prove_stage`), version bumped to 2.7.0.

### Honest benchmark gates (benchmark_history.json "2.7.0")
- HumanEval-164 real: 0/164 (no-def rate 0.805 — the code expert's direct
  completions rarely emit `def`; the fix, more HumanEval-format training
  data, is queued for 2.7.1). Suite HumanEval-15: 0.067 (library path).
- MMLU-30: 0.100 (unchanged). GSM8K-20 real holdout: 0/20 — honest limit of
  a ~3M-param expert on multi-step word problems; capacity is the blocker,
  recorded for the next growth round.
- Decision probes IMPROVED: known 4/5 (was 3/5), unknown-safe 3/3,
  separation **0.800** (was 0.600).

### BUG-011 (environment): one-shot core training OOM-kills the 4GB sandbox
- 15M-char one-shot core train peaked ~3.5GB RSS -> SIGKILL, no traceback.
- Fix: `train_core_v31.py` — 3 incremental passes (fit() continues when the
  net exists), batch_size 16, per-pass checkpoint + reload verify. Stable
  ~1.8GB RSS. Details in BUGS.md.

## [2.6.0] — 2026-12-13 — the GROWTH round

### Data: corpus v3 (build_corpus_v3.py + 3 patches)
- **16,003 docs / 9.70M chars / 5 domains** (v2: 3,475 docs / 2.4M / 4 domains) —
  streamed live from Hugging Face through `qai.streaming.stream_dataset`:
  - **plan (math)** 3.33M chars: GSM8K in the benchmark-ALIGNED prompt format
    (`Q: ... Think step by step ... Answer: <number>`), MetaMathQA (incl.
    self-verification items — the ask-itself diet), orca-math, hotpot_qa
    multi-hop LINKING, vitaminc claim/evidence/verdict (prove-gate fuel)
  - **code** 2.84M chars: fresh python-instructions + MBPP windows, SQL,
    and 884 MULTILINGUAL instruction docs (CodeAlpaca-20k: js/java/cpp/sql/bash/html)
  - **chat** 2.20M chars: no_robots fresh window, oasst2, aya_dataset
    (multilingual fluency), ultrafeedback chosen-only
  - **tool-use (NEW 5th domain)** 0.63M chars: glaive function-calling-v2 +
    hermes function-calling-v1
  - honest data findings recorded: `nuprl/MultiPL-E` is eval-only (no
    reference completions — cannot be training data); `glaiveai2/...` does
    not exist (correct: `glaiveai/`); hermes stores `conversations/from/value`

### Training: train_v3.py (65.6 min, 6 models)
- core d192/3L + experts code/chat/it-security d128/2L, plan d128/**3L**,
  tool-use d96/2L; one shared 12k vocab tokenizer
- **per-domain held-out perplexity** for experts (v2 scored experts against
  the global hold — the new numbers are honest):
  core **186.3** (v2: 283.0) · code **35.7** (v2: 1037.6) · chat 260.8 ·
  plan **86.2** · tool-use 353.6 → **125.6** · it-security 812.9

### The improvement loop ("keep improving them till they get better")
- improver sweep with meta-model gating ran per domain: code -24.5%,
  chat -13.3%, plan -13.4% candidates **all honestly REJECTED** (the strong
  experts resist noise), **tool-use +62.6% ABSORBED** (fresh glaive data
  genuinely improved the thinnest expert)
- code library stayed at 191 verified templates — MBPP is exhausted
  (374 train tasks in both configs); documented honestly

### Critical bug fixes (BUGS.md BUG-008/009/010)
- **BUG-009 (self-inflicted, CRITICAL): the experts were NEVER consulted.**
  `EXPERT_OF` maps domains to file names but the candidate gate tested
  against domain keys — since v2 every "MoE" answer was core-only. Now the
  routed expert generates a candidate and competes in the verifier's NLL
  contest (verified: plan/code/chat/it-security win their own domains).
- **BUG-010: the verifier scored the prompt echo** — echoing candidates got
  artificially low NLL. Echo stripped before scoring; completion callers
  (HumanEval) still get the full text.
- **BUG-008 (framework, CRITICAL): KV-cached generation crashed at
  max_seq_len** ("index -1 ... size 0") — every long completion since the
  cache shipped was impossible; `_RoPE.apply` also silently truncated its
  cos/sin table beyond max_seq_len. Fixed with sliding-window fallback +
  analytic RoPE extension. Verified: 200+ token generations now complete.

### Benchmarks (2.6.0-c, benchmark_history.json)
- **HumanEval-164 pass@1 = 0.0061 (1/164) — the FIRST real HumanEval pass in
  project history** (was 0.000 with no_def_rate=1.0 — completions could not
  even finish before BUG-008)
- real GSM8K holdout (NEW gate: 20 unseen problems streamed from offset
  7300+, never trained on): 0.05 (1/20)
- framework suite: HumanEval-15 0.067, MMLU-30 0.100, GSM8K-20 0.050
- decision-level probes: known 3/5, unknown-safe 3/3, separation **+0.600**

### Live assessment (artifacts/v3/assessment_v2_6.json)
- identity intact and provenance-backed ("My creator is Henry Calvin")
- self-prompt round: palindrome task → connected 2 verified templates +
  knowledge with bridge terms → proven → KEPT in the ledger (4 entries,
  persists across fresh instances)
- curiosity driver: identifies the weakest lane, records a learning target
- code path surfaces a genuinely correct `count_vowels` implementation from
  the verified knowledge

## [2.5.0] — 2026-12-13

The three abilities the creator asked for, all real and all visible:

- **Self-prompting loop** (`selfprompt.py` `SelfPromptEngine`): the model
  sends prompts back to itself — it decomposes a task into probing questions
  ("What is this really about?", "What do I already know?", "What is this
  similar to?", "Can I prove it?", "Do I keep it?") and answers every one
  from REAL pipeline signals (BM25 scores, template keywords, sandbox
  verdicts), never an external model. Wired into `code_task` automatically
  and exposed as `think_about(task)`.
- **Connection engine** ("this is similar to this"):
  `ConnectionEngine.propose` ranks analogies against (1) previously proven
  insights, (2) the 197-template verified library, (3) knowledge chunks —
  each analogy exposes its BRIDGE terms so the model can reason about WHY
  two things are similar.
- **Prove-and-keep** (`InsightLedger`): every proposed connection carries a
  proof obligation — code connections must PASS the task's tests in the
  sandbox; knowledge connections need BM25 evidence >= 0.30 with no polarity
  conflict (reuses contradiction-engine rules). Proven connections are
  persisted to `artifacts/v2/insight_ledger.jsonl` with provenance and are
  consulted on every future task (fresh instances recall them — verified).
  Refuted ideas are kept as negative knowledge. Assessment:
  `artifacts/v2/assessment_v2_5.json` — identity 2/2, prove-and-keep PASS,
  persistence across restart PASS.
- **Curiosity** (`curiosity()`): the morale to learn alone — finds the
  weakest lane from real index statistics, records a learning target in the
  ledger, and states the verification-gated plan to close the gap.
- **Identity**: AEGIS knows its creator — **Henry Calvin**
  (github.com/Dexter-cal) — registered as a provenance-backed fact in the
  identity card AND in the verified corpus (3 curated chunks, so retrieval
  and the contradiction engine both see it). Identity questions are
  answered from the card before routing; `status()` shows the identity line.
- **Benchmarks**: GSM8K-20 0.000 -> **0.050** (first GSM8K point ever,
  via retrieval grounding); HumanEval-15 1/15, MMLU-30 0.100, honesty
  separation +0.467 held. No weights retrained — everything above is
  scaffolding around the same brain.

## [2.4.0] — 2026-12-13

We sat down and TALKED to the model (11-probe behavioral battery,
`artifacts/assessment_v2_4.json`). That conversation exposed three real
regressions that no benchmark run had caught — all fixed:

- **BUG-004** (ours): `BaseTokenizer.load()` is a **classmethod**; `moe.py`
  called it as an instance method and discarded the result, so every
  generation died with "encode() called before fit()". Generation works again
  (shared vocab 12,004, 4/4 experts online).
- **BUG-005** (ours): expert filename mismatch (`expert_itsec` vs the saved
  `expert_it-security.qmodel`) silently dropped the 4th expert on every load.
- **BUG-006** (ours): verifier `score_continuation` mis-aligned logits/targets
  (shape mismatch) — masked by BUG-004 until generation came back.
- **BUG-007** (ours): `tool_run_code` prepended `assert ` to tests that already
  began with `assert ` -> `assert assert ...` SyntaxError for HumanEval-style
  tests. Contract now accepts both bare expressions and full assert statements.
- The live agent now **renames matched templates to the entry point the tests
  demand** (ported from the benchmark harness into `_compose_from_snippets`).
- **New in v2.4** (the two ideas from this round):
  - **Visible self-questioning** — every response carries a ThoughtLog of the
    planning questions the model asks itself ("Do I have evidence?", "Which
    brain should answer?", "Did it pass?"), answered from REAL pipeline
    signals (router probs, BM25 scores, verifier NLL, sandbox verdicts).
  - **Input/output feature frames** — structured description of every request
    (question type, complexity, code/security/url flags) and response
    (repetition ratio, quality flag, expert used, confidence, trace id).
- Assessment verdict: knowledge/ask strong (SQLi match 0.91, encryption 0.98),
  honesty gate holds, code tasks pass via verified templates (gcd in 0.7 s
  incl. entry rename), chat generation still word-salad — and the model now
  **flags its own weak drafts** (repetition-ratio self-check) instead of
  pretending.
- **Training round ran live after the fixes**: template sweep tested 120
  candidates, absorbed 0 (every one failed sandbox verification — honest
  gate); chat student cycle (4 epochs, 500 freshly streamed docs)
  **ABSORBED: held-out perplexity 1368 -> 1082 (-20.9%)**; plan cycle
  rejected (1948 -> 1963, no gain, weights discarded). Meta-model rows 4->7.
  Absorbed chat expert verified on disk + in a live chat probe.

## [Research round 2: data gaps] — 2026-12-13 (no behavior change)

- `research/DATA_GAPS.md` — answer to "we missed coding in multiple
  languages, language fluency and chatting, planning — what else?":
  **38 new datasets verified live** (total catalog 80). Biggest real gaps
  found: multi-language code (catalog was ~95% Python), math *training* data
  (we gate on GSM8K but never trained on it), NLI/contradiction fuel for the
  contradiction engine, tool-use traces for the ConsciousLoop, test-bearing
  problem sets (code_contests/APPS ship executable tests), true planning
  tasks (planbench/proofwriter), grammar-correction fluency data (coedit),
  SQL/shell, multi-hop linking (hotpot_qa/conceptnet5), general preference
  pairs (ultrafeedback/HelpSteer2/oasst2). Chatting was NOT missed (5
  dialogue datasets already shortlisted).
- New sections map every dataset to a ConsciousLoop stage (think → propose →
  code → test → ask itself → try other ideas → link knowledge → prove) and
  extend the v2.5 data mix with phases F (multi-language), G (tool-use),
  H (linking).
- Honest misses logged with primary-source replacements (nl2bash,
  natural-plan, ToolBench, AgentInstruct on GitHub).
- Raw verification: `research/data_gaps_verify.json`,
  `research/data_gaps_verify_retry.json`.

## [Research round] — 2026-12-13 (no behavior change)

- `research/data_catalog.json` — 252 candidate datasets discovered live on
  the HF Hub across 10 domains (code errors/bugs, SWE, IT ops, CS,
  networking, cybersecurity, books, chat, reasoning, misconceptions).
- `research/shortlist.json` — 42 shortlisted datasets verified one-by-one
  against the HF API with license + gate status.
- `research/DATASETS.md` — curated catalog with roles, licenses, gated-access
  notes, non-HF primary sources (Gutenberg, NVD CVE API, MITRE ATT&CK STIX,
  OWASP CheatSheets, Stack Exchange dumps) and the proposed v2.5 data mix.
- `research/FRAMEWORK_FEATURES.md` — docs deep-read: found the native
  `model.input()` / `model.output()` / `io_summary()` accessors + chainable
  `ModelOutput`, `qai.reasoning` (ChainOfThought/SelfConsistency/BestOfN/
  BudgetForcing/StepVerifier/trainable ProcessRewardModel), `qai.mind`
  (QuantumMind think/dream/self_diagnose, CodeAgent.evolve_code),
  DPO/GRPO trainers, retrieval-memory conflict detection at add time,
  active-learning queue, train_until_target, EMA/SWA training enhancements.
- `research/DESIGN_PROPOSALS.md` — ConsciousLoop (visible self-questioning:
  understand → propose → mix → decide → prove), framework I/O binding,
  idea-mixing with per-lane proof obligations, ranked feature backlog.

## [2.3.0] — 2026-12-13

The self-improvement loop is closed and measurable end-to-end:

- **Honesty gate fixed**: router now routes chat questions to the chat expert;
  knowledge claims require domain agreement + BM25 evidence. Unknown-topic
  false-claim rate dropped from ~100% to 1/3 probes; known-answer rate 4/5.
- **Internal improver ran a full student sweep**: streamed fresh data per domain,
  retrained candidates, absorbed only on real held-out gain (chat +21.7%,
  plan +9.4%) and ROLLED BACK the code candidate (-42%) — the brain now
  demonstrably kills bad weights.
- **Contradiction engine**: 690 claims extracted, 90 pairs checked (polarity +
  numeric conflicts), trust-weighted verdicts, poisoned chunks removed from the
  index. Conservative after the false-positive fix (1 true pair in this corpus).
- **Verified code library grew to 191 templates** (183 MBPP sandbox-verified +
  8 classic CS patterns), powering retrieval-composed code answers.
- **First real benchmark pass**: framework HumanEval-15 went 0/15 -> 1/15
  (greatest_common_divisor passes via verified template + entry-point rename +
  sandbox self-check). Real HumanEval-164 remains honestly 0.000 for a
  128-dim word-level LM — that is the next frontier (needs a real code LLM).
- **Signed release**: `releases/aegis_v2.3.0.qmodel` (22.1 MB, HMAC-signed,
  verify_bundle PASS) uploaded to huggingface.co/Dexter055/AEGIS; the unbundled
  workdir stays live for continuous improvement.

## [2.0.0] — 2026-12-13

- Corpus v2 via `qai.stream_dataset` (HF streaming): 2.58M chars across
  code / chat / plan / it-security domains (no_robots, python_code_instructions,
  mbpp, gsm8k + v1 base).
- AEGIS-MoE: core d192 + 4 experts d128 + TF-IDF/LogReg router (train acc on
  router_data) + verifier selection.
- Real HumanEval-164 harness (subprocess-isolated, official 164 problems).
- Framework bug fixed: `benchmark_suite.py:685` SyntaxError (see BUGS.md).
- Improved trainer: single EPOCHS constant, save+reload verification.

## [1.0.0] — 2026-12-13

First working agent on QAI 1.8.30 (see git history).

## [2.8.0] — 2026-12-19 — THE DICTIONARY ROUND

Henry: "Maybe teach it also the dictionary for English etc with more sources,
add more ideas and features."

### New: grounded English dictionary (48,876 words)
- `scripts/build_dictionary.py` builds `aegis/artifacts/dictionary.json`
  (WordNet 3.1 definitions + wordfreq zipf ranking, words with zipf >= 1.5
  — about 1-in-30M coverage; 4 POS groups, synonyms, example sentences).
- New tool `tool_lookup_word(word, pos)` in `aegis/tools.py`: exact lookup,
  difflib did-you-mean on misspellings, honest "I will not invent a
  definition" on unknown words. Zero hallucination: answers come from the
  artifact, not model weights.
- `agent_v2` definition intent (what does X mean / define X / synonym of X /
  use X in a sentence) answered from the dictionary BEFORE any model
  generation, with visible thought-log. Verified live: serendipity,
  misspelled "serindipity" -> did-you-mean, ephemeral, firewall.

### New: AEGIS web (rebuilt)
- `aegis-web/server.py` + `index.html`: CHAT / ASK-GROUNDED / DEFINE modes.
- `GET /define?word=` serves the dictionary artifact; `POST /chat`,
  `POST /ask`, `GET /status` as before.

### Fixed: BUG-015 (framework)
- `@qai.logic` + `max_seconds` crashed EVERY tool in threaded servers
  (signal.signal outside main thread). Fixed in `qai/core/logic.py` with
  main-thread guard + regression test. This is why /define 500'd on launch.

### v8 GB-scale round results (Kaggle T4, run-2, COMPLETE)
- Pools packed from HF streams: chat 238.3M, code 59.8M, plan 2.15M (source
  ran dry — v9 tops it up), it-security 29.8M tokens.
- Gates: core ACCEPTED (sft ppl 56.5); expert_chat REJECTED (ppl 72.9,
  degenerate probes — pool was web prose, not dialogue); expert_code
  REJECTED (ppl 9.1 but broken generated code caught by syntax gate);
  expert_tool-use REJECTED (probe not tool-shaped); expert_plan + expert_
  it-security accepted by numbers (it-security ppl 1.15 = memorization
  suspicion, flagged for review).
- Strict-gate verdict: 1 accepted, 3 quarantined — gates did their job.

### v9 kernel (pushed v2: Kaggle GPU run, weekly quota reset Sat 00:00 UTC)
- `aegis/train_v9_kernel.py` (v2, 2026-12-19): core **d640/10L/10H
  (~70M params, 3.7x v8 core)** — the v7 capacity lesson; experts
  d288/4L -> **d384/6L/h6** (~23M). Expert order: chat FIRST.
- **DIALOGUE-FIRST chat pool** (v8 run-2 lesson: fineweb web prose
  filled the pool before any dialogue source ran -> expert_chat
  quarantined for degenerate probes). New order: smoltalk -> ultrachat
  -> everyday -> no_robots -> TinyStories (400k stories) -> fineweb-edu
  -> wikitext, all under the 240M token cap.
- **NEW dictionary pool** (Henry: "teach it the dictionary"): OpenGloss
  (`mjbommar/opengloss-dictionary-definitions`: word/POS/definition/
  synonyms/examples, 3 sentence shapes) + WordNet 2021
  (`marksverdhei/wordnet-definitions-en-2021`), 10M token target,
  per-pool min-length floor (28 chars) so short definitions survive.
- **Plan pool fixed**: OpenMathInstruct-2 (`train_1M` split) bulk
  reasoning + s1K + MMLU-Pro (v8 plan was 2.15M/45M — source ran dry).
- **NEW dict-recall gate**: 6 held-out (word, definition) pairs never
  packed — measures keyword-overlap + coherence on UNSEEN words, so
  dictionary training must transfer, not memorize.
- Same strict gates (ppl + coherence + gsm8k/code), auto-train-to-
  target, soup variant selection, incremental V9_ROUND_REPORT.json.

### Fixed: tool-call format bleed into chat (moe.py, 2026-12-19)
- Live fluency probes showed greetings returning `< / tool_call >` and
  `{"":"","":""}` garbage: the tool-use expert (held-out ppl 5.2) is so
  strong at its format that its template won the verifier on chat turns.
- New `AEGISMoE._sanitize_toolbleed()`: for every winner whose domain
  is NOT tool-use, cut at the first tool-call marker, drop empty-key
  JSON fragments + role-prefixed JSON + punctuation noise runs.
  Tool-use winners keep their format. Regression test
  `scripts/test_bleed_fix.py`: 7/7 (all real garbage shapes observed).
- Verified live: greeting/color/joke turns now return clean English
  (semantic quality still word-salad at 18.7M params — v9's job).

### 2.7.1 queue (found by the live demo + expert tests, 2026-12-14)
1. `agent.ask()` lets BM25 retrieval intercept math-shaped questions (the
   Tom's-pencils demo returned retrieved gsm8k CHUNKS with match 1.0 instead
   of running the plan expert + PROVE). Fix: math-shaped inputs must bypass
   the extractive path and go to moe.generate (which has the PROVE stage).
2. Router: bare user tool utterances ("what's the weather in Nairobi? call
   get_weather") route to chat (47%) — router_data needs bare-utterance
   tool-use examples, not just SYSTEM-prefixed FC transcripts.
3. Code expert no-def rate 0.805 on HumanEval-style prompts — add
   HumanEval-format (bare `def` continuation) docs to the code diet.
4. GSM8K capacity: plan expert is ~2.8M params; multi-step word problems
   need a bigger plan expert (d256/4L) or a dedicated arithmetic head —
   next growth round.
| 2.9.5 | 0.000 | 0.067 | 0.100 | 0.050 | +0.600 | verification-law round (no GPU): BUG-033 framework seed param PAID (native seed= in Transformer init+fit, 31/31), BUG-034 cross-verify recall (fuzzy corroboration tier; cross_verified_rate 0.0 -> 0.86 LIVE), BUG-035 prose filter (88 -> 814 real sentences, boilerplate can no longer train), BUG-036 HTML entities decoded; 7th brain honest-failed gates -> quarantined; fluency 10/10, math PASS, firewall held |
