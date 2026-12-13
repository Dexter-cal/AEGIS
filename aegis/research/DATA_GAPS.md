# AEGIS data-gap audit — what we missed (v2.5 research round 2)

2026-12-13. Follow-up to `DATASETS.md` (42 verified datasets). This audit
answers: "we missed coding in multiple languages, language fluency and
chatting, planning — look for other things we missed."

Method: every dataset below was checked live against
`https://huggingface.co/api/datasets/<id>` (raw candidates in
`data_gaps_verify.json` / `data_gaps_verify_retry.json`). **38 new verified**,
so the catalog now totals **80 verified sources**. Nothing downloaded yet —
research only.

## 1. The gaps, ranked

| # | gap | evidence it was missed | severity |
| --- | --- | --- | --- |
| 1 | **Multi-language code** | our CODE data is ~95% Python (MBPP, HumanEval, SWE-smith, pytest traces). AEGIS cannot write/read Java, C++, JS, Go, Rust, SQL, shell | high — you named it |
| 2 | **Math training data** | we *gate* on GSM8K-20 (score 0.000) but train on **zero** math | high |
| 3 | **Contradiction/fact-check fuel (NLI)** | contradiction engine has polarity+numeric checks but no training pairs; only misconception lists | high — engine needs training data |
| 4 | **Tool-use / function-calling traces** | ConsciousLoop calls `tool_run_code`, but the model never saw tool-call data | high — loop fuel |
| 5 | **Test-bearing problem sets** | think→code→**test** loop needs (problem, solution, tests, error, repair) tuples; ours mostly have no tests | high |
| 6 | **True planning tasks** | s1K/OpenThoughts are reasoning *CoT*, not planning (decomposition, state tracking, constraints) | medium — you named it |
| 7 | **Fluency/writing quality** | prose fixes word-salad, but nothing teaches *correct* fluency (grammar correction, paraphrase) | medium — you named it |
| 8 | **Chatting** | already covered (ultrachat, no_robots, everyday-conversations) | ok — not missed |
| 9 | **SQL / shell / DevOps** | daily IT reality; completely absent from catalog | medium |
| 10 | **Knowledge-linking (multi-hop)** | "linking information from weights and knowledge" needs multi-hop QA + relation triples | medium |
| 11 | **Preference/verifier pairs** | improver had only code-review pairs; needs general chosen/rejected | medium |

## 2. Verified datasets for each gap (38 new, live counts)

### 2.1 Multi-language code (gap #1, #5)

| dataset | why it makes AEGIS better | license | gated | dl |
| --- | --- | --- | --- | --- |
| `deepmind/code_contests` | competitive-programming problems in **13 languages**, with executable **tests** and multiple solutions per problem — the single best think→code→test corpus in many languages | cc-by-4.0 | no | 106,456 |
| `codeparrot/apps` | 10K problems (Python/C++) **with unit tests** — the sandbox can prove/disprove every candidate | mit | no | 42,293 |
| `nuprl/MultiPL-E` | HumanEval/MBPP translated into 18+ languages → our first **multi-language eval gate** | mit | no | 51,003 |
| `bigcode/the-stack-v2` | 619 languages of raw permissively-licensed code (needs Dexter055 gate accept) | other | **auto** | 15,142 |
| `codeparrot/github-code` | multi-language GitHub code by language subset | other | no | 34,363 |
| `code_search_net` | 6 languages, function ↔ docstring pairs (code↔English linking) | other | no | 121,300 |
| `Fsoft-AIC/the-vault` | code + docstrings across languages | mit | no | 3,543 |

### 2.2 Math, logic, planning (gaps #2, #6)

| dataset | why | license | gated | dl |
| --- | --- | --- | --- | --- |
| `openai/gsm8k` | our gate becomes **trainable** | mit | no | 1,781,959 |
| `meta-math/MetaMathQA` | augmented GSM8K/MATH with **self-verification QAs** — direct fuel for "asks itself questions" | mit | no | 103,064 |
| `microsoft/orca-math-word-problems-200k` | 200K word problems | mit | no | 45,005 |
| `EleutherAI/hendrycks_math` | competition math (7 subjects) | mit | no | 302,009 |
| `lucasmccabe/logiqa` | logical reasoning MCQ | not declared | no | 5,109 |
| `tasksource/proofwriter` | formal deduction **proofs** — trains "proves it" | not declared | no | 4,863 |
| `tasksource/clutrr` | relational chain reasoning (family relations) — state tracking | not declared | no | 629 |
| `tau/commonsense_qa` | commonsense MCQ for PLAN/CHAT lanes | mit | no | 115,978 |
| `ChilleD/StrategyQA` | implicit multi-step strategy questions ("Could Aristotle use a laptop?") — teaches question decomposition | mit | no | 16,589 |
| `tasksource/planbench` | THE planning benchmark (blocksworld, travel planning) | not declared | no | 1,334 |

### 2.3 NLI / contradiction / fact-checking (gap #3)

| dataset | why | license | gated | dl |
| --- | --- | --- | --- | --- |
| `nyu-mll/multi_nli` | 400K entailment/contradiction/neutral pairs — trains the polarity check itself | cc-by-3.0,cc-by-sa-3.0,mit,other | no | 34,091 |
| `stanfordnlp/snli` | 570K NLI pairs | cc-by-sa-4.0 | no | 33,390 |
| `fever/fever` | fact extraction & verification: claim → SUPPORTS/REFUTES + evidence sentences | cc-by-sa-3.0,gpl-3.0 | no | 3,196 |
| `copenlu/fever_gold_evidence` | clean FEVER evidence sets | cc-by-sa-3.0,gpl-3.0 | no | 5,913 |
| `tals/vitaminc` | fact verification with *numerics* (matches our numeric-conflict check) | cc-by-sa-3.0 | no | 12,568 |
| `pietrolesci/nli_fever` | NLI-ified FEVER | not declared | no | 4,785 |

### 2.4 Tool-use / agent traces (gap #4)

| dataset | why | license | gated | dl |
| --- | --- | --- | --- | --- |
| `NousResearch/hermes-function-calling-v1` | function-calling conversations in the format our loop uses | apache-2.0 | no | 27,774 |
| `Salesforce/xlam-function-calling-60k` | 60K verified function-calling pairs (needs gate accept) | cc-by-4.0 | **auto** | 26,891 |
| `glaiveai/glaive-function-calling-v2` | tool-call dialogue | apache-2.0 | no | 19,337 |

### 2.5 Fluency / writing (gap #7)

| dataset | why | license | gated | dl |
| --- | --- | --- | --- | --- |
| `grammarly/coedit` | grammar correction + rewriting + paraphrase tasks (GEC replaces the unavailable jfleg) | apache-2.0 | no | 2,337 |
| `liweili/c4_200m` | synthetic GEC at scale (subsample) | not declared | no | 563 |
| `google-research-datasets/paws` | adversarial paraphrase pairs — pairs that LOOK same but differ → sharpen "decides what is what" | other | no | 69,655 |
| `CohereForAI/aya_dataset` | 100+ language fluency prompts | apache-2.0 | no | 31,635 |

### 2.6 SQL / shell / DevOps (gap #9)

| dataset | why | license | gated | dl |
| --- | --- | --- | --- | --- |
| `b-mc2/sql-create-context` | schema → SQL with context | cc-by-4.0 | no | 12,934 |
| `gretelai/synthetic_text_to_sql` | 100K text→SQL across 10 domains | apache-2.0 | no | 11,288 |

### 2.7 Knowledge linking (gap #10)

| dataset | why | license | gated | dl |
| --- | --- | --- | --- | --- |
| `hotpotqa/hotpot_qa` | multi-hop QA requiring **linking two documents** — trains retrieval+reasoning fusion | cc-by-sa-4.0 | no | 126,008 |
| `conceptnet5/conceptnet5` | relation triples (A relatedTo B) — cheap symbolic glue between weights and knowledge index | cc-by-4.0 | no | 2,495 |

### 2.8 Preference / verifier pairs (gap #11)

| dataset | why | license | gated | dl |
| --- | --- | --- | --- | --- |
| `HuggingFaceH4/ultrafeedback_binarized` | chosen/rejected across tasks → improver policy (DPO/GRPO) | mit | no | 21,752 |
| `nvidia/HelpSteer2` | helpfulness/correctness/coherence/complexity ratings | cc-by-4.0 | no | 47,888 |
| `OpenAssistant/oasst2` | human-ranked dialogue trees | apache-2.0 | no | 44,769 |

## 3. Honest misses (unverifiable from here)

HTTP 401 (hidden/auth-only): `iamtarun/code_instructions_122k`,
`bigcode/self-oss-instruct-sc2`, `osunlp/AgentInstruct`,
`ToolBench/ToolBench`, `google/natural-plan`,
`google-research-datasets/jfleg`, `lt-asset/nl2bash`,
`dijksterhuis/planbench`, `moonshotai/KodCode-Light-RL-10K`.
HTTP 404: `m-a-p/CodeI/O`.

Primary-source replacements (free, structured, no Hub account needed):
- **nl2bash** → github.com/tellina/nl2bash (shell commands from natural language)
- **natural-plan** → github.com/google-deepmind/natural-plan (planning tasks: calendar, meeting, trip)
- **ToolBench** → github.com/OpenBMB/ToolBench
- **AgentInstruct** → github.com/osunlp/AgentInstruct
- **JFLEG** → covered by `grammarly/coedit` GEC tasks
- (carry-over from DATASETS.md §9: NVD, MITRE ATT&CK STIX, OWASP Cheat Sheets, RFCs, Stack Exchange dumps)

## 4. Mapping data → ConsciousLoop stages

The loop you described: *think → code → test the code → ask itself questions
through the input/output features → try different ideas by linking
information from its weights and knowledge.* Every stage now has fuel:

| loop stage | question the model asks itself | data that trains it |
| --- | --- | --- |
| THINK | "what kind of task is this?" | StrategyQA (implicit sub-questions), CommonsenseQA, code_contests problem statements |
| PROPOSE | "what are 3 candidate answers?" | OpenCodeReasoning traces, s1K (existing), APPS (multiple solutions per problem) |
| CODE | "can I write it?" | code_contests (13 langs), MultiPL-E, the-stack-v2 |
| TEST | "does my code actually run?" | code_contests/APPS **executable tests** → sandbox verdict = proof |
| ASK ITSELF | "what broke? what do I not know?" | MetaMathQA self-verification QAs, Eedi misconceptions (existing), pytest stack-trace traces (existing), NLI pairs (spot own contradictions) |
| TRY OTHER IDEAS | "is idea B better? is it even different?" | PAWS (looks-same-but-different), ultrafeedback chosen/rejected, code-review preference pairs (existing), oasst2 trees |
| LINK knowledge | "what do my weights + knowledge index say?" | hotpot_qa (multi-hop), conceptnet5 triples, the-vault/code_search_net (code↔docstring linking), FEVER evidence |
| PROVE / DECIDE | "which one is right — can I prove it?" | proofwriter (proofs), FEVER/VitaminC (evidence-based claims), MNLI/SNLI (contradiction veto), StepVerifier (framework) |

## 5. Updated v2.5 data-mix (extends DATASETS.md §10 phases A–E)

| phase | feeds | new sources | target |
| --- | --- | --- | --- |
| A — fluency (existing) | chat expert | + coedit GEC + paws paraphrase | chat ppl + repetition gate |
| B — knowledge (existing) | knowledge index, itsec | unchanged | MMLU-30 ≥ 0.30 |
| C — mistakes (existing) | code expert, contradiction engine | + MNLI/SNLI + VitaminC | contradiction engine trains on real NLI |
| D — planning (existing) | plan expert | + **gsm8k + MetaMathQA + orca-math + planbench + proofwriter** | GSM8K-20 > 0.000 at last |
| E — verification (existing) | improver | + ultrafeedback + HelpSteer2 + oasst2 | DPO/GRPO ready |
| **F — multi-language (new)** | code expert | code_contests + MultiPL-E + github-code subsets | MultiPL-E pass@1 > 0 in ≥3 languages |
| **G — tool-use (new)** | loop / tool lane | hermes + glaive (+ xlam gated) | tool-call format accuracy |
| **H — linking (new)** | retrieval fusion | hotpot_qa + conceptnet5 + the-vault | multi-hop answers cite 2+ chunks |

Gate acceptance needed (Dexter055): `bigcode/the-stack-v2`,
`Salesforce/xlam-function-calling-60k` (both auto), plus carry-over
`Vyber07/cyber-security`, `lmsys/chatbot_arena_conversations`.

## 6. Bottom line

Chatting was NOT missed (5 dialogue datasets verified). What WAS missed and
is now fixed in the catalog: multi-language code, math training, NLI
contradiction fuel, tool-use traces, test-bearing problem sets, true
planning tasks, grammar/fluency correction, SQL/shell, multi-hop linking,
and general preference pairs — 38 new verified sources, catalog total 80.
