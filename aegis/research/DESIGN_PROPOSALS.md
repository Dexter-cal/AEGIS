# AEGIS design proposals — visible thinking, I/O features, idea-mixing with proof

Research phase proposals (nothing coded yet, per your instruction). Everything
builds on features verified to exist in the framework
(see FRAMEWORK_FEATURES.md).

## 1. The ConsciousLoop — "the model asks itself questions, and we can see the thoughts"

v2.4 already ships a visible `ThoughtLog` (real pipeline signals: router
probs, BM25 scores, verifier NLL, sandbox verdicts). The proposal extends it
into a five-stage loop where each stage **asks itself a question, answers it
with evidence, and prints it**:

```
STAGE 1 — UNDERSTAND (input features)
  Q1 "What kind of task is this?"        -> question_type, complexity, domain flags
  Q2 "What do I NOT know yet?"           -> gap list vs knowledge index

STAGE 2 — PROPOSE (ideas, not one answer)
  Q3 "What are 3 candidate answers?"     -> one per source: expert LM, template
                                            library, retrieval (BM25 evidence)

STAGE 3 — MIX (related ideas merge)
  Q4 "Are any candidates about the same thing?"
       -> similarity gate merges them; contradiction engine runs polarity /
          numeric checks; merged ideas keep provenance (who said what)

STAGE 5 — DECIDE (what is what)
  Q5 "Which candidate is right?"
       -> ProcessRewardModel scores each (trainable: update() from sandbox
          verdicts); SelfConsistency vote as tiebreak; honesty gate still
          vetoes unevidenced knowledge claims

STAGE 6 — PROVE
  Q6 "Can I prove it?"
       -> code: sandbox execution of candidate against tests (already exists)
       -> knowledge: cite BM25 chunk + score; refuse if below threshold
       -> plan: StepVerifier walks each reasoning step

OUTPUT = answer + full ThoughtLog (all 6 questions answered) +
         input/output feature frames + confidence + trace_id
```

Why this shape: every question is answerable from *real signals* the
pipeline already produces — no fake introspection. The trace stays honest,
which is the same principle as our honesty gate.

## 2. `model.input` / `model.output` — binding the framework accessors

The framework's contract (`tests/test_model_input_output.py`):

- `model.input()` → last `predict()` input, defensive copy, `None` if fresh
- `model.output()` → `ModelOutput` wrapper: `.value`, `.format(json/text/yaml/csv)`,
  `.redact()`, `.mask()`, `.filter()`, `.sort()`, `.limit()`, `.save()`, `["key"]` access
- `model.io_summary()` → input/output types + shapes for the technique

Proposed AEGIS integration:

1. **Per-expert I/O contract at load time** — `status()` lists each expert's
   `io_summary()` so the brain's expected inputs are inspectable.
2. **Recorded state** — after every expert call, store `expert.input()` /
   `expert.output().value` into the response trace (real recorded tensors,
   not reconstructions).
3. **Chainable final output** — `AEGIS.ask()` returns the answer rendered
   through `ModelOutput`: `.format("json")` for programs, `.redact(...)`
   for anything matching secrets patterns, `.save()` to artifacts per trace_id.
4. **Feature frames stay** — the v2.4 input/output feature frames ride on top
   as the *semantic* description; the accessors are the *state* layer.

## 3. Idea mixing + adjudication ("it decides what is what and proves it")

- **Mixing gate**: pairwise embedding/BM25 similarity of candidate answers;
  merge when similarity above threshold AND no polarity/numeric conflict
  (contradiction engine already implements both checks).
- **Adjudication**: `ProcessRewardModel.score_chain` over the merged ideas +
  `SelfConsistency` (n=3..5 votes from different experts = diverse voters);
  ties broken by evidence quality (BM25 score / sandbox verdict).
- **Proof obligation by lane**:
  - CODE: must pass sandbox tests (already enforced) — proof = green run.
  - ASK: must cite a retrieved chunk above score threshold — proof = evidence.
  - CHAT: must pass repetition-ratio + fluency self-check — proof = quality gate.
  - PLAN: must pass `StepVerifier` — proof = step-verified chain.
- If no proof exists → the model says so and lowers confidence (honesty gate
  generalizes: "no proof, no claim").

## 4. Training-data pipeline for v2.5 (from DATASETS.md)

Streaming intake (qai.streaming) → `active_learning_queue` uncertainty
sampling (learn surprising docs only) → dedupe (`fuzzy_deduplicate`) +
quality gate (`quality_report`) → domain split → student cycle
(`train_until_target`, EMA/SWA) → sandbox-verified absorption → contradiction
check at add time (retrieval-tier conflict detection) → provenance recorded
(source, license, date, verified flag) for every absorbed fact.

Error-injection curriculum (new): take our 191 verified templates, inject
seeded bugs (off-by-one, wrong comparison, missing return), have the model
repair them, verify by tests → multiplies error-repair training pairs
without needing to find real buggy data. SWE-smith + stack-trace traces give
the real-data counterpart.

## 5. Feature backlog (ranked, with the feature that enables it)

| rank | feature | enables |
| --- | --- | --- |
| 1 | Trainable `ProcessRewardModel` on sandbox verdicts | real self-judgment |
| 2 | `BestOfN`/`SelfConsistency` over experts | deliberation quality |
| 3 | Framework `model.input/output/io_summary` + ModelOutput chain | the I/O contract you asked for |
| 4 | Add-time conflict detection (retrieval memory) | knowledge base stays clean continuously |
| 5 | `active_learning_queue` intake | efficient student learning |
| 6 | `train_until_target` + EMA/SWA | stable absorption, no epoch guessing |
| 7 | `HallucinationDetector` + `ConfidenceCalibrator` | honesty gate 2.0 |
| 8 | GRPO/DPO on preference pairs (rmems + own pass/fail) | improver gets a real policy gradient |
| 9 | Error-injection curriculum from template library | 100x error-repair pairs |
| 10 | `NeuralDebateChamber` adjudication (experimental) | visible multi-model debate |
| 11 | Gutenberg + NVD + ATT&CK + OWASP + Stack Exchange ingesters | networking gap closed with primary sources |
| 12 | MCP exposure of AEGIS (`qai.mcp`) | serve the brain as tools later |

## 6. Honest assessment of where we stand (context for the above)

Current v2.4.0: HumanEval-164 0.000, framework HumanEval-15 1/15 (0.067),
MMLU-30 0.100, GSM8K-20 0.000, honesty separation +0.467, chat expert
absorbed at held-out ppl 1082 (still word-salad by repetition-ratio check).
The 128-dim word-level LM is the hard ceiling: benchmarks beyond ~0.1 need a
real code LLM (next frontier — larger transformer + subword tokenizer via
`qai.real_tokenizers`, or a served expert backend via `qai.serving`).
The deliberation loop above maximizes what the current brain *can* do and
builds the verification scaffolding that a bigger model will plug straight into.
