# Framework feature audit — what the QAI docs actually contain (2026-12-13 research round)

You were right: the docs hold features I was not using. I read
`docs/USER_MANUAL.md` (5,529 lines, structure + targeted sections),
`docs/UNDOCUMENTED_FEATURES.md` (489 previously-undocumented APIs),
`docs/MODULE_REGISTRY.md`, `docs/FINDINGS.md`, `docs/UNBUILT_FEATURES.md`,
all 16 `docs/guides/*.md`, `CHANGELOG.md`, and the source of the modules
below. These are the discoveries that matter for AEGIS.

## 1. `model.input()` / `model.output()` — the exact feature you meant

The framework already ships this (`qai/core/model.py:583-640`, contract in
`tests/test_model_input_output.py`):

- `model.input()` — returns the most recent value passed to `predict()`,
  as a **defensive copy** (mutating the returned array cannot corrupt state).
  Returns `None` before the first prediction.
- `model.output()` — returns the most recent prediction wrapped in a
  **`ModelOutput`** (`qai/chainable_output.py`) with a chainable API:
  `.value`, `.format("json"/"text"/"yaml"/"csv")`, `.redact(patterns)`,
  `.mask(fields)`, `.filter(keys)`, `.sort(key)`, `.limit(n)`, `.summary()`,
  `.save(path)`, plus dict-like access (`out["prediction"]`).
- `model.io_summary()` — one-glance dict of expected input type/shape and
  produced output type/shape per technique.

**AEGIS implication:** v2.4 added *feature frames* (our own
`extract_input_features` / `extract_output_features`). The next step is to
also bind the underlying qai accessors: every expert call records its raw
`model.input()` / `model.output()`, the final agent response is emitted as a
`ModelOutput` chain (e.g. `.format("json").redact(api_keys)`) so AEGIS gets
redaction + saving for free, and `io_summary()` per expert goes into
`status()` so the I/O contract of the brain is visible.

## 2. `qai.reasoning` — self-questioning machinery already exists

`qai/reasoning.py` provides six pluggable reasoners, all taking any
`llm: Callable[[str], str]` — which is exactly what AEGIS's generator is:

| class | what it does |
| --- | --- |
| `ChainOfThought` | explicit stepwise reasoning pass |
| `SelfConsistency` | n samples → majority vote on extracted answer |
| `BestOfN` | n candidates → pick by scorer |
| `BudgetForcing` | iterate "wait, reconsider" up to a token budget |
| `StepVerifier` | verify each reasoning step against the previous |
| `ProcessRewardModel` | **trainable** step scorer: `score_step`, `score_chain`, `update(step, reward)` |

`ProcessRewardModel` is the big one: we can train it on our sandbox
verdicts (pass=+1, fail=-1) so the model learns *which of its own thoughts
are trustworthy* — a real "decides what is what" mechanism, not a prompt trick.

## 3. `qai.mind.QuantumMind` — a cognitive architecture in the framework

`think(question, strategy)`, `dream(steps)` (off-line replay/consolidation),
`self_diagnose()`, `recall(query)`, `learn(fact)`, `learn_skill()`,
`biography()` (a lifetime log). Plus `CodeAgent` with `write_code`,
`debug_code(code, error)`, `evolve_code(request, generations)` —
**evolutionary code improvement with sandbox execution**, i.e. our
improver's `evolve` idea, already half-built upstream. `ResearchAgent`
decomposes questions and runs literature reviews.

## 4. Alignment trainers (improver upgrades)

- `qai.DPOTrainer`, `qai.GRPOTrainer`, `qai.RLHFTrainer`
- `qai.distillation_v2` (canonical Hinton KL)
- Feeding: `rmems/code-review-preference-pairs` + our own sandbox
  pass/fail pairs → GRPO on the code expert.

## 5. Memory system with conflict detection

`qai.memory` three tiers: working (sliding window), retrieval (vector store
**that reports conflicts when you add contradicting facts**), weights
(snapshots + drift), with **auto-promotion** of facts between tiers.
`qai.MemoryVault` for long-term storage. This aligns 1:1 with our
`contradictions.py` — we should move verdicts into the retrieval tier so
contradictions are caught at *add time*, not in batch sweeps.

## 6. RAG variants (honesty-gate upgrades)

`qai.rag`: `CorrectiveRAG` (grades retrieved docs before use),
`SelfRAG` (self-reflective retrieval decisions), `RAGFusion` (multi-query),
`HyDE` (hypothetical document embeddings), `GraphRAG`.

## 7. Model health (honesty-gate upgrades)

`qai.HallucinationDetector` (`qai.model_health`, experimental),
`qai.ConfidenceCalibrator` (fix overconfidence),
`qai.SelfHealingModel` (auto-detect + retrain), `qai.ModelMonitor`.

## 8. Data machinery we under-use

- `qai.data`: `quality_report` (6 dimensions), `fuzzy_deduplicate`,
  `from_document` chunking, PII detection.
- `qai.DataProfiler`, `qai.DataAugmentor`, `qai.SyntheticDataGenerator`.
- `qai.active_learning_queue` — **uncertainty sampling: learn only the docs
  that surprise the model** (the "student" loop, formalized).
- `qai.CurriculumLearner` (easy→hard ordering), `qai.CuriosityEngine`.
- `qai.benchmark_downloads`: cached `download_mmlu/humaneval/gsm8k/glue`.
- `qai.streaming`: `stream_dataset` / `stream_text` (already in use).

## 9. Training enhancements (wrap ANY torch technique)

`qai.SAM, SWA, EMA, Lookahead, MixupTrainer, LabelSmoother, CosineAnnealer,
OneCyclePolicy, TTA, PseudoLabeler, SnapshotEnsemble` — drop-in stability
upgrades for our expert retrain cycles (chat expert absorbed at ppl 1368→1082;
EMA/SWA should reduce that variance). Also `train_until_target` in the
Universal Trainer: **stop as soon as a held-out metric is hit** — better than
fixed epochs. `neural_network(..., modern=True, use_sam=True, cosine_schedule=True)`.

## 10. Test-time reasoning + agents

AGENTS_MCP guide: ReAct loop, multi-agent teams, `qai.AIAgent`, "test-time
reasoning (scale compute at inference)" — the framework's own version of
BestOfN-style deliberation. `qai.mcp` server with 14 built-in tools (a path
to serve AEGIS over MCP later). `NeuralDebateChamber` (`qai.creative`,
experimental) — multi-model debate: the "mix ideas if related, decide what
is what" adjudicator.

## Scoreboard of what we should wire next (design in DESIGN_PROPOSALS.md)

| # | feature | replaces / upgrades |
| --- | --- | --- |
| 1 | `ProcessRewardModel` trained on sandbox verdicts | fixed verifier NLL gate |
| 2 | `BestOfN` + `SelfConsistency` over experts | single-shot router answer |
| 3 | `model.input()/output()/io_summary()` + `ModelOutput` chain | ad-hoc feature frames only |
| 4 | retrieval-tier conflict detection at add time | batch contradiction sweeps |
| 5 | `active_learning_queue` intake | blind 500-doc streaming cycles |
| 6 | `train_until_target` + EMA/SWA | fixed-epochs retrain |
| 7 | `HallucinationDetector` + `ConfidenceCalibrator` | fixed honesty threshold |
| 8 | `evolve_code` / GRPO on preference pairs | improver candidate retrain only |
