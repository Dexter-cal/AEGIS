# AEGIS changelog

All notable changes. Benchmark scores are recorded per version in
`artifacts/benchmark_history.json` (and summarized here).

## [1.0.0] — 2026-12-13

First working agent on QAI 1.8.30.

- Corpus v1: 29 internet docs (OWASP cheat sheets, CPython docs, Linux kernel docs,
  Git docs) + 75 curated verified statements → 373 training records / 1,160 retrieval chunks.
- Core LM "AEGIS-1" trained: d_model=192, 3 layers, vocab 4,976 — held-out perplexity 34.27.
- Six behaviors + eight tools as `@qai.logic` functions.
- Wine-quality pilot bundle validated the packaging pipeline earlier the same day.

## [2.0.0] — in progress (this branch)

Everything below is the v2 line — "toward SI":

- **Framework bug fixed**: `benchmark_suite.py:685` SyntaxError (see BUGS.md).
- **Corpus v2 via Hugging Face streaming** (`qai.stream_dataset`): code / chat /
  planning domains added on top of the IT/security base, streamed token-budgeted.
- **AEGIS-MoE**: expert LMs (CODE / CHAT / PLAN) + trained router + verifier-gated
  answer selection.
- **Layer ops**: framework `remove_layer` used for pruning; layer-growth documented
  (framework `add_layer` limitation noted in BUGS.md).
- **Internal improver (meta-model)**: scores every answer, finds weak capabilities,
  plans study cycles; contradiction engine verifies and prunes bad knowledge.
- **Real benchmark harness**: HumanEval-164 sandboxed runner + framework suite;
  per-version scores recorded.
- **Packaging**: signed v2 bundle keeps model + behaviors + tools together;
  an unbundled workdir copy stays available for continuous improvement.
