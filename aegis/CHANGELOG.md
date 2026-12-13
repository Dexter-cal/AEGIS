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
