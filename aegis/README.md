# AEGIS — Agentic Engineering Guard for IT Systems

AEGIS is an agentic AI for **software engineering, IT and cybersecurity**, built on the
[QAI framework](https://github.com/Dexter-cal/Quantum-Frame-work) (QAI 1.8.30).

It is not just a model — it ships **weights + behaviors + tools** in one signed bundle:

| Layer | What it is |
| --- | --- |
| **Brain** | Transformer causal-LM core (QAI `technique="transformer"`) trained on a verified IT/security corpus |
| **Knowledge** | BM25 + `qai.memory.RetrievalMemory` index over verified chunks; answers are extractive, never guessed |
| **Behaviors** | `@qai.logic` functions: honesty gate, verify-before-absorb, resource guard, code loop policy, proactive report, scope guard |
| **Tools** | Sandboxed code execution, safe fetch, log analysis, JWT decode, hashing, password strength |
| **MoE (v2)** | Expert LMs (code / chat / plan) + trained router + verifier — see `docs/` |

## Design principles

1. **Honesty** — when confidence is low, say "I don't know". Never guess silently.
2. **Verify-before-absorb** — new knowledge is tested before it enters the brain.
3. **Test-driven code loop** — write → run → repair → repeat until tests pass.
4. **Lightweight** — RAM-aware; steps down to extractive-only mode under pressure.
5. **Proactive** — every task ends with a structured "here is what I did" report.
6. **Defensive only** — refuses to build attack tooling, helps you defend instead.

## Repository layout

```
aegis/
  agent.py         # the agent: ask / code_task / learn / use_tool / status
  behaviors.py     # @qai.logic behaviors (the character of the model)
  tools.py         # @qai.logic tools (the hands of the model)
  knowledge.py     # BM25 + RetrievalMemory verified index
  build_corpus.py  # internet + curated corpus builder
  train_core.py    # core LM trainer with honest held-out perplexity
  moe.py           # (v2) mixture-of-experts: experts + router + verifier
  improver.py      # (v2) internal improver meta-model
  contradictions.py# (v2) contradiction detection & pruning
  benchmarks/      # (v2) HumanEval-164 runner + eval suites
  artifacts/       # trained tokenizer, training reports, benchmark scores
BUGS.md            # framework bugs found & fixed during the build
CHANGELOG.md       # versioned history, benchmark scores per version
```

## Status

**v2.7.0 — EXPERT GROWTH round** (see [CHANGELOG.md](CHANGELOG.md) for the
per-version benchmark record, [STATS_2.7.0.md](STATS_2.7.0.md) for full stats):

- **18,662,400 parameters** across 6 models: 1 generalist core + 5 domain
  experts (code / chat / plan / it-security / tool-use) + learned router + verifier
- corpus v3.1: **23,495 verified docs / 16.3M chars** streamed from Hugging Face
- held-out perplexity (2.6.0 -> 2.7.0): core 186->32, tool-use 354->5.2,
  it-security 813->62, chat 261->89, plan 86->40, code 35.7->22
- ConsciousLoop PROVE stage: the model links a similar solved problem
  ("this is similar to this"), transfers its solution chain, and executes
  every arithmetic step in the sandbox — visible in its thought log
- registered identity: AEGIS knows its creator, **Henry Calvin**
- honest gates: MMLU-30 0.100, decision-probe separation 0.800 (4/5 known,
  3/3 unknown-safe); GSM8K/HumanEval remain the known capacity frontier,
  tracked per version without embellishment

## License

Same as the QAI framework (see upstream).
