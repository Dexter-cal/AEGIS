# AEGIS

**Agentic Engineering Guard for IT Systems** — a self-improving agent for software
engineering, IT and cybersecurity, built on the
[QAI framework](https://github.com/Dexter-cal/Quantum-Frame-work) (v1.8.30).

Current release: **v2.3.0** — per-version benchmark record in
[aegis/CHANGELOG.md](aegis/CHANGELOG.md) and `aegis/artifacts/benchmark_history.json`.

## What's inside

| Path | What it is |
| --- | --- |
| `aegis/` | The agent project: brain, MoE, knowledge index, behaviors, tools, benchmarks, training artifacts, signed releases |
| `qai-framework/` | Pinned snapshot of the QAI framework working copy, including our upstream bug fixes (see `aegis/BUGS.md`) |

## Highlights (v2.3.0)

- **System-level Mixture-of-Experts**: core LM + code / chat / plan / it-security
  experts + trained router + verifier selection.
- **Internal improver meta-model**: retrains candidates per domain on streamed data,
  absorbs only on real held-out gains (chat +21.7%, plan +9.4%) and rolled back a
  code candidate that regressed (-42%) — bad weights demonstrably get killed.
- **Contradiction engine**: 690 claims extracted, 90 pairs checked, poisoned chunks
  pruned from the knowledge index.
- **Honesty gate**: +0.467 known-vs-unknown confidence separation.
- **Real benchmarks**: HumanEval-164 harness (subprocess-isolated), framework
  HumanEval-15 (first real pass: 1/15), MMLU-30, GSM8K-20.
- **Signed release**: `aegis/releases/aegis_v2.3.0.qmodel` (22.1 MB, HMAC-signed,
  `verify_bundle` PASS; also published on HF Hub at `Dexter055/AEGIS`).

## Framework bugs found & fixed

See [aegis/BUGS.md](aegis/BUGS.md): BUG-001 (`benchmark_suite.py:685` corrupted
slice syntax that breaks the whole framework import on stock CPython — fixed in our
copy), BUG-002 (`spec_completion.add_layer` is a no-op for torch models — reported
with suggested upstream fix).

## Roadmap (v2.4)

- **Visible self-questioning**: a ThoughtLog of the planning questions the model
  asks itself and how it answers them, inspectable per response.
- Formal input/output feature schema for every request.
- More per-domain training rounds via HF streaming.
