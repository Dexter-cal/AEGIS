# Framework bugs found while building AEGIS

AEGIS is a stress test of the QAI framework (v1.8.30). Bugs found during the build are
recorded here — fixed locally in our working copy, reported for upstream.

## BUG-001 (critical, FIXED) — `qai/benchmark_suite.py:685` SyntaxError breaks imports

**Where:** `qai/benchmark_suite.py`, class `HumanEvalBenchmark`, method `_has_function_def`.

**Symptom:** the shipped source contains

```python
tail = codeatch.end():]
```

instead of

```python
tail = code[match.end():]
```

On a stock CPython this is a hard `SyntaxError` ("unmatched ']'"), and because
`qai/__init__.py` does `from . import benchmark_suite`, **the entire framework fails to
import** on a clean machine. In our dev sandbox a patched interpreter tolerated the line,
which masked the bug for a while — `inspect.getsource()` even displayed the corrupted
text while correct bytecode ran.

**Fix applied:** `tail = code[match.end():]` — verified: `ast.parse` passes, the
module imports, and `HumanEvalBenchmark._has_function_def` behaves correctly
(returns True for a real function body, False for `pass`-only bodies).

**Discovered:** 2026-12-13, while wiring AEGIS v2.0.0 benchmarks.

## BUG-002 (limitation, REPORTED) — `qai/spec_completion.add_layer` is a no-op for torch models

**Where:** `qai/spec_completion.py:181`.

**Symptom:** `add_layer(model, layer_type, ...)` claims to add `nn.Module` layers to
torch-backed techniques, but only appends when `hasattr(tech.net, "append")` — true for
plain Python lists, false for every real `nn.Module` container. For QAI's own transformer
technique the call silently falls through to a `UserWarning` and changes nothing.

**Impact:** AEGIS v2 wanted framework-native layer growth for the MoE layer system.
We work around it by rebuilding architectures (our `moe.py` grows experts by
constructing new `qai.build` models and warm-starting), and use the REAL
`remove_layer` (nn.Identity replacement) for pruning — which works correctly.

**Suggested upstream fix:** resolve the insertion point via `named_modules()`
(like `remove_layer` already does) and use `nn.ModuleList.insert()`.

## BUG-003 (cosmetic, self-inflicted, FIXED in our trainer) — training-report drift

`aegis/train_core.py` v1 passed `epochs=18` to `qai.build`, printed "epochs=10", and
wrote `"epochs": 30` into the report — three different numbers for one run. The v2
trainer takes a single `EPOCHS` constant used for build, print and report.

## Observation (not a bug) — file-read instability in the dev sandbox

While diagnosing BUG-001, reads of the same file flip-flopped between the corrupted
and the fixed text across processes (verified via md5 + `compile()` polls). We pin
fixes deterministically and re-verify on every load. Worth knowing if you reproduce
BUG-001 in a managed environment.
