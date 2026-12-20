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

## BUG-014 (moderate, FIXED) — `qai.metrics` documented but nonexistent; basic metrics missing

**Where:** `qai/metrics.py` (new facade module); docstring of `qai/core/metrics.py`;
User Manual Section 11 ("Metrics (`qai.metrics` / `qai.core.metrics`)").

**Symptom:** the manual's metrics section points readers at `qai.metrics`, but
`import qai.metrics` raised `ModuleNotFoundError`. Worse, the most basic metric
functions did not exist ANYWHERE in the package — no standalone `accuracy()`,
`precision()`, `recall()`, or `f1_score()` (accuracy only as a `Model` method),
and `mean_squared_error()` was promised in `qai/core/metrics.py`'s own module
docstring but never implemented. `qai/evaluate.py` is an empty facade with 0
public names. Found 2026-12-16 while writing a smoke test for the core
`qai.build` → train → score workflow: the first documented pattern a new user
would write (`qai.metrics.accuracy(y_true, y_pred)`) crashes on a stock install.

**Fix applied:** added `qai/metrics.py` — the documented public facade. It
re-exports the full `qai.core.metrics` surface and implements the missing
basics (`accuracy`, `precision`, `recall`, `f1_score`, `f_beta_score`,
`mean_squared_error`, `root_mean_squared_error`) in the same lazy-sklearn style
as the rest of the framework. Regression tests in
`tests/test_metrics_facade.py` (6 tests, including the exact manual usage
pattern). Verified: import clean, metrics correct, manual pattern passes.

**Discovered:** 2026-12-16, during AEGIS v8 model-status verification.

## BUG-015 (major perf, FIXED) — `RetrievalMemory.add` is O(N²): bulk index builds appear to hang

**Where:** `qai/memory/__init__.py` — `RetrievalMemory._cosine_all()` (called
from `add()` and `search()`).

**Symptom:** `_cosine_all()` did `np.stack(self._vectors)` — re-stacking the
ENTIRE vector store on EVERY add and every search. Building a knowledge index
therefore copies O(N²) memory: AEGIS's 6k-chunk corpus build sat at 100% CPU
for 22+ CPU-minutes with no output and looked hung (found via py-spy stack
dump of the live agent load, 2026-12-18). At dim=1024 the per-add cost grows
linearly, so the 6,000th add re-copied ~24 MB every time.

**Fix applied:** incremental matrix buffer (`_mat_buf`) with capacity doubling
— amortized O(1) append per add; `_cosine_all()` uses `buf[:n] @ vec` when the
buffer is in sync, falls back to the old `np.stack` after mutations; buffer
invalidated by `remove()`, `clear()`, and `from_state()`. Semantics unchanged
(conflict detection still runs per add).

**Measured:** 6,000 adds @ dim=1024 with conflict scan ON: **12.7 s (473
adds/s)** — the same build that previously ran 20+ minutes. Regression tests
in `tests/test_retrieval_memory_bug015.py` (correctness of add/search/conflict/
remove/clear round-trips + speed gate).

**Discovered:** 2026-12-18, during the live fluency probe of AEGIS 2.7.0.

---

## BUG-017 — `load_model` cannot load CUDA-saved models on a CPU-only machine (fixed + pushed)

**Where:** `qai/core/persistence.py` — `load_model`.

**Symptom:** every `.qmodel` trained on Kaggle T4 (`save_model` called with
the net on `cuda:0`) raised `RuntimeError: Attempting to deserialize object
on a CUDA device but torch.cuda.is_available() is False` when loaded on a
CPU-only machine. This stranded EVERY Kaggle-trained AEGIS artifact (the
"34.3 MB stranded GPU model" from the v5 round was this same bug, never
diagnosed). `torch.load(..., map_location="cpu")` is NOT a sufficient fix:
qmodel pickles embed nested `torch.save` bytes blobs whose storages bypass
the outer map_location and ask `default_restore_location` for "cuda:0"
directly. Two more layers were needed: (a) force
`torch.serialization.default_restore_location` to cpu during the retry
unpickle; (b) the pickled technique carries its training-time
`.device == "cuda"`, so every forward pass crashed with `Torch not compiled
with CUDA enabled` even after a successful load — the loader now remaps
`technique.net` and device attrs to cpu (best-effort).

**Fix applied:** in `load_model`, catch the CUDA RuntimeError and re-unpickle
under a temporary `_cpu_restore` wrapper (nested-blob-safe), then
`_remap_model_device_to_cpu(model)`; separately, raw `torch.save()` files
(persistent-load ids plain pickle cannot parse) reroute to
`torch.load(map_location="cpu")` when `allow_pickle=True` (BUG-017b).

**Regression tests:** `tests/test_bug017_cuda_load.py` — raw torch.save
round-trip + the REAL v8 run-2 core (23,221,248 params, saved on Kaggle T4)
loading on CPU. PASS.

**Discovered:** 2026-12-19, wiring the accepted v8 core for the fluency A/B probe.

## BUG-018 — `qai.data.quality_report` is not importable (module-level function never existed)

**Where:** `qai/data/__init__.py` module surface; callers:
`train_v8_kernel.py:audit_with_qai()` and every training kernel since v8.

**Symptom:** `from qai.data import quality_report` raised ImportError.
Every per-source data audit in the v8 and v9 kernels degraded to
`"quality": "audit skipped: ImportError"` (see v9 `pack_manifest.json`
audits) — 382.5M tokens trained with ZERO quality audits while the
manifest stayed green because PII scans (a separate, existing function)
still ran.

**Root cause:** docs + kernels use a module-level function API; only the
`DataDataset.quality_report()` METHOD ever existed.

**Fix applied:** module-level `quality_report(data)` exported from
`qai.data`, accepting a DataDataset (delegates), a list of text documents
(text-aware completeness/uniqueness + n_docs/avg_doc_chars), a DataFrame
or ndarray (same cell math as the method). Unsupported input raises
TypeError instead of guessing.

**Regression tests:** `tests/test_bug018_quality_report.py` — kernel-exact
import, text math (empty/dup docs), Dataset delegation, ndarray, explicit
TypeError. PASS.

**Discovered:** 2026-12-20, auditing the v9 pack manifest
(`"audit skipped: ImportError"` on all 5 streams).

**Lesson:** an audit helper that fails import produces a green manifest
with no audit inside — kernels must treat `audit skipped` as a HARD
failure, not a note.
