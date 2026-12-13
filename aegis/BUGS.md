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

## BUG-004 (self-inflicted, FIXED v2.4.0) — tokenizer loaded as instance method

`BaseTokenizer.load()` is a **classmethod** that returns a new tokenizer.
`moe.py` did `self.tok = WordTokenizer(...); self.tok.load(path)` and threw
the return value away, leaving an unfitted tokenizer in place. Every
generation (chat, code, plan) then failed with "encode() called before fit()"
while extractive/knowledge answers kept working — benchmarks that only score
extraction did not notice. Fix: `self.tok = WordTokenizer.load(tok_path)`.

## BUG-005 (self-inflicted, FIXED v2.4.0) — expert filename mismatch

The loader mapped the it-security expert to `expert_itsec.qmodel` but the
trainer saves `expert_it-security.qmodel` (f"expert_{domain}"). Result: the
MoE silently ran with 3 of 4 experts ("core + 3 experts" in status output was
the tell). Fix: name map now matches the trainer's pattern.

## BUG-006 (self-inflicted, FIXED v2.4.0) — verifier NLL mis-alignment

`score_continuation` truncated the concatenated ids and then indexed targets
from a *re-encoded* prompt length, so `shifted[rows, y]` threw a broadcast
error whenever the prompt had >1 token. It never fired while BUG-004 was
alive (candidates died earlier and were scored inf). Fix: slice logits rows
`len(ids_p)-1 .. L-2` against targets `ids[len(ids_p) .. L-1]`.

## BUG-007 (self-inflicted, FIXED v2.4.0) — "assert assert" test contract

`tool_run_code` prepended `"assert "` to every test string, but HumanEval-style
callers pass full statements (`"assert f(1) == 2"`) -> `assert assert ...`
SyntaxError, so the test verifier rejected *correct* code. Contract now
normalizes: a leading `"assert "` is stripped before the prefix is added.

## Observation (v2.4) — the sandbox flip-flop also hit git state

Beyond file contents (see earlier observation), a staged index change vanished
between processes and one commit message came out corrupted in `git log` while
the object-store blob read clean seconds later. Countermeasure used for the
framework fix: pure plumbing (hash-object -> temp index -> commit-tree ->
update-ref) + post-push verification against raw.githubusercontent.com, whose
content matched the intended md5 (d9e4ca698f69af20dbad6d9aebf40c59). Trust the
remote, not the sandbox.

## Observation (not a bug) — file-read instability in the dev sandbox

While diagnosing BUG-001, reads of the same file flip-flopped between the corrupted
and the fixed text across processes (verified via md5 + `compile()` polls). We pin
fixes deterministically and re-verify on every load. Worth knowing if you reproduce
BUG-001 in a managed environment.

## Observation (v2.5 research round) — display flip-flop vs byte truth, settled

The push of 2026-12-13 (merge 33f585f) re-raised the question of whether
benchmark_suite.py line 685 is corrupted in the pushed blob. Byte-level
verification settled it:

- local HEAD blob md5 = remote raw md5 = **d9e4ca698f69af20dbad6d9aebf40c59**
- that hash was recorded here (BUG-001) as the md5 of the FIXED content
- substring reads of the same bytes flip between the fixed form
  (`tail = code[match.end():]`) and the corrupted form
  (`tail = codeatch.end():]`) depending on process and read path,
  while md5/sha1 stay constant

Conclusion: the committed and pushed bytes are the FIXED content; the
corruption appears only in some read views (display-layer flip-flop).
Countermeasure for future audits: never trust a single line-oriented read
of this file in the dev sandbox — verify by hashing bytes and comparing
against d9e4ca698f69af20dbad6d9aebf40c59 (fixed) and by repeated
cross-process substring checks, majority + hash together.
