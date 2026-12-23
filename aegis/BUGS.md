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

## BUG-008 (framework, CRITICAL, FIXED v2.6.0) — KV-cached generation crashes at max_seq_len

**Where:** `qai/techniques/transformer.py`, `TransformerTechnique.generate()` step loop.

**Symptom:** any generation whose total length (prompt + new tokens) reached
`max_seq_len` crashed with

```
IndexError: index -1 is out of bounds for dimension 1 with size 0
```

The cached step forward fed 1 token while the KV cache had grown to
`max_seq_len`; the attention path returned an **empty** logits tensor
`(1, 0, vocab)` and `logits[0, -1, :]` blew up. Deterministic and silent
until the boundary — short prompts (<= ~30 tokens, e.g. our smoke tests)
never hit it, while HumanEval prompts (~113 tokens) crashed every 96-token
completion. This is why HumanEval-164 `no_def_rate` was 1.0 in v2.6.0-a/b.

**Impact:** every long completion since the KV cache feature shipped was
impossible. Also masked behind it: `_RoPE.apply` silently truncated its
precomputed cos/sin table beyond `max_seq_len` (127 vs 126 shape mismatch
when the sliding-window fallback ran).

**Fix applied (two parts):**
1. `generate()` — once `len(generated) > max_seq_len`, the loop falls back to
   the sliding-window recompute path (same as `use_cache=False`) instead of
   the exhausted cache.
2. `_RoPE.apply` — RoPE is analytic: when `position_offset + seq_len` exceeds
   the precomputed table, cos/sin are computed on the fly for the exact
   position range (`getattr(self, "base", 10000.0)` keeps old pickles loadable).

**Verified:** 96-token completion on a 113-token HumanEval prompt now
completes (206 tokens total); 200-token generation on a short prompt works.

**Discovered:** 2026-12-13, during the v2.6.0 benchmark round.

## BUG-009 (self-inflicted, CRITICAL, FIXED v2.6.0) — experts were never consulted

**Where:** `aegis/moe.py`, `AEGISMoE.generate()`.

**Symptom:** `EXPERT_OF` maps domains to *file names* (`"plan" ->
"expert_plan"`), but the candidate gate tested `expert_name in self.experts`
— and `self.experts` is keyed by *domain*. The membership test never
matched, so the router picked an expert, and then the MoE generated with the
core only. Every "MoE" answer since v2 was core-only; the verifier had a
single candidate and the experts were dead weight on disk.

**Fix:** `if top_dom in self.experts and conf >= 0.45:` — the routed expert
now actually generates a candidate and competes in the verifier's NLL
contest (smoke test: plan/code/chat/it-security all win their own domains).

## BUG-010 (self-inflicted, FIXED v2.6.0) — verifier scored the prompt echo

`technique.generate()` returns the FULL text including the echoed prompt.
The verifier scored that whole string as the "continuation": an echoing
candidate got artificially low NLL (prompt text is trivially predictable)
and could beat the domain expert. Fix: `AEGISMoE._strip_echo()` strips the
prompt echo before NLL scoring; completion-style callers (HumanEval) still
receive the full prompt+continuation text they need.

## Observation (v2.6 corpus rounds) — stale dataset IDs on the Hub

`glaiveai2/glaive-function-calling-v2` does not exist (correct: `glaiveai/`);
`NousResearch/hermes-function-calling-v1` stores turns under
`conversations` with `from`/`value` keys (not `messages`/`role`/`content`);
`nuprl/MultiPL-E` is an EVAL harness (test split only, no reference
completions — it cannot be training data); legacy `code_search_net` is no
longer resolvable (no namespace). Dedupe keys built from the first 180 chars
also silently collapse hermes docs (identical system boilerplate at the
head) — sample the tail for the dedupe key.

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

## BUG-011 (environment, CRITICAL for growth rounds, WORKAROUND SHIPPED v2.7.0) — one-shot core training OOM-kills the 4GB sandbox

Training `core` in a single `model.train(docs)` call over the full corpus v3.1
(21,616 docs / 15.09M chars, d_model=192, 3 layers) peaked at ~3.5GB RSS and
was SIGKILLed by the kernel OOM killer (`constraint=CONSTRAINT_NONE`,
`task=python3, anon-rss:3564844kB`). No traceback — the process just
vanishes, which looks like a trainer bug but is an environment limit.

Workaround shipped in `train_core_v31.py`:
- `TransformerTechnique.fit()` only builds the net when `self.net is None`
  (transformer.py:662), so repeated `train()` calls CONTINUE training —
  exploited for incremental passes.
- 3 passes of ~5M chars each (stratified thirds, 2+1+1 epochs), batch_size
  lowered 32 -> 16 (halves the transient `logits` buffer B*T*V), per-pass
  checkpoint save + reload-verify.
- Result: stable ~1.8GB RSS, core ppl 186.31 -> 32.18 (-82.7%).
Lesson for future rounds: never one-shot train anything above ~4M chars in
this sandbox; use incremental passes and watch RSS.

## BUG-013 (critical, FIXED 2026-12-16) — uncommitted kernel-created modules + tokenizers 1.0 API break killed v8 kernel run #1

**Where:** `qai-framework/qai/tokenizers/bpe_fast.py` (the whole file
lived only inside a v7 Kaggle session; commit 828b1d7 later restored it) +
unpinned kernel deps.

**Symptom 1 (missing module):** the first `aegis-v8-gb-scale-fluency`
kernel (pushed 2026-12-15 20:26 UTC) imports
`from qai.tokenizers.bpe_fast import BPETokenizerFast`, but the repo it
clones did not contain the module at clone time — crash minutes after
start, 0-byte output, a full Tesla T4 session wasted while the API kept
reporting "running".

**Symptom 2 (dependency drift):** `pip install tokenizers` (unpinned) now
resolves to `tokenizers 1.0.0`, which removed the classic API —
`encode/encode_batch/decode/get_vocab/get_vocab_size` moved behind
`Tokenizer.compile()` and `trainers`/`train_from_iterator` are gone
entirely. Both `load()` (`_sync_vocab` → `get_vocab`) and `save()`
(`to_str`) broke on a fresh pip resolve, so even with the module restored
the kernel would have crashed a second time.

**Fix applied:**
1. `_compat()` guard in `bpe_fast.py`: 0.x objects pass through; 1.0+
   objects are wrapped via `.compile()` (classic surface restored);
   `get_vocab(with_added_tokens=...)` falls back to the 1.0 signature;
   `save()` serializes from the raw tokenizer (`_tok_raw.to_str()`).
2. Verified against the REAL v7 artifact
   (`artifacts/v7-candidate/core_tokenizer.json`): load → encode → decode
   roundtrip → save → load, 32,768 vocab, `kind`-first wrapper intact.
3. Kernel deps pinned: `tokenizers<1.0`, `datasets<4.0`.

**Lesson (process bug, not just code bug):** anything a kernel session
creates under `qai/` must be committed BEFORE pushing a kernel that
imports it, and a fresh-clone `python -c "import qai"` smoke test must
pass before any long GPU launch. Repos drift; GPUs bill either way.

---

## BUG-015 — @qai.logic deadline kills every tool in threaded servers

**Where:** `qai/core/logic.py`, `_sigalrm_deadline()` used by the `@qai.logic`
decorator whenever a tool declares `max_seconds`.

**Symptom:** ANY tool call executed outside the main interpreter thread
crashed with `ValueError: signal only works in main thread of the main
interpreter`. Every AEGIS tool (`tool_run_code`, `tool_lookup_word`, …)
returns HTTP 500 under FastAPI/uvicorn (threadpool workers), gunicorn
workers, or any background executor. Found live: the AEGIS web `/define`
endpoint failed on its first request, 2026-12-19.

**Why it matters:** the framework's own docs push QAI as server-ready; a
decorator that works only on the main thread silently breaks the entire
tool layer in the standard deployment shape (threaded ASGI servers).

**Root cause:** `_sigalrm_deadline()` called `signal.signal(SIGALRM, ...)`
unconditionally. POSIX forbids signal handlers in non-main threads.

**Fix applied:**
1. `_sigalrm_deadline()` now checks
   `threading.current_thread() is threading.main_thread()`; worker threads
   get the same no-preemption path Windows already used (SIGALRM could
   never have interrupted them anyway), with the post-hoc elapsed check
   still reporting overruns. Main-thread callers keep real preemption.
2. Regression test `tests/test_bug015_threaded_logic.py`: main-thread
   deadline tool, worker-thread tool call, and tool defined+called entirely
   inside a worker thread — all pass.

**Lesson:** deadline enforcement is a thread-dependent capability; any
helper that arms signals must degrade, not crash, when the capability is
missing.

## BUG-018 (framework, CRITICAL for data quality, FIXED 2026-12-20) — `qai.data.quality_report` doesn't exist as importable function

**Where:** `qai/data/__init__.py` (module surface), used by
`aegis/train_v8_kernel.py:audit_with_qai()` and every kernel since.

**Symptom:** `from qai.data import quality_report` raised ImportError.
Every per-source data audit in the v8 and v9 kernels degraded to
`"quality": "audit skipped: ImportError"` (see v9 `pack_manifest.json`
audits array) — **382.5M tokens were packed and trained on with ZERO
quality audits**, while the manifest looked healthy because PII scans
(a different function that DOES exist) still ran.

**Why it matters:** the whole point of QAI's data-tool layer is "clean
and test data before training". A documented data tool that cannot be
imported turns the audit stage into a silent no-op — training data
quality regressions become invisible.

**Root cause:** the docs (and the kernels) use a module-level function
API; the framework only ever had a `DataDataset.quality_report()` METHOD.

**Fix applied:**
1. Module-level `quality_report(data)` exported from `qai.data`,
   accepting exactly what the trainers pass: a DataDataset (delegates),
   a list of text documents (text-aware completeness/uniqueness +
   n_docs/avg_doc_chars), a DataFrame or ndarray (same cell math as the
   method). Unsupported input raises TypeError instead of silently
   returning something.
2. Regression test `tests/test_bug016_quality_report.py`: kernel-exact
   import, text scoring (empty-doc/dup-doc math), Dataset delegation,
   ndarray, and explicit TypeError on garbage.

**Lesson:** an audit helper that fails import is worse than no audit
helper — it produces a green manifest with no audit inside. Kernels
should treat `audit skipped` as a HARD failure, not a note.

## BUG-019 (ops, CRITICAL for rounds, RULE CREATED 2026-12-20) — accepted
weights lived only in the sandbox; the recycle erased them

**Symptom:** after a sandbox recycle, `artifacts/v9/expert_chat.qmodel`
(23.2M params, held-out ppl 7.26, all gates PASS — the single best model
the project has produced) no longer existed anywhere. The MoE silently
fell back to the v3.1-era experts: answers stayed structurally fluent but
degraded to semantic salad on open conversation. Nobody noticed for hours
because the fluency regex still passed.

**Root cause:** three independent failures stacking:
1. `artifacts/**/*.qmodel` is gitignored (right for repo size) — accepted
   weights never reached GitHub.
2. `/tmp` backups mirror the tree but the v9 fetch script copied only
   reports + tokenizer, never the models.
3. Kaggle `/kernels/output` carries the log + small artifacts only — the
   model files were never recoverable from Kaggle after the fact (verified
   2026-12-20: output zip contains reports/tokenizer/manifest, no qmodel).

**Fix / rule:** accepted weights must be (a) fetched into
`aegis/artifacts/<round>/` the same day the kernel completes, AND (b)
uploaded as a private Kaggle dataset (`aegis-accepted-weights`) so any
later round can re-mount them. Until (b) exists for v10, every kernel must
list its accepted models in the round report with byte sizes so absence is
detectable. Also: the MoE now logs a WARNING when a previously-accepted
bridge model is missing instead of silently falling back.

## BUG-020 (agent, FIXED 2026-12-20) — chat path discarded strong evidence

**Symptom:** "what is a firewall?" retrieved 5 chunks (best BM25 match
0.73, networking domain) and then threw them away because the router said
"chat" — the generative path answered with word salad instead of the
verified text it already had in hand.

**Fix:** grounded-first in `agent_v2.ask()`: chat-routed questions with
best >= 0.60 AND a topically-overlapping extractive answer AND a
knowledge-shaped question form (what is / why / how does — with social
patterns like "how are you" excluded first) are answered extractively from
verified chunks with sources. The first version of this fix shipped
topic-mismatched extracts for greetings (fluent structure, wrong topic —
caught by the eval harness, not by the fluency regex); the topical +
knowledge-shaped gates are the lesson.

## BUG-021 (agent, FIXED 2026-12-20) — verifier + retry-loop holes

Three holes found by the v2.9.0 eval harness:
1. Verifier ranked a 3-token degenerate echo above the fluent expert
   (short sequences accumulate less NLL). Fixed: structural penalty
   (<6 words, repetition, role/tool markers) added to verifier scores.
2. Retry loop's ROLE_MARKER only matched `^aegis:` at line start, so
   mid-line fabricated turns passed validation; the guided strategy's
   instruction wrapper could be echoed back verbatim. Fixed: mid-line
   markers rejected; wrapper echoes rejected.
3. Pseudo-code that never parses ("def( string # loop for i in range(")
   shipped as an answer to a code question. Fixed: AST parse gate on
   code-shaped answers (SyntaxError = failed draft).

## BUG-022 (agent, FIXED 2026-12-20) — word ledger ingested phrase fragments as "words"

**Symptom:** 3 ledger atoms like `" is often used where \`relation"` — not
words. WordNet definition text contains backtick-quoted fragments
("(`relationship' is often used where `relation' would serve"); the
vocab-qa parser took the first `'...'` span without word-boundary checks.

**Fix:** parse rule in `word_ledger.build_ledger()`: quoted span must be
a single token (`^[A-Za-z][A-Za-z-]{0,29}$`, no spaces/backticks, bounded
by non-word chars) AND must exist in the 47,876-word dictionary.
Rebuild: 1,523 atoms, 0 junk.

## BUG-023 (test, FIXED 2026-12-20) — test_wrong_fact_is_clipped was flaky

**Symptom:** passed ~50% of runs. The test picked the marker to flip by
iterating a SET (randomized per process): sometimes `discouraged ->
recommended` (real polarity flip), sometimes `strongly -> weakly`
(intensity word — polarity unchanged, correctly nothing clipped).

**Fix:** test now requires the flip to actually reverse `polarity_of()`
and replaces on word boundaries (`\b`). 3 consecutive full runs green.

## BUG-024 (metric, FIXED 2026-12-20) — corpus corroboration 0.0 was a blind measurement, not a fact

**Symptom:** all 3 active brains reported `corpus_corroboration_rate`
0.0 — read as "no fact corroborated". Root cause: the brains studied
e-ink / biology sources; the reference corpus is IT-security. The exam
facts were being checked against a knowledge base that never contained
their topics, AND the study text was never persisted to check against.

**Fix (two-sided honesty):**
1. `learnbrain` persists `study_corpus.jsonl` per brain at merge time.
2. `contradictions_v3.cross_corroborate_brains()` reports BOTH numbers:
   `own_study` (internal consistency: exam facts drawn from real studied
   text) and `main_corpus` (external agreement), with `refs` labeled.
Old brains keep `own_study: null` — disclosed, not faked.

## BUG-025 (environment, recurring) — sandbox recycle wipes the Python env

Every fresh session: torch + qai deps gone (kaggle.json survived in
/tmp backup but site-packages did not). Restore: `pip install torch
--index-url https://download.pytorch.org/whl/cpu`, then
`pip install -r qai-framework/requirements.txt`; qai imports via
PYTHONPATH (no setup.py in repo root). Cost: ~2 min, must happen before
any probe or training run.

## BUG-028 (framework/kernel, FIXED 2026-12-20) — in-kernel data audits still IndexError after the BUG-018 fix

**Symptom:** V9_ROUND_REPORT.json (v10 rounds 2 and 3) shows every audit as
`"quality": "audit skipped: IndexError"` — the same silent no-op BUG-018
fixed on 2026-12-20 (module-level `quality_report` export). The fix made the
function importable, but the kernels CALL it wrong: they build
`qai.Dataset.from_arrays(np.array([len(t) for t in texts]), np.zeros(...))`
— a degenerate 1-column float array of document LENGTHS as "features" —
and `quality_report` raises IndexError on that input. 645M+ tokens of
v9+v10 training data shipped with the audit line present but empty.

**Fix (train_v10_chat_kernel.py, kernel-side):** audits no longer route
through the degenerate Dataset construction. Statistics (mean/median/p90
chars, mean word-unique-ratio) are computed directly in `audit_with_qai()`;
PII scanning still uses the framework (`qai.security.detect_pii`) because
that path works. The report now reads
`"quality": "audited: n=400 mean_chars=812 unique_ratio=0.71"` instead of
a silent skip. Regression test: `test_bug028_audit.py` asserts the audit
dict carries real numbers, not "skipped".

**Lesson:** a "fixed" framework bug whose only caller is kernel-embedded
code needs the KERNEL side patched too, not just the export.

## BUG-029 (gate, FIXED 2026-12-20) — coherence heuristic passed semantic garbage: it-security ACCEPTED on gibberish

**Symptom:** v10 round-3 accepted expert_it-security (held-out ppl 1.14)
whose own probe answer was `"a: 0\n\nI made a to ignore:\nA: The farm was a
return {'.\na:\na:\"Susence analyzed analyzed was the main err today."` —
obvious token salad. The coherence gate passed it because the heuristic
measures only STRUCTURE (>=6 words, >=4 distinct, alpha_ratio, trigram
repeat<0.45) and the salad happens to be structurally clean. v9 caught the
same failure mode only because a human read the probe; the gate itself
never protected against it.

**Fix (train_v10_chat_kernel.py + train_v10_kernel.py, kernel-side):**
`coherence_score(text, prompt=None)` gains two hard signals:
1. `semantic_overlap(prompt, answer)` — fraction of the probe's content
   words (>=4 letters, stopwords removed) that reappear in the answer.
   Knowledge probes (overlap >= 0 computable) with an 8+-word answer and
   ZERO overlap now FAIL: an answer about a firewall that shares no word
   with "how does a firewall filter traffic" is not an answer.
2. `role_leak` — any inline `user:/aegis:/assistant:/system:` marker
   anywhere in the continuation fails the draft (the v2.9.0 fabricated-turn
   fix, now part of the gate instead of a downstream sanitizer).

Both are recorded per-probe in the round report (`semantic_overlap`,
`role_leak` fields) so the "no mercy" ledger stays auditable. Honest note:
this gate is topical-overlap only — it cannot catch a fluent answer about
the wrong thing; that needs the micro-quiz + dict-recall lanes (v2.9.1).

**Regression test:** `test_bug029_coherence.py` — the round-3 it-security
salad now FAILS against its own probe prompt; a real firewall answer
PASSES; greeting probes without a knowledge shape are exempt (overlap -1).

## BUG-030: learnbrain.py clip stage referenced `report` before it existed
**Symptom:** every local `LearnBrain.learn()` call died with
`UnboundLocalError: cannot access local variable 'report'` inside the
stage-3.5 contradiction-clip block (and again inside its own except
handler). Net effect: the learning-time contradiction clipper NEVER ran
in the live local pipeline — the law only ever fired inside the Kaggle
kernels (which carry their own copy, the 274–340 clip_events/expert).
**Fix:** `report` is created before the clip stage; the clip evidence is
re-attached after the training-loop `report` reassignment, so
`contradiction_clip` survives into the final report.
**Status:** fixed 2026-12-22, first exercised by the TLS study round
(`artifacts/learnbrain_tls_run.json`).

## BUG-031: word_ledger rebuild clobbered live-model (micro-quiz) evidence
**Symptom:** every `word_ledger.py` rebuild recomputed the ledger from
only two sources (vocab-qa + brain exams) and OVERWROTE the file,
silently destroying the third evidence family — the micro-quiz
write-backs from `microquiz._write_back_evidence()`. The live model's
verdicts ("does the model itself know this atom?") were erased on every
rebuild, and micro-quiz-only atoms vanished entirely. Discovered while
wiring the spaced-repetition upgrade: the 2026-12-21 quiz evidence had
already been lost to an earlier rebuild and had to be replayed from
`microquiz_report.json`.
**Fix:** `build_ledger()` now MERGES the prior ledger back in — every
non-recomputable evidence key survives a rebuild, and micro-quiz-only
atoms keep their identity card. Also added true spaced repetition:
`REP_INTERVALS` (mastery >= 0.5 -> re-probe after 7 days, >= 0.25 ->
3 days, else 1 day), `is_due()` reading dates from last_probed AND from
evidence keys that embed one (e.g. `micro-quiz:2026-12-21`), and
`spaced_feed()` now puts DUE atoms first in the v11 study queue.
**Regression test:** `test_word_ledger.py::test_bug031_rebuild_preserves_live_evidence`
+ `test_spaced_repetition_intervals` — 7/7 PASS.
**Status:** fixed 2026-12-22.

## BUG-032: synapse skip path never wrote back hypothesis status
**Symptom:** `synapse.test_hypothesis()` returns `{"ok": False}` for
hypotheses whose role neighborhood has < 4 study sentences, but neither
the batch tester nor the engine updated the hypothesis record — 23
"untestable" rows kept the status `analogy hypothesis — untested`
forever, so every future batch re-sampled them, wasted time re-skipping
them, and the ledger never showed a fully-resolved state.
**Fix:** `scripts/synapse_mark_untestable.py` sweeps the bridges file
once with the same <4-study-sentence gate and stamps honest statuses
(`not testable: only N study sentences`). Combined with three batch
runs (seeds 42/77/101), the ledger is now FULLY resolved: 70/70
hypotheses — 14 CONFIRMED transfers (gains +18%..+45%), 33 honest
no-transfer, 23 not testable. Also hardened `synapse_batch_test.py` to
flush statuses after every completed hypothesis so a timeout can no
longer lose a partially-tested batch.
**Status:** fixed 2026-12-22.

## BUG-033: QAI transformer technique never seeds train()/init — learn-brain gates flipped run-to-run
**Symptom:** the SAME `LearnBrain.learn()` call on the same synthetic
topic passed all gates (12/12 tests) in one process and failed 7 tests
in the next, with no code change. The flip sat exactly at the marginal
gate boundary (win_rate 3/8 = 0.375 vs the 0.40 threshold; ppl ratio
near its line).
**Root cause (framework):** `qai.Trainer` seeds (`torch.manual_seed`,
`trainer.py`), but the transformer technique's causal-LM path does NOT
route through it — `Transformer.__init__` builds the network with an
unseeded global RNG, and inside `techniques/transformer.py` the only
`torch.manual_seed` call sits in **generate()** (sampling), never in
`__init__`/`train()`. So every `qai.build(...).train(...)` round drew a
fresh random init; learnbrain's own `RandomState(42)` only pinned the
DATA split, not the weights. Marginal gates therefore measured init
luck as much as learning.
**Fix (AEGIS side, thin wrapper — framework stays untouched):**
`learnbrain.seeded_build(hp, epochs)` pins CPU threads (bit-stable
reductions) and calls `torch.manual_seed(LEARN_SEED)` +
`np.random.seed(LEARN_SEED)` BEFORE every build. Brain and control
share ONE seed deliberately: identical init + identical architecture =
the gate now measures exactly what the topic DATA taught (paired
experiment), not init luck. Proof: `test_learnbrain.py` 12/12 PASS
three consecutive runs.
**Framework debt (honest note):** the proper fix belongs in
`Technique.train`/`Transformer.__init__` — accept a `seed` param and
seed init + training. Deferred to a dedicated QAI round so this round
cannot silently change every framework consumer's behavior.
**Framework debt PAID 2026-12-23:** `Transformer.__init__` now accepts
`seed: Optional[int] = None` and seeds BOTH weight init (in
`_build_model`, right before `_TransformerLM` construction) and the
training run (in `fit()`: batch shuffling + dropout masks). Backward
compatible: `seed=None` keeps the historical fresh-random-init behavior.
Proof: 4 new tests in `qai-framework/tests/test_transformer.py::TestSeedReproducibility`
(same seed → bit-identical init AND training; different seed → different
init; None → still random) — full transformer suite 31/31 PASS;
`learnbrain.seeded_build()` now ALSO passes the native `seed=LEARN_SEED`
(belt-and-suspenders alongside its global-RNG pinning) and
`test_learnbrain.py` holds 12/12. Default behavior of every existing
consumer is unchanged (they never passed seed).
**Status:** fixed 2026-12-22 (AEGIS side), `test_learnbrain.py` stable;
framework-side fixed 2026-12-23, `test_transformer.py` 31/31.

## BUG-034: cross-verification only counted exact 6-grams — every brain's cross_verified_rate pinned at 0.0
**Symptom:** every learn-brain report showed `cross_verified_rate: 0.0`
and the corroboration table showed 0 cross-brain corroboration, even for
brains trained on 2+ sources that clearly restate the same facts.
**Root cause:** `_cross_verify()` required a shared EXACT 6-gram substring
in >=2 sources. Two sources stating the same fact in different wording
("Use TLS 1.3 for all transport." vs "Deploy TLS 1.3 on every
connection.") share no 6-gram, so no fact ever got the cross-verified
label. Same failure class as BUG-027 (contradiction marker pairs too
strict) — exact-match gates silently zero out recall.
**Fix:** two-tier verification. Tier 1 (unchanged): exact shared 6-gram.
Tier 2 (fuzzy, order-free): a source corroborates a fact when >=4 of the
fact's stemmed content words (stopwords can never count) appear in it AND
that covers >=50% of the fact's content vocabulary; >=2 distinct sources
must agree. Light stemming folds plurals (connections->connection) so
re-wording doesn't hide the match.
**Proof:** 3 new tests in `test_learnbrain.py` — paraphrase across two
sources is caught by fuzzy and missed by strict-only; stopword-heavy
boilerplate does NOT corroborate; one matching source is NOT enough.
Suite 15/15 PASS.
**Status:** fixed 2026-12-23.

## BUG-035: extractor admitted nav/CTA/marketing boilerplate — study streams and quizzes polluted
**Symptom:** the first phishing round (NCSC + Kaspersky + phishing.org)
kept only 88 sentences and quiz items came out as "Secure Your Early
Bird Rate Now --> Platform + Pricing", "Filter by: Filter by: Mac",
"Platform Overview Join 70,000+ Organizations...". The gates correctly
failed the brain (hit_rate 0.071 = control), but the waste was
avoidable: pure marketing/nav text was training.
**Root cause:** extract_sentences() filtered only on length + dedup.
Website chrome (menus, CTAs, footers) passes both.
**Fix:** `_looks_like_prose()` gate in extract_sentences: blocklist
regex for nav/CTA/footer patterns (early bird, filter by, privacy
policy, subscribe, download now, ...), no CTA punctuation (`-->`,
`|`), >=8 words, <3 ALL-CAPS words. Honest accounting added:
`dropped_boilerplate` + 8 examples kept in every extract report.
**Deliberate scope note:** "sign in"/"login" are NOT in the blocklist —
the first draft had them and it killed every legitimate anti-phishing
sentence ("fake login page"); short nav items are already removed by
SENT_MIN=60.
**Proof:** phishing round re-run on 4 dense vendor knowledge bases:
kept 88 -> 814 sentences (9x real prose), 27 boilerplate dropped,
quiz prefixes now real content ("The Phishing Kit Phishing kits have
become more modular..."). Suite test_extract_sentences_drops_boilerplate
PASS (16/16).
**Status:** fixed 2026-12-23.

## BUG-036: HTML entities leaked into study streams ("target&#39;s")
**Symptom:** quiz target text contained `&#39;` fragments; entity
garbage fragments the tokenizer vocab.
**Root cause:** _strip_html only handled &nbsp; and &amp; by hand.
**Fix:** `html.unescape()` over the whole text after tag stripping
(after, so escaped `&lt;script&gt;` cannot become live script blocks).
**Status:** fixed 2026-12-23.
