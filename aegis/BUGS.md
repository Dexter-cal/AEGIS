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

## BUG-011 (medium, FIXED locally 2026-12-16) — `create_server(transport=...)` raises TypeError

**Where:** `qai/mcp/__init__.py` → `create_server()` forwarding `**kwargs` into `MCPServer.__init__()`.

**Symptom:** every doc that mentions MCP (`docs/guides/AGENTS_MCP.md`, the
tutorial) shows `qai.mcp.create_server(transport="stdio")` as the canonical
way to start a server. `MCPServer.__init__` has never accepted a `transport`
kwarg, so the documented one-liner dies with
`TypeError: MCPServer.__init__() got an unexpected keyword argument 'transport'`.

**Fix applied (local working copy):** `create_server()` now takes
`transport: Optional[str]` explicitly, validates it (`None | "stdio" | "http"`),
stores it on the server, and a companion `serve(server)` helper dispatches:
`stdio → server.stdio_serve()`, `http → server.build_http_app().run(...)`.
Verified: `create_server(transport="stdio")` now constructs cleanly and the
built-in registry registers 9 reference tools in one call.

**Upstream:** needs push to Dexter-cal/Quantum-Frame-work (git token expired
in this sandbox; see note below).

## Observation (2026-12-16) — Kaggle REST v1 param drift (external, not QAI)

`scripts/kgctl.py` had to be patched: `/kernels/list` now requires `user`
(was `userName`), while `/kernels/status` still requires `userName`.
`/kernels/push` and `/kernels/get` reject the legacy `ID: {userName, kernelSlug}`
payload entirely ("Invalid value for 'ID'"). Push works only through the new
kaggle CLI metadata-file flow (env `KAGGLE_API_TOKEN=<KGAT_ token>` +
`kaggle kernels push -p <dir>`). Any automation still using the old payloads
will 400. kgctl.py updated accordingly for list; push path added to notes.

## BUG-012 (low, FIXED locally 2026-12-16) — `serialize_tools(list_tools())` TypeError

**Where:** `qai/tools_runtime.py` → `serialize_tools()`.

**Symptom:** `list_tools()` returns NAMES (strings) — the registry's own
canonical listing API — but `serialize_tools(tools)` assumes every entry is a
callable and passes it straight to `inspect.signature` / `getattr(fn,
"_qai_tool")`. The most natural bundling flow,
`serialize_tools(list_tools())`, therefore dies with
`TypeError: 'run_code' is not a callable object`.

**Fix applied (local working copy):** `serialize_tools()` now resolves string
entries through the registry (`_TOOLS[name].fn`), ships name-only definitions
(deserialized registries with no `fn`) verbatim, and raises a CLEAR
`TypeError("... is neither a callable nor a registered tool name")` for
anything else. Verified with the 8 real AEGIS tools: ship file written
(9,879 bytes), round-trips through `deserialize_tools`.

**Upstream:** needs push to Dexter-cal/Quantum-Frame-work (with BUG-011).
