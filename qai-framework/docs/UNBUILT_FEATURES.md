# QAI Framework — Implementation Status

> **Status: ALL 108 spec sections implemented. Focus list EMPTY since v1.8.13.**
>
> This file was previously the "unbuilt features" tracker. All 11 items
> that were tracked here have been resolved. This file is now kept as
> a historical record only.
>
> For what the framework CAN do, see:
> - [Module Registry](MODULE_REGISTRY.md) — complete A–Z of all modules
> - [Task Manual](guides/README.md) — navigate by what you want to do
> - [User Manual](USER_MANUAL.md) — full API reference (5400+ lines)
> - [Undocumented Features](UNDOCUMENTED_FEATURES.md) — catalog of
>   previously undocumented features (now documented there)
>
> **There are no remaining unbuilt features.** All 108 spec sections
> are implemented. The only items not built are 5 advanced browser UI
> features (WebRTC, WebGL, Web Speech API) that are correctly tracked
> in the [ROADMAP](ROADMAP.md) as future planned work.

---

## Historical Record (all resolved)

All 11 focus-list items were resolved between v1.8.3 and v1.8.13.
The details are preserved in the [CHANGELOG](../CHANGELOG.md) under
each version. A summary:

1. **Bundle logic.py signing** — resolved v1.8.3 (logic.py covered by HMAC)
2. **Distillation loss** — resolved v1.8.5 (canonical Hinton KL in distillation_v2)
3. **Structured pruning** — resolved v1.8.6 (real neuron removal + rebuild)
4. **Bayesian optimizer** — resolved v1.8.7 (real GP + EI engine)
5. **GPU conv2d numpy fallback** — resolved v1.8.8 (real vectorized cross-correlation)
6. **GGUF format** — resolved v1.8.9 (one canonical reader/writer)
7. **OAuth callback** — resolved v1.8.10 (built-in localhost listener)
8. **EXL2 export** — resolved v1.8.11 (honest refusal without exllamav2)
9. **Runtime hinges** — resolved v1.8.13 (lazy import + [WHAT]/[WHY]/[FIX])
10. **FAISS consolidation** — resolved v1.8.13 (one implementation)
11. **Time budget** — resolved v1.8.13 (SIGALRM enforcement)

## Verification method

1. `grep` the `qai/` tree for `NotImplementedError`, `TODO`, `stub`,
   `placeholder` — every hit is triaged: real gap → this list; false
   positive (abstract base class, HTML attribute) → ignored.
2. Module-coverage check: every module is searched across all docs.
3. Any item fixed is noted in the [CHANGELOG](../CHANGELOG.md).
