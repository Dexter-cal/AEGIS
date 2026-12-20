# AEGIS v2.9.0 — the learning-safety + micro-learning round

Kaggle kernel: **v10 queued** (`aegis-v10-capacity-knowledge`, blocked by
Kaggle "Maximum batch GPU session count of 2"; auto-retry armed, job 580957).
Local eval: `artifacts/probe_20261220_v290.json`.

## What was built (Henry's "Go" list)

| feature | file | proof |
| --- | --- | --- |
| Learning-time contradiction clipper v3 ("if wrong, clip that weight out") | `contradictions_v3.py` | planted-lie test: 4/12 wrong claims CLIPPED before training, 0 false clips on 300 clean sentences; wrong-side loses on trust-weighted evidence (curated 3.0 > docs 2.0 > web 1.0); clip_log.jsonl |
| Word-atom mastery ledger ("small things matter") | `word_ledger.py` | 1,526 atoms: morphology + collocations + synonym ties + mastery score; brain-exam write-back; spaced study feed `vocab_feed_next.jsonl` for the next training round |
| Micro-quiz gate | probe `[B]` | 16 spaced-feed words: **2.94/3 avg, 16/16 answered** with real WordNet-style definitions (was: word salad on definition probes) |
| Persistent retry knob `attempts=N` | `persistent.py` + `agent_v2.ask_persistent` | 6 escalating strategies (direct→evidence→warm→guided→shelf→consistency); code answers now AST-syntax-gated; honest "not sure + what I tried" fallback |
| Cross-brain corroboration | `contradictions_v3.cross_corroborate_brains` | every active brain carries `corpus_corroboration_rate` in the registry (currently 0.0 — honest zero; the 3 quiz-gated brains' facts are 6-gram checked against the whole clean corpus) |
| Synapse scale-up | `synapse.py` | 502 concepts, 600 bridges, 68 original hypotheses scored pre/post query |

## Did the model get better? The honest ledger

**The SYSTEM got measurably better (receipts above). The weights did not —
and one thing got worse before it gets better.**

### The v9 chat weights were lost in a sandbox recycle
- Root cause chain: `.qmodel` files are gitignored → never reached GitHub;
  not copied to `/tmp` backups; Kaggle kernel output carries reports +
  tokenizer but NOT model files. The 09:02 "10/10 fluency" baseline ran on
  those lost weights; every run after the recycle fell back to the v3-era
  MoE (v3.1 experts), which produce structurally-valid English but
  semantically salad on open conversation.
- Fix in place: v10 kernel now REBUILDS expert_chat with the proven v9
  recipe (dialogue-first + dictionary), **first in expert order** so a late
  cancellation still ships the conversational model. New rule recorded:
  accepted weights must be fetched into the project tree AND uploaded as a
  Kaggle dataset the same day.

### Wiring fixes this round (all verified against the failing probes)

| bug | before | after |
| --- | --- | --- |
| chat path threw away strong BM25 evidence | "what is a firewall?" → word salad despite 5 chunks / best 0.73 | grounded extractive answer, 124 words, correct content, sources listed |
| verifier NLL bias for tiny drafts | 3-token degenerate echo scored "perfect" (ratio 1.0) and beat the fluent expert | structural penalty: <6 words / repeated / role / tool markup drafts lose |
| fabricated-turn leak | "...the world? aegis: oh! aegis: i am well." shipped to the user | answer cut at first inline user:/aegis:/assistant: marker + trailing bare role word |
| tool-schema JSON leak | `{"name": "get_random_joke"...` in chat answers | cut for every non-tool-use winner |
| retry loop accepted mid-line role leak | nonsense draft with `aegis:` passed the loop | ROLE_MARKER catches mid-line markers; strategy-wrapper echoes rejected |
| guided strategy echo | answer echoed "answer this question clearly..." | wrapper echo rejected → next strategy tried |
| pseudo-code accepted | "def( string # loop for i in range(" shipped as an answer | AST parse gate on code-shaped answers; SyntaxError = failed draft |

### Where the model stands right now (same 10 probes, local, post-fixes)

| probe | answer quality | mechanism |
| --- | --- | --- |
| identity | correct, provenance-cited | curated fact store |
| math "17 plus 25" | "42 (sandbox-verified)" | sandbox fast path |
| what is a firewall | correct, grounded, sourced | NEW grounded-first + topical gate |
| 16/16 word definitions | WordNet-style, correct | dictionary + word-ledger path |
| hard/novel questions | honest "not sure + what I tried" | retry loop |
| greetings / small talk / humor | structurally clean but **semantically weak (v3.1-era)** | awaiting v10 chat rebuild |

The fluency regex says 10/10; the honest read is: **grounded knowledge and
micro-learning are genuinely good; open conversation is the one remaining
hole, and it is a weights hole, not a wiring hole.** v10 (chat-first) closes
it; strict gates decide who ships, as always.
