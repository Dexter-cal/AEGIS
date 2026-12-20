# AEGIS v2.8.0 — the V9 dictionary-fluency round

Kernel: `henrycalvin/aegis-v9-dictionary-fluency-wider-models` (Kaggle T4,
run completed 2026-12-19, ~11.9h to deadline; graceful time-guard stop
before expert_tool-use). Full report: `artifacts/v9/V9_ROUND_REPORT.json`.

## What was trained

| stream | tokens | target | hit |
| --- | --- | --- | --- |
| chat | 238,189,568 | 240M | yes |
| dictionary (NEW — WordNet-style definitions) | 9,932,800 | 10M | yes |
| code | 59,805,696 | 60M | yes |
| plan | 44,685,312 | 45M | yes (v8 only reached 2.1M) |
| it-security | 29,924,864 | 30M | yes |
| **total** | **382,538,240** | 385M | **99.4%** |

Tokenizer: 32k BPE (`aegis-v5-pretrain`), block 512, batch 24.
Data audits: silently skipped in-kernel (BUG-018, fixed this round).

## Gate results ("no mercy" ledger)

| model | params | held-out ppl | gates | verdict |
| --- | --- | --- | --- | --- |
| core | 70,182,400 | **5.22** (was 32.2) | ppl PASS, coherence PASS, **gsm8k FAIL (-1.0)** | quarantined |
| expert_chat | 23,221,248 | **7.26** (was 88.5) | ppl PASS, coherence PASS, dict-recall PASS | **ACCEPTED, wired into MoE** |
| expert_it-security | 23,221,248 | 1.11 (suspiciously low = memorized) | coherence FAIL (garbage probe) | quarantined |
| expert_plan | 23,221,248 | 4.10 | coherence FAIL (token salad) | quarantined |
| expert_code | 23,221,248 | 9.53 | coherence FAIL (no code structure) | quarantined |
| expert_tool-use | — | — | — | never trained (deadline) |

QAI auto-train (target-percentage + coherence, unattended) validated live:
`TARGETS MET — stopping early` on core and expert_chat.

## Fluency: before vs after (live local probes, same 10 questions)

| metric | v2.7.0 (v3.1 experts) | v2.8.0 (v9 chat wired) |
| --- | --- | --- |
| structurally fluent turns | 2/10 | **10/10** |
| tool-garbage leaks | 6/10 answers | **0/10** |
| arithmetic "17 plus 25" | "…3 inches = 80,000 answer: 300" | **"17 + 25 = 42 (sandbox-verified)"** |
| dictionary probe | collapse | *"generosity means A descriptor that emphasizes partnership or shared passions… Synonyms: shared purpose"* |
| grammar | broken echoes | real English sentences, 1.6–1.9 s/answer |

Remaining honest weakness: **semantic grounding** — grammar is fluent,
meaning still drifts on knowledge questions ("firewall → a system of
communication that responds to different states…"). That is the 23M-param
frontier, not a wiring bug. Next lever: capacity + knowledge-heavy streams
(v10), and experts that actually pass their gates.

## Wiring (v9_bridge.py)

- kernel-exact generation: BPE-32k, temp 0.75, EOS-aware, block 512
- chat-template wrap `user: …\naegis:` + fabricated-turn cut (any inline
  `user:`/`aegis:` marker ends the answer)
- runtime gates before the draft reaches the user: tool-markup refusal,
  role-marker refusal, fluency heuristic (≥6 words, distinct ratio, alpha
  ratio, tri-gram loop check); failing draft falls back to the MoE verifier
- sandbox-math fast path: plain arithmetic computed by `safe_eval`,
  zero language-model draft, PROVE record surfaced in the ThoughtLog
