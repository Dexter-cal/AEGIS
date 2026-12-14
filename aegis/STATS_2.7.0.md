# AEGIS 2.7.0 — EXPERT GROWTH round: full stats

## Training corpus v3.1

- docs: **23,495** (v3.0: 16,003) — 16,345,229 chars (v3.0: 9.7M)
- retrieval chunks: 38,162, router samples: 6,733
- patch sources: hermes +2019, glaive +1, fc-chatml +0, json-agentic +0, no_robots +2422, oasst2 +405, precinct6 +0, mitre-qa +0, dattaraj +214, cybernative +318, gsm8k-fresh +2113
- math training window: rows 0..7300 of gsm8k train (benchmark holdout 7300+ NEVER trained on)

  - chat: 5,598 docs, 4,099,956 chars
  - code: 6,926 docs, 2,835,824 chars
  - it-security: 733 docs, 1,046,703 chars
  - plan: 7,770 docs, 4,330,091 chars
  - tool-use: 2,468 docs, 4,032,655 chars

## Models (per-domain held-out perplexity, lower=better)

| model | params | params@2.6 | ppl 2.6 -> 2.7 | delta | train_s | tests |
|---|---|---|---|---|---|---|
| core | 3,637,440 | 3,637,440 | 186.31 -> 32.18 | 82.7% | 1154 | - |
| expert_code | 2,846,880 | 1,932,288 | 35.67 -> 22.38 | 37.3% | 1043 | HumanEval-40 0/40 |
| expert_chat | 3,637,440 | 1,932,288 | 260.84 -> 88.53 | 66.1% | 1847 | rep-ratio 0.083 |
| expert_plan | 2,846,880 | 2,130,048 | 86.21 -> 40.04 | 53.6% | 2007 | GSM8K holdout 0/16 |
| expert_tool-use | 2,846,880 | 1,375,488 | 353.61 -> 5.15 | 98.5% | 1530 | tool-structure 0.60 |
| expert_it-security | 2,846,880 | 1,932,288 | 812.87 -> 62.5 | 92.3% | 374 | rep-ratio 0.212 |

- TOTAL parameters: **18,662,400** (2.6.0: 12,939,840)

## MoE-level benchmark (2.7.0 recorded)
- real HumanEval-164: pass@1 0.0 (0/164), no-def rate 0.8049
- suite HumanEval-15: 0.06666666666666667
- suite MMLU-30: 0.1
- suite GSM8K-20: 0.0
- REAL GSM8K holdout (offset 7300+): 0.0
- decision probes: 4/5 known / 3/3 unknown-safe, separation 0.8
