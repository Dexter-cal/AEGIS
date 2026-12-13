# AEGIS training-data research (verified live against the Hugging Face Hub)

Research phase — nothing downloaded yet. Every dataset below was checked
against `https://huggingface.co/api/datasets/<id>` on 2026-12-13
(`research/data_catalog.json` = 252 raw candidates,
`research/shortlist.json` = 42/42 verified with license metadata).
Downloads (`dl`) are live counts at verification time.

## 1. Code — bugs, errors, mistake-repair (CODE expert)

| dataset | why it makes AEGIS better | license | gated | dl |
| --- | --- | --- | --- | --- |
| `google-research-datasets/mbpp` | 974 crowd-sourced Python tasks + asserts — already powers our 191 verified templates; keep mining | cc-by-4.0 | no | 481,755 |
| `openai/openai_humaneval` | 164 clean eval tasks — our real benchmark gate | mit | no | 328,404 |
| `SWE-bench/SWE-smith` | 50K synthesized software-engineering instances (bug → repair) — the biggest *mistake-repair* corpus on the Hub | mit | no | 52,807 |
| `SWE-bench/SWE-smith-trajectories` | full agent trajectories on those tasks — teaches *how* to fix, not just what | mit | no | 40,650 |
| `SWE-bench/SWE-bench_Lite` | 300 real repo issue→patch pairs — hardest eval gate | not declared on card | no | 33,108 |
| `m-a-p/CodeFeedback-Filtered-Instruction` | 156K code instructions with feedback incl. correction rounds | apache-2.0 | no | 33,794 |
| `ise-uiuc/Magicoder-Evol-Instruct-110K` | OSS-Instruct: instructions seeded from real GitHub code (many are error-driven) | apache-2.0 | no | 25,791 |
| `rmems/code-review-preference-pairs` | chosen/rejected review pairs → direct fuel for the improver (DPO/GRPO) | apache-2.0 | no | 592 |
| `whitney-ai/code-review-rl` | code-review data for RL-style training | other (check card) | no | 6,762 |
| `open-athena/glm52-datagen-r11-38-stack-pytest-large-v2-traces` | pytest stack-trace repair traces — exactly our `tool_run_code` failure mode | not declared | no | 266 |

## 2. Cybersecurity (IT-SEC expert)

| dataset | why | license | gated | dl |
| --- | --- | --- | --- | --- |
| `Vyber07/cyber-security` | largest open cyber corpus on the Hub (3.2K likes) | apache-2.0 | **auto** (accept gate with Dexter055 token) | 160,401 |
| `witfoo/precinct6-cybersecurity` | cyber-ops knowledge, open | apache-2.0 | no | 17,240 |
| `LANA-CyberSecurity/cvefixes` | CVE → fixing-commit pairs (vulnerability repair curriculum) | other (card) | **manual** | 15,350 |
| `LANA-CyberSecurity/morefixes` | more security-bug fix pairs | other (card) | **manual** | 12,608 |
| `unileon-robotics/malware-samples` | malware family samples — feature/analysis knowledge only (cc-by-nc-sa: research use) | cc-by-nc-sa-4.0 | no | 15,724 |
| `Trendyol/Trendyol-Cybersecurity-Instruction-Tuning-Dataset` | ready-made cyber instruction tuning (Q/A style matches our `ask` lane) | apache-2.0 | no | 5,037 |
| `mjbommar/linux-cve-dossiers` | CVE dossiers for knowledge chunks | not declared | no | 1,644 |

## 3. IT operations (IT-OPS knowledge)

| dataset | why | license | gated | dl |
| --- | --- | --- | --- | --- |
| `mecha-org/linux-command-dataset` | Linux command usage → sysadmin answers | apache-2.0 | no | 2,720 |
| `tasksource/it-support-tickets` | real support-ticket language → troubleshooting style | cc-by-4.0 | no | 1,889 |
| `tmskss/linux-man-pages-tldr-summarized` | man-page/tldr summaries → precise CLI knowledge | not declared | no | 1,393 |
| `missvector/linux-commands` | command explanations | apache-2.0 | no | 1,237 |

## 4. Computer science (knowledge + PLAN)

| dataset | why | license | gated | dl |
| --- | --- | --- | --- | --- |
| `cais/mmlu` | already our MMLU-30 gate; has computer_science subsets | mit | no | 1,008,451 |
| `TIGER-Lab/MMLU-Pro` | harder MCQs — upgrade the knowledge gate when we beat 0.100 | mit | no | 349,686 |
| `CS26/Computer-Science` | CS domain corpus | mit | no | 126,755 |
| `gabrieljimenez/epfl-computer-science-mcqa` | university-level CS MCQ | not declared | no | 265 |

## 5. Books / long-form prose (the word-salad fixer for CHAT)

Our chat expert still word-salads. This is the medicine — long coherent
human prose streamed in big, cheap batches:

| dataset | why | license | gated | dl |
| --- | --- | --- | --- | --- |
| `HuggingFaceFW/fineweb-edu` | educational web prose, streaming-friendly, huge | odc-by | no | 637,787 |
| `Salesforce/wikitext` | classic clean LM corpus | cc-by-sa-3.0/gfdl | no | 3,879,502 |
| `wikimedia/wikipedia` | encyclopedic knowledge prose | cc-by-sa-3.0/gfdl | no | 490,565 |
| `applied-ai-018/pretraining_v1-omega_books` | book-length prose | not declared | no | 614,697 |
| `Beifengdo/Electronic-Books` | books collection | not declared | no | 86,460 |
| `bookcorpus/bookcorpus` | books, but license "unknown" — use only if Gutenberg replaces it | unknown | no | 6,422 |

Non-HF replacement for books (clean license): **Project Gutenberg**
public-domain texts, bulk via mirrors + offline catalogs
(https://www.gutenberg.org/ebooks/offline_catalogs.html,
robot policy https://www.gutenberg.org/policy/robot_access.html).

## 6. Dialogue / chat (CHAT expert)

| dataset | why | license | gated | dl |
| --- | --- | --- | --- | --- |
| `HuggingFaceH4/ultrachat_200k` | 200K multi-turn assistant dialogues | mit | no | 116,845 |
| `HuggingFaceH4/no_robots` | 10K human-written, human-labeled chats (NC license — research OK) | cc-by-nc-4.0 | no | 39,339 |
| `teknium/OpenHermes-2.5` | 1M instructions | not declared on card | no | 24,636 |
| `HuggingFaceTB/everyday-conversations-llama3.1-2k` | small, natural everyday chats — style seed for greeting/small-talk probes | apache-2.0 | no | 3,785 |
| `lmsys/chatbot_arena_conversations` | real user chats + preferences | cc | **auto** | 3,718 |

## 7. Reasoning & planning (PLAN expert + self-questioning curriculum)

| dataset | why | license | gated | dl |
| --- | --- | --- | --- | --- |
| `IFM/Code-Reasoning` | code-domain reasoning chains | apache-2.0 | no | 88,641 |
| `simplescaling/s1K-1.1` | 1K *curated* high-quality reasoning traces — small enough to fully verify | mit | no | 46,390 |
| `FreedomIntelligence/medical-o1-reasoning-SFT` | long self-questioning CoT (structure generalizes beyond medicine) | apache-2.0 | no | 25,106 |
| `open-thoughts/OpenThoughts2-1M` | 1M reasoning traces — subsample | apache-2.0 | no | 5,205 |

## 8. Mistakes & misconceptions (contradiction-engine fuel)

| dataset | why | license | gated | dl |
| --- | --- | --- | --- | --- |
| `Eedi/Eedi-Misconceptions-Graph` | wrong-answer → misconception mappings — direct training pairs for "know what you don't know" | cc-by-4.0 | no | 835 |
| `notrichardren/misconceptions_tf` | false-belief QA pairs (used in hallucination research) | not declared | no | 1,080 |
| `open-misconceptions/miscon-data` | misconception corpus | cc-by-4.0 | no | 419 |

## 9. Networking — honest gap

HF is thin here (best finds: `JudyStar/cisco-mod-sync` 429 dl,
`ndavidson/processed_cisco_sft_phi-3` 65 dl — both tiny). Recommendation:
**build our own networking corpus** from primary sources, which are free
and structured:

- **NVD CVE API 2.0** — https://services.nvd.nist.gov/rest/json/cves/2.0
  (free; optional API key raises rate limits) — structured CVEs with CWE,
  CVSS, descriptions.
- **MITRE ATT&CK STIX** — https://github.com/mitre/cti (STIX 2.0) and
  https://github.com/mitre-attack/attack-stix-data (STIX 2.1) —
  tactic/technique knowledge base.
- **OWASP Cheat Sheet Series** — https://github.com/OWASP/CheatSheetSeries
  (markdown, directly chunkable into knowledge entries).
- **RFCs** — rfc-editor.org plain text (TCP/IP, DNS, HTTP).
- **Stack Exchange data dumps** (CC BY-SA) —
  https://archive.org/download/stackexchange — superuser, serverfault,
  security, unix, networkengineering sites: real-world IT error Q&A at
  scale.

## 10. Proposed data mix for the next training round (v2.5)

| phase | feeds | sources | target |
| --- | --- | --- | --- |
| A — fluency | chat expert (word-salad fix) | fineweb-edu + wikitext + Gutenberg sample, 5K+ docs streamed | held-out ppl ≤ 900 (from 1082) |
| B — knowledge | knowledge index + itsec/chat experts | witfoo + Trendyol + linux-command + it-support-tickets + MMLU-Pro CS | MMLU-30 ≥ 0.30, honesty separation ≥ +0.45 held |
| C — mistakes | code expert + contradiction engine | SWE-smith + stack-trace traces + Eedi misconceptions | framework HumanEval-15 ≥ 2/15; contradiction engine gets misconception pairs |
| D — planning | plan expert | s1K-1.1 (verified subset) + IFM/Code-Reasoning | GSM8K-20 > 0 via step-verified answers |
| E — verification | improver + eval gates | code-review-preference-pairs (DPO), HumanEval/MBPP/SWE-bench_Lite as gates | every absorbed weight must improve a held-out gate |

Gate acceptance needed (one-time, Dexter055 login): `Vyber07/cyber-security`
(auto), `lmsys/chatbot_arena_conversations` (auto), `LANA-CyberSecurity/*`
(manual).
