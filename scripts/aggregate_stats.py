#!/usr/bin/env python3
"""Aggregate the full AEGIS 2.7.0 stats table (params, ppl deltas, tests,
benchmarks, corpus) -> artifacts/STATS_2.7.0.md + JSON."""
import json
import os
import sys

AEGIS_DIR = "/home/z/my-project/aegis"
ART = os.path.join(AEGIS_DIR, "artifacts", "v3")

BASE = {  # 2.6.0 baseline
    "core": 186.31, "expert_code": 35.67, "expert_chat": 260.84,
    "expert_plan": 86.21, "expert_tool-use": 353.61,
    "expert_it-security": 812.87,
}
OLD_PARAMS = {"core": 3637440, "expert_code": 1932288, "expert_chat": 1932288,
              "expert_plan": 2130048, "expert_tool-use": 1375488,
              "expert_it-security": 1932288}


def main():
    lines = ["# AEGIS 2.7.0 — EXPERT GROWTH round: full stats", ""]
    stats = {"round": "2.7.0-expert-growth"}

    # corpus
    man = json.load(open(os.path.join(AEGIS_DIR, "corpus",
                                      "v3_1_manifest.json")))
    lines += ["## Training corpus v3.1", "",
              f"- docs: **{man['docs']:,}** (v3.0: 16,003) — "
              f"{man['total_chars']:,} chars (v3.0: 9.7M)",
              f"- retrieval chunks: {man['retrieval_chunks']:,}, "
              f"router samples: {man['router_samples']:,}",
              "- patch sources: " + ", ".join(
                  f"{k} +{v}" for k, v in man["patch_sources"].items()),
              "- math training window: rows 0..7300 of gsm8k train "
              "(benchmark holdout 7300+ NEVER trained on)", ""]
    for d, c in sorted(man["chars_by_domain"].items()):
        lines.append(f"  - {d}: {man['docs_by_domain'][d]:,} docs, {c:,} chars")
    stats["corpus"] = {k: man[k] for k in ("docs", "total_chars",
                                           "retrieval_chunks",
                                           "router_samples")}

    # models
    lines += ["", "## Models (per-domain held-out perplexity, lower=better)",
              "", "| model | params | params@2.6 | ppl 2.6 -> 2.7 | delta |"
              " train_s | tests |", "|---|---|---|---|---|---|---|"]
    tot_new = tot_old = 0
    models = {}
    for name in ["core", "expert_code", "expert_chat", "expert_plan",
                 "expert_tool-use", "expert_it-security"]:
        rp = os.path.join(ART, f"{name}_report.json")
        if not os.path.exists(rp):
            continue
        r = json.load(open(rp))
        ppl, base = r["heldout_perplexity"], BASE.get(name)
        delta = f"{(base - ppl) / base * 100:.1f}%" if base else "-"
        tot_new += r.get("params", 0)
        tot_old += OLD_PARAMS.get(name, 0)
        tests = r.get("tests", {})
        tstr = []
        if "gsm8k_holdout" in tests:
            t = tests["gsm8k_holdout"]
            tstr.append(f"GSM8K holdout {t.get('correct', 0)}/{t.get('n', 0)}")
        if "humaneval_40" in tests:
            t = tests["humaneval_40"]
            tstr.append(f"HumanEval-40 {t.get('passed', 0)}/{t.get('n', 0)}")
        if "tool_structure" in tests:
            t = tests["tool_structure"]
            tstr.append(f"tool-structure {t.get('rate', 0):.2f}")
        if "probes" in tests:
            tstr.append(f"rep-ratio {tests['probes'].get('repetition_ratio_avg', '-')}")
        lines.append(f"| {name} | {r.get('params', 0):,} | "
                     f"{OLD_PARAMS.get(name, 0):,} | {base} -> {ppl} | "
                     f"{delta} | {r.get('train_seconds', 0):.0f} | "
                     f"{'; '.join(tstr) or '-'} |")
        models[name] = {"params": r.get("params"), "ppl": ppl,
                        "baseline_ppl": base, "ppl_delta_pct": r.get("ppl_delta_pct"),
                        "tests": tests, "config": r.get("config")}
    lines += ["", f"- TOTAL parameters: **{tot_new:,}** (2.6.0: {tot_old:,})"]
    stats["models"] = models
    stats["total_params"] = tot_new
    stats["total_params_260"] = tot_old

    # framework benchmark history (MoE-level)
    hist_path = os.path.join(AEGIS_DIR, "artifacts", "benchmark_history.json")
    if os.path.exists(hist_path):
        h = json.load(open(hist_path))
        if h:
            last = h[-1]
            fs = last.get("framework_suite", {})
            he = last.get("humaneval164", {})
            lines += ["", "## MoE-level benchmark (2.7.0 recorded)",
                      f"- real HumanEval-164: pass@1 "
                      f"{he.get('pass_at_1')} "
                      f"({he.get('n_passed', 0)}/{he.get('n_run', 0)}), "
                      f"no-def rate {he.get('no_def_rate')}",
                      f"- suite HumanEval-15: {fs.get('humaneval', {}).get('accuracy')}",
                      f"- suite MMLU-30: {fs.get('mmlu', {}).get('accuracy')}",
                      f"- suite GSM8K-20: {fs.get('gsm8k', {}).get('accuracy')}",
                      f"- REAL GSM8K holdout (offset 7300+): "
                      f"{last.get('real_gsm8k_holdout', {}).get('accuracy')}",
                      f"- decision probes: {last.get('probes', {}).get('known_answered')} "
                      f"known / {last.get('probes', {}).get('unknown_safe')} "
                      f"unknown-safe, separation "
                      f"{last.get('probes', {}).get('separation')}"]
            stats["last_bench"] = {
                "version": last.get("version"),
                "humaneval164": he,
                "framework_suite": fs,
                "real_gsm8k": last.get("real_gsm8k_holdout", {}).get("accuracy"),
                "probes": last.get("probes")}

    with open(os.path.join(ART, "STATS_2.7.0.json"), "w") as f:
        json.dump(stats, f, indent=2)
    with open(os.path.join(AEGIS_DIR, "STATS_2.7.0.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("\nsaved -> aegis/STATS_2.7.0.md + artifacts/v3/STATS_2.7.0.json")


if __name__ == "__main__":
    main()
