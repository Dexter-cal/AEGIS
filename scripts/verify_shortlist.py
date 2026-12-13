#!/usr/bin/env python3
"""Verify the AEGIS shortlist: full metadata (license, gated, size hint, tasks)
for each shortlisted dataset, merged into aegis/research/data_catalog.json."""
import json
import os
import time
import urllib.parse
import urllib.request

ROOT = "/home/z/my-project"
CAT = os.path.join(ROOT, "aegis", "research", "data_catalog.json")
OUT = os.path.join(ROOT, "aegis", "research", "shortlist.json")

SHORTLIST = {
    "code": [
        "ise-uiuc/Magicoder-Evol-Instruct-110K",
        "m-a-p/CodeFeedback-Filtered-Instruction",
        "google-research-datasets/mbpp",
        "openai/openai_humaneval",
        "SWE-bench/SWE-bench_Lite",
        "SWE-bench/SWE-smith",
        "SWE-bench/SWE-smith-trajectories",
        "whitney-ai/code-review-rl",
        "rmems/code-review-preference-pairs",
        "open-athena/glm52-datagen-r11-38-stack-pytest-large-v2-traces",
    ],
    "cybersecurity": [
        "Vyber07/cyber-security",
        "witfoo/precinct6-cybersecurity",
        "Trendyol/Trendyol-Cybersecurity-Instruction-Tuning-Dataset",
        "LANA-CyberSecurity/cvefixes",
        "LANA-CyberSecurity/morefixes",
        "unileon-robotics/malware-samples",
    ],
    "it_ops": [
        "mecha-org/linux-command-dataset",
        "tasksource/it-support-tickets",
        "tmskss/linux-man-pages-tldr-summarized",
        "missvector/linux-commands",
    ],
    "computer_science": [
        "CS26/Computer-Science",
        "cais/mmlu",
        "TIGER-Lab/MMLU-Pro",
        "gabrieljimenez/epfl-computer-science-mcqa",
    ],
    "books_longtext": [
        "HuggingFaceFW/fineweb-edu",
        "applied-ai-018/pretraining_v1-omega_books",
        "Beifengdo/Electronic-Books",
        "wikimedia/wikipedia",
        "Salesforce/wikitext",
        "bookcorpus/bookcorpus",
    ],
    "dialogue_chat": [
        "HuggingFaceTB/everyday-conversations-llama3.1-2k",
        "HuggingFaceH4/no_robots",
        "HuggingFaceH4/ultrachat_200k",
        "teknium/OpenHermes-2.5",
        "lmsys/chatbot_arena_conversations",
    ],
    "reasoning_planning": [
        "FreedomIntelligence/medical-o1-reasoning-SFT",
        "IFM/Code-Reasoning",
        "simplescaling/s1K-1.1",
        "open-thoughts/OpenThoughts2-1M",
    ],
    "misconceptions": [
        "Eedi/Eedi-Misconceptions-Graph",
        "open-misconceptions/miscon-data",
        "notrichardren/misconceptions_tf",
    ],
}


def api(path):
    url = "https://huggingface.co" + path
    req = urllib.request.Request(url, headers={"User-Agent": "aegis-research/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.loads(r.read().decode())
    except Exception as e:  # noqa: BLE001
        return {"ERROR": str(e)}


def main():
    results = {}
    for dom, ids in SHORTLIST.items():
        print(f"[{dom}]")
        for did in ids:
            info = api("/api/datasets/" + urllib.parse.quote(did))
            time.sleep(0.35)
            if info and "ERROR" not in info and info.get("id"):
                card = info.get("cardData") or {}
                tags = info.get("tags") or []
                results[did] = {
                    "domain": dom,
                    "license": card.get("license"),
                    "gated": info.get("gated"),
                    "downloads": info.get("downloads"),
                    "likes": info.get("likes"),
                    "lastModified": info.get("lastModified"),
                    "tasks": [t.split(":", 1)[1] for t in tags if t.startswith("task_categories:")][:3],
                    "size_hint": next((t.split(":", 1)[1] for t in tags if t.startswith("size_category:")), None),
                    "verified": True,
                }
                r = results[did]
                print(f"  OK   {did:<58} lic={str(r['license']):<24} gated={str(r['gated']):<6} dl={r['downloads']}")
            else:
                results[did] = {"domain": dom, "verified": False, "error": (info or {}).get("ERROR", "404/not found")}
                print(f"  FAIL {did}  ({results[did]['error'][:60]})")

    with open(OUT, "w") as f:
        json.dump({"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "datasets": results}, f, indent=2)
    ok = sum(1 for v in results.values() if v.get("verified"))
    print(f"\nverified {ok}/{len(results)} -> {OUT}")


if __name__ == "__main__":
    main()
