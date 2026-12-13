#!/usr/bin/env python3
"""AEGIS research phase: discover + verify training datasets on the Hugging Face Hub.

Live-queries the HF Hub API, aggregates candidates per AEGIS domain, verifies
existence + metadata, writes aegis/research/data_catalog.json, prints a summary.
No dataset files are downloaded here — research only.
"""
import json
import os
import time
import urllib.parse
import urllib.request

ROOT = "/home/z/my-project"
OUT = os.path.join(ROOT, "aegis", "research", "data_catalog.json")

DOMAINS = {
    "code_bugs_errors": {
        "role": "bug-fixing dialogues, stack traces, debugging -> CODE expert + error-repair curriculum",
        "terms": ["bug fix code", "stack trace", "code debugging", "code error correction", "code review"],
    },
    "software_engineering": {
        "role": "repo-level issue->patch pairs -> hardest CODE curriculum",
        "terms": ["swe-bench", "software engineering issues"],
    },
    "it_ops": {
        "role": "sysadmin / troubleshooting / CLI Q&A -> IT-OPS knowledge",
        "terms": ["IT support", "troubleshooting", "linux", "sysadmin"],
    },
    "computer_science": {
        "role": "CS theory, algorithms, exams -> knowledge + PLAN",
        "terms": ["computer science", "algorithms", "data structures"],
    },
    "networking": {
        "role": "networking concepts & configuration -> IT-SEC/OPS knowledge",
        "terms": ["computer networking", "cisco", "TCP IP networking"],
    },
    "cybersecurity": {
        "role": "threats, malware, intrusion, vulnerabilities -> IT-SEC expert",
        "terms": ["cybersecurity", "malware", "phishing", "network intrusion detection", "vulnerability"],
    },
    "books_longtext": {
        "role": "long-form prose -> fluent chat generation (the word-salad fixer)",
        "terms": ["books", "gutenberg", "fineweb", "stories"],
    },
    "dialogue_chat": {
        "role": "multi-turn assistant dialogues -> CHAT expert",
        "terms": ["instruction tuning", "assistant chat", "conversation"],
    },
    "reasoning_planning": {
        "role": "step-by-step reasoning, self-correction, planning -> PLAN expert + self-questioning curriculum",
        "terms": ["chain of thought", "self correction", "reasoning", "planning"],
    },
    "misconceptions_mistakes": {
        "role": "common mistakes & misconceptions -> contradiction-engine fuel",
        "terms": ["misconception", "common mistakes", "error analysis"],
    },
}

KNOWN = [
    "princeton-nlp/SWE-bench", "princeton-nlp/SWE-bench_Lite", "princeton-nlp/SWE-bench_Verified",
    "openai/openai_humaneval", "google-research-datasets/mbpp",
    "ise-uiuc/Magicoder-Evol-Instruct-110K", "m-a-p/CodeFeedback-Filtered-Instruction",
    "cais/mmlu", "TIGER-Lab/MMLU-Pro",
    "HuggingFaceFW/fineweb-edu", "HuggingFaceH4/ultrachat_200k", "HuggingFaceH4/no_robots",
    "teknium/OpenHermes-2.5", "bookcorpus/bookcorpus",
    "simplescaling/s1K-1.1", "open-thoughts/OpenThoughts2-1M",
    "wikimedia/wikipedia", "Salesforce/wikitext", "fka/awesome-chatgpt-prompts",
]


def hf_token():
    for var in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_API_TOKEN"):
        v = os.environ.get(var)
        if v:
            return v
    env = os.path.join(ROOT, ".env")
    if os.path.exists(env):
        for line in open(env):
            if "=" in line and line.split("=")[0].strip() in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
                return line.split("=", 1)[1].strip().strip('"\'')
    tok = os.path.expanduser("~/.cache/huggingface/token")
    if os.path.exists(tok):
        t = open(tok).read().strip()
        if t:
            return t
    return None


TOKEN = hf_token()
HDRS = {"User-Agent": "aegis-research/1.0"}
if TOKEN:
    HDRS["Authorization"] = "Bearer " + TOKEN


def api(path, params=None, retries=2):
    url = "https://huggingface.co" + path
    if params:
        url += "?" + urllib.parse.urlencode(params)
    last_err = None
    for i in range(retries + 1):
        try:
            req = urllib.request.Request(url, headers=HDRS)
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.loads(r.read().decode())
        except Exception as e:  # noqa: BLE001
            last_err = e
            if "429" in str(e):
                time.sleep(3 + 2 * i)
            else:
                time.sleep(1)
    print("  ! api failed:", url[:110], "|", last_err)
    return None


def brief(d):
    card = d.get("cardData") if isinstance(d.get("cardData"), dict) else {}
    return {
        "downloads": d.get("downloads"),
        "likes": d.get("likes"),
        "gated": d.get("gated"),
        "lastModified": d.get("lastModified"),
        "license": card.get("license"),
        "size_hint": next((t for t in (d.get("tags") or []) if "size_category" in t), None),
    }


def main():
    found = {}
    for dom, cfg in DOMAINS.items():
        print(f"[{dom}] searching ...")
        for term in cfg["terms"]:
            res = api("/api/datasets", {"search": term, "limit": 8,
                                        "sort": "downloads", "direction": -1})
            time.sleep(0.4)
            if not res:
                continue
            for d in res:
                did = d.get("id")
                if not did or "/" not in did:
                    continue
                e = found.setdefault(did, {"brief": brief(d), "domains": set(), "terms": set()})
                e["domains"].add(dom)
                e["terms"].add(term)
        print(f"  total candidates: {len(found)}")

    print("verifying known-candidates ...")
    for did in KNOWN:
        info = api("/api/datasets/" + did)
        time.sleep(0.3)
        if info and info.get("id"):
            e = found.setdefault(did, {"brief": brief(info), "domains": set(), "terms": set()})
            e["terms"].add("known-list")
        else:
            found.pop(did, None)
            print("  MISSING/404:", did)

    out = {
        "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
        "authenticated": bool(TOKEN),
        "note": "metadata only, nothing downloaded; verified live against huggingface.co API",
        "datasets": [],
    }
    for did, e in found.items():
        row = {"id": did, "domains": sorted(e["domains"]), "matched_terms": sorted(e["terms"])}
        row.update(e["brief"])
        out["datasets"].append(row)
    out["datasets"].sort(key=lambda x: -(x["downloads"] or 0))

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(out, f, indent=2)
    print("saved", OUT, "| datasets:", len(out["datasets"]))

    by_dom = {}
    for r in out["datasets"]:
        for dom in r["domains"]:
            by_dom.setdefault(dom, []).append(r)
    for dom in DOMAINS:
        rows = by_dom.get(dom, [])
        print(f"\n== {dom} ({len(rows)}) ==")
        for r in rows[:9]:
            print(f"  {r['id']:<58} dl={str(r['downloads']):>9} likes={str(r['likes']):>5} "
                  f"gated={str(r['gated']):<5} lic={r['license']}")


if __name__ == "__main__":
    main()
