"""Verify NEW candidate datasets (gaps found in the v2.5 audit) against the
Hugging Face Hub API. Writes aegis/research/data_gaps_verify.json.

Research-only script: no data is downloaded, only /api/datasets/<id> metadata.
"""
import json
import time
import urllib.request

OUT = "/home/z/my-project/aegis/research/data_gaps_verify.json"

GROUPS = {
    "multi_lang_code": [
        "deepmind/code_contests",
        "codeparrot/apps",
        "nuprl/MultiPL-E",
        "bigcode/the-stack-v2",
        "codeparrot/github-code",
        "code_search_net",
        "iamtarun/code_instructions_122k",
        "Fsoft-AIC/the-vault",
    ],
    "test_driven_loop_fuel": [
        "nvidia/OpenCodeReasoning",
        "moonshotai/KodCode-Light-RL-10K",
    ],
    "math_logic_planning": [
        "openai/gsm8k",
        "meta-math/MetaMathQA",
        "microsoft/orca-math-word-problems-200k",
        "EleutherAI/hendrycks_math",
        "lucasmccabe/logiqa",
        "tasksource/proofwriter",
        "tasksource/clutrr",
        "dijksterhuis/planbench",
        "google/natural-plan",
        "google-research-datasets/natural-plan",
        "tau/commonsense_qa",
        "ChilleD/StrategyQA",
    ],
    "nli_contradiction_factcheck": [
        "nyu-mll/multi_nli",
        "stanfordnlp/snli",
        "fever/fever",
        "copenlu/fever_gold_evidence",
        "tals/vitaminc",
        "pietrolesci/nli_fever",
    ],
    "tool_use_agent_traces": [
        "NousResearch/hermes-function-calling-v1",
        "Salesforce/xlam-function-calling-60k",
        "glaiveai/glaive-function-calling-v2",
        "osunlp/AgentInstruct",
        "ToolBench/ToolBench",
    ],
    "fluency_writing": [
        "google-research-datasets/jfleg",
        "grammarly/coedit",
        "liweili/c4_200m",
        "google-research-datasets/paws",
        "CohereForAI/aya_dataset",
    ],
    "sql_shell_devops": [
        "b-mc2/sql-create-context",
        "gretelai/synthetic_text_to_sql",
        "lt-asset/nl2bash",
    ],
    "knowledge_linking": [
        "hotpotqa/hotpot_qa",
        "conceptnet5/conceptnet5",
    ],
    "preference_verifier": [
        "HuggingFaceH4/ultrafeedback_binarized",
        "nvidia/HelpSteer2",
        "OpenAssistant/oasst2",
    ],
}


def check(ds_id):
    url = f"https://huggingface.co/api/datasets/{ds_id}"
    req = urllib.request.Request(url, headers={"User-Agent": "aegis-research/2.4"})
    for attempt in (1, 2):
        try:
            with urllib.request.urlopen(req, timeout=15) as r:
                d = json.load(r)
            card = d.get("cardData") or {}
            lic = card.get("license")
            if isinstance(lic, list):
                lic = ",".join(lic)
            return {
                "id": ds_id,
                "ok": True,
                "gated": d.get("gated", False),
                "downloads": d.get("downloads", 0),
                "likes": d.get("likes", 0),
                "license": lic or "not declared",
            }
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return {"id": ds_id, "ok": False, "err": "404 not found"}
            err = f"HTTP {e.code}"
        except Exception as e:  # noqa: BLE001
            err = f"{type(e).__name__}: {e}"
        time.sleep(1.5)
    return {"id": ds_id, "ok": False, "err": err}


def main():
    results = {}
    n_ok = 0
    total = 0
    for group, ids in GROUPS.items():
        results[group] = []
        for ds in ids:
            total += 1
            res = check(ds)
            results[group].append(res)
            if res["ok"]:
                n_ok += 1
                dl = res["downloads"]
                gate = res["gated"]
                lic = res["license"]
                print(f"OK    {group:28s} {ds:55s} dl={dl:>9,} gated={gate} lic={lic}")
            else:
                print(f"MISS  {group:28s} {ds:55s} {res.get('err')}")
    with open(OUT, "w") as f:
        json.dump({"verified_at": time.strftime("%Y-%m-%d"), "n_ok": n_ok,
                   "n_total": total, "groups": results}, f, indent=2)
    print(f"\n{n_ok}/{total} verified -> {OUT}")


if __name__ == "__main__":
    main()
