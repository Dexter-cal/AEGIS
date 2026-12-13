"""Retry 401/missed dataset IDs WITH the HF token from .env, plus alternates.

No data is downloaded; only Hub API metadata. Appends nothing — writes
aegis/research/data_gaps_verify_retry.json.
"""
import json
import os
import time
import urllib.request

OUT = "/home/z/my-project/aegis/research/data_gaps_verify_retry.json"

RETRY = [
    "iamtarun/code_instructions_122k",
    "moonshotai/KodCode-Light-RL-10K",
    "dijksterhuis/planbench",
    "tasksource/planbench",
    "google/natural-plan",
    "google-research-datasets/natural-plan",
    "osunlp/AgentInstruct",
    "xlang-ai/ToolBench",
    "google-research-datasets/jfleg",
    "lt-asset/nl2bash",
    "m-a-p/CodeI/O",
    "bigcode/self-oss-instruct-sc2",
    "BEE-spoke-data/fineweb-edu-mini-multiple-langs",
]


def load_token():
    path = "/home/z/my-project/.env"
    if not os.path.exists(path):
        return None
    for line in open(path):
        line = line.strip()
        if line.startswith("HF_TOKEN="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
        if line.startswith("HUGGING_FACE_HUB_TOKEN="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    return None


def check(ds_id, token):
    url = f"https://huggingface.co/api/datasets/{ds_id}"
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "aegis-research/2.4",
            **({"Authorization": f"Bearer {token}"} if token else {}),
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            d = json.load(r)
        card = d.get("cardData") or {}
        lic = card.get("license")
        if isinstance(lic, list):
            lic = ",".join(lic)
        return {"id": ds_id, "ok": True, "gated": d.get("gated", False),
                "downloads": d.get("downloads", 0),
                "license": lic or "not declared"}
    except urllib.error.HTTPError as e:
        return {"id": ds_id, "ok": False, "err": f"HTTP {e.code}"}
    except Exception as e:  # noqa: BLE001
        return {"id": ds_id, "ok": False, "err": f"{type(e).__name__}"}


def main():
    token = load_token()
    print("token loaded:", bool(token))
    out = []
    for ds in RETRY:
        res = check(ds, token)
        out.append(res)
        if res["ok"]:
            print(f"OK    {ds:55s} dl={res['downloads']:>9,} gated={res['gated']} lic={res['license']}")
        else:
            print(f"MISS  {ds:55s} {res.get('err')}")
        time.sleep(0.5)
    with open(OUT, "w") as f:
        json.dump({"verified_at": time.strftime("%Y-%m-%d"), "results": out}, f, indent=2)
    n_ok = sum(1 for r in out if r["ok"])
    print(f"\n{n_ok}/{len(out)} verified with auth -> {OUT}")


if __name__ == "__main__":
    main()
