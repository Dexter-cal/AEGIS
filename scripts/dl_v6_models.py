#!/usr/bin/env python3
"""Download v6 kernel output models from Kaggle (bearer auth)."""
import json
import os
import requests

c = json.load(open("/home/z/my-project/secrets/kaggle.json"))
H = {"Authorization": f"Bearer {c['key']}"}
BASE = "https://www.kaggle.com/api/v1"
SLUGS = {
    "aegis-v6-fluency-math": {
        "core.qmodel": "core.qmodel",
        "chat.qmodel": "chat.qmodel",
        "plan.qmodel": "plan.qmodel",
        "code.qmodel": "code.qmodel",
        "core_tokenizer.json": "core_tokenizer.json",
        "core_report.json": "core_report.json",
        "chat_report.json": "chat_report.json",
        "plan_report.json": "plan_report.json",
        "code_report.json": "code_report.json",
        "V6_ROUND_REPORT.json": "V6_ROUND_REPORT.json",
    },
}
DEST = "/home/z/my-project/aegis/artifacts/v6-kaggle"

for slug, want in SLUGS.items():
    os.makedirs(DEST, exist_ok=True)
    token = None
    while True:
        params = {"userName": c["username"], "kernelSlug": slug}
        if token:
            params["pageToken"] = token
        r = requests.get(f"{BASE}/kernels/output", headers=H, params=params,
                         timeout=120)
        r.raise_for_status()
        j = r.json()
        for f in j.get("files") or []:
            n = f.get("fileName")
            if n in want:
                dest = os.path.join(DEST, want[n])
                if os.path.exists(dest) and os.path.getsize(dest) > 0:
                    print("have", n, flush=True)
                    continue
                d = requests.get(f["url"], stream=True, timeout=900)
                d.raise_for_status()
                with open(dest, "wb") as fh:
                    for ch in d.iter_content(1 << 20):
                        fh.write(ch)
                print("got", n, os.path.getsize(dest), flush=True)
        if j.get("hasNextPageToken") and j.get("nextPageToken"):
            token = j["nextPageToken"]
        else:
            break
print("ALL DONE", flush=True)
