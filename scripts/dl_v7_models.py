#!/usr/bin/env python3
"""Download v7 kernel output artifacts (qmodels + reports + tokenizer)."""
import json
import os
import requests

c = json.load(open("/home/z/my-project/secrets/kaggle.json"))
H = {"Authorization": f"Bearer {c['key']}"}
BASE = "https://www.kaggle.com/api/v1"
SLUG = "aegis-v7-pretrain-curriculum"
DEST = "/home/z/my-project/aegis/artifacts/v7-candidate"
os.makedirs(DEST, exist_ok=True)

names = ["core.qmodel", "expert_chat.qmodel", "expert_plan.qmodel",
         "expert_code.qmodel", "expert_tool-use.qmodel",
         "expert_it-security.qmodel", "core_tokenizer.json",
         "V7_ROUND_REPORT.json"]

token = None
got = []
while True:
    params = {"userName": c["username"], "kernelSlug": SLUG}
    if token:
        params["pageToken"] = token
    r = requests.get(f"{BASE}/kernels/output", headers=H, params=params, timeout=120)
    r.raise_for_status()
    j = r.json()
    for f in j.get("files") or []:
        n = f.get("fileName")
        if n in names:
            dest = os.path.join(DEST, n)
            if os.path.exists(dest) and os.path.getsize(dest) > 0:
                got.append((n, "cached"))
                continue
            d = requests.get(f["url"], stream=True, timeout=900)
            d.raise_for_status()
            with open(dest, "wb") as fh:
                for ch in d.iter_content(1 << 20):
                    fh.write(ch)
            got.append((n, os.path.getsize(dest)))
    if j.get("hasNextPageToken") and j.get("nextPageToken"):
        token = j["nextPageToken"]
    else:
        break

for n, s in got:
    print(f"{n}: {s}")
print("DONE")
