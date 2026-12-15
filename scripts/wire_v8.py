#!/usr/bin/env python3
"""
wire_v8 — pull the v8 GB-scale kernel output and wire it into AEGIS.

Steps (merge-on-proof, per Henry's rules):
  1. fetch kernel output file listing (paginated)
  2. download the fresh v8 artifacts (round report + 6 qmodels + tokenizer)
  3. STRICT GATE CHECK: a model ships only if V8_ROUND_REPORT.json says
     accepted=true for it (ppl gate + coherence gate [+ task gates])
  4. accepted artifacts -> aegis/artifacts/v8-kaggle/ (+ WeightsMemory-style
     promotion record), else they stay quarantined in v8-quarantine/
  5. restart the local server and run greeting probes, print PASS/FAIL

Usage: python3 scripts/wire_v8.py [--kernel-slug aegis-v8-gb-scale-fluency]
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import urllib.parse

import requests

ROOT = "/home/z/my-project"
CREDS = os.path.join(ROOT, "secrets", "kaggle.json")
BASE = "https://www.kaggle.com/api/v1"
SLUG = sys.argv[sys.argv.index("--kernel-slug") + 1] if "--kernel-slug" in sys.argv \
    else "aegis-v8-gb-scale-fluency"
USER = json.load(open(CREDS))["username"]

FRESH = ["V8_ROUND_REPORT.json", "core.qmodel", "core_tokenizer.json",
         "expert_chat.qmodel", "expert_plan.qmodel", "expert_code.qmodel",
         "expert_tool-use.qmodel", "expert_it-security.qmodel"]

def hdr():
    return {"Authorization": f"Bearer {json.load(open(CREDS))['key']}"}

def list_output_files():
    files, tok = [], None
    for _ in range(30):
        params = {"userName": USER, "kernelSlug": SLUG, "pageSize": 200}
        if tok:
            params["pageToken"] = tok
        r = requests.get(f"{BASE}/kernels/output", headers=hdr(), params=params,
                         timeout=120)
        body = r.json()
        files.extend(body.get("files") or [])
        tok = body.get("nextPageTokenNullable") or body.get("nextPageToken")
        if not tok or not body.get("hasNextPageToken"):
            break
        time.sleep(0.4)
    return files

def pick_fresh(files):
    """The kernel saves fresh artifacts at the repo root of /kaggle/working;
    older repo files also appear (cloned tree) — keep only path-tail matches
    that are NOT inside artifacts/ or releases/ or showcase/."""
    out = {}
    for f in files:
        url = f.get("urlNullable") or ""
        path = urllib.parse.unquote(url)
        if "/artifacts/" in path or "/releases/" in path or "/showcase/" in path \
                or "/qai-framework/" in path or "/corpus" in path:
            continue
        for tail in FRESH:
            if path.rstrip().endswith("/" + tail) or path.rstrip().endswith(tail):
                # prefer the SHALLOWEST match (fewest path segments)
                segs = path.split("/")
                if tail not in out or len(segs) < out[tail][1]:
                    out[tail] = (url, len(segs))
    return {k: v[0] for k, v in out.items()}

def download(url: str, dest: str) -> int:
    r = requests.get(url, timeout=600)
    with open(dest, "wb") as fh:
        fh.write(r.content)
    return len(r.content)

def main() -> int:
    print(f"[wire] kernel: {USER}/{SLUG}")
    st = requests.get(f"{BASE}/kernels/status", headers=hdr(),
                      params={"userName": USER, "kernelSlug": SLUG}, timeout=60).json()
    print(f"[wire] status: {st.get('status')}")
    if st.get("status") != "complete":
        print("[wire] kernel not complete — nothing to wire yet")
        return 1

    files = list_output_files()
    print(f"[wire] output files: {len(files)}")
    targets = pick_fresh(files)
    missing = [f for f in FRESH if f.endswith("ROUND_REPORT.json") and f not in targets]
    if not targets or ("V8_ROUND_REPORT.json" not in targets):
        print("[wire] no fresh round report found — kernel may have crashed "
              "before saving anything")
        return 1

    tmp = "/tmp/v8wire"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp, exist_ok=True)
    sizes = {}
    for name, url in targets.items():
        sizes[name] = download(url, os.path.join(tmp, name))
        print(f"[wire]  {name}: {sizes[name]:,} bytes")

    rep = json.load(open(os.path.join(tmp, "V8_ROUND_REPORT.json")))
    models = rep.get("models", {})
    accepted, rejected = [], []
    for name, r in models.items():
        artifact = f"{name}.qmodel"
        if artifact in sizes and r.get("accepted"):
            accepted.append((name, r.get("heldout_ppl_final")))
        else:
            rejected.append((name, r.get("heldout_ppl_final"),
                             {k: v.get("pass") for k, v in
                              (r.get("gates") or {}).items()}))
    print(f"[wire] GATES -> accepted: {accepted}")
    print(f"[wire]          rejected: {rejected}")

    dest_dir = os.path.join(ROOT, "aegis", "artifacts", "v8-kaggle")
    quar_dir = os.path.join(ROOT, "aegis", "artifacts", "v8-quarantine")
    if accepted:
        os.makedirs(dest_dir, exist_ok=True)
        for name, _ in accepted:
            for suffix in (".qmodel", "_report.json"):
                src = os.path.join(tmp, f"{name}{suffix}")
                if os.path.exists(src):
                    shutil.copy2(src, os.path.join(dest_dir, f"{name}{suffix}"))
        for fn in ("core_tokenizer.json", "V8_ROUND_REPORT.json",
                   "pack_manifest.json"):
            if os.path.exists(os.path.join(tmp, fn)):
                shutil.copy2(os.path.join(tmp, fn), os.path.join(dest_dir, fn))
        # promotion record (WeightsMemory-style provenance)
        with open(os.path.join(dest_dir, "promotion_record.json"), "w") as f:
            json.dump({"promoted_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                       "kernel": SLUG, "accepted": accepted,
                       "rejected": [r[0] for r in rejected],
                       "round_report": {n: {"ppl": r.get("heldout_ppl_final"),
                                             "variant": r.get("variant")}
                                         for n, r in models.items()}}, f, indent=2)
        print(f"[wire] PROMOTED {len(accepted)} models -> {dest_dir}")
    if rejected:
        os.makedirs(quar_dir, exist_ok=True)
        for name, _ppl, gates in rejected:
            artifact = f"{name}.qmodel"
            if artifact in sizes:
                shutil.copy2(os.path.join(tmp, artifact),
                             os.path.join(quar_dir, artifact))
        print(f"[wire] quarantined rejected models -> {quar_dir}")

    # restart the server so the brain picks up the new generation
    subprocess.run(["pkill", "-f", "aegis-web/server.py"], check=False)
    time.sleep(2)
    subprocess.Popen(["python3", "server.py"], cwd=os.path.join(ROOT, "aegis-web"),
                     stdout=open("server.log", "ab"), stderr=subprocess.STDOUT,
                     start_new_session=True)
    time.sleep(14)
    for _ in range(10):
        try:
            s = requests.get("http://localhost:3000/api/status", timeout=8).json()
            if s.get("ready"):
                print(f"[wire] server ready: experts {s.get('experts_loaded')}")
                break
        except Exception:
            pass
        time.sleep(4)
    for probe_q in ["hello, who are you?", "what is sql injection?",
                    "can you greet my friend John?"]:
        try:
            a = requests.post("http://localhost:3000/api/chat", timeout=90,
                              json={"message": probe_q, "mode": "chat"}).json()
            print(f"[probe] {probe_q!r} -> {a.get('answer','')[:160]!r}")
        except Exception as e:
            print(f"[probe] {probe_q!r} failed: {e}")
    return 0

if __name__ == "__main__":
    sys.exit(main())
