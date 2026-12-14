#!/usr/bin/env python3
"""Probe 2: find working it-security datasets + inspect glaive JSON schema."""
import json
import os
import sys
sys.path.insert(0, "/home/z/my-project/qai-framework")

def load_token():
    return os.environ.get("HF_TOKEN", "")

from huggingface_hub import HfApi, hf_hub_download
api = HfApi(token=load_token())

print("--- cyber candidates ---")
for repo in ["airesearch/whitehat", "Iker/CyberSecurity", "Yukang/cybersec",
             "tevers122/cybersecurity", "mrmars123/cybersecurity",
             "d0rj/cybersecurity", "Prajjwal15/cyber_sec", "LLM-TAX/cyber",
             "ArielUranio/cyber-security", "AmyHembram/cyber-security-dataset"]:
    try:
        info = api.dataset_info(repo)
        files = api.list_repo_files(repo, repo_type="dataset")
        df = [f for f in files if f.endswith((".jsonl", ".parquet", ".json", ".csv"))][:5]
        print(json.dumps({"repo": repo, "ok": True, "files": df}))
    except Exception as e:
        print(json.dumps({"repo": repo, "ok": False, "err": str(e)[:60]}))

print("--- glaive json schema ---")
try:
    p = hf_hub_download("glaiveai/glaive-function-calling",
                        "glaive_function_calling.json", repo_type="dataset")
    raw = open(p).read()
    print("file head:", raw[:300])
    data = json.loads(raw) if raw.strip().startswith("[") or raw.strip().startswith("{") else []
    print("type:", type(data), "len:", len(data) if hasattr(data, "__len__") else "?")
    if isinstance(data, list) and data:
        print("first keys:", list(data[0].keys()) if isinstance(data[0], dict) else data[0][:200])
except Exception as e:
    print("glaive err:", type(e).__name__, str(e)[:120])

print("--- fc-chatml row schema ---")
from qai.streaming import stream_dataset
try:
    for batch in stream_dataset("Locutusque/function-calling-chatml", split="train",
                                batch_size=4, max_samples=4):
        s = batch["batch"][0]
        print("keys:", list(s.keys()))
        print(json.dumps(s, default=str)[:400])
        break
except Exception as e:
    print("fc-chatml err:", type(e).__name__, str(e)[:150])
