#!/usr/bin/env python3
"""Probe candidate function-calling / tool-use datasets on the Hub (streaming)."""
import json
import os
import sys

def load_token():
    env = "/home/z/my-project/.env"
    if os.path.exists(env):
        for line in open(env):
            if line.startswith("HF_TOKEN="):
                return line.strip().split("=", 1)[1]
    return os.environ.get("HF_TOKEN", "")

from huggingface_hub import HfApi
api = HfApi(token=load_token())

CANDIDATES = [
    "NousResearch/hermes-function-calling-v1",
    "argilla/glaive-function-calling-v2",
    "glaiveai/glaive-function-calling",
    "Jofthomas/hermes-function-calling",
    "interstellarninja/json-mode-agentic",
    "interstellarninja/function-calling-datasets",
    "Nexusflow/ai-function-calling",
    "zishan330/function-calling",
    "Ali-Cpp/ToolBench",
    "ibm/agent-toolbench",
    "mahiatlinux/ToolBench-V2-sharegpt-format",
    "Locutusque/function-calling-chatml",
    "ChrisJohnson111/toolbench1",
    "harborwater/function-calling",
    "HuggingFaceH4/no_robots",           # chat booster
    "HKUST-SAIL/sail_search",            # skip probe
]

def probe(repo):
    try:
        info = api.dataset_info(repo)
        gated = getattr(info, "gated", False)
        size = None
        try:
            files = api.list_repo_files(repo, repo_type="dataset")
            data_files = [f for f in files if f.endswith((".jsonl", ".parquet", ".json", ".csv"))][:8]
        except Exception:
            data_files = []
        return {"repo": repo, "ok": True, "gated": gated, "files": data_files}
    except Exception as e:
        return {"repo": repo, "ok": False, "err": f"{type(e).__name__}: {str(e)[:90]}"}

for c in CANDIDATES:
    r = probe(c)
    print(json.dumps(r))

# also test chat datasets sizes for the chat boost
print("\n--- chat datasets ---")
for c in ["HuggingFaceH4/no_robots", "OpenAssistant/oasst2", "cohere-for-ai/aya_dataset",
          "allenai/ultrafeedback_binarized", "lmsys/lmsys-chat-1m"]:
    r = probe(c)
    print(json.dumps(r))
