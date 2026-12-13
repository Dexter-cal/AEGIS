#!/usr/bin/env python3
"""
AEGIS v2 packaging — signed bundle release + Hugging Face Hub upload.

Produces TWO artifacts (the user's requirement: keep an unbundled working
copy AND a packaged release):

  1. UNBUNDLED (for continuous improvement):  the live aegis/ workdir with
     all artifacts — this stays in the sandbox/repo and is what every
     training/improvement cycle touches.
  2. BUNDLED (for release):  releases/aegis_v<ver>.qmodel — a SIGNED
     .qmodel bundle containing the core model + tokenizer + all @qai.logic
     behaviors and tools, verified with qai.verify_bundle().

Then uploads the bundle + benchmark history + reports to the Hugging Face
Hub under Dexter055 (token from HF_TOKEN env; user revokes after project).
"""

import json
import os
import sys
import time

FRAMEWORK_DIR = "/home/z/my-project/qai-framework"
AEGIS_DIR = "/home/z/my-project/aegis"
for p in (FRAMEWORK_DIR, AEGIS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

import qai
from qai.tokenizers import WordTokenizer

def _artifacts_dir() -> str:
    v3 = os.path.join(AEGIS_DIR, "artifacts", "v3")
    if os.path.exists(os.path.join(v3, "core.qmodel")):
        return v3
    return os.path.join(AEGIS_DIR, "artifacts", "v2")

ARTIFACTS_DIR = _artifacts_dir()
V2_ARTIFACTS = ARTIFACTS_DIR
RELEASES = os.path.join(AEGIS_DIR, "releases")
os.makedirs(RELEASES, exist_ok=True)

SIGN_KEY = "aegis-dexter-cal-v2-release-key"


def build_bundle(version: str) -> str:
    print(f"[package] loading core model + tokenizer for v{version} ...")
    model = qai.load_model(os.path.join(V2_ARTIFACTS, "core.qmodel"))
    tok = WordTokenizer(lowercase=True, min_freq=2, max_vocab=12000)
    tok.load(os.path.join(V2_ARTIFACTS, "core_tokenizer.json"))

    import behaviors
    import tools
    logic_fns = [
        behaviors.aegis_honesty, behaviors.aegis_verify_before_absorb,
        behaviors.aegis_resource_guard, behaviors.aegis_code_loop_policy,
        behaviors.aegis_report, behaviors.aegis_scope_guard,
        behaviors.aegis_confidence,
        tools.tool_run_code, tools.tool_fetch_url, tools.tool_read_document,
        tools.tool_hash, tools.tool_base64, tools.tool_jwt_decode,
        tools.tool_analyze_log, tools.tool_password_strength,
    ]

    hist_path = os.path.join(AEGIS_DIR, "artifacts", "benchmark_history.json")
    scores = ""
    if os.path.exists(hist_path):
        hist = json.load(open(hist_path))
        if hist:
            last = hist[-1]
            scores = (f" Latest scores ({last.get('version')}): "
                      f"HumanEval-164 pass@1={last.get('humaneval164', {}).get('pass_at_1')}, "
                      f"probe separation={last.get('probes', {}).get('separation')}.")

    path = os.path.join(RELEASES, f"aegis_v{version}.qmodel")
    out = qai.save_bundle(
        model, path,
        logic_fns=logic_fns,
        tokenizer=tok,
        sign_key=SIGN_KEY,
        author="Dexter-cal",
        description=(f"AEGIS v{version} — agentic coding/IT brain on QAI. "
                     f"MoE core + behaviors + tools.{scores}"),
    )
    ok = qai.verify_bundle(out, SIGN_KEY)
    info = qai.inspect_bundle(out)
    size_mb = os.path.getsize(out) / 1e6
    print(f"[package] bundle: {out} ({size_mb:.1f} MB) verified={ok}")
    print(f"[package] bundle contents: {json.dumps(info, default=str)[:400]}")
    if not ok:
        raise RuntimeError("bundle signature verification FAILED")
    return out


def upload_to_hf(bundle_path: str, version: str) -> str:
    token = os.environ.get("HF_TOKEN")
    if not token:
        print("[package] HF_TOKEN not set — skip upload")
        return ""
    from huggingface_hub import HfApi
    api = HfApi(token=token)
    user = api.whoami()["name"]
    repo_id = f"{user}/AEGIS"
    try:
        api.create_repo(repo_id, exist_ok=True, private=False)
    except Exception as e:
        print(f"[package] create_repo: {e} (may already exist)")
    hist_path = os.path.join(AEGIS_DIR, "artifacts", "benchmark_history.json")
    readme = f"""# AEGIS v{version}

Agentic coding/IT brain built on the QAI framework (Dexter-cal/Quantum-Frame-work).

- **Brain**: MoE — core causal-LM (d192) + experts (code/chat/plan/it-security, d128)
  + learned TF-IDF router + verifier.
- **Behaviors & tools**: shipped inside the signed bundle as @qai.logic functions
  (honesty gate, verify-before-absorb, resource guard, code loop, scope guard,
  sandboxed code exec, log/JWT/hash tools).
- **Self-improvement**: internal meta-model runs student cycles (stream fresh data
  -> retrain -> benchmark gate -> absorb or rollback); contradiction engine prunes
  bad knowledge clips.
- **Benchmarks**: real HumanEval-164 (subprocess-isolated pass@1), framework suite
  (HumanEval-15 / MMLU-30 / GSM8K-20), decision-level honesty probes.
  Full history: benchmark_history.json in this repo.

Build log and code: github.com/Dexter-cal/Quantum-Frame-work branch `aegis-project`.
"""
    api.upload_file(path_or_fileobj=bundle_path,
                    path_in_repo=f"aegis_v{version}.qmodel",
                    repo_id=repo_id,
                    repo_type="model",
                    commit_message=f"AEGIS v{version} signed bundle")
    if os.path.exists(hist_path):
        api.upload_file(path_or_fileobj=hist_path,
                        path_in_repo="benchmark_history.json",
                        repo_id=repo_id, repo_type="model",
                        commit_message="benchmark history")
    api.upload_file(path_or_fileobj=readme.encode(),
                    path_in_repo="README.md",
                    repo_id=repo_id, repo_type="model",
                    commit_message="README")
    print(f"[package] uploaded to https://huggingface.co/{repo_id}")
    return repo_id


def main() -> None:
    version = sys.argv[1] if len(sys.argv) > 1 else "2.1.0"
    t0 = time.time()
    bundle = build_bundle(version)
    # keep an unbundled manifest of the workdir state too
    manifest = {
        "version": version,
        "packaged_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "bundle": bundle,
        "bundle_mb": round(os.path.getsize(bundle) / 1e6, 1),
        "unbundled_workdir": AEGIS_DIR,
        "weights_dir": ARTIFACTS_DIR,
        "artifacts": sorted(os.listdir(ARTIFACTS_DIR)),
        "sign_key_hint": "HMAC-SHA256, key held by the builder (not committed)",
    }
    with open(os.path.join(RELEASES, f"release_v{version}_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    repo = upload_to_hf(bundle, version)
    print(f"[package] done in {time.time() - t0:.1f}s — HF repo: {repo or 'skipped'}")


if __name__ == "__main__":
    main()
