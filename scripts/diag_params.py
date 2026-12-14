#!/usr/bin/env python3
"""Diagnostics: parameter counts + baseline stats for all AEGIS v3 models."""
import json
import os
import sys

FRAMEWORK_DIR = "/home/z/my-project/qai-framework"
sys.path.insert(0, FRAMEWORK_DIR)

import torch  # noqa: E402
import qai  # noqa: E402

torch.set_num_threads(2)
ART = "/home/z/my-project/aegis/artifacts/v3"


def count_params(model) -> dict:
    net = model.technique.net
    total = sum(p.numel() for p in net.parameters())
    trainable = sum(p.numel() for p in net.parameters() if p.requires_grad)
    emb = 0
    for name, p in net.named_parameters():
        if "emb" in name.lower() or "embed" in name.lower():
            emb += p.numel()
    return {"total": total, "trainable": trainable, "embedding": emb,
            "non_embedding": total - emb}


def main():
    models = ["core", "expert_code", "expert_chat", "expert_plan",
              "expert_tool-use", "expert_it-security"]
    print(f"QAI {qai.__version__}\n{'model':22s} {'params':>10s} {'non-emb':>10s} "
          f"{'file_MB':>8s} {'ppl':>8s}")
    stats = {}
    for name in models:
        path = os.path.join(ART, f"{name}.qmodel")
        if not os.path.exists(path):
            print(f"{name:22s} MISSING")
            continue
        m = qai.load_model(path)
        pc = count_params(m)
        mb = os.path.getsize(path) / 1e6
        rep_path = os.path.join(ART, f"{name}_report.json")
        ppl = "-"
        if os.path.exists(rep_path):
            with open(rep_path) as f:
                ppl = json.load(f).get("heldout_perplexity", "-")
        stats[name] = {**pc, "file_mb": round(mb, 2), "heldout_ppl": ppl}
        print(f"{name:22s} {pc['total']:>10,} {pc['non_embedding']:>10,} "
              f"{mb:>8.2f} {str(ppl):>8s}")
    grand = sum(v["total"] for v in stats.values())
    print(f"\nTOTAL params across all 6 models: {grand:,}")
    with open(os.path.join(ART, "param_counts.json"), "w") as f:
        json.dump(stats, f, indent=2)
    print("saved -> artifacts/v3/param_counts.json")


if __name__ == "__main__":
    main()
