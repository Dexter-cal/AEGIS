#!/usr/bin/env python3
"""BUG-017 regression: qai.load_model must handle CUDA-saved torch models.

BUG-017a: qmodel pickles recorded storage location "cuda:0" -> loading on
a CPU-only machine crashed with "Attempting to deserialize object on a
CUDA device". Fix: force torch's default_restore_location to cpu during
the retry unpickle (nested torch.save bytes blobs bypass map_location).

BUG-017b: raw torch.save() files (persistent ids) raised UnpicklingError
under allow_pickle=True; they now reroute to torch.load(map_location).
"""
import sys

sys.path.insert(0, "/home/z/my-project/qai-framework")

import torch
import torch.nn as nn
import qai


def main() -> int:
    ok = True

    # 1. BUG-017b: raw torch.save file loads via allow_pickle=True fallback
    m = nn.Linear(4, 2)
    torch.save(m, "/tmp/bug017_cpu.pt")
    r = qai.load_model("/tmp/bug017_cpu.pt", allow_pickle=True)
    print("torch-saved model loads via fallback:", type(r).__name__)
    ok &= isinstance(r, nn.Module)

    # 2. BUG-017a: the REAL v8 core (saved on Kaggle T4, storages recorded
    #    cuda:0, nested torch.save blobs) loads on a CPU-only machine with
    #    the default allow_pickle=False path.
    core = qai.load_model(
        "/home/z/my-project/aegis/artifacts/v8-kaggle/core.qmodel")
    n_par = sum(p.numel() for p in core.technique.net.parameters())
    print(f"v8 core (cuda-saved) loads on CPU: params={n_par:,}")
    ok &= n_par > 20_000_000

    print("\nBUG-017 regression:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
