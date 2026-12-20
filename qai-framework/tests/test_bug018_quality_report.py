#!/usr/bin/env python3
"""BUG-018 regression: module-level quality_report must be importable and
work on every input shape the trainers use.

History: the AEGIS v8/v9 kernels call `from qai.data import quality_report`;
only the DataDataset METHOD existed, so every kernel data audit since v8
silently degraded to "audit skipped: ImportError" — v9 shipped 382.5M tokens
with zero quality audits.
"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def main() -> int:
    import numpy as np

    # 1. the exact import the kernels do must work
    from qai.data import quality_report  # noqa: F401  (this IS the bug)

    # 2. works on raw text documents (trainer audit shape)
    texts = ["hello world, this is document one. " * 5,
             "document two talks about networks and firewalls. " * 4,
             "",  # empty doc -> completeness < 1
             "document two talks about networks and firewalls. " * 4]  # dup
    rep = quality_report(texts)
    assert rep["n_docs"] == 4, rep
    assert rep["completeness"] == 0.75, rep          # 3/4 non-empty
    assert rep["uniqueness"] == round(2 / 3, 4), rep  # 2 unique of 3 non-empty
    print("texts  ->", rep)

    # 3. works on a Dataset object (delegation path)
    from qai.data import DataDataset
    ds = DataDataset(data=[[1, "a"], [2, "b"], [2, "b"]],
                     columns=["num", "label"])
    rep2 = quality_report(ds)
    assert "completeness" in rep2 and "uniqueness" in rep2, rep2
    print("dataset->", rep2)

    # 4. works on tabular input
    rep3 = quality_report(np.array([[1, 2], [3, 4], [5, 6]]))
    assert rep3["completeness"] == 1.0, rep3
    print("ndarray->", rep3)

    # 5. rejects garbage explicitly, not silently
    try:
        quality_report(12345)
        raise AssertionError("expected TypeError for unsupported input")
    except TypeError:
        print("bad input -> TypeError (correct)")

    print("BUG-018 regression: ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
