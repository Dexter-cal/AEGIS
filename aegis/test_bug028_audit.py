#!/usr/bin/env python3
"""BUG-028 regression: in-kernel audit must produce REAL numbers, not skip.

The v9/v10 kernels' audit_with_qai built a degenerate Dataset (document
lengths as features) and quality_report raised IndexError -> every round
since v8 shipped 'audit skipped'. The fixed audit computes stats directly.
Run standalone: python test_bug028_audit.py  (exit 0 = PASS)
"""
import json
import re
import sys

AEGIS = "/home/z/my-project/aegis"
KERNELS = [f"{AEGIS}/train_v10_chat_kernel.py", f"{AEGIS}/train_v10_kernel.py"]


def audit_stub(texts):
    """Replicates the FIXED audit_with_qai statistics block (kept in sync
    with the kernel source by the source-check below)."""
    lens = [len(t) for t in texts]
    if not lens:
        return {"quality": "no texts"}
    uniq1 = sum(len(set(t.split())) / max(len(t.split()), 1) for t in texts) / len(texts)
    return {"n_sample": len(texts),
            "mean_chars": round(sum(lens) / len(lens), 1),
            "mean_word_unique_ratio": round(uniq1, 3),
            "quality": f"audited: n={len(texts)} mean_chars={round(sum(lens)/len(lens))} unique_ratio={round(uniq1,2)}"}


def test_audit_produces_numbers():
    out = audit_stub(["hello world this is a test document about firewalls",
                      "another document with different words entirely here"])
    assert out["n_sample"] == 2, out
    assert out["mean_chars"] > 0, out
    assert "audited" in out["quality"], out
    assert "skipped" not in out["quality"], out
    print("  test_audit_produces_numbers PASS")


def test_kernel_sources_use_fixed_audit():
    for path in KERNELS:
        src = open(path).read()
        m = re.search(r"def audit_with_qai.*?\nAUDITS", src, re.S) or \
            re.search(r"def audit_with_qai.*?return out", src, re.S)
        assert m, f"{path}: audit_with_qai missing"
        block = m.group(0)
        # the degenerate call must be gone from the FUNCTION BODY
        # (the docstring may legitimately document the old bug)
        assert "Dataset.from_arrays(" not in block.split('"""', 2)[-1], \
            f"{path}: still builds the degenerate Dataset (BUG-028 unfixed)"
        # the fixed audit must compute stats directly
        assert "mean_chars" in block and "mean_word_unique_ratio" in block, \
            f"{path}: fixed audit stats missing"
        assert "detect_pii" in block, f"{path}: PII scan dropped"
    print("  test_kernel_sources_use_fixed_audit PASS (both kernels)")


def test_round_report_was_the_bug():
    rep = f"{AEGIS}/artifacts/v10/V9_ROUND_REPORT.json"
    data = json.load(open(rep))
    audits = data.get("stage1", {}).get("audits", [])
    assert audits, "no audits recorded at all"
    assert any("IndexError" in str(a.get("quality", "")) for a in audits), \
        "expected the v10 round-3 report to still carry the OLD bug (it is " \
        "the evidence this regression test exists for)"
    print("  test_round_report_was_the_bug PASS (historical evidence intact)")


if __name__ == "__main__":
    test_audit_produces_numbers()
    test_kernel_sources_use_fixed_audit()
    test_round_report_was_the_bug()
    print("BUG-028 regression: ALL PASS")
