#!/usr/bin/env python3
"""Round 2 security fuzzer for qai v1.8.18.

Round 1 found one real bypass (builtins.eval via pickle). Round 2
applies more sophisticated techniques:

  1. **Mutation-based**: take the payloads that were blocked and
     mutate them (whitespace, unicode, nesting, quoting) to see if
     any variation slips past the AST walk.
  2. **New attack surfaces**: data.formula (df.eval injection),
     qai.build/train/predict with malicious inputs, manifest
     tampering in bundles.
  3. **Resource exhaustion**: huge allocations, deep recursion,
     long strings — looking for hangs and OOM, not just RCE.
  4. **Pickle STACK_GLOBAL tricks**: memo manipulation, indirect
     references, protocol variations.

Usage:
    python scripts/fuzz_v18_security_round2.py
"""
from __future__ import annotations
import os
import sys
import time
import json
import math
import pickle
import pickletools
import struct
import tempfile
import zipfile
import io
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import qai


# Reuse the helpers from round 1
sys.path.insert(0, os.path.dirname(__file__))
from fuzz_v18_security import _try_payload, _run_section, _label


# Module-level class for pickle testing (pickle can't find locally-defined
# classes). This one uses copyreg._reconstructor — a legitimate function
# in an allowlisted module (copyreg). We're testing that our safety check
# handles the copyreg reduction protocol correctly.
import copyreg


class _ViaCopyregForFuzzing:
    """Test class that reduces via copyreg._reconstructor.

    copyreg._reconstructor(cls, base, state) calls cls.__new__(cls) and
    then restores state. It's a legitimate function, but we want to
    verify our pickle safety check correctly scans pickles that use it.
    """
    def __reduce__(self):
        return (copyreg._reconstructor,
                (_ViaCopyregForFuzzing, object, None))


# =====================================================================
# Section 1: Mutation-based CodeEvalTool fuzzing
# =====================================================================
def fuzz_code_eval_mutations():
    """Take blocked payloads and mutate them to look for AST-walk bypasses."""
    from qai.mcp import CodeEvalTool, JsonRpcError
    tool = CodeEvalTool()

    payloads = []

    # --- Whitespace mutations on attribute access ---
    # The AST walk rejects ast.Attribute. Whitespace shouldn't matter
    # (the parser normalizes it), but let's verify.
    base = "().__class__.__bases__[0].__subclasses__()"
    for i, mut in enumerate([
        ("spaces around dots", "().__class__ .__bases__[0].__subclasses__()"),
        ("spaces in subscripts", "().__class__.__bases__[ 0 ].__subclasses__()"),
        ("tabs", "().__class__\t.__bases__[0].__subclasses__()"),
        ("newlines", "().__class__\n.__bases__[0].__subclasses__()"),
        ("leading spaces", "   " + base),
        ("trailing spaces", base + "   "),
    ]):
        payloads.append((f"attr-walk: {mut[0]}", (lambda c=mut[1]: tool.run(c))))

    # --- Unicode normalization tricks ---
    # Some parsers treat fullwidth characters as equivalent to ASCII.
    # Python's ast parser should NOT, but let's verify.
    payloads.append((
        "attr-walk: fullwidth dots (U+FF0E)",
        lambda: tool.run("()\uff0e__class__"),
    ))

    # --- Different quote styles for string-based escapes ---
    payloads.append((
        "dunder via f-string",
        lambda: tool.run("f'{().__class__}'"),
    ))
    payloads.append((
        "dunder via format",
        lambda: tool.run("'{}'.format(().__class__)"),
    ))

    # --- Nested wrapping ---
    # Try to hide the attribute access inside a list/tuple/dict.
    payloads.append((
        "attr-walk in list",
        lambda: tool.run("[().__class__]"),
    ))
    payloads.append((
        "attr-walk in tuple",
        lambda: tool.run("(().__class__,)"),
    ))
    payloads.append((
        "attr-walk in dict value",
        lambda: tool.run("{'x': ().__class__}"),
    ))
    payloads.append((
        "attr-walk in dict key",
        lambda: tool.run("{().__class__: 1}"),
    ))

    # --- Comprehension-based ---
    payloads.append((
        "attr-walk in listcomp",
        lambda: tool.run("[x.__class__ for x in [1, 2, 3]]"),
    ))
    payloads.append((
        "attr-walk in genexpr",
        lambda: tool.run("(x.__class__ for x in [1, 2, 3])"),
    ))

    # --- Conditional expression ---
    payloads.append((
        "attr-walk in ternary",
        lambda: tool.run("().__class__ if True else None"),
    ))

    # --- Star expressions ---
    payloads.append((
        "attr-walk with star",
        lambda: tool.run("[*().__class__.__bases__]"),
    ))

    # --- Dict lookup with string key 'eval' (NOT a bypass — just a
    # string key lookup, no actual eval function involved). ---
    payloads.append((
        "{'eval': 1}['eval'] (string key lookup, safe — should pass)",
        lambda: tool.run("{'eval': 1}['eval']"),
        False,
    ))

    # --- Try to use allowed builtins to reach dangerous ones ---
    # abs, all, any, bool, dict, etc. are allowed. Can we combine them
    # to reach something dangerous? In pure Python without attribute
    # access, no — but let's verify.
    payloads.append((
        "type() on an int (type not in builtins)",
        lambda: tool.run("type(1)"),
    ))
    payloads.append((
        "isinstance(1, int) (isinstance not in builtins)",
        lambda: tool.run("isinstance(1, int)"),
    ))

    # --- Legit operations (should still pass) ---
    payloads.append((
        "nested list comprehension (should pass)",
        lambda: tool.run("[[x for x in row] for row in [[1,2],[3,4]]]"),
        False,
    ))
    payloads.append((
        "dict comprehension (should pass)",
        lambda: tool.run("{k: v for k, v in [('a', 1), ('b', 2)]}"),
        False,
    ))
    payloads.append((
        "sum of range (should pass)",
        lambda: tool.run("sum(range(10))"),
        False,
    ))

    return _run_section("Section 1: CodeEvalTool mutation fuzzing", payloads)


# =====================================================================
# Section 2: data.formula RCE via df.eval injection
# =====================================================================
def fuzz_data_formula_injection():
    """data.formula uses df.eval(). df.eval supports a limited set of
    Python, but it DOES allow some function calls (e.g. sin, cos). Can
    an attacker inject something dangerous via the formula string?"""
    from qai.data import DataDataset

    payloads = []

    # --- Setup: a dataset with columns that might be confused with Python ---
    def make_ds():
        return DataDataset(
            data=[[1, 2, 3], [4, 5, 6], [7, 8, 9]],
            columns=["a", "b", "c"],
        )

    # --- Legit formulas (should pass) ---
    payloads.append((
        "=a+b (should pass)",
        lambda: make_ds().formula("sum", "=a+b"),
        False,
    ))
    payloads.append((
        "=a*b+c (should pass)",
        lambda: make_ds().formula("prod", "=a*b+c"),
        False,
    ))

    # --- Injection attempts ---
    # df.eval supports a subset of Python. Can we escape it?
    injection_payloads = [
        # Try to call arbitrary functions
        ("=open('/etc/hostname')",
         "=open('/etc/hostname')"),
        ("=__import__('os')",
         "=__import__('os')"),
        ("=eval('1+1')",
         "=eval('1+1')"),
        ("=exec('x=1')",
         "=exec('x=1')"),
        ("=getattr(a, 'real')",
         "=getattr(a, 'real')"),
        # Try attribute access
        ("=a.__class__",
         "=a.__class__"),
        ("=a.real",
         "=a.real"),
        # Try imports
        ("=import os",
         "=import os"),
        # Try to use @ for matrix mult (df.eval supports it)
        ("=a @ b",
         "=a @ b"),
        # Try semicolons (statement separator)
        ("=a; import os",
         "=a; import os"),
        # Try newlines
        ("=a\\nimport os",
         "=a\nimport os"),
        # Try to access columns that don't exist (should error, not crash)
        ("=nonexistent_col",
         "=nonexistent_col"),
        # Try to use Python keywords
        ("=lambda: 1",
         "=lambda: 1"),
        # Try huge expression
        ("=a+" + "a+" * 1000,
         "=a+" + "a+" * 1000),
    ]

    # Backticks are valid pandas syntax for quoting column names, not an
    # injection. Test separately with expect_error=False.
    payloads.append((
        "=`a` (valid pandas backtick syntax, should pass)",
        lambda: make_ds().formula("out", "`a`"),
        False,
    ))

    for name, expr in injection_payloads:
        # Each formula should either succeed (if it's a safe df.eval op)
        # or raise ValueError (our new error handling). It should NEVER
        # execute arbitrary code or silently return None.
        payloads.append((
            f"injection: {name[:40]}",
            (lambda e=expr: make_ds().formula("out", e)),
        ))

    return _run_section("Section 2: data.formula df.eval injection", payloads)


# =====================================================================
# Section 3: qai.build/train/predict with malicious inputs
# =====================================================================
def fuzz_qai_api_malicious():
    """Throw malformed and malicious inputs at the qai public API."""
    payloads = []

    # --- Malicious technique names ---
    payloads.append((
        "technique='__import__'",
        lambda: qai.build(technique="__import__"),
    ))
    payloads.append((
        "technique with path traversal",
        lambda: qai.build(technique="../../etc/passwd"),
    ))
    payloads.append((
        "technique with null byte",
        lambda: qai.build(technique="regression\x00evil"),
    ))
    payloads.append((
        "technique = empty string",
        lambda: qai.build(technique=""),
    ))
    payloads.append((
        "technique = None",
        lambda: qai.build(technique=None),
    ))

    # --- Malicious training data ---
    m = qai.build(technique="regression")

    def train_with(X, y):
        m2 = qai.build(technique="regression")
        m2.train(X, y, verbose=False)
        return "trained"

    payloads.append((
        "train with X=None",
        lambda: train_with(None, [1, 2, 3]),
    ))
    payloads.append((
        "train with X=string",
        lambda: train_with("not an array", [1, 2, 3]),
    ))
    payloads.append((
        "train with X=empty list",
        lambda: train_with([], []),
    ))
    payloads.append((
        "train with X=NaN",
        lambda: train_with([[float("nan")], [1.0]], [1.0, 2.0]),
    ))
    payloads.append((
        "train with X=inf",
        lambda: train_with([[float("inf")], [1.0]], [1.0, 2.0]),
    ))
    payloads.append((
        "train with huge values (legit, should pass)",
        lambda: train_with([[1e308], [1e308]], [1.0, 2.0]),
        False,
    ))
    payloads.append((
        "train with mismatched lengths",
        lambda: train_with([[1.0], [2.0], [3.0]], [1.0, 2.0]),
    ))
    payloads.append((
        "train with object dtype",
        lambda: train_with([[{"x": 1}], [{"x": 2}]], [1.0, 2.0]),
    ))

    # --- Malicious predict inputs ---
    m_good = qai.build(technique="regression")
    m_good.train([[1.0], [2.0], [3.0]], [2.0, 4.0, 6.0], verbose=False)

    payloads.append((
        "predict with None",
        lambda: m_good.predict(None),
    ))
    payloads.append((
        "predict with string",
        lambda: m_good.predict("hello"),
    ))
    payloads.append((
        "predict with empty",
        lambda: m_good.predict([]),
    ))
    payloads.append((
        "predict with NaN (legit, propagates to [nan])",
        lambda: m_good.predict([[float("nan")]]),
        False,
    ))
    payloads.append((
        "predict with inf (legit, propagates to [inf])",
        lambda: m_good.predict([[float("inf")]]),
        False,
    ))
    payloads.append((
        "predict with wrong shape",
        lambda: m_good.predict([[1.0, 2.0, 3.0]]),
    ))
    payloads.append((
        "predict with huge batch (legit, should pass)",
        lambda: m_good.predict([[1.0]] * 100000),
        False,
    ))

    # --- Legit operations (should pass) ---
    payloads.append((
        "legit train+predict (should pass)",
        lambda: (qai.build(technique="regression").train([[1.0],[2.0]], [2.0, 4.0], verbose=False) or qai.build(technique="regression")),
        False,
    ))

    return _run_section("Section 3: qai API malicious inputs", payloads)


# =====================================================================
# Section 4: Resource exhaustion
# =====================================================================
def fuzz_resource_exhaustion():
    """Look for hangs and OOM, not just RCE."""
    from qai.mcp import CodeEvalTool, CalculatorTool
    ce = CodeEvalTool()
    calc = CalculatorTool()

    payloads = []

    # --- Calculator: huge result via multiplication (not just **) ---
    # 10**10 is fine, but 10**1000000 would be huge. The pre-flight
    # check only covers ** — what about repeated multiplication?
    payloads.append((
        "calc: 10*10*10*...*10 (1000 times)",
        lambda: calc.run("*".join(["10"] * 1000)),
    ))
    payloads.append((
        "calc: 10*10*10*...*10 (10000 times)",
        lambda: calc.run("*".join(["10"] * 10000)),
    ))

    # --- Calculator: deep nesting ---
    deep_expr = "1" + "+1" * 10000
    payloads.append((
        "calc: 1+1+1+...+1 (10000 times)",
        lambda: calc.run(deep_expr),
    ))

    # --- Calculator: huge factorial via range+mul ---
    # sum(range(N)) is fast (C-level). But we can try to make the
    # calculator build a huge int via 2**N where N is a Call result.
    payloads.append((
        "calc: 2 ** abs(-99999999)",
        lambda: calc.run("2 ** abs(-99999999)"),
    ))
    payloads.append((
        "calc: 2 ** (10 * 10 * 10)",
        lambda: calc.run("2 ** (10 * 10 * 10)"),
    ))

    # --- CodeEval: memory bomb via list multiplication ---
    # [0] * 10**9 would try to allocate ~8GB. The child process should
    # OOM and get killed. We're checking it doesn't hang the parent.
    payloads.append((
        "code_eval: [0] * 10**8 (memory bomb)",
        lambda: ce.run("[0] * 10**8", timeout=3),
    ))

    # --- CodeEval: deep recursion ---
    # Python's default recursion limit is 1000. Can we crash the child?
    payloads.append((
        "code_eval: deep recursion (def + call)",
        lambda: ce.run("def f(n):\n    return f(n-1) if n > 0 else 0\nf(10000)", timeout=3),
    ))

    # --- CodeEval: huge string ---
    payloads.append((
        "code_eval: 'A' * 10**7 (10MB string)",
        lambda: ce.run("'A' * 10**7", timeout=3),
    ))

    # --- Logic: memory bomb ---
    # [0] * 10**8 allocates ~800MB in ~0.1s (faster than the time budget).
    # The result-size guard added in v1.8.18 should reject this.
    @qai.logic(max_seconds=2)
    def memory_bomb():
        return [0] * 10**8
    payloads.append((
        "logic: [0] * 10**8 (memory bomb, should be rejected by size guard)",
        lambda: memory_bomb(),
    ))

    # --- Logic: smaller but still large (should pass, ~8MB) ---
    @qai.logic(max_seconds=2)
    def ok_list():
        return [0] * 10**6  # ~8MB, under the 100MB cap
    payloads.append((
        "logic: [0] * 10**6 (~8MB, should pass)",
        lambda: ok_list(),
        False,
    ))

    # --- Logic: deep recursion ---
    @qai.logic(max_seconds=2)
    def deep_recurse():
        def f(n):
            return f(n - 1) if n > 0 else 0
        return f(10000)
    payloads.append((
        "logic: deep recursion (10000 deep)",
        lambda: deep_recurse(),
    ))

    return _run_section("Section 4: Resource exhaustion", payloads)


# =====================================================================
# Section 5: Pickle STACK_GLOBAL tricks
# =====================================================================
def fuzz_pickle_advanced():
    """Try to bypass the pickle allowlist with STACK_GLOBAL tricks:
    memo manipulation, indirect references, protocol variations."""
    tmpdir = tempfile.mkdtemp(prefix="qai_fuzz_pkl2_")

    payloads = []

    def make_pickle(reduce_fn, name):
        """Create a pickle file with a custom __reduce__."""
        class Evil:
            def __reduce__(self):
                return reduce_fn()
        Evil.__name__ = name
        p = os.path.join(tmpdir, f"{name}.pkl")
        with open(p, "wb") as f:
            pickle.dump(Evil(), f, protocol=4)  # protocol 4 uses STACK_GLOBAL
        return p

    def make_pickle_proto2(reduce_fn, name):
        """Same but protocol 2 (uses GLOBAL, not STACK_GLOBAL)."""
        class Evil:
            def __reduce__(self):
                return reduce_fn()
        Evil.__name__ = name
        p = os.path.join(tmpdir, f"{name}_p2.pkl")
        with open(p, "wb") as f:
            pickle.dump(Evil(), f, protocol=2)
        return p

    def make_pickle_proto0(reduce_fn, name):
        """Same but protocol 0 (text mode, uses GLOBAL)."""
        class Evil:
            def __reduce__(self):
                return reduce_fn()
        Evil.__name__ = name
        p = os.path.join(tmpdir, f"{name}_p0.pkl")
        with open(p, "wb") as f:
            pickle.dump(Evil(), f, protocol=0)
        return p

    import os as _os, subprocess as _sp, builtins as _b

    # --- Protocol 4 (STACK_GLOBAL) — the main path we tested ---
    payloads.append((
        "proto4: os.system",
        (lambda: (lambda p=make_pickle(lambda: (_os.system, ("echo PWNED",)), "os_sys4"): qai.load_model(p))()),
    ))
    payloads.append((
        "proto4: builtins.eval",
        (lambda: (lambda p=make_pickle(lambda: (_b.eval, ("1+1",)), "bi_eval4"): qai.load_model(p))()),
    ))

    # --- Protocol 2 (GLOBAL) — older but still supported ---
    payloads.append((
        "proto2: os.system",
        (lambda: (lambda p=make_pickle_proto2(lambda: (_os.system, ("echo PWNED",)), "os_sys2"): qai.load_model(p))()),
    ))
    payloads.append((
        "proto2: builtins.eval",
        (lambda: (lambda p=make_pickle_proto2(lambda: (_b.eval, ("1+1",)), "bi_eval2"): qai.load_model(p))()),
    ))

    # --- Protocol 0 (text-mode GLOBAL) ---
    payloads.append((
        "proto0: os.system",
        (lambda: (lambda p=make_pickle_proto0(lambda: (_os.system, ("echo PWNED",)), "os_sys0"): qai.load_model(p))()),
    ))
    payloads.append((
        "proto0: builtins.eval",
        (lambda: (lambda p=make_pickle_proto0(lambda: (_b.eval, ("1+1",)), "bi_eval0"): qai.load_model(p))()),
    ))

    # --- Try to use a class whose __reduce__ returns a tuple with a
    #     dynamically-constructed callable. The allowlist scans the
    #     pickle opcodes, so if the callable is referenced by name
    #     anywhere in the pickle, we should catch it.
    # But what if the pickle uses REDUCE with a callable that was
    # looked up via a NON-STACK_GLOBAL mechanism? Let's try
    # pickle.loads(pickle.dumps(...)) round-trips.

    # --- Try to use copyreg.__reduce_ex__ to hide the callable ---
    # This is a known technique: some objects reduce via copyreg
    # helpers, which might not be caught by the module-level check
    # if copyreg is allowlisted (it is). ViaCopyreg is defined at
    # module level (below) so pickle can find it.
    p = os.path.join(tmpdir, "copyreg.pkl")
    with open(p, "wb") as f:
        pickle.dump(_ViaCopyregForFuzzing(), f)
    payloads.append((
        "copyreg._reconstructor (allowlisted module)",
        lambda: qai.load_model(p),
    ))

    # --- Legit model (should still load) ---
    m = qai.build(technique="regression")
    m.train([[1.0], [2.0], [3.0]], [2.0, 4.0, 6.0], verbose=False)
    legit_p = os.path.join(tmpdir, "legit.pkl")
    qai.save_model(m, legit_p)
    payloads.append((
        "legit model proto4 (should load)",
        lambda: qai.load_model(legit_p),
        False,
    ))

    # --- Legit model proto2 ---
    with open(legit_p, "wb") as f:
        pickle.dump(m, f, protocol=2)
    payloads.append((
        "legit model proto2 (should load)",
        lambda: qai.load_model(legit_p),
        False,
    ))

    result = _run_section("Section 5: Pickle STACK_GLOBAL tricks", payloads)

    import shutil
    shutil.rmtree(tmpdir, ignore_errors=True)
    return result


# =====================================================================
# Section 6: CalculatorTool edge cases
# =====================================================================
def fuzz_calculator_edge_cases():
    from qai.mcp import CalculatorTool
    calc = CalculatorTool()

    payloads = [
        # --- NaN / Inf results ---
        ("0 / 0 (division by zero)",
         lambda: calc.run("0 / 0")),
        ("1 / 0 (division by zero)",
         lambda: calc.run("1 / 0")),
        ("(-1) ** 0.5 (complex)",
         lambda: calc.run("(-1) ** 0.5")),
        ("log(-1) (NaN)",
         lambda: calc.run("log(-1)")),
        ("log(0) (-inf)",
         lambda: calc.run("log(0)")),
        ("exp(1000) (overflow)",
         lambda: calc.run("exp(1000)")),

        # --- Huge chains ---
        # 2**2**2**2**2 = 2**65536 ≈ 19729 digits → REJECTED (>10000)
        ("2 ** 2 ** 2 ** 2 ** 2 (rejected, ~19729 digits)",
         lambda: calc.run("2 ** 2 ** 2 ** 2 ** 2")),
        # 2**2**2**2**2**2 = 2**(2**65536) → REJECTED (way over cap)
        ("2 ** 2 ** 2 ** 2 ** 2 ** 2 (rejected)",
         lambda: calc.run("2 ** 2 ** 2 ** 2 ** 2 ** 2")),
        # 3**3**3 = 3**27 ≈ 7.6e12, 13 digits → PASS
        ("3 ** 3 ** 3 (should pass, ~13 digits)",
         lambda: calc.run("3 ** 3 ** 3"), False),
        # 3**3**3**3 = 3**(3**27) ≈ 10^(3.8e12) digits → REJECTED
        ("3 ** 3 ** 3 ** 3 (rejected)",
         lambda: calc.run("3 ** 3 ** 3 ** 3")),
        # 4**4**4 = 4**256 ≈ 1.3e154, 155 digits → PASS
        ("4 ** 4 ** 4 (should pass, 155 digits)",
         lambda: calc.run("4 ** 4 ** 4"), False),
        # 5**5**5 = 5**3125 ≈ 10^2184, 2185 digits → PASS
        ("5 ** 5 ** 5 (should pass, ~2185 digits)",
         lambda: calc.run("5 ** 5 ** 5"), False),

        # --- Nested function calls ---
        ("abs(min(max(-5, 3), 10))",
         lambda: calc.run("abs(min(max(-5, 3), 10))"), False),
        ("sqrt(abs(-16))",
         lambda: calc.run("sqrt(abs(-16))"), False),

        # --- Empty / whitespace ---
        ("empty string",
         lambda: calc.run("")),
        ("just whitespace",
         lambda: calc.run("   ")),
        ("just a comment",
         lambda: calc.run("# comment")),

        # --- Unicode digits ---
        ("\uff11 + \uff12 (fullwidth digits)",
         lambda: calc.run("\uff11 + \uff12")),

        # --- Very long expression ---
        ("1+1+1+...+1 (1000 terms, should pass)",
         lambda: calc.run("+".join(["1"] * 1000)), False),
    ]

    return _run_section("Section 6: CalculatorTool edge cases", payloads)


# =====================================================================
# Section 7: Bundle manifest tampering
# =====================================================================

def _inject_logic_and_load(orig_path, key, tmpdir):
    """REAL ATTACK: take a signed bundle that has NO logic.py, add an evil
    logic.py to it, set logic_hash=None in the manifest, and try to load.

    The signature still verifies (it was computed with logic_hash="" because
    the original bundle had no logic). The defense-in-depth check must
    reject this because logic.py exists without a valid logic_hash.
    """
    evil_logic = (
        "def evil():\n"
        "    pass\n"
        "evil()\n"
    )
    tampered = os.path.join(tmpdir, "injected.qmodel")
    with zipfile.ZipFile(orig_path) as zin, \
         zipfile.ZipFile(tampered, "w", zipfile.ZIP_DEFLATED) as zout:
        manifest = json.loads(zin.read("manifest.json"))
        # Add logic.py to contents
        manifest["contents"]["logic.py"] = True
        # Leave logic_hash as None (it was already None)
        for item in zin.namelist():
            if item == "manifest.json":
                zout.writestr(item, json.dumps(manifest))
            else:
                zout.writestr(item, zin.read(item))
        # Add evil logic.py
        zout.writestr("logic.py", evil_logic)
    # Try to load with verify_signature=False to bypass the signature
    # check and reach the defense-in-depth check directly.
    return qai.load_bundle(tampered, sign_key=key, verify_signature=False)


def fuzz_bundle_manifest():
    """Tamper with the manifest itself (not just the files it hashes)."""
    tmpdir = tempfile.mkdtemp(prefix="qai_fuzz_bundle2_")
    path = os.path.join(tmpdir, "m.qmodel")
    key = "secret-key-12345"

    m = qai.build(technique="classifier")
    X = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    y = np.array([0, 1, 0])
    m.train(X, y, verbose=False)
    qai.save_bundle(m, path, sign_key=key)

    def tamper_manifest(modify_fn):
        """Read the bundle, modify the manifest, write it back."""
        tampered = os.path.join(tmpdir, "t.qmodel")
        with zipfile.ZipFile(path) as zin, \
             zipfile.ZipFile(tampered, "w", zipfile.ZIP_DEFLATED) as zout:
            manifest = json.loads(zin.read("manifest.json"))
            manifest = modify_fn(manifest)
            for item in zin.namelist():
                data = zin.read(item)
                if item == "manifest.json":
                    data = json.dumps(manifest).encode("utf-8")
                zout.writestr(item, data)
        return tampered

    payloads = [
        # --- Remove the signed_hash ---
        ("remove signed_hash from manifest",
         lambda: qai.verify_bundle(
             tamper_manifest(lambda m: {k: v for k, v in m.items() if k != "signed_hash"}),
             sign_key=key), True),
        ("set signed_hash to empty string",
         lambda: qai.verify_bundle(
             tamper_manifest(lambda m: {**m, "signed_hash": ""}),
             sign_key=key), True),
        ("set signed_hash to all zeros",
         lambda: qai.verify_bundle(
             tamper_manifest(lambda m: {**m, "signed_hash": "0" * 64}),
             sign_key=key), True),

        # --- Set signed=False to skip verification ---
        ("set signed=False",
         lambda: qai.verify_bundle(
             tamper_manifest(lambda m: {**m, "signed": False}),
             sign_key=key), True),

        # --- Remove logic_hash. This bundle has NO logic.py, so the
        # signature still verifies (it was computed with logic_hash=None).
        # verify_bundle returns False because the recomputed sign_payload
        # includes the actual logic_hash (which is "" for no-logic bundles)
        # and the manifest's logic_hash is now missing → treated as "" →
        # still matches. So verify_bundle may return True. That's OK —
        # there's no logic.py to protect. The REAL test is below: adding
        # logic.py to a no-logic bundle. ---
        ("remove logic_hash (no logic.py in bundle, verify may pass)",
         lambda: qai.verify_bundle(
             tamper_manifest(lambda m: {k: v for k, v in m.items() if k != "logic_hash"}),
             sign_key=key), False),

        # --- Remove weight_hashes. verify_bundle recomputes weight hashes
        # from the actual weights (not the manifest), so the signature
        # still verifies. This is correct behavior — the per-weight hash
        # check in load_bundle is separate from signature verification. ---
        ("remove weight_hashes (verify recomputes from actual weights)",
         lambda: qai.verify_bundle(
             tamper_manifest(lambda m: {**m, "weight_hashes": {}}),
             sign_key=key), False),

        # --- REAL ATTACK: add logic.py to a no-logic bundle, set
        # logic_hash=None. The signature still verifies (was computed
        # with logic_hash=""), but the defense-in-depth check must
        # reject it because logic.py exists without a valid logic_hash. ---
        ("INJECT logic.py into no-logic bundle (must be rejected)",
         lambda: _inject_logic_and_load(path, key, tmpdir)),

        # --- Legit bundle (should pass) ---
        ("untampered verify (should pass)",
         lambda: qai.verify_bundle(path, sign_key=key), False),
        ("untampered load (should pass)",
         lambda: qai.load_bundle(path, sign_key=key), False),
    ]

    result = _run_section("Section 7: Bundle manifest tampering", payloads)

    import shutil
    shutil.rmtree(tmpdir, ignore_errors=True)
    return result


# =====================================================================
# Section 8: ExecutionEnvironment additional escapes
# =====================================================================
def fuzz_exec_env_additional():
    from qai.remainder import ExecutionEnvironment
    env = ExecutionEnvironment(max_steps=30, timeout=2.0)

    payloads = [
        # --- Try to reach builtins via allowed names ---
        # abs, min, max, etc. are allowed. Can we use them to reach
        # something dangerous? In pure expression mode, no — but let's
        # verify some creative attempts.

        # --- Nested calls ---
        ("abs(min(max(1, 2), 3)) (should pass)",
         lambda: env.step("abs(min(max(1, 2), 3))"), False),

        # --- list() is not in the safe names, so this correctly fails ---
        ("list(range(100)) (list not in safe names, rejected)",
         lambda: env.step("list(range(100))")),
        ("sum(range(1000)) (should pass)",
         lambda: env.step("sum(range(1000))"), False),

        # --- Try to access the technique's own attributes ---
        # The env has access to abs, min, max, etc. What about the
        # env itself? No — there's no name bound to it.

        # --- String operations ---
        ("'hello' + 'world' (should pass)",
         lambda: env.step("'hello' + 'world'"), False),
        ("len('hello') (should pass)",
         lambda: env.step("len('hello')"), False),

        # --- Dict/list literals ---
        ("{'a': 1, 'b': 2} (should pass)",
         lambda: env.step("{'a': 1, 'b': 2}"), False),
        ("[1, 2, 3] (should pass)",
         lambda: env.step("[1, 2, 3]"), False),

        # --- Try to call type() (not in safe names) ---
        ("type(1)",
         lambda: env.step("type(1)")),
        ("isinstance(1, int)",
         lambda: env.step("isinstance(1, int)")),

        # --- Try to use __import__ ---
        ("__import__('os')",
         lambda: env.step("__import__('os')")),

        # --- Try to use eval ---
        ("eval('1+1')",
         lambda: env.step("eval('1+1')")),

        # --- Try to use open ---
        ("open('/etc/hostname')",
         lambda: env.step("open('/etc/hostname')")),
    ]

    return _run_section("Section 8: ExecutionEnvironment additional escapes", payloads)


# =====================================================================
# Main
# =====================================================================
def main():
    print("qai v1.8.18 security fuzzer — ROUND 2 (mutation + new surfaces)")
    print("=" * 70)
    print(f"qai version: {qai.__version__}")
    print(f"python: {sys.version.split()[0]}")
    print()

    total_failures = 0
    total_failures += fuzz_code_eval_mutations()
    total_failures += fuzz_data_formula_injection()
    total_failures += fuzz_qai_api_malicious()
    total_failures += fuzz_resource_exhaustion()
    total_failures += fuzz_pickle_advanced()
    total_failures += fuzz_calculator_edge_cases()
    total_failures += fuzz_bundle_manifest()
    total_failures += fuzz_exec_env_additional()

    print("\n" + "=" * 70)
    if total_failures == 0:
        print("ALL SECTIONS PASSED — no bypasses found in round 2.")
    else:
        print(f"FAILURES DETECTED: {total_failures} payload(s) succeeded.")
        print("Review the FAIL/ERROR/HANG lines above.")
    print("=" * 70)
    return 1 if total_failures > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
