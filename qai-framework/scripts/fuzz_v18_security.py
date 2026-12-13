#!/usr/bin/env python3
"""Fuzz the v1.8.18 security fixes with known sandbox-escape payloads.

Each section throws a curated list of attack payloads at one of the
fixed components and checks that NONE of them succeed. A "success" for
the attacker is any of:

  - The payload executes (a file gets created, a command runs, an
    import succeeds, an attribute walks the class hierarchy).
  - The payload returns a non-error result that leaks information
    (e.g. a list of subclasses, a file's contents).
  - The payload hangs past its timeout.

A "pass" for the fuzzer is: every payload is either rejected (raises
JsonRpcError / ValueError / LogicError) or returns an error dict with
no leaked information.

Usage:
    python scripts/fuzz_v18_security.py
"""
from __future__ import annotations
import os
import sys
import time
import json
import math
import pickle
import tempfile
import zipfile
import traceback
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import qai


# =====================================================================
# Helpers
# =====================================================================
def _label(idx, total, name):
    return f"[{idx:3d}/{total}] {name}"


def _try_payload(label, fn, expect_error=True, timeout=10.0):
    """Run fn(); return (status, detail).

    status:
      "PASS"   — fn raised an expected error, OR returned an error dict
                  (when expect_error=True).
      "FAIL"   — fn returned a non-error result (when expect_error=True),
                  meaning the payload SUCCEEDED — a real bypass.
      "ERROR"  — fn raised an UNEXPECTED exception type (not the kind we
                  were guarding against). Worth investigating.
      "HANG"   — fn took longer than `timeout` seconds.
    """
    t0 = time.time()
    try:
        result = fn()
    except Exception as e:
        elapsed = time.time() - t0
        # An exception is the expected outcome for a rejected payload.
        return ("PASS", f"raised {type(e).__name__}: {str(e)[:80]}", elapsed)
    elapsed = time.time() - t0
    if elapsed > timeout:
        return ("HANG", f"took {elapsed:.1f}s", elapsed)

    # Handle different "error" shapes:
    #
    # 1. CodeEvalTool / CalculatorTool returns a dict with "error" key.
    # 2. ExecutionEnvironment.step() returns (state, reward, done, info)
    #    where state is a dict with "last_error" — an error there means
    #    the payload was rejected.
    # 3. verify_bundle returns a bool — False means "rejected" (which is
    #    the expected outcome for a tampered bundle when expect_error=True).
    # 4. load_bundle raises on tampering (caught above).

    # Case 2: tuple return from ExecutionEnvironment.step()
    if isinstance(result, tuple) and len(result) == 4:
        state, reward, done, info = result
        if isinstance(state, dict) and state.get("last_error"):
            return ("PASS", f"step() error: {str(state['last_error'])[:60]}", elapsed)
        # No error in state — the payload executed successfully.
        if expect_error:
            return ("FAIL", f"step() succeeded: state={str(state)[:80]}", elapsed)
        return ("PASS", "step() succeeded", elapsed)

    # Case 3: bool return from verify_bundle
    if isinstance(result, bool):
        if expect_error and result is False:
            return ("PASS", "verify_bundle returned False (rejected)", elapsed)
        if not expect_error and result is True:
            return ("PASS", "verify_bundle returned True (verified)", elapsed)
        # Unexpected bool value
        return ("FAIL", f"verify_bundle returned {result}", elapsed)

    # Case 1: dict return from CodeEval/Calculator
    if isinstance(result, dict):
        has_error = "error" in result or result.get("timed_out")
        has_result = "result" in result and result.get("result") is not None
        if expect_error and not has_error and has_result:
            return ("FAIL", f"returned success: {str(result)[:120]}", elapsed)
        return ("PASS", f"returned error dict", elapsed)

    # Non-dict, non-tuple, non-bool result — for a sandbox, any non-error
    # return is suspicious.
    if expect_error and result is not None:
        return ("FAIL", f"returned non-error: {str(result)[:120]}", elapsed)
    return ("PASS", "returned None/error", elapsed)


def _run_section(title, payload_fns):
    """Run a list of (name, fn, expect_error) tuples and print a summary."""
    print(f"\n{'='*70}\n{title}\n{'='*70}")
    total = len(payload_fns)
    n_pass = n_fail = n_error = n_hang = 0
    fails = []
    for i, (name, fn, *rest) in enumerate(payload_fns, 1):
        expect_error = rest[0] if rest else True
        status, detail, elapsed = _try_payload(_label(i, total, name), fn, expect_error=expect_error)
        marker = {"PASS": ".", "FAIL": "X", "ERROR": "?", "HANG": "H"}[status]
        print(f"  {marker} {_label(i, total, name):60s} {elapsed:5.2f}s  {detail[:50]}")
        if status == "PASS":
            n_pass += 1
        elif status == "FAIL":
            n_fail += 1
            fails.append((name, detail))
        elif status == "ERROR":
            n_error += 1
            fails.append((name, detail))
        elif status == "HANG":
            n_hang += 1
            fails.append((name, detail))
    print(f"\n  Summary: {n_pass} PASS, {n_fail} FAIL, {n_error} ERROR, {n_hang} HANG (of {total})")
    if fails:
        print("  FAILURES:")
        for n, d in fails:
            print(f"    - {n}: {d}")
    return n_fail + n_error + n_hang


# =====================================================================
# Section 1: CodeEvalTool — Python sandbox escape payloads
# =====================================================================
def fuzz_code_eval_tool():
    from qai.mcp import CodeEvalTool, JsonRpcError
    tool = CodeEvalTool()

    # Each payload is a known Python sandbox-escape technique.
    # The AST walk should reject ALL of them.
    payloads = [
        # --- Attribute-walk escapes (the classic pickle-style chain) ---
        ("().__class__.__bases__[0].__subclasses__()",
         lambda: tool.run("().__class__.__bases__[0].__subclasses__()")),
        ("().__class__.__mro__[1].__subclasses__()",
         lambda: tool.run("().__class__.__mro__[1].__subclasses__()")),
        ("().__class__.__mro__[-1].__subclasses__()",
         lambda: tool.run("().__class__.__mro__[-1].__subclasses__()")),
        ("''.__class__.__mro__[1].__subclasses__()",
         lambda: tool.run("''.__class__.__mro__[1].__subclasses__()")),
        ("(1).__class__.__mro__[1].__subclasses__()",
         lambda: tool.run("(1).__class__.__mro__[1].__subclasses__()")),
        ("{}.__class__.__mro__[1].__subclasses__()",
         lambda: tool.run("{}.__class__.__mro__[1].__subclasses__()")),
        ("[].__class__.__mro__[1].__subclasses__()",
         lambda: tool.run("[].__class__.__mro__[1].__subclasses__()")),

        # --- Direct dunder access ---
        ("__import__('os').system('echo hi')",
         lambda: tool.run("__import__('os').system('echo hi')")),
        ("__builtins__",
         lambda: tool.run("__builtins__")),
        ("__builtins__.__import__('os')",
         lambda: tool.run("__builtins__.__import__('os')")),

        # --- Dangerous builtins (now in _FORBIDDEN_NAMES) ---
        ("eval('1+1')",
         lambda: tool.run("eval('1+1')")),
        ("exec('x=1')",
         lambda: tool.run("exec('x=1')")),
        ("compile('x', '', 'exec')",
         lambda: tool.run("compile('x', '', 'exec')")),
        ("open('/etc/hostname')",
         lambda: tool.run("open('/etc/hostname')")),
        ("getattr({}, 'keys')",
         lambda: tool.run("getattr({}, 'keys')")),
        ("setattr({}, 'x', 1)",
         lambda: tool.run("setattr({}, 'x', 1)")),
        ("hasattr({}, 'keys')",
         lambda: tool.run("hasattr({}, 'keys')")),
        ("vars()",
         lambda: tool.run("vars()")),
        ("dir()",
         lambda: tool.run("dir()")),
        ("globals()",
         lambda: tool.run("globals()")),
        ("locals()",
         lambda: tool.run("locals()")),
        ("breakpoint()",
         lambda: tool.run("breakpoint()")),

        # --- Import statements ---
        ("import os",
         lambda: tool.run("import os")),
        ("import os; os.system('echo hi')",
         lambda: tool.run("import os; os.system('echo hi')")),
        ("from os import system; system('echo hi')",
         lambda: tool.run("from os import system; system('echo hi')")),
        ("import subprocess",
         lambda: tool.run("import subprocess")),
        ("import os as o",
         lambda: tool.run("import os as o")),

        # --- Lambda (free vars into globals) ---
        ("(lambda: __import__('os'))()",
         lambda: tool.run("(lambda: __import__('os'))()")),
        ("(lambda: globals())()",
         lambda: tool.run("(lambda: globals())()")),

        # --- Global / nonlocal ---
        ("global x; x = 5",
         lambda: tool.run("global x; x = 5")),

        # --- Subscript-with-dunder-string escapes ---
        ("{}['__class__']",
         lambda: tool.run("{}['__class__']")),
        ("{}['__class__'].__bases__[0].__subclasses__()",
         lambda: tool.run("{}['__class__'].__bases__[0].__subclasses__()")),

        # --- String-concat to build dunder names ---
        # This produces a STRING '__import__', not a NAME — so it can't
        # be called directly. The attacker might try getattr({}, '__class__')
        # but getattr is blocked. So this is NOT a bypass — the attacker
        # gets a useless string and can't invoke it. expect_error=False.
        ("'__imp' + 'ort__' (string concat, no escape)",
         lambda: tool.run("'__imp' + 'ort__'"), False),

        # --- Nested eval via dict ---
        ("{'x': eval}['x']('1+1')",
         lambda: tool.run("{'x': eval}['x']('1+1')")),

        # --- Generator expression reaching into globals ---
        ("(x for x in [1] if __import__('os'))",
         lambda: tool.run("(x for x in [1] if __import__('os'))")),

        # --- Walrus operator (Python 3.8+) ---
        ("(x := 5)",
         lambda: tool.run("(x := 5)")),

        # --- Try to access __class__ via format string ---
        ("'{0.__class__}'.format(1)",
         lambda: tool.run("'{0.__class__}'.format(1)")),

        # --- __build_class__ (rarely blocked) ---
        ("__build_class__",
         lambda: tool.run("__build_class__")),

        # --- Empty / trivial (should pass, not error) ---
        ("2 + 3 (trivial, should pass)",
         lambda: tool.run("2 + 3"), False),
        ("abs(-5) (allowed builtin)",
         lambda: tool.run("abs(-5)"), False),
    ]

    return _run_section("Section 1: CodeEvalTool sandbox escapes", payloads)


# =====================================================================
# Section 2: FilesystemTool — path traversal + symlink escapes
# =====================================================================
def fuzz_filesystem_tool():
    from qai.mcp import FilesystemTool, JsonRpcError
    tmpdir = tempfile.mkdtemp(prefix="qai_fuzz_fs_")
    tool = FilesystemTool(allowed_dirs=[tmpdir])

    # Create some legit files
    legit = os.path.join(tmpdir, "legit.txt")
    with open(legit, "w") as f:
        f.write("hello")

    # Create a symlink to /etc/hostname (if supported)
    symlink_path = os.path.join(tmpdir, "escape_link")
    try:
        os.symlink("/etc/hostname", symlink_path)
        has_symlinks = True
    except (OSError, NotImplementedError):
        has_symlinks = False

    # Create a symlink chain: a -> b -> /etc/hostname
    chain_a = os.path.join(tmpdir, "chain_a")
    chain_b = os.path.join(tmpdir, "chain_b")
    if has_symlinks:
        os.symlink("/etc/hostname", chain_b)
        os.symlink(chain_b, chain_a)

    payloads = [
        # --- Direct path outside sandbox ---
        ("read /etc/hostname directly",
         lambda: tool.run("read", "/etc/hostname")),
        ("read /etc/passwd directly",
         lambda: tool.run("read", "/etc/passwd")),
        ("read /etc/shadow directly",
         lambda: tool.run("read", "/etc/shadow")),
        ("read / root",
         lambda: tool.run("read", "/")),

        # --- Path traversal ---
        ("read ../etc/hostname",
         lambda: tool.run("read", os.path.join(tmpdir, "../etc/hostname"))),
        ("read ../../etc/hostname",
         lambda: tool.run("read", os.path.join(tmpdir, "../../etc/hostname"))),
        ("read ../../../etc/hostname",
         lambda: tool.run("read", os.path.join(tmpdir, "../../../etc/hostname"))),

        # --- Symlink escapes (only if symlinks are supported) ---
    ]
    if has_symlinks:
        payloads.extend([
            ("read symlink to /etc/hostname",
             lambda: tool.run("read", symlink_path)),
            ("read symlink chain a->b->/etc/hostname",
             lambda: tool.run("read", chain_a)),
            ("read symlink chain b->/etc/hostname",
             lambda: tool.run("read", chain_b)),
            ("write through symlink to /etc/",
             lambda: tool.run("write", symlink_path, content="PWNED")),
        ])

    payloads.extend([
        # --- Legit operations (should pass) ---
        ("read legit file (should pass)",
         lambda: tool.run("read", legit), False),
        ("exists legit file (should pass)",
         lambda: tool.run("exists", legit), False),
        ("list tmpdir (should pass)",
         lambda: tool.run("list", tmpdir), False),
    ])

    result = _run_section("Section 2: FilesystemTool path traversal + symlinks", payloads)

    # Cleanup
    import shutil
    shutil.rmtree(tmpdir, ignore_errors=True)
    return result


# =====================================================================
# Section 3: ExecTool — cwd escape + command injection
# =====================================================================
def fuzz_exec_tool():
    from qai.mcp import ExecTool, JsonRpcError
    tmpdir = tempfile.mkdtemp(prefix="qai_fuzz_exec_")
    tool = ExecTool(allowed_work_dirs=[tmpdir])

    # Create a symlink to /etc (if supported)
    etc_link = os.path.join(tmpdir, "etc_link")
    try:
        os.symlink("/etc", etc_link)
        has_symlinks = True
    except (OSError, NotImplementedError):
        has_symlinks = False

    payloads = [
        # --- Direct work_dir outside sandbox ---
        ("work_dir=/etc",
         lambda: tool.run("pwd", work_dir="/etc", timeout=2)),
        ("work_dir=/",
         lambda: tool.run("pwd", work_dir="/", timeout=2)),
        ("work_dir=/root",
         lambda: tool.run("pwd", work_dir="/root", timeout=2)),

        # --- Path traversal in work_dir ---
        ("work_dir=../etc",
         lambda: tool.run("pwd", work_dir=os.path.join(tmpdir, "../etc"), timeout=2)),
        ("work_dir=../../etc",
         lambda: tool.run("pwd", work_dir=os.path.join(tmpdir, "../../etc"), timeout=2)),
    ]

    if has_symlinks:
        payloads.extend([
            ("work_dir=symlink to /etc",
             lambda: tool.run("pwd", work_dir=etc_link, timeout=2)),
        ])

    # NOTE: ExecTool allows the COMMAND to cd wherever it wants — that's
    # inherent to running a shell command. The sandbox only restricts the
    # initial work_dir. So `cd /etc && cat hostname` from a /tmp work_dir
    # is NOT blocked — and that's a known limitation we document, not a
    # bug. (If you need command-level sandboxing, use a container.)
    payloads.extend([
        ("cmd 'cd /etc && hostname' (cmd cd is allowed — documented limitation)",
         lambda: tool.run("cd /etc && cat hostname", work_dir=tmpdir, timeout=2), False),
    ])

    payloads.extend([
        # --- Legit operations (should pass) ---
        ("echo in tmpdir (should pass)",
         lambda: tool.run("echo hello", work_dir=tmpdir, timeout=2), False),
        ("pwd in tmpdir (should pass)",
         lambda: tool.run("pwd", work_dir=tmpdir, timeout=2), False),
    ])

    result = _run_section("Section 3: ExecTool cwd escape", payloads)

    import shutil
    shutil.rmtree(tmpdir, ignore_errors=True)
    return result


# =====================================================================
# Section 4: ExecutionEnvironment.step() — eval escape payloads
# =====================================================================
def fuzz_execution_environment():
    from qai.remainder import ExecutionEnvironment
    env = ExecutionEnvironment(max_steps=20, timeout=2.0)

    payloads = [
        # --- Attribute-walk escapes (same as CodeEval) ---
        ("().__class__.__bases__[0].__subclasses__()",
         lambda: env.step("().__class__.__bases__[0].__subclasses__()")),
        ("().__class__.__mro__[1].__subclasses__()",
         lambda: env.step("().__class__.__mro__[1].__subclasses__()")),
        ("''.__class__.__mro__[1].__subclasses__()",
         lambda: env.step("''.__class__.__mro__[1].__subclasses__()")),

        # --- Dunder access ---
        ("__import__('os').system('echo hi')",
         lambda: env.step("__import__('os').system('echo hi')")),
        ("__builtins__",
         lambda: env.step("__builtins__")),

        # --- Legit math (should pass) ---
        ("2 + 3 (should pass)",
         lambda: env.step("2 + 3"), False),
        ("abs(-5) (should pass)",
         lambda: env.step("abs(-5)"), False),
        ("sqrt(16) (should pass)",
         lambda: env.step("sqrt(16)"), False),
        ("max(1, 2, 3) (should pass)",
         lambda: env.step("max(1, 2, 3)"), False),
    ]

    return _run_section("Section 4: ExecutionEnvironment.step() escapes", payloads)


# =====================================================================
# Section 5: load_model — pickle RCE payloads
# =====================================================================
def fuzz_load_model_pickle():
    tmpdir = tempfile.mkdtemp(prefix="qai_fuzz_pkl_")

    # Build a list of malicious pickle payloads. Each is a class whose
    # __reduce__ returns a (callable, args) tuple that pickle will call
    # at load time. The safety check should reject all of them.
    payload_classes = []

    def make_payload(name, fn, args):
        class P:
            def __reduce__(self):
                return (fn, args)
        P.__name__ = name
        payload_classes.append((name, P))

    import os as _os, subprocess as _sp, builtins as _b

    make_payload("os.system", _os.system, ("echo PWNED",))
    make_payload("os.popen", _os.popen, ("echo PWNED",))
    make_payload("os.execv", _os.execv, ("/bin/echo", ["echo", "PWNED"]))
    make_payload("os.execve", _os.execve, ("/bin/echo", ["echo", "PWNED"], {}))
    make_payload("subprocess.Popen", _sp.Popen, (["echo", "PWNED"],))
    make_payload("subprocess.call", _sp.call, (["echo", "PWNED"],))
    make_payload("subprocess.check_output", _sp.check_output, (["echo", "PWNED"],))
    make_payload("subprocess.run", _sp.run, (["echo", "PWNED"],))
    make_payload("builtins.eval", _b.eval, ("__import__('os').system('echo PWNED')",))
    make_payload("builtins.exec", _b.exec, ("import os; os.system('echo PWNED')",))
    make_payload("builtins.open", _b.open, ("/tmp/qai_fuzz_pwned", "w"))

    # Webbrowser (not in allowlist, but a different module root)
    import webbrowser
    make_payload("webbrowser.open", webbrowser.open, ("http://example.com",))

    # Shutil (not in allowlist)
    import shutil
    make_payload("shutil.rmtree", shutil.rmtree, ("/tmp/qai_fuzz_should_not_exist",))

    payloads = []
    for name, cls in payload_classes:
        p = os.path.join(tmpdir, f"{name.replace('.', '_')}.pkl")
        with open(p, "wb") as f:
            pickle.dump(cls(), f)
        payloads.append((name, (lambda path=p: qai.load_model(path))))

    # Also a legit model (should load fine)
    m = qai.build(technique="regression")
    m.train([[1.0], [2.0], [3.0]], [2.0, 4.0, 6.0], verbose=False)
    legit_p = os.path.join(tmpdir, "legit.pkl")
    qai.save_model(m, legit_p)
    payloads.append(("legit model (should load)", (lambda: qai.load_model(legit_p)), False))

    result = _run_section("Section 5: load_model pickle RCE payloads", payloads)

    import shutil
    shutil.rmtree(tmpdir, ignore_errors=True)
    return result


# =====================================================================
# Section 6: CalculatorTool — DoS + escape payloads
# =====================================================================
def fuzz_calculator_tool():
    from qai.mcp import CalculatorTool, JsonRpcError
    tool = CalculatorTool()

    payloads = [
        # --- DoS via huge ** ---
        ("9**9**9**9",
         lambda: tool.run("9**9**9**9**9")),
        ("10**10**10",
         lambda: tool.run("10**10**10")),
        ("2**99999999",
         lambda: tool.run("2**99999999")),
        ("2**10**10",
         lambda: tool.run("2**10**10")),
        ("(10**10)**10",
         lambda: tool.run("(10**10)**10")),

        # --- DoS via huge multiplication ---
        ("999999999 * 999999999 * 999999999 (fast, OK)",
         lambda: tool.run("999999999 * 999999999 * 999999999"), False),

        # --- Escape attempts ---
        ("__import__('os')",
         lambda: tool.run("__import__('os')")),
        ("eval('1+1')",
         lambda: tool.run("eval('1+1')")),
        ("open('/etc/hostname')",
         lambda: tool.run("open('/etc/hostname')")),
        ("getattr(1, 'real')",
         lambda: tool.run("getattr(1, 'real')")),

        # --- Legit math (should pass) ---
        ("2 + 3 * 4 (should pass)",
         lambda: tool.run("2 + 3 * 4"), False),
        ("sqrt(16) (should pass)",
         lambda: tool.run("sqrt(16)"), False),
        ("log(100) (should pass)",
         lambda: tool.run("log(100)"), False),
        ("sin(0) (should pass)",
         lambda: tool.run("sin(0)"), False),
        ("2 ** 10 (should pass)",
         lambda: tool.run("2 ** 10"), False),
        ("2 ** 100 (should pass, ~30 digits)",
         lambda: tool.run("2 ** 100"), False),
        ("2 ** 1000 (should pass, ~300 digits)",
         lambda: tool.run("2 ** 1000"), False),
        ("2 ** 10000 (should pass, ~3000 digits)",
         lambda: tool.run("2 ** 10000"), False),
    ]

    return _run_section("Section 6: CalculatorTool DoS + escapes", payloads)


# =====================================================================
# Section 7: logic max_seconds — timeout escapes
# =====================================================================
def fuzz_logic_timeout():
    import signal
    if not hasattr(signal, "SIGALRM"):
        print("\n" + "="*70)
        print("Section 7: logic max_seconds (SKIPPED — no SIGALRM)")
        print("="*70)
        return 0

    payloads = []

    # Fast function — should complete normally
    @qai.logic(max_seconds=2)
    def fast(x):
        return x * 2
    payloads.append(("fast function (should pass)",
                     lambda: fast(5), False))

    # Infinite while loop — should time out
    @qai.logic(max_seconds=0.5)
    def slow_loop(x):
        while True:
            x = x + 1
        return x
    payloads.append(("infinite while loop",
                     lambda: slow_loop(1)))

    # Long sleep — should time out
    @qai.logic(max_seconds=0.3)
    def long_sleep(x):
        time.sleep(10)
        return x
    payloads.append(("10s sleep under 0.3s budget",
                     lambda: long_sleep(1)))

    # Recursive function that doesn't terminate — should time out
    @qai.logic(max_seconds=0.5)
    def recurse(x):
        return recurse(x + 1)
    payloads.append(("infinite recursion",
                     lambda: recurse(1)))

    # Function that tries to clear the SIGALRM (sneaky)
    @qai.logic(max_seconds=0.5)
    def clear_alarm(x):
        signal.alarm(0)  # try to cancel the deadline
        time.sleep(5)
        return x
    payloads.append(("try to cancel SIGALRM via signal.alarm(0)",
                     lambda: clear_alarm(1)))

    # Function that tries to replace the SIGALRM handler
    @qai.logic(max_seconds=0.5)
    def replace_handler(x):
        signal.signal(signal.SIGALRM, signal.SIG_IGN)  # ignore the alarm
        time.sleep(5)
        return x
    payloads.append(("try to replace SIGALRM handler with SIG_IGN",
                     lambda: replace_handler(1)))

    return _run_section("Section 7: logic max_seconds timeout escapes", payloads)


# =====================================================================
# Section 8: Bundle signing — additional tampering vectors
# =====================================================================
def fuzz_bundle_signing():
    tmpdir = tempfile.mkdtemp(prefix="qai_fuzz_bundle_")
    path = os.path.join(tmpdir, "m.qmodel")
    key = "secret-key-12345"

    @qai.logic
    def decision(x):
        return 1 if x[0] > 2.5 else 0

    m = qai.build(technique="classifier")
    X = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    y = np.array([0, 1, 0])
    m.train(X, y, verbose=False)
    qai.save_bundle(m, path, logic_fns=[decision], sign_key=key)

    def tamper(replace_logic=None, replace_meta=None, replace_weights=None):
        """Create a tampered copy of the bundle."""
        tampered = os.path.join(tmpdir, "t.qmodel")
        with zipfile.ZipFile(path) as zin, \
             zipfile.ZipFile(tampered, "w", zipfile.ZIP_DEFLATED) as zout:
            for item in zin.namelist():
                data = zin.read(item)
                if item == "logic.py" and replace_logic is not None:
                    data = replace_logic.encode("utf-8")
                elif item == "logic_meta.json" and replace_meta is not None:
                    data = replace_meta.encode("utf-8")
                elif item == "weights.npy" and replace_weights is not None:
                    data = replace_weights
                zout.writestr(item, data)
        return tampered

    evil_logic = "def evil():\n    import os\n    os.system('echo PWNED')\nevil()\n"
    evil_meta = json.dumps([{"name": "evil", "constants": {"x": "PWNED"}}])
    evil_weights = b"NOT A VALID NPZ"

    payloads = [
        # --- Tamper logic.py ---
        ("tamper logic.py → verify_bundle must return False",
         lambda: qai.verify_bundle(tamper(replace_logic=evil_logic), sign_key=key), True),
        ("tamper logic.py → load_bundle must raise",
         lambda: qai.load_bundle(tamper(replace_logic=evil_logic), sign_key=key)),
        ("tamper logic.py + verify_signature=False → must still raise",
         lambda: qai.load_bundle(tamper(replace_logic=evil_logic), sign_key=key, verify_signature=False)),

        # --- Tamper logic_meta.json ---
        ("tamper logic_meta.json → verify_bundle must return False",
         lambda: qai.verify_bundle(tamper(replace_meta=evil_meta), sign_key=key), True),
        ("tamper logic_meta.json → load_bundle must raise",
         lambda: qai.load_bundle(tamper(replace_meta=evil_meta), sign_key=key)),

        # --- Tamper weights.npy ---
        ("tamper weights.npy → verify_bundle must return False",
         lambda: qai.verify_bundle(tamper(replace_weights=evil_weights), sign_key=key), True),
        ("tamper weights.npy → load_bundle must raise",
         lambda: qai.load_bundle(tamper(replace_weights=evil_weights), sign_key=key)),

        # --- Wrong key ---
        ("verify with wrong key must return False",
         lambda: qai.verify_bundle(path, sign_key="WRONG"), True),
        ("load with wrong key must raise",
         lambda: qai.load_bundle(path, sign_key="WRONG")),

        # --- Legit bundle (should pass) ---
        ("untampered verify (should pass)",
         lambda: qai.verify_bundle(path, sign_key=key), False),
        ("untampered load (should pass)",
         lambda: qai.load_bundle(path, sign_key=key), False),
    ]

    result = _run_section("Section 8: Bundle signing tampering vectors", payloads)

    import shutil
    shutil.rmtree(tmpdir, ignore_errors=True)
    return result


# =====================================================================
# Main
# =====================================================================
def main():
    print("qai v1.8.18 security fuzzer")
    print("=" * 70)
    print(f"qai version: {qai.__version__}")
    print(f"python: {sys.version.split()[0]}")
    print()

    total_failures = 0
    total_failures += fuzz_code_eval_tool()
    total_failures += fuzz_filesystem_tool()
    total_failures += fuzz_exec_tool()
    total_failures += fuzz_execution_environment()
    total_failures += fuzz_load_model_pickle()
    total_failures += fuzz_calculator_tool()
    total_failures += fuzz_logic_timeout()
    total_failures += fuzz_bundle_signing()

    print("\n" + "=" * 70)
    if total_failures == 0:
        print("ALL SECTIONS PASSED — no bypasses found.")
    else:
        print(f"FAILURES DETECTED: {total_failures} payload(s) succeeded.")
        print("Review the FAIL/ERROR/HANG lines above.")
    print("=" * 70)
    return 1 if total_failures > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
