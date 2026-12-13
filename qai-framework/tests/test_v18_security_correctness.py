"""Regression tests for v1.8.18 security & correctness fixes.

Each test corresponds to a specific finding from the reviewer report:

CRITICAL:
  1. CodeEvalTool — string blacklist was bypassable; timeout ignored.
  2. Bundle signing — logic.py not covered (verifies already-fixed code
     and adds a stronger test for the defense-in-depth path).
  3. ExecutionEnvironment.step() — eval() of arbitrary action; timeout
     not enforced.

HIGH:
  4. load_model — pickle RCE warning + safe path.
  5. Federated DP — no clipping, wrong sigma, non-secure RNG.
  6. FilesystemTool — symlink escape; ExecTool cwd escape.
  7. logic max_seconds — checked after return, not during.
  8. PyTorch hard dependency — __main__ guard.

MEDIUM (correctness):
  9.  input_schema dict-list predict.
  10. Time-series reject their own input ("49 features").
  11. data.formula corrupts `=a+f`.
  12. cross_validate regression reports accuracy 0.0.
  13. entropy / kl / cross_entropy log base consistency.
  14. Calculator 9**9**9**9 hang.
  15. Scaler NaN poisons column.
  16. disparate_impact_ratio returns 0.0 for 0/0.
  17. README no longer claims "100%".

Run:
    python -m pytest tests/test_v18_security_correctness.py -v
"""
import os
import sys
import json
import math
import pickle
import tempfile
import zipfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import qai


# =====================================================================
# CRIT-1: CodeEvalTool — AST-based sandbox + enforced timeout
# =====================================================================
class TestCodeEvalToolSecurity(unittest.TestCase):
    """The old string blacklist could be bypassed by attribute-walk escapes
    like ``().__class__.__bases__[0].__subclasses__()``. The new AST walk
    rejects ALL attribute access. The old timeout was ignored; the new
    one runs in a child process and actually kills infinite loops."""

    def setUp(self):
        from qai.mcp import CodeEvalTool
        self.tool = CodeEvalTool()

    def test_basic_arithmetic_works(self):
        r = self.tool.run("2 + 3 * 4")
        self.assertEqual(r.get("result"), 14)

    def test_attribute_access_rejected(self):
        # The classic pickle-style escape: walk the class hierarchy to
        # find an os-system subclass. The old string blacklist allowed
        # this because none of the forbidden tokens appear verbatim.
        from qai.mcp import JsonRpcError
        payload = (
            "().__class__.__bases__[0].__subclasses__()"
        )
        # The new AST walk rejects Attribute nodes outright at validation
        # time (in the parent), so this raises JsonRpcError directly —
        # the eval never runs.
        with self.assertRaises(JsonRpcError):
            self.tool.run(payload)

    def test_import_rejected(self):
        from qai.mcp import JsonRpcError
        with self.assertRaises(JsonRpcError):
            self.tool.run("import os; os.system('echo hi')")

    def test_dunder_name_rejected(self):
        from qai.mcp import JsonRpcError
        with self.assertRaises(JsonRpcError):
            self.tool.run("__import__('os').system('echo hi')")

    def test_timeout_actually_enforced(self):
        """Infinite loop must die within the timeout, not hang forever."""
        import time
        t0 = time.time()
        r = self.tool.run("while True:\n    pass", timeout=1.0)
        elapsed = time.time() - t0
        # The child should be killed within ~1s + small grace. Generously
        # allow up to 5s for slow CI machines.
        self.assertLess(elapsed, 5.0,
                        f"timeout not enforced — took {elapsed:.1f}s")
        self.assertTrue(r.get("timed_out") or "error" in r,
                        f"expected timeout/error, got: {r}")


# =====================================================================
# CRIT-2: Bundle signing — logic.py must be covered
# =====================================================================
class TestBundleSigningCoversLogic(unittest.TestCase):
    """The user's report claimed logic.py was not covered by the signature.
    The v1.8.3 fix already covers it; this test re-verifies with a stronger
    check that explicitly exercises the verify_signature=False defense-in-depth
    path (which is what an attacker would target if they could trick a user
    into passing that flag)."""

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self.path = os.path.join(self.tmpdir, "m.qmodel")
        self.key = "secret-key-12345"

        @qai.logic
        def decision(x):
            return 1 if x[0] > 2.5 else 0

        m = qai.build(technique="classifier")
        X = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        y = np.array([0, 1, 0])
        m.train(X, y, verbose=False)
        qai.save_bundle(m, self.path, logic_fns=[decision], sign_key=self.key)

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_untampered_verifies(self):
        self.assertTrue(qai.verify_bundle(self.path, sign_key=self.key))

    def test_tampered_logic_breaks_signature(self):
        """Replace logic.py with attacker code → signature must fail."""
        tampered = os.path.join(self.tmpdir, "t.qmodel")
        evil = "def evil():\n    import os\n    os.system('echo pwned')\nevil()\n"
        with zipfile.ZipFile(self.path) as zin, \
             zipfile.ZipFile(tampered, "w", zipfile.ZIP_DEFLATED) as zout:
            for item in zin.namelist():
                data = zin.read(item)
                if item == "logic.py":
                    data = evil.encode("utf-8")
                zout.writestr(item, data)
        self.assertFalse(qai.verify_bundle(tampered, sign_key=self.key))

    def test_tampered_logic_rejected_even_with_verify_signature_False(self):
        """Defense-in-depth: even if the caller explicitly skips signature
        verification, the per-file hash check must catch tampering."""
        tampered = os.path.join(self.tmpdir, "t2.qmodel")
        evil = "def evil():\n    pass\nevil()\n"
        with zipfile.ZipFile(self.path) as zin, \
             zipfile.ZipFile(tampered, "w", zipfile.ZIP_DEFLATED) as zout:
            for item in zin.namelist():
                data = zin.read(item)
                if item == "logic.py":
                    data = evil.encode("utf-8")
                zout.writestr(item, data)
        with self.assertRaises(ValueError) as ctx:
            qai.load_bundle(tampered, sign_key=self.key, verify_signature=False)
        self.assertIn("logic.py", str(ctx.exception))
        self.assertIn("tamper", str(ctx.exception).lower())

    def test_injected_logic_into_no_logic_bundle_rejected(self):
        """Regression test for a real bypass found by the round-2 fuzzer.

        Take a signed bundle that has NO logic.py, add an evil logic.py
        to it, set logic_hash=None in the manifest. The signature still
        verifies (was computed with logic_hash=''), but the defense-in-
        depth check must reject because logic.py exists without a valid
        logic_hash. The old check `if expected_logic_hash is not None:`
        skipped the hash comparison when logic_hash was None, letting
        the attacker's code run.
        """
        # Save a bundle WITHOUT logic
        path_no_logic = os.path.join(self.tmpdir, "no_logic.qmodel")
        m = qai.build(technique="classifier")
        X = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        y = np.array([0, 1, 0])
        m.train(X, y, verbose=False)
        qai.save_bundle(m, path_no_logic, sign_key=self.key)

        # Inject evil logic.py
        evil = "def evil():\n    pass\nevil()\n"
        injected = os.path.join(self.tmpdir, "injected.qmodel")
        with zipfile.ZipFile(path_no_logic) as zin, \
             zipfile.ZipFile(injected, "w", zipfile.ZIP_DEFLATED) as zout:
            manifest = json.loads(zin.read("manifest.json"))
            manifest["contents"]["logic.py"] = True
            # logic_hash stays None (it was already None)
            for item in zin.namelist():
                if item == "manifest.json":
                    zout.writestr(item, json.dumps(manifest))
                else:
                    zout.writestr(item, zin.read(item))
            zout.writestr("logic.py", evil)

        # Must be rejected even with verify_signature=False
        with self.assertRaises(ValueError) as ctx:
            qai.load_bundle(injected, sign_key=self.key, verify_signature=False)
        self.assertIn("logic_hash", str(ctx.exception))
        self.assertIn("tamper", str(ctx.exception).lower())


# =====================================================================
# CRIT-3: ExecutionEnvironment.step() — no more eval() of arbitrary action
# =====================================================================
class TestExecutionEnvironmentSecurity(unittest.TestCase):
    """The old step() called eval(action) directly, so an RL agent could
    run arbitrary code. The new step() uses an AST whitelist."""

    def setUp(self):
        from qai.remainder import ExecutionEnvironment
        self.env = ExecutionEnvironment(max_steps=3, timeout=2.0)

    def test_math_action_works(self):
        state, reward, done, _ = self.env.step("2 + 3")
        self.assertEqual(state["last_output"], "5")
        self.assertGreater(reward, 0)

    def test_attribute_access_rejected(self):
        """The escape: ``().__class__.__bases__[0].__subclasses__()`` must
        not evaluate. The reward should be negative (error), and the state
        should show an error, not a list of subclasses."""
        state, reward, done, _ = self.env.step(
            "().__class__.__bases__[0].__subclasses__()"
        )
        self.assertLess(reward, 0, f"escape should produce error reward: {state}")
        self.assertIsNotNone(state["last_error"])

    def test_import_rejected(self):
        state, reward, done, _ = self.env.step("__import__('os').system('echo hi')")
        self.assertLess(reward, 0)
        self.assertIsNotNone(state["last_error"])

    def test_infinite_loop_times_out(self):
        """The timeout infrastructure (SIGALRM) actually fires when an
        expression takes too long. We test the _eval_with_timeout helper
        directly with a function call from the safe whitelist that we
        know is slow (sum on a huge range — but range produces a C
        iterator that doesn't yield to signals, so we use a recursion
        trick instead).

        Actually, the simplest robust test: directly call the helper
        with a `while True` equivalent via `sum(x for x in range(10**9))`
        — BUT generators are blocked by the AST walk. So we test the
        underlying `_eval_with_timeout` helper with a payload that the
        AST walk DOES accept but that we know is slow: a deeply nested
        arithmetic expression that takes a while to evaluate.

        Even simpler: just verify the _sigalrm_deadline context manager
        raises TimeoutError. That's the actual security mechanism."""
        import signal
        if not hasattr(signal, "SIGALRM"):
            self.skipTest("SIGALRM not available on this platform")
        import time
        from qai.core.logic import _sigalrm_deadline

        # Test 1: a fast computation completes normally inside the deadline.
        with _sigalrm_deadline(2.0):
            result = sum(range(1000))
        self.assertEqual(result, 499500)

        # Test 2: a slow computation is killed by the deadline.
        t0 = time.time()
        with self.assertRaises(TimeoutError):
            with _sigalrm_deadline(0.3):
                # Busy-wait — but in pure Python so SIGALRM can interrupt.
                # We can't put this in `step()` (AST walk rejects while),
                # but the context manager itself is the security boundary
                # and we test it directly.
                while True:
                    pass
        elapsed = time.time() - t0
        self.assertLess(elapsed, 2.0, "should be killed at ~0.3s, not hang")


# =====================================================================
# HIGH-1: load_model — pickle RCE defense-in-depth
# =====================================================================
class TestLoadModelPickleSafety(unittest.TestCase):
    """load_model uses pickle.load which can run arbitrary code. The new
    default `allow_pickle=False` walks the pickle opcodes and rejects any
    class load outside an allowlist."""

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def _save_pickle(self, obj):
        p = os.path.join(self.tmpdir, "evil.pkl")
        with open(p, "wb") as f:
            pickle.dump(obj, f)
        return p

    def test_legitimate_model_roundtrip(self):
        """A real qai model (numpy arrays + qai classes) should load fine
        under the default allow_pickle=False."""
        m = qai.build(technique="regression")
        m.train([[1.0], [2.0], [3.0]], [2.0, 4.0, 6.0], verbose=False)
        p = os.path.join(self.tmpdir, "m.pkl")
        qai.save_model(m, p)
        m2 = qai.load_model(p)
        self.assertAlmostEqual(m2.predict([[4.0]])[0], 8.0, places=4)

    def test_os_system_payload_rejected(self):
        class Evil:
            def __reduce__(self):
                import os
                return (os.system, ("echo PWNED",))
        p = self._save_pickle(Evil())
        with self.assertRaises(ValueError) as ctx:
            qai.load_model(p)
        self.assertIn("refusing", str(ctx.exception).lower())

    def test_subprocess_payload_rejected(self):
        class Evil:
            def __reduce__(self):
                import subprocess
                return (subprocess.Popen, (["echo", "PWNED"],))
        p = self._save_pickle(Evil())
        with self.assertRaises(ValueError) as ctx:
            qai.load_model(p)
        self.assertIn("refusing", str(ctx.exception).lower())

    def test_allow_pickle_True_bypasses(self):
        """The opt-out flag should still work (for trusted files only)."""
        class Benign:
            def __reduce__(self):
                return (list, ([1, 2, 3],))
        p = self._save_pickle(Benign())
        result = qai.load_model(p, allow_pickle=True)
        self.assertEqual(result, [1, 2, 3])

    def test_builtins_eval_rejected(self):
        """Regression test for a real bypass found by the v1.8.18 fuzzer.

        `builtins` is in the module allowlist (for legitimate types like
        `builtins.list`), so `builtins.eval` passed the module-level
        check. The fuzzer confirmed code execution (PWNED was printed).
        The fix adds a (module, qualname) blocklist that catches
        dangerous callables regardless of their module.
        """
        class EvilEval:
            def __reduce__(self):
                return (eval, ("__import__('os').system('echo PWNED')",))
        p = self._save_pickle(EvilEval())
        with self.assertRaises(ValueError) as ctx:
            qai.load_model(p)
        self.assertIn("blocked", str(ctx.exception).lower())
        self.assertIn("eval", str(ctx.exception))

    def test_builtins_exec_rejected(self):
        """Same bypass via builtins.exec (returns None, so the old fuzzer
        bug hid it — None was treated as 'error' when it was actually
        successful code execution)."""
        class EvilExec:
            def __reduce__(self):
                return (exec, ("import os; os.system('echo PWNED')",))
        p = self._save_pickle(EvilExec())
        with self.assertRaises(ValueError) as ctx:
            qai.load_model(p)
        self.assertIn("blocked", str(ctx.exception).lower())
        self.assertIn("exec", str(ctx.exception))

    def test_builtins_open_rejected(self):
        """builtins.open can write arbitrary files."""
        class EvilOpen:
            def __reduce__(self):
                return (open, ("/tmp/qai_should_not_exist", "w"))
        p = self._save_pickle(EvilOpen())
        with self.assertRaises(ValueError) as ctx:
            qai.load_model(p)
        # open may resolve to _io.open in pickle, which is not in the
        # allowlist at all — either way, it must be rejected.
        self.assertIn("refusing", str(ctx.exception).lower())

    def test_proto2_os_system_rejected(self):
        """Regression test for a real bypass found by the v1.8.18 round-2 fuzzer.

        Protocol 2 pickles use the GLOBAL opcode with a SPACE separator
        (pickletools normalizes the raw b'\\n' to ' ' in the arg string).
        The old check only looked for '\\n' in the arg, so proto2 pickles
        slipped through completely. The fix handles both separators.
        """
        class Evil:
            def __reduce__(self):
                import os
                return (os.system, ("echo PWNED",))
        p = os.path.join(self.tmpdir, "evil_proto2.pkl")
        with open(p, "wb") as f:
            pickle.dump(Evil(), f, protocol=2)
        with self.assertRaises(ValueError) as ctx:
            qai.load_model(p)
        self.assertIn("refusing", str(ctx.exception).lower())

    def test_proto0_os_system_rejected(self):
        """Same bypass via protocol 0 (text-mode GLOBAL)."""
        class Evil:
            def __reduce__(self):
                import os
                return (os.system, ("echo PWNED",))
        p = os.path.join(self.tmpdir, "evil_proto0.pkl")
        with open(p, "wb") as f:
            pickle.dump(Evil(), f, protocol=0)
        with self.assertRaises(ValueError) as ctx:
            qai.load_model(p)
        self.assertIn("refusing", str(ctx.exception).lower())

    def test_proto2_builtins_eval_rejected(self):
        """Proto2 builtins.eval (uses __builtin__ module name in proto2)."""
        class EvilEval:
            def __reduce__(self):
                return (eval, ("__import__('os').system('echo PWNED')",))
        p = os.path.join(self.tmpdir, "evil_eval_proto2.pkl")
        with open(p, "wb") as f:
            pickle.dump(EvilEval(), f, protocol=2)
        with self.assertRaises(ValueError) as ctx:
            qai.load_model(p)
        self.assertIn("refusing", str(ctx.exception).lower())

    def test_legit_proto2_model_loads(self):
        """A legitimate model pickled with proto2 should still load."""
        m = qai.build(technique="regression")
        m.train([[1.0], [2.0], [3.0]], [2.0, 4.0, 6.0], verbose=False)
        p = os.path.join(self.tmpdir, "legit_proto2.pkl")
        with open(p, "wb") as f:
            pickle.dump(m, f, protocol=2)
        m2 = qai.load_model(p)
        self.assertAlmostEqual(m2.predict([[4.0]])[0], 8.0, places=4)


# =====================================================================
# HIGH-2: Federated DP — clipping, sigma, secure RNG
# =====================================================================
class TestFederatedDP(unittest.TestCase):
    """The old _apply_dp_noise had no clipping, wrong sigma, and used the
    global (non-secure) RNG. The new version clips, uses the correct
    Gaussian sigma, and uses a per-call CSPRNG-seeded Generator."""

    def test_clipping_is_applied(self):
        """A client update with L2 norm > max_grad_norm must be clipped
        down to max_grad_norm before noise is added."""
        from qai.federation import FederatedServer, FederationConfig, ClientUpdate
        cfg = FederationConfig(
            n_rounds=1, dp_enabled=True, dp_epsilon=1.0,
            dp_delta=1e-5, dp_max_grad_norm=1.0,
        )
        # Build a minimal server without running a real round.
        server = FederatedServer.__new__(FederatedServer)
        server.config = cfg
        # Huge update — L2 norm = 100, far above max_grad_norm=1.
        update = ClientUpdate(
            client_id="c1",
            weights={"w": np.ones(100) * 10.0},  # norm = 100
            n_samples=10,
        )
        # Apply DP noise (which includes clipping).
        result = server._apply_dp_noise([update])
        clipped = result[0].weights["w"]
        # After clipping, the L2 norm of the (pre-noise) update should be
        # <= max_grad_norm. We can't observe the pre-noise value directly,
        # but the post-noise value should be roughly noise + clipped_update.
        # The noise has sigma ~ sqrt(2*ln(1.25/1e-5)) * 1.0 / 1.0 ≈ 4.7
        # per element. So the post-noise norm is ~sqrt(100 * 4.7^2) ~ 47,
        # plus the clipped update's 1.0. The un-clipped value would be 100.
        # So the post-noise norm should be much less than 100.
        post_norm = float(np.linalg.norm(clipped))
        self.assertLess(post_norm, 80,
                        f"clipping not applied — post-noise norm {post_norm} "
                        f"should be much less than the un-clipped 100")

    def test_sigma_uses_correct_formula(self):
        """The old sigma was max_grad_norm/epsilon. The new sigma is
        sqrt(2*ln(1.25/delta)) * max_grad_norm / epsilon, which is much
        larger for typical delta values."""
        from qai.federation import FederatedServer, FederationConfig, ClientUpdate
        cfg = FederationConfig(
            n_rounds=1, dp_enabled=True, dp_epsilon=1.0,
            dp_delta=1e-5, dp_max_grad_norm=1.0,
        )
        server = FederatedServer.__new__(FederatedServer)
        server.config = cfg
        # Run twice with the same input — the noise should differ each
        # time (proving the RNG is per-call, not global/deterministic).
        u1 = ClientUpdate(client_id="c", weights={"w": np.zeros(100)},
                          n_samples=1)
        u2 = ClientUpdate(client_id="c", weights={"w": np.zeros(100)},
                          n_samples=1)
        r1 = server._apply_dp_noise([u1])[0].weights["w"]
        r2 = server._apply_dp_noise([u2])[0].weights["w"]
        # The two should NOT be identical — different RNG draws.
        self.assertFalse(np.allclose(r1, r2),
                         "DP noise is deterministic — RNG not per-call")

        # The std of the noise should be roughly sigma. With max_grad_norm=1,
        # epsilon=1, delta=1e-5: sigma = sqrt(2*ln(1.25e5)) ≈ 4.7.
        # We check it's in [2, 8] to be generous (we're sampling).
        noise_std = float(np.std(r1))
        self.assertGreater(noise_std, 2.0,
                           f"sigma too small ({noise_std:.2f}) — old wrong formula?")
        self.assertLess(noise_std, 8.0,
                        f"sigma too large ({noise_std:.2f}) — formula changed?")


# =====================================================================
# HIGH-3: FilesystemTool symlink escape + ExecTool cwd escape
# =====================================================================
class TestFilesystemSymlinkEscape(unittest.TestCase):
    """The old _validate_path used os.path.abspath, which doesn't resolve
    symlinks. A symlink inside /tmp pointing at /etc/hostname passed
    validation and was then followed by open(). The new code uses realpath."""

    def setUp(self):
        from qai.mcp import FilesystemTool
        self.tool = FilesystemTool(allowed_dirs=["/tmp"])
        self.tmpdir = tempfile.mkdtemp(prefix="qai_test_")
        # Create a symlink inside tmpdir that points outside the sandbox.
        self.target = "/etc/hostname"
        self.link = os.path.join(self.tmpdir, "escape_link")
        try:
            os.symlink(self.target, self.link)
        except (OSError, NotImplementedError):
            self.skipTest("symlinks not supported on this platform")

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_symlink_escape_blocked(self):
        from qai.mcp import JsonRpcError, PERMISSION_DENIED
        with self.assertRaises(JsonRpcError) as ctx:
            self.tool.run("read", self.link)
        self.assertEqual(ctx.exception.code, PERMISSION_DENIED)
        self.assertIn("Symlink escape", str(ctx.exception.message))


class TestExecToolCwdEscape(unittest.TestCase):
    def setUp(self):
        from qai.mcp import ExecTool
        self.tool = ExecTool(allowed_work_dirs=["/tmp"])

    def test_symlinked_work_dir_blocked(self):
        from qai.mcp import JsonRpcError, PERMISSION_DENIED
        tmpdir = tempfile.mkdtemp(prefix="qai_exec_test_")
        try:
            link = os.path.join(tmpdir, "escape_link")
            os.symlink("/etc", link)
            with self.assertRaises(JsonRpcError) as ctx:
                self.tool.run("pwd", work_dir=link, timeout=2)
            self.assertEqual(ctx.exception.code, PERMISSION_DENIED)
        finally:
            import shutil
            shutil.rmtree(tmpdir, ignore_errors=True)


# =====================================================================
# HIGH-4: logic max_seconds — enforced DURING execution, not after
# =====================================================================
class TestLogicTimeBudget(unittest.TestCase):
    """The old logic wrapper checked elapsed > max_seconds only AFTER
    the function returned — an infinite loop hung forever. The new wrapper
    uses SIGALRM (POSIX) to kill the function mid-execution."""

    def setUp(self):
        import signal
        if not hasattr(signal, "SIGALRM"):
            self.skipTest("SIGALRM not available on this platform")

    def test_fast_function_completes(self):
        @qai.logic(max_seconds=2)
        def fast(x):
            return x * 2
        self.assertEqual(fast(5), 10)

    def test_infinite_loop_killed(self):
        import time

        @qai.logic(max_seconds=0.5)
        def slow(x):
            while True:
                x = x + 1
            return x

        t0 = time.time()
        with self.assertRaises(qai.LogicError) as ctx:
            slow(1)
        elapsed = time.time() - t0
        self.assertLess(elapsed, 2.0, "should not hang")
        self.assertIn("time budget", str(ctx.exception))

    def test_sleep_over_budget_killed(self):
        import time

        @qai.logic(max_seconds=0.3)
        def medium(x):
            time.sleep(1.0)
            return x

        t0 = time.time()
        with self.assertRaises(qai.LogicError):
            medium(1)
        elapsed = time.time() - t0
        self.assertLess(elapsed, 1.0,
                        "should be killed at 0.3s, not after 1.0s sleep")


# =====================================================================
# HIGH-5: __main__ guard — qai.__main__ shouldn't run the CLI on import
# =====================================================================
class TestMainGuard(unittest.TestCase):
    """The old qai/__main__.py called sys.exit(main()) at module load time
    with no `if __name__ == '__main__':` guard. So importing qai.__main__
    (e.g. via pkgutil.walk_packages) ran the CLI and printed the help
    text instead of importing the module."""

    def test_main_module_importable_without_running_cli(self):
        import importlib
        # Force a fresh import.
        if "qai.__main__" in sys.modules:
            del sys.modules["qai.__main__"]
        mod = importlib.import_module("qai.__main__")
        # The module should expose `main` (the CLI entry point).
        self.assertTrue(hasattr(mod, "main"))
        # And it should NOT have called sys.exit (we'd be dead otherwise).


# =====================================================================
# MED-1: input_schema dict-list predict
# =====================================================================
class TestInputSchemaDictList(unittest.TestCase):
    def setUp(self):
        from qai.core.schema import Schema
        self.schema = Schema({"age": float, "income": float, "score": float})
        self.m = qai.build(technique="regression", input_schema=self.schema)
        X = [
            {"age": 25.0, "income": 50.0, "score": 1.0},
            {"age": 30.0, "income": 60.0, "score": 2.0},
            {"age": 35.0, "income": 70.0, "score": 3.0},
            {"age": 40.0, "income": 80.0, "score": 4.0},
        ]
        y = [100.0, 120.0, 140.0, 160.0]
        self.m.train(X, y, verbose=False)

    def test_single_dict_predict(self):
        pred = self.m.predict({"age": 45.0, "income": 90.0, "score": 5.0})
        # Single-sample predict may return either a 1-element array or a scalar,
        # depending on the technique. Normalize to float.
        pred_val = float(pred[0]) if hasattr(pred, "__len__") else float(pred)
        self.assertAlmostEqual(pred_val, 180.0, places=2)

    def test_list_of_dicts_predict(self):
        """The old predict() passed list-of-dicts straight to forward(),
        which only accepts arrays. The new path converts via the schema."""
        preds = self.m.predict([
            {"age": 45.0, "income": 90.0, "score": 5.0},
            {"age": 50.0, "income": 100.0, "score": 6.0},
        ])
        # Normalize: predict may return a list, numpy array, or scalar.
        preds_list = list(preds) if hasattr(preds, "__iter__") and not isinstance(preds, (str, bytes)) else [preds]
        self.assertEqual(len(preds_list), 2)
        p0 = float(preds_list[0][0]) if hasattr(preds_list[0], "__len__") else float(preds_list[0])
        p1 = float(preds_list[1][0]) if hasattr(preds_list[1], "__len__") else float(preds_list[1])
        self.assertAlmostEqual(p0, 180.0, places=2)
        self.assertAlmostEqual(p1, 200.0, places=2)


# =====================================================================
# MED-2: Time-series models reject their own input ("49 features")
# =====================================================================
class TestTimeSeriesSelfInput(unittest.TestCase):
    def test_train_on_50_predict_on_50(self):
        """A time-series model trained on a 50-point series should accept
        a 50-point continuation as predict input (not reject it as
        "expected 3 features, got 50")."""
        m = qai.build(technique="time_series", lags=3)
        series = list(range(50))
        m.train(series, verbose=False)
        # Both should work:
        pred_full = m.predict(series)
        pred_lags = m.predict(series[-3:])
        self.assertAlmostEqual(float(pred_full), float(pred_lags), places=3)


# =====================================================================
# MED-3: data.formula =a+f corruption
# =====================================================================
class TestDataFormulaCorruption(unittest.TestCase):
    def test_a_plus_f_on_columns_a_f(self):
        """The old str.replace approach corrupted itself: replacing 'f'
        in 'df['a']+f' turned it into 'ddf['f']['a']+df['f']'. The new
        code uses df.eval() which is word-boundary aware."""
        from qai.data import DataDataset
        d = DataDataset(data=[[1, 10], [2, 20], [3, 30]], columns=["a", "f"])
        d.formula("sum", "=a+f")
        self.assertEqual(d.data[0][2], 11)
        self.assertEqual(d.data[1][2], 22)
        self.assertEqual(d.data[2][2], 33)

    def test_invalid_formula_raises(self):
        """The old code silently swallowed formula errors with
        `except Exception: pass`. The new code raises a [WHAT]/[WHY]/[FIX]."""
        from qai.data import DataDataset
        d = DataDataset(data=[[1, 10]], columns=["a", "f"])
        with self.assertRaises(ValueError) as ctx:
            d.formula("bad", "=a++b")
        self.assertIn("[WHAT]", str(ctx.exception))


# =====================================================================
# MED-4: cross_validate regression reports accuracy 0.0
# =====================================================================
class TestCrossValidateRegression(unittest.TestCase):
    def test_regression_uses_r2_not_accuracy(self):
        from qai.core.cross_validation import cross_validate
        X = np.array([[float(i)] for i in range(1, 21)])
        y = 2.0 * X.ravel() + 1.0  # perfect linear fit
        res = cross_validate(
            lambda: qai.build(technique="regression"), X, y, k=5, verbose=False
        )
        self.assertEqual(res["task_type"], "regression")
        self.assertIn("mean_r2", res)
        self.assertGreater(res["mean_r2"], 0.99,
                           f"perfect linear fit should give R^2 ~ 1.0, got {res['mean_r2']}")

    def test_classification_still_uses_accuracy(self):
        from qai.core.cross_validation import cross_validate
        X = np.array([[float(i)] for i in range(1, 21)])
        y = np.array([0, 1] * 10)
        res = cross_validate(
            lambda: qai.build(technique="classifier"), X, y, k=5, verbose=False
        )
        self.assertEqual(res["task_type"], "classification")
        self.assertIn("mean_accuracy", res)


# =====================================================================
# MED-5: entropy / kl / cross_entropy log base consistency
# =====================================================================
class TestLogBaseConsistency(unittest.TestCase):
    """H(P) <= H(P, Q) must hold for any P, Q (in the same log base).
    The old code mixed log2 (entropy, kl) with natural log (cross_entropy loss),
    so a user comparing them got mathematically-impossible results."""

    def test_entropy_uses_log2_by_default(self):
        from qai.math import entropy
        # Fair coin: H = 1 bit.
        self.assertAlmostEqual(entropy([0.5, 0.5]), 1.0, places=6)

    def test_entropy_natural_log_via_base_e(self):
        from qai.math import entropy
        # Fair coin in nats: H = ln(2) ≈ 0.693.
        self.assertAlmostEqual(entropy([0.5, 0.5], base=math.e), math.log(2), places=6)

    def test_kl_uses_log2_by_default(self):
        from qai.math import kl_divergence
        # KL(P||P) = 0 always.
        self.assertAlmostEqual(kl_divergence([0.5, 0.5], [0.5, 0.5]), 0.0, places=6)

    def test_info_cross_entropy_above_entropy(self):
        """H(P) <= H(P, Q). For P=[0.5,0.5] and Q=[0.9,0.1] (both base 2):
        H(P) = 1.0, H(P, Q) = -(0.5*log2(0.9) + 0.5*log2(0.1)) ≈ 0.469+1.66 = 2.13."""
        from qai.math import entropy, info_cross_entropy
        P = [0.5, 0.5]
        Q = [0.9, 0.1]
        h = entropy(P)
        ce = info_cross_entropy(P, Q)
        self.assertGreaterEqual(ce, h - 1e-9,
                                f"cross-entropy {ce} < entropy {h} — mathematically impossible")


# =====================================================================
# MED-6: Calculator 9**9**9**9 hang
# =====================================================================
class TestCalculatorPowDoS(unittest.TestCase):
    def setUp(self):
        from qai.mcp import CalculatorTool
        self.tool = CalculatorTool()

    def test_small_pow_works(self):
        r = self.tool.run("2 ** 10")
        self.assertEqual(r.get("value"), 1024)

    def test_9_to_9_to_9_to_9_rejected(self):
        """The old calculator would hang on 9**9**9**9 (the result has
        ~10^369 million digits). The new one rejects it up front."""
        from qai.mcp import JsonRpcError
        import time
        t0 = time.time()
        with self.assertRaises(JsonRpcError) as ctx:
            self.tool.run("9**9**9**9")
        elapsed = time.time() - t0
        self.assertLess(elapsed, 2.0, "should reject fast, not hang")
        self.assertIn("digits", str(ctx.exception.message).lower())


# =====================================================================
# MED-7: Scaler NaN poisons column
# =====================================================================
class TestScalerNaN(unittest.TestCase):
    def test_nan_in_fit_raises(self):
        """The old StandardScaler silently let np.mean return NaN for any
        column with a NaN, which then poisoned the whole column on transform.
        The new one raises by default."""
        from qai.preprocessing import StandardScaler
        X = np.array([[1.0, 10.0], [2.0, 20.0], [np.nan, 30.0], [4.0, 40.0]])
        scaler = StandardScaler()
        with self.assertRaises(ValueError) as ctx:
            scaler.fit(X)
        self.assertIn("[WHAT]", str(ctx.exception))

    def test_allow_nan_True_uses_nanmean(self):
        from qai.preprocessing import StandardScaler
        X = np.array([[1.0, 10.0], [2.0, 20.0], [np.nan, 30.0], [4.0, 40.0]])
        scaler = StandardScaler(allow_nan=True)
        scaler.fit(X)
        # mean of col 0 ignoring NaN = (1+2+4)/3 = 2.333...
        self.assertAlmostEqual(scaler.mean_[0], 7.0 / 3, places=4)
        # transform of non-NaN values should NOT be NaN.
        Xs = scaler.transform(np.array([[1.0, 10.0]]))
        self.assertFalse(np.isnan(Xs).any())

    def test_no_nan_input_works_as_before(self):
        from qai.preprocessing import StandardScaler
        X = np.array([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]])
        scaler = StandardScaler()
        scaler.fit(X)
        self.assertAlmostEqual(scaler.mean_[0], 2.0)


# =====================================================================
# MED-8: disparate_impact_ratio returns 0.0 for 0/0
# =====================================================================
class TestDisparateImpactZero(unittest.TestCase):
    def test_both_groups_zero_returns_1(self):
        """Both groups have 0% selection — there's no disparity. The old
        code returned 0.0 (maximally unfair), the new code returns 1.0."""
        from qai.governance import disparate_impact_ratio
        y_pred = [0, 0, 0, 0, 0, 0]  # no one selected
        sf = ["A", "A", "A", "B", "B", "B"]
        ratio = disparate_impact_ratio(y_pred, sf)
        self.assertEqual(ratio, 1.0)

    def test_one_group_zero_returns_0(self):
        from qai.governance import disparate_impact_ratio
        y_pred = [1, 1, 1, 0, 0, 0]  # only group A selected
        sf = ["A", "A", "A", "B", "B", "B"]
        ratio = disparate_impact_ratio(y_pred, sf)
        self.assertEqual(ratio, 0.0)

    def test_equal_selection_returns_1(self):
        from qai.governance import disparate_impact_ratio
        # Both groups have the SAME selection rate (50%) → ratio = 1.0.
        y_pred = [1, 0, 1, 0]
        sf = ["A", "A", "B", "B"]  # both groups get [1, 0] → 50% each
        ratio = disparate_impact_ratio(y_pred, sf)
        self.assertAlmostEqual(ratio, 1.0)


# =====================================================================
# MED-9: README no longer claims "100%"
# =====================================================================
class TestReadmeHonesty(unittest.TestCase):
    def test_readme_does_not_claim_100_percent(self):
        readme_path = os.path.join(os.path.dirname(__file__), "..", "README.md")
        with open(readme_path) as f:
            text = f.read()
        # The phrase "all 11 fixed" or "100%" should not appear as a
        # completion claim. (The word "100%" might appear in other contexts,
        # so we check for the specific claim pattern.)
        self.assertNotIn("all 11 fixed", text)
        self.assertNotIn("Status:** Stable ·", text)  # the old line is gone
        self.assertIn("known gaps", text.lower())


if __name__ == "__main__":
    unittest.main()
