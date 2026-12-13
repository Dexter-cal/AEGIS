# Security Policy

## Trust Model

QAI's security boundary is designed around the following assumptions:

### Trusted
- **The framework code itself** — you installed qai from a trusted source (PyPI, GitHub main).
- **Your own training data** — you generated or vetted it.
- **Your own model files** — you trained the model yourself on the same machine.

### Untrusted
- **Model files from other people** — `.pkl`, `.qmodel`, `.pt` files received over the network, email, or downloaded from untrusted sources.
- **User-supplied code** — code passed to `CodeEvalTool`, `ExecutionEnvironment.step()`, or `@qai.logic` functions.
- **Federated client updates** — weights from clients you don't control.
- **Bundle logic files** — `logic.py` inside `.qmodel` bundles from untrusted sources.

## Security Features

### 1. Pickle Safety (`qai.load_model`)

`load_model` uses `pickle.load`, which can execute arbitrary code. The default
`allow_pickle=False` walks the pickle opcodes and rejects any class load from
non-allowlisted modules (os, subprocess, etc.) or blocked qualnames
(builtins.eval, builtins.exec, etc.).

**What it protects against:** common RCE payloads (os.system, subprocess.Popen,
builtins.eval).

**What it does NOT protect against:** a sufficiently clever attacker who
smuggles a payload using only allowlisted modules (numpy, sklearn, etc.). The
allowlist is defense-in-depth, not a sandbox.

**For untrusted files:** use `qai.load_bundle` (the `.qmodel` format) instead.
It uses JSON + `.npy` (no pickle) and supports HMAC-SHA256 signing.

### 2. Bundle Signing (`qai.save_bundle` / `qai.load_bundle`)

`.qmodel` bundles are ZIP archives containing JSON metadata + `.npy` weights +
optional `logic.py`. Every file is covered by the HMAC-SHA256 signature,
including `logic.py` (which is `exec`'d at load time).

**Defense-in-depth:** even if the caller skips signature verification
(`verify_signature=False`), per-file hash checks catch tampering before
`logic.py` is executed.

**What it protects against:** tampering with any file in the bundle after
signing.

**What it does NOT protect against:** a malicious signing key — if the
attacker has your `sign_key`, they can create valid signatures.

### 3. Code Execution Sandbox (`CodeEvalTool`)

The MCP `CodeEvalTool` runs user-supplied Python in a restricted environment:

- **AST whitelist:** rejects all attribute access, imports, lambdas, dunders,
  and dangerous builtins (eval, exec, open, getattr, etc.).
- **Child process:** user code runs in a forked child process with a hard
  wall-clock timeout (default 5s, max 30s). On timeout, the child is SIGKILLed.
- **Limited builtins:** only numeric/collection functions (abs, min, max, len,
  range, etc.). No `type`, `isinstance`, `getattr`, `locals`, `globals`.

**What it protects against:** arbitrary code execution via the classic
`().__class__.__bases__[0].__subclasses__()` escape and similar attribute-walk
attacks.

**What it does NOT protect against:** a vulnerability in the Python interpreter
itself, or a bug in the AST walk (if you find one, please report it).

### 4. Filesystem Sandbox (`FilesystemTool`)

Path validation uses `os.path.realpath` (not `abspath`) so symlinks are
resolved before validation. A symlink inside the allowed directory that points
outside is rejected.

### 5. Federated Differential Privacy

The `_apply_dp_noise` method implements the Gaussian mechanism for DP-SGD:

- **L2 clipping:** every client update is clipped to `dp_max_grad_norm` before
  noise is added.
- **Correct sigma:** `sigma = sqrt(2 * ln(1.25 / delta)) * sensitivity / epsilon`
- **CSPRNG:** per-call `np.random.default_rng()` seeded from OS entropy.

**What it provides:** (epsilon, delta)-differential privacy under the advanced
composition theorem.

**What it does NOT provide:** a formal DP proof — the composition accounting is
a simple per-round sum, not a moments accountant. For production DP, integrate a
real DP accountant.

## Reporting a Vulnerability

If you find a security vulnerability:

1. **Do NOT open a public issue.**
2. Email the maintainer directly.
3. Include a proof-of-concept if possible.
4. You will receive a response within 48 hours.

## Known Limitations

- **`ExecTool` command-level sandboxing:** the `ExecTool` restricts the initial
  `work_dir` but the command itself can `cd` anywhere. This is inherent to
  running a shell command — if you need command-level sandboxing, use a
  container.
- **`allow_pickle=True` bypasses all pickle safety:** only use for files you
  wrote yourself.
- **Windows lacks `SIGALRM`:** the `@qai.logic` timeout and
  `ExecutionEnvironment` timeout are not enforced on Windows. The time budget
  is still checked after the function returns, but an infinite loop will hang.
- **The pickle allowlist is not a sandbox:** a determined attacker may find a
  payload using only allowlisted modules. Use `.qmodel` bundles for untrusted
  models.
