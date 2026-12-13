"""
qai.core.persistence -- Binary serialization for trained qai models.
Provides save_model(model, filepath) and load_model(filepath).

Security note
-------------
``load_model`` uses ``pickle.load``, which deserializes *arbitrary Python
objects*. A malicious ``.pkl`` file crafted by an attacker can execute
arbitrary code at load time — this is a well-known pickle
footgun (https://docs.python.org/3/library/pickle.html#module-pickle).

``load_model`` is therefore ONLY safe for files you wrote yourself on the
same machine. Do NOT use it to load ``.pkl`` files received over the
network, attached to emails, downloaded from untrusted sources, etc.

For sharing models across trust boundaries, use one of these instead:

    - ``qai.save_bundle`` / ``qai.load_bundle`` with a ``sign_key=`` —
      the .qmodel format is a ZIP of JSON + .npy weights (no pickle), and
      the signature covers every file including ``logic.py``.
    - ``qai.save_model`` followed by manual inspection of the .pkl before
      ``load_model``.

The new ``allow_pickle=False`` flag (the default) refuses to load a pickle
that contains class names outside a small allowlist, which prevents the
common RCE payloads (``os.system``, ``subprocess.Popen``, ``builtins.eval``,
etc.). Set ``allow_pickle=True`` to restore the old behavior, but only for
files you trust.
"""
from __future__ import annotations
import pickle
import os
import io
from typing import Any, Dict, List


# A small allowlist of module roots whose classes may legitimately appear
# in a qai-model pickle. Anything else (os.*, subprocess.*, etc.) is
# rejected when allow_pickle=False. This is defense-in-depth — it stops
# the common RCE payloads, but a sufficiently clever attacker may still
# smuggle in a payload using only allowlisted modules. The real fix is
# to use qai.save_bundle / load_bundle instead.
_ALLOWED_PICKLE_MODULES = frozenset({
    "qai", "numpy", "torch", "sklearn", "scipy", "pandas",
    "builtins", "__builtin__",  # Python 3 and Python 2 name for builtins
    "collections", "types", "functools", "operator",
    "copyreg", "_codecs", "io", "json",
})

# Even if the module IS allowlisted, these specific (module, qualname)
# pairs are ALWAYS blocked — they're the dangerous callables that an
# attacker can use to escape the allowlist. The fuzzer found that
# `builtins.eval` and `builtins.exec` passed the module-level allowlist
# because `builtins` is allowlisted (for legitimate types like
# `builtins.list`); the qualname blocklist closes that hole.
_BLOCKED_PICKLE_QUALNAMES = frozenset({
    # builtins — code execution / introspection (Python 3 name)
    ("builtins", "eval"), ("builtins", "exec"), ("builtins", "compile"),
    ("builtins", "open"), ("builtins", "input"), ("builtins", "breakpoint"),
    ("builtins", "__import__"),
    ("builtins", "getattr"), ("builtins", "setattr"), ("builtins", "delattr"),
    ("builtins", "hasattr"),
    ("builtins", "vars"), ("builtins", "dir"), ("builtins", "globals"),
    ("builtins", "locals"),
    ("builtins", "exit"), ("builtins", "quit"),
    # __builtin__ — same dangerous callables, Python 2 name (proto2 pickles)
    ("__builtin__", "eval"), ("__builtin__", "exec"), ("__builtin__", "compile"),
    ("__builtin__", "open"), ("__builtin__", "input"),
    ("__builtin__", "__import__"),
    ("__builtin__", "getattr"), ("__builtin__", "setattr"), ("__builtin__", "delattr"),
    ("__builtin__", "hasattr"),
    ("__builtin__", "vars"), ("__builtin__", "dir"), ("__builtin__", "globals"),
    ("__builtin__", "locals"),
    # os — system/shell
    ("os", "system"), ("os", "popen"), ("os", "execv"), ("os", "execve"),
    ("os", "execl"), ("os", "execvp"), ("os", "execvpe"),
    ("os", "spawnl"), ("os", "spawnle"), ("os", "spawnlp"),
    ("os", "spawnv"), ("os", "spawnve"),
    # subprocess
    ("subprocess", "Popen"), ("subprocess", "call"), ("subprocess", "run"),
    ("subprocess", "check_call"), ("subprocess", "check_output"),
    # pickle itself (can be used to smuggle more)
    ("pickle", "loads"), ("pickle", "load"),
    ("pickle", "Unpickler"),
    ("_pickle", "loads"), ("_pickle", "load"),
    ("_pickle", "Unpickler"),
    # shutil — destructive
    ("shutil", "rmtree"), ("shutil", "move"),
    # webbrowser
    ("webbrowser", "open"),
    # ctypes — FFI escape
    ("ctypes", "CDLL"), ("ctypes", "POINTER"),
})


def _check_pickle_safety(path: str) -> None:
    """Walk the pickle opcodes and reject any class load outside the allowlist.

    Uses ``pickletools.genops`` to scan the pickle bytecode without executing
    it. Tracks the unicode-string values that feed each STACK_GLOBAL opcode
    (including strings pulled from the memo via BINGET / LONG_BINGET), so we
    can identify the module + qualname being loaded.
    """
    import pickletools
    with open(path, "rb") as f:
        data = f.read()
    bio = io.BytesIO(data)
    # We simulate just enough of the pickle stack to identify the two
    # strings that precede each STACK_GLOBAL. The memo maps an int id to
    # a value we've seen. We don't track non-string values — they just
    # get pushed as a placeholder None so the stack depth stays correct.
    memo: Dict[int, Any] = {}
    stack: List[Any] = []
    try:
        for opcode, arg, pos in pickletools.genops(bio):
            name = opcode.name
            if name in ("SHORT_BINUNICODE", "BINUNICODE", "UNICODE",
                        "BINSTRING", "SHORT_BINSTRING"):
                stack.append(arg if isinstance(arg, str) else None)
            elif name == "MEMOIZE" and stack:
                # Memoize the top of stack under the next memo id.
                memo[len(memo)] = stack[-1]
            elif name in ("BINGET", "LONG_BINGET"):
                # Push the memoized value back onto the stack.
                if isinstance(arg, int) and arg in memo:
                    stack.append(memo[arg])
                else:
                    stack.append(None)
            elif name == "STACK_GLOBAL":
                # Pops the top two items (qualname, module) and loads the
                # class. We inspect them; if either is a non-allowlisted
                # module root, OR the (module, qualname) pair is on the
                # blocked qualname list, reject.
                if len(stack) >= 2:
                    qual = stack[-1]
                    mod = stack[-2]
                    if isinstance(mod, str) and isinstance(qual, str):
                        root = mod.split(".", 1)[0] if mod else ""
                        if root not in _ALLOWED_PICKLE_MODULES:
                            raise ValueError(
                                f"[WHAT] load_model refusing to unpickle class "
                                f"{mod!r}.{qual!r}\n"
                                f"[WHY] Pickle can execute arbitrary code at "
                                f"load time. A class from {mod!r} is not in "
                                f"the allowlist {sorted(_ALLOWED_PICKLE_MODULES)}.\n"
                                f"[FIX] Either trust this file and pass "
                                f"allow_pickle=True, OR switch to "
                                f"qai.save_bundle / qai.load_bundle (the "
                                f".qmodel format) which uses JSON + .npy."
                            )
                        # Even allowlisted modules have dangerous callables.
                        # E.g. `builtins.eval` passes the module check but
                        # is an RCE primitive. The qualname blocklist catches
                        # these regardless of module.
                        if (mod, qual) in _BLOCKED_PICKLE_QUALNAMES:
                            raise ValueError(
                                f"[WHAT] load_model refusing to unpickle "
                                f"blocked callable {mod!r}.{qual!r}\n"
                                f"[WHY] Even though {mod!r} is in the "
                                f"module allowlist, {qual!r} is a dangerous "
                                f"callable (code execution, shell, file I/O, "
                                f"etc.) that an attacker can use via pickle's "
                                f"__reduce__ mechanism.\n"
                                f"[FIX] Either trust this file and pass "
                                f"allow_pickle=True, OR switch to "
                                f"qai.save_bundle / qai.load_bundle (the "
                                f".qmodel format) which uses JSON + .npy."
                            )
                # STACK_GLOBAL pops 2 and pushes 1.
                if len(stack) >= 2:
                    stack.pop(); stack.pop()
                stack.append("<class>")
            elif name == "GLOBAL" and isinstance(arg, str):
                # GLOBAL opcode format in the raw bytes is
                # b'c' + module + b'\n' + name + b'\n', but pickletools
                # normalizes the separator to a SPACE in the arg string
                # (i.e. arg = "module name"). We need to handle BOTH
                # separators to catch proto0/proto2 pickles. The fuzzer
                # found that proto2 pickles slipped through because the
                # old code only checked for "\n".
                if "\n" in arg:
                    mod, qual = arg.split("\n", 1)
                elif " " in arg:
                    mod, qual = arg.split(" ", 1)
                else:
                    mod, qual = arg, ""
                root = mod.split(".", 1)[0] if mod else ""
                if root not in _ALLOWED_PICKLE_MODULES:
                    raise ValueError(
                        f"[WHAT] load_model refusing to unpickle class from "
                        f"non-allowlisted module {mod!r}\n"
                        f"[WHY] Pickle can execute arbitrary code at load "
                        f"time. A class from {mod!r} is not in the allowlist "
                        f"{sorted(_ALLOWED_PICKLE_MODULES)}.\n"
                        f"[FIX] Either trust this file and pass "
                        f"allow_pickle=True, OR switch to qai.save_bundle / "
                        f"qai.load_bundle (the .qmodel format) which uses "
                        f"JSON + .npy and is safe to share."
                    )
                if (mod, qual) in _BLOCKED_PICKLE_QUALNAMES:
                    raise ValueError(
                        f"[WHAT] load_model refusing to unpickle blocked "
                        f"callable {mod!r}.{qual!r}\n"
                        f"[WHY] {qual!r} is a dangerous callable (code "
                        f"execution, shell, file I/O, etc.) that an attacker "
                        f"can use via pickle's __reduce__ mechanism.\n"
                        f"[FIX] Either trust this file and pass "
                        f"allow_pickle=True, OR switch to qai.save_bundle / "
                        f"qai.load_bundle (the .qmodel format) which uses "
                        f"JSON + .npy and is safe to share."
                    )
            # We don't simulate every opcode — only the ones that
            # interact with string tracking. Unknown opcodes may leave
            # the stack in a wrong state, but we'll still catch any
            # STACK_GLOBAL where the strings happen to be the most
            # recent items on the stack.
    except ValueError:
        raise
    except Exception:
        # If we can't scan the pickle (e.g. it's not actually pickle
        # format), let pickle.load raise the real error below.
        pass


def save_model(model, filepath: str) -> str:
    """Serialize a trained qai Model or Pipeline object to disk.

    Uses Python's pickle. See the module docstring for why this is unsafe
    for sharing across trust boundaries — use ``qai.save_bundle`` instead.
    """
    with open(filepath, "wb") as f:
        pickle.dump(model, f)
    return filepath


def load_model(filepath: str, allow_pickle: bool = False):
    """Load a serialized qai Model or Pipeline object from disk.

    Args:
        filepath: Path to a pickle file produced by ``save_model``.
        allow_pickle: When False (the default), the pickle is scanned
            BEFORE unpickling and rejected if it references classes from
            modules outside a small allowlist. This blocks the common
            RCE payloads (os.system, subprocess.Popen, etc.) but is NOT
            a complete sandbox. When True, the pickle is loaded
            unrestricted — only do this for files you wrote yourself.

    Returns:
        The deserialized Model / Pipeline.

    Raises:
        ValueError: if ``allow_pickle=False`` and the pickle references
            a non-allowlisted class.
        FileNotFoundError: if the file doesn't exist.

    Security:
        Pickle can run arbitrary code at load time. The default
        ``allow_pickle=False`` is defense-in-depth, not a sandbox. For
        untrusted files, use ``qai.load_bundle`` (the .qmodel format)
        instead.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Model file not found: '{filepath}'")
    if not allow_pickle:
        _check_pickle_safety(filepath)
    with open(filepath, "rb") as f:
        model = pickle.load(f)
    return model

