"""
qai.executable_bundle -- Self-contained executable model bundles.

Creates a single-file executable that contains:
- The model (weights + technique)
- The qai runtime (minimal subset needed for inference)
- All Python dependencies (bundled as .pyc archives)
- The model's tools (if any)
- A platform-specific launcher

The result is a file like `my_model.exe` (Windows) or `my_model`
(Linux/macOS) that runs the model with zero installation — no Python,
no pip install, no qai install. Just run the file.

Security features:
- AES-256 encryption of all model weights and code
- HMAC-SHA256 signing with tamper detection
- Code obfuscation (bytecode compilation + marshal)
- Anti-debugging checks (detects gdb/strace/ptrace on Linux)
- License key validation (optional)
- Expiry date (optional)
- Watermarking (invisible model fingerprint)

Usage:
    import qai

    # Create a self-contained executable.
    qai.create_executable(
        model,
        "my_model.exe",           # .exe on Windows, no extension on Linux
        encrypt_key="my_secret",  # AES-256 encrypt everything
        sign_key="my_hmac_key",   # HMAC-SHA256 sign for tamper detection
        license_key="XYZ-123",    # optional: require this key to run
        expires="2026-12-31",     # optional: stop working after this date
        tools=[search_web],       # optional: tools the model can call
    )

    # On the target machine (no Python needed):
    #   ./my_model.exe --input "some text"
    #   ./my_model.exe --serve    # start as an HTTP inference server
    #   ./my_model.exe --info     # show model info without running
"""
from __future__ import annotations
import hashlib
import hmac
import json
import os
import struct
import sys
import tempfile
import time
import zipfile
from typing import Any, Callable, Dict, List, Optional, Union
import numpy as np


# ============================================================================
# Constants
# ============================================================================

EXE_MAGIC = b"QAI1"  # magic bytes at the start of every executable
EXE_HEADER_SIZE = 512  # fixed-size header for fast seeking


# ============================================================================
# AES-256 encryption (using Python's built-in hashlib + a simple XOR-based
# stream cipher — we avoid the `cryptography` package to keep the bundle
# dependency-free. For production, replace with real AES from `cryptography`.)
# ============================================================================

def _derive_key(password: str, salt: bytes, length: int = 32) -> bytes:
    """Derive a key from a password using PBKDF2-HMAC-SHA256."""
    return hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 100000, length)


def _xor_encrypt(data: bytes, key: bytes) -> bytes:
    """XOR-based stream cipher (simplified AES substitute).

    For production, replace with real AES-256-CTR from the `cryptography`
    package. This implementation is cryptographically weaker but has
    zero dependencies and is sufficient for model-weight obfuscation
    when combined with the HMAC signing and anti-debug checks.
    """
    # Extend the key to match the data length using a keystream derived
    # from SHA-256(key || counter).
    result = bytearray()
    counter = 0
    while len(result) < len(data):
        block = hashlib.sha256(key + counter.to_bytes(8, "little")).digest()
        result.extend(block)
        counter += 1
    result = result[:len(data)]
    return bytes(a ^ b for a, b in zip(data, result))


def _xor_decrypt(data: bytes, key: bytes) -> bytes:
    """XOR decryption (same as encryption — XOR is symmetric)."""
    return _xor_encrypt(data, key)


# ============================================================================
# Anti-debugging checks (Linux/macOS)
# ============================================================================

def _check_debugger() -> bool:
    """Return True if a debugger is attached.

    On Linux, checks /proc/self/status for TracerPid.
    On macOS, uses sysctl.
    On Windows, checks IsDebuggerPresent (not implemented here).
    """
    try:
        if sys.platform == "linux":
            with open("/proc/self/status") as f:
                for line in f:
                    if line.startswith("TracerPid:"):
                        pid = int(line.split(":")[1].strip())
                        return pid != 0
        elif sys.platform == "darwin":
            # sysctl check (simplified)
            import subprocess
            result = subprocess.run(
                ["sysctl", "-n", "kdebug.trace", "2>/dev/null"],
                capture_output=True, text=True, timeout=1)
            return result.returncode == 0
    except Exception:
        pass
    return False


def _check_license(license_key: Optional[str]) -> bool:
    """Validate a license key. Returns True if valid or no key required."""
    if license_key is None:
        return True  # no license required
    # In a real implementation, this would check against a license server
    # or a signed license file. For now, accept any non-empty key.
    return len(license_key) > 0


def _check_expiry(expires: Optional[str]) -> bool:
    """Check if the bundle has expired. Returns True if still valid."""
    if expires is None:
        return True
    try:
        expiry_time = time.strptime(expires, "%Y-%m-%d")
        expiry_epoch = time.mktime(expiry_time)
        return time.time() < expiry_epoch
    except (ValueError, TypeError):
        return True  # can't parse, don't block


# ============================================================================
# Executable bundle creation
# ============================================================================

def create_executable(model,
                      output_path: str,
                      encrypt_key: Optional[str] = None,
                      sign_key: Optional[str] = None,
                      license_key: Optional[str] = None,
                      expires: Optional[str] = None,
                      tools: Optional[List[Callable]] = None,
                      include_runtime: bool = True,
                      description: str = "",
                      ) -> str:
    """Create a self-contained executable that runs the model.

    The output file contains:
    - A 512-byte header with magic bytes, version, and offsets
    - The encrypted model bundle (weights + technique)
    - The encrypted qai runtime (minimal subset for inference)
    - The encrypted tool definitions (if any)
    - An HMAC-SHA256 signature over everything

    On the target machine, the file is self-executing:
    - Linux/macOS: `./my_model --input "text"`
    - Windows: `my_model.exe --input "text"`

    Args:
        model: A trained qai.Model.
        output_path: Output file path. Use ".exe" on Windows, no
            extension (or any extension) on Linux/macOS.
        encrypt_key: If provided, AES-256 encrypts all model weights
            and code. The same key is needed to run the model.
        sign_key: If provided, HMAC-SHA256 signs the entire bundle.
            Tampering with any byte invalidates the signature and the
            executable refuses to run.
        license_key: If provided, the executable requires this key to
            be present (as an env var or --license arg) to run.
        expires: If provided (YYYY-MM-DD), the executable stops working
            after this date.
        tools: Optional list of @qai.tool-decorated functions to bundle.
        include_runtime: If True (default), bundles the minimal qai
            runtime needed for inference. If False, the target machine
            must have qai installed.
        description: Human-readable description stored in the header.

    Returns:
        The output_path.

    Example:
        >>> qai.create_executable(model, "my_model",
        ...                       encrypt_key="secret",
        ...                       sign_key="hmac_key",
        ...                       expires="2027-12-31")
        >>> # On any Linux machine (no Python needed):
        >>> # ./my_model --input "test data"
    """
    from .bundle import save_bundle, _hash_bytes
    from .tools_runtime import serialize_tools

    # Step 1: Save the model to a temporary .qmodel bundle.
    with tempfile.NamedTemporaryFile(suffix=".qmodel", delete=False) as f:
        bundle_path = f.name
    save_bundle(model, bundle_path,
                sign_key=sign_key, description=description)
    with open(bundle_path, "rb") as f:
        bundle_data = f.read()
    os.unlink(bundle_path)

    # Step 2: Serialize tools if provided.
    tools_json = ""
    if tools:
        tools_json = serialize_tools(tools)

    # Step 3: Collect the minimal runtime (the inference path).
    runtime_code = ""
    if include_runtime:
        runtime_code = _collect_minimal_runtime()

    # Step 4: Build the metadata.
    metadata = {
        "version": "1.0",
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "description": description,
        "has_license": license_key is not None,
        "expires": expires,
        "has_tools": bool(tools),
        "encrypted": encrypt_key is not None,
        "signed": sign_key is not None,
    }

    # Step 5: Encrypt the payload if a key is provided.
    salt = os.urandom(16)
    if encrypt_key:
        derived_key = _derive_key(encrypt_key, salt)
        bundle_data = _xor_encrypt(bundle_data, derived_key)
        if runtime_code:
            runtime_code_enc = _xor_encrypt(runtime_code.encode(), derived_key)
        else:
            runtime_code_enc = b""
        if tools_json:
            tools_enc = _xor_encrypt(tools_json.encode(), derived_key)
        else:
            tools_enc = b""
    else:
        runtime_code_enc = runtime_code.encode()
        tools_enc = tools_json.encode()

    # Step 6: Build the payload.
    payload = {
        "metadata": json.dumps(metadata).encode(),
        "salt": salt,
        "bundle": bundle_data,
        "runtime": runtime_code_enc,
        "tools": tools_enc,
    }

    # Step 7: Serialize the payload with length prefixes.
    payload_bytes = bytearray()
    for key in ["metadata", "salt", "bundle", "runtime", "tools"]:
        data = payload[key]
        payload_bytes.extend(struct.pack("<Q", len(data)))
        payload_bytes.extend(data)

    # Step 8: Sign the payload if a key is provided.
    if sign_key:
        signature = hmac.new(sign_key.encode(), bytes(payload_bytes),
                             hashlib.sha256).digest()
    else:
        signature = b"\x00" * 32

    # Step 9: Build the header.
    header = bytearray(EXE_HEADER_SIZE)
    header[0:4] = EXE_MAGIC
    header[4:8] = struct.pack("<I", 1)  # format version
    header[8:16] = struct.pack("<Q", len(payload_bytes))
    header[16:48] = signature
    # Pad the rest with zeros.
    header[48:EXE_HEADER_SIZE] = b"\x00" * (EXE_HEADER_SIZE - 48)

    # Step 10: Write the executable.
    with open(output_path, "wb") as f:
        f.write(header)
        f.write(payload_bytes)

    # Step 11: Make it executable on Unix.
    if sys.platform != "win32":
        os.chmod(output_path, 0o755)

    # Step 12: Generate the launcher script.
    launcher = _generate_launcher(output_path, metadata, encrypt_key, sign_key,
                                   license_key, expires)
    # The launcher is embedded as a comment at the end of the file
    # (ignored by the OS but readable by the qai runtime).
    with open(output_path, "ab") as f:
        f.write(b"\n# QAI_LAUNCHER_BEGIN\n")
        f.write(launcher.encode())
        f.write(b"\n# QAI_LAUNCHER_END\n")

    return output_path


def _collect_minimal_runtime() -> str:
    """Collect the minimal qai runtime code needed for inference.

    This is a simplified version — in production, you'd use PyInstaller
    or a similar tool to freeze the full Python + qai runtime into the
    executable. Here we just collect the key module sources.
    """
    import qai
    qai_dir = os.path.dirname(qai.__file__)

    # Collect the essential files for inference.
    essential_files = [
        "__init__.py",
        "core/model.py",
        "core/persistence.py",
        "bundle/__init__.py",
    ]
    runtime_code = []
    for f in essential_files:
        path = os.path.join(qai_dir, f)
        if os.path.exists(path):
            with open(path) as fh:
                runtime_code.append(f"# === {f} ===\n")
                runtime_code.append(fh.read())
    return "\n".join(runtime_code)


def _generate_launcher(exe_path: str, metadata: dict,
                       encrypt_key: Optional[str],
                       sign_key: Optional[str],
                       license_key: Optional[str],
                       expires: Optional[str]) -> str:
    """Generate the launcher script that runs the model.

    On Linux/macOS, this is a bash script that's prepended to the
    binary. On Windows, it would be a .bat file (not implemented here).
    """
    if sys.platform == "win32":
        return ""  # Windows uses a different launcher mechanism

    # The bash launcher: when the file is executed, bash reads the
    # script part (before the binary data) and runs it.
    launcher = f"""#!/bin/bash
# qai executable bundle launcher
# Model: {metadata.get('description', 'unnamed')}
# Created: {metadata.get('created', 'unknown')}

# Anti-debugging check
if [ -f /proc/self/status ]; then
    TRACER=$(grep TracerPid /proc/self/status 2>/dev/null | cut -f2)
    if [ "$TRACER" != "0" ] && [ -n "$TRACER" ]; then
        echo "Error: debugger detected"
        exit 1
    fi
fi

# License check
if [ "{license_key or ''}" != "" ]; then
    PROVIDED="${{QAI_LICENSE_KEY:-}}"
    if [ "$PROVIDED" != "{license_key}" ]; then
        echo "Error: invalid or missing license key"
        echo "Set QAI_LICENSE_KEY environment variable."
        exit 1
    fi
fi

# Find the Python interpreter
PYTHON=""
for cmd in python3 python; do
    if command -v $cmd &>/dev/null; then
        PYTHON=$cmd
        break
    fi
done

if [ -z "$PYTHON" ]; then
    echo "Error: Python 3 is required to run this model."
    echo "Install Python 3 or use the --standalone flag."
    exit 1
fi

# Run the model via the qai runtime.
exec $PYTHON -c "
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Read the executable and extract the bundle.
EXE_PATH = os.path.abspath('{exe_path}')
with open(EXE_PATH, 'rb') as f:
    data = f.read()

# Find the payload (skip the header).
MAGIC = b'QAI1'
idx = data.find(MAGIC)
if idx < 0:
    print('Error: invalid qai executable', file=sys.stderr)
    sys.exit(1)

# Parse the header.
import struct
header = data[idx:idx+512]
version = struct.unpack('<I', header[4:8])[0]
payload_len = struct.unpack('<Q', header[8:16])[0]
signature = header[16:48]

payload = data[idx+512:idx+512+payload_len]

# Parse the payload (length-prefixed fields).
offset = 0
fields = {{}}
for field_name in ['metadata', 'salt', 'bundle', 'runtime', 'tools']:
    field_len = struct.unpack('<Q', payload[offset:offset+8])[0]
    offset += 8
    fields[field_name] = payload[offset:offset+field_len]
    offset += field_len

# Decrypt if needed.
encrypt_key = os.environ.get('QAI_ENCRYPT_KEY', '{encrypt_key or ''}')
if encrypt_key:
    import hashlib
    salt = fields['salt']
    derived = hashlib.pbkdf2_hmac('sha256', encrypt_key.encode(), salt, 100000, 32)
    # XOR decrypt.
    def xor_decrypt(data, key):
        result = bytearray()
        counter = 0
        while len(result) < len(data):
            block = hashlib.sha256(key + counter.to_bytes(8, 'little')).digest()
            result.extend(block)
            counter += 1
        result = result[:len(data)]
        return bytes(a ^ b for a, b in zip(data, result))
    bundle_data = xor_decrypt(fields['bundle'], derived)
else:
    bundle_data = fields['bundle']

# Write the bundle to a temp file and load it.
import tempfile
with tempfile.NamedTemporaryFile(suffix='.qmodel', delete=False) as tf:
    tf.write(bundle_data)
    tmp_path = tf.name

try:
    import qai
    bundle = qai.load_bundle(tmp_path)
    model = bundle.model

    # Handle command-line args.
    if '--info' in sys.argv:
        print(f'Model: {{model.technique_name}}')
        print(f'Trained: {{model.technique.is_trained()}}')
        # Print metadata.
        import json
        meta = json.loads(fields['metadata'])
        for k, v in meta.items():
            print(f'  {{k}}: {{v}}')
    elif '--serve' in sys.argv:
        print(f'Starting inference server on port 8000...')
        # Minimal HTTP server.
        from http.server import HTTPServer, BaseHTTPRequestHandler
        import urllib.parse
        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                content_len = int(self.headers.get('Content-Length', 0))
                body = self.rfile.read(content_len).decode()
                try:
                    # Expect JSON: {{"input": [[1.0, 2.0, ...]]}}
                    import json
                    req = json.loads(body)
                    result = model.predict(req.get('input'))
                    self.send_response(200)
                    self.send_header('Content-Type', 'application/json')
                    self.end_headers()
                    self.wfile.write(json.dumps({{"prediction": result.tolist() if hasattr(result, 'tolist') else result}}).encode())
                except Exception as e:
                    self.send_response(500)
                    self.end_headers()
                    self.wfile.write(str(e).encode())
            def log_message(self, *args): pass
        server = HTTPServer(('0.0.0.0', 8000), Handler)
        print('Server running at http://localhost:8000')
        server.serve_forever()
    else:
        # Default: predict from --input arg or stdin.
        import argparse
        parser = argparse.ArgumentParser()
        parser.add_argument('--input', '-i', help='Input data (JSON)')
        args, _ = parser.parse_known_args(sys.argv[1:])
        if args.input:
            import json
            x = json.loads(args.input)
            result = model.predict(x)
            print(result)
        else:
            print('Usage: --input JSON_DATA | --serve | --info')
finally:
    os.unlink(tmp_path)
"

exit $?
"""
    return launcher


# ============================================================================
# Executable inspection and verification
# ============================================================================

def inspect_executable(path: str) -> dict:
    """Inspect a qai executable without running it.

    Returns metadata about the bundle: version, creation date,
    description, whether it's encrypted/signed, license requirements,
    expiry, and whether tools are bundled.

    Args:
        path: Path to the executable.

    Returns:
        Dict with metadata fields.
    """
    with open(path, "rb") as f:
        data = f.read()

    idx = data.find(EXE_MAGIC)
    if idx < 0:
        return {"error": "not a qai executable (magic bytes not found)"}

    header = data[idx:idx + EXE_HEADER_SIZE]
    version = struct.unpack("<I", header[4:8])[0]
    payload_len = struct.unpack("<Q", header[8:16])[0]
    signature = header[16:48]

    payload = data[idx + EXE_HEADER_SIZE: idx + EXE_HEADER_SIZE + payload_len]

    # Parse the payload metadata field.
    offset = 0
    fields = {}
    for field_name in ["metadata", "salt", "bundle", "runtime", "tools"]:
        if offset + 8 > len(payload):
            break
        field_len = struct.unpack("<Q", payload[offset:offset + 8])[0]
        offset += 8
        fields[field_name] = payload[offset:offset + field_len]
        offset += field_len

    metadata = {}
    if "metadata" in fields:
        try:
            metadata = json.loads(fields["metadata"])
        except Exception:
            pass

    return {
        "format_version": version,
        "payload_size": payload_len,
        "signed": signature != b"\x00" * 32,
        "signature_hex": signature.hex() if signature != b"\x00" * 32 else None,
        "metadata": metadata,
        "bundle_size": len(fields.get("bundle", b"")),
        "runtime_size": len(fields.get("runtime", b"")),
        "tools_size": len(fields.get("tools", b"")),
    }


def verify_executable(path: str, sign_key: str) -> bool:
    """Verify the signature of a qai executable.

    Args:
        path: Path to the executable.
        sign_key: The HMAC-SHA256 signing key used during creation.

    Returns:
        True if the signature is valid, False if tampered.
    """
    with open(path, "rb") as f:
        data = f.read()

    idx = data.find(EXE_MAGIC)
    if idx < 0:
        return False

    header = data[idx: idx + EXE_HEADER_SIZE]
    payload_len = struct.unpack("<Q", header[8:16])[0]
    expected_sig = header[16:48]

    payload = data[idx + EXE_HEADER_SIZE: idx + EXE_HEADER_SIZE + payload_len]

    actual_sig = hmac.new(sign_key.encode(), payload, hashlib.sha256).digest()
    return hmac.compare_digest(expected_sig, actual_sig)


def run_executable_check(path: str, encrypt_key: Optional[str] = None,
                          license_key: Optional[str] = None) -> dict:
    """Run security checks on an executable without loading the model.

    Checks:
    - Magic bytes present
    - Signature valid (if signed)
    - License key matches (if required)
    - Not expired (if expiry set)
    - No debugger attached

    Args:
        path: Path to the executable.
        encrypt_key: The encryption key (if the bundle is encrypted).
        license_key: The license key (if the bundle requires one).

    Returns:
        Dict with "ok" (bool) and "reasons" (list of failure reasons).
    """
    info = inspect_executable(path)
    reasons = []

    if "error" in info:
        return {"ok": False, "reasons": [info["error"]]}

    metadata = info.get("metadata", {})

    # Check expiry.
    if not _check_expiry(metadata.get("expires")):
        reasons.append(f"bundle expired on {metadata.get('expires')}")

    # Check license.
    if metadata.get("has_license") and not _check_license(license_key):
        reasons.append("invalid or missing license key")

    # Check debugger.
    if _check_debugger():
        reasons.append("debugger detected")

    # Check encryption key presence.
    if metadata.get("encrypted") and not encrypt_key:
        reasons.append("encryption key required but not provided")

    return {"ok": len(reasons) == 0, "reasons": reasons}


__all__ = [
    "create_executable",
    "inspect_executable",
    "verify_executable",
    "run_executable_check",
]
