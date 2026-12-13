"""
qai.model_cli — CLI for the model registry (push/pull/list).

Like `docker push/pull` but for qai model bundles (.qmodel files).
Stores models in a local registry directory with versioning.

Usage:
    # Push a model to the local registry
    qai model push my_model.qmodel --name iris_classifier

    # List models in the registry
    qai model list

    # Pull a model from the registry
    qai model pull iris_classifier --version latest -o downloaded.qmodel
"""
from __future__ import annotations
import os, json, shutil, hashlib, time
from typing import Any, Dict, List, Optional
from pathlib import Path


def _registry_dir() -> Path:
    """Get the registry directory (~/.qai/registry/)."""
    d = Path.home() / ".qai" / "registry"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _manifest_path() -> Path:
    return _registry_dir() / "manifest.json"


def _load_manifest() -> Dict[str, Any]:
    p = _manifest_path()
    if p.exists():
        with open(p) as f:
            return json.load(f)
    return {"models": {}}


def _save_manifest(manifest: Dict):
    with open(_manifest_path(), "w") as f:
        json.dump(manifest, f, indent=2)


def push(path: str, name: str, description: str = "", version: str = "latest") -> str:
    """Push a .qmodel file to the local registry.

    Args:
        path: path to the .qmodel file
        name: model name in the registry
        description: optional description
        version: version tag (default "latest")

    Returns:
        The registry path where the model was stored.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"[WHAT] Model file not found: {path}")

    # Compute hash for integrity
    with open(path, "rb") as f:
        sha256 = hashlib.sha256(f.read()).hexdigest()

    file_size = os.path.getsize(path)

    # Store in registry
    model_dir = _registry_dir() / name
    model_dir.mkdir(parents=True, exist_ok=True)
    dest = model_dir / f"{version}.qmodel"
    shutil.copy2(path, dest)

    # Update manifest
    manifest = _load_manifest()
    if name not in manifest["models"]:
        manifest["models"][name] = {"versions": {}, "description": description}
    manifest["models"][name]["versions"][version] = {
        "path": str(dest),
        "sha256": sha256,
        "size_bytes": file_size,
        "pushed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    manifest["models"][name]["description"] = description or manifest["models"][name].get("description", "")
    _save_manifest(manifest)

    return str(dest)


def pull(name: str, version: str = "latest", output: Optional[str] = None) -> str:
    """Pull a model from the local registry.

    Args:
        name: model name
        version: version tag (default "latest")
        output: output path (default: {name}_{version}.qmodel)

    Returns:
        Path to the downloaded model.
    """
    manifest = _load_manifest()
    if name not in manifest["models"]:
        raise KeyError(
            f"[WHAT] Model '{name}' not found in registry\n"
            f"[WHY] No model with that name has been pushed\n"
            f"[FIX] Use 'qai model list' to see available models"
        )
    versions = manifest["models"][name]["versions"]
    if version not in versions:
        raise KeyError(
            f"[WHAT] Version '{version}' not found for model '{name}'\n"
            f"[WHY] Available versions: {list(versions.keys())}\n"
            f"[FIX] Use one of the available versions"
        )

    src = versions[version]["path"]
    if output is None:
        output = f"{name}_{version}.qmodel"

    # Verify hash
    with open(src, "rb") as f:
        actual_hash = hashlib.sha256(f.read()).hexdigest()
    expected_hash = versions[version]["sha256"]
    if actual_hash != expected_hash:
        raise ValueError(
            "[WHAT] Hash mismatch — registry file may be corrupted\n"
            f"[WHY] Expected {expected_hash}, got {actual_hash}\n"
            "[FIX] Re-push the model to the registry"
        )

    shutil.copy2(src, output)
    return output


def list_models() -> List[Dict[str, Any]]:
    """List all models in the registry.

    Returns:
        List of dicts with name, versions, description, latest_size.
    """
    manifest = _load_manifest()
    result = []
    for name, info in manifest["models"].items():
        versions = info.get("versions", {})
        latest = versions.get("latest", {})
        result.append({
            "name": name,
            "description": info.get("description", ""),
            "versions": list(versions.keys()),
            "latest_size_mb": latest.get("size_bytes", 0) / 1024 / 1024,
            "latest_pushed": latest.get("pushed_at", ""),
        })
    return result


def remove(name: str, version: Optional[str] = None) -> bool:
    """Remove a model (or specific version) from the registry.

    Args:
        name: model name
        version: if None, remove all versions

    Returns:
        True if removed, False if not found.
    """
    manifest = _load_manifest()
    if name not in manifest["models"]:
        return False

    if version is None:
        # Remove all versions
        model_dir = _registry_dir() / name
        if model_dir.exists():
            shutil.rmtree(model_dir)
        del manifest["models"][name]
    else:
        versions = manifest["models"][name]["versions"]
        if version not in versions:
            return False
        # Remove the file
        p = Path(versions[version]["path"])
        if p.exists():
            p.unlink()
        del versions[version]
        if not versions:
            del manifest["models"][name]

    _save_manifest(manifest)
    return True


def main():
    """CLI entry point: `python -m qai.model_cli push/pull/list/remove`."""
    import sys
    if len(sys.argv) < 2:
        print("Usage: qai model <push|pull|list|remove> [args]")
        sys.exit(1)

    cmd = sys.argv[1]
    if cmd == "push":
        if len(sys.argv) < 4:
            print("Usage: qai model push <path> --name <name> [--version <ver>]")
            sys.exit(1)
        path = sys.argv[2]
        name = ""
        version = "latest"
        desc = ""
        for i, arg in enumerate(sys.argv[3:], 3):
            if arg == "--name" and i + 1 < len(sys.argv):
                name = sys.argv[i + 1]
            elif arg == "--version" and i + 1 < len(sys.argv):
                version = sys.argv[i + 1]
            elif arg == "--desc" and i + 1 < len(sys.argv):
                desc = sys.argv[i + 1]
        dest = push(path, name, desc, version)
        print(f"Pushed {name}:{version} → {dest}")

    elif cmd == "pull":
        if len(sys.argv) < 3:
            print("Usage: qai model pull <name> [--version <ver>] [-o <output>]")
            sys.exit(1)
        name = sys.argv[2]
        version = "latest"
        output = None
        for i, arg in enumerate(sys.argv[3:], 3):
            if arg == "--version" and i + 1 < len(sys.argv):
                version = sys.argv[i + 1]
            elif arg == "-o" and i + 1 < len(sys.argv):
                output = sys.argv[i + 1]
        result = pull(name, version, output)
        print(f"Pulled {name}:{version} → {result}")

    elif cmd == "list":
        models = list_models()
        if not models:
            print("Registry is empty.")
        for m in models:
            print(f"  {m['name']:30s} versions={m['versions']}  "
                  f"size={m['latest_size_mb']:.1f}MB  pushed={m['latest_pushed']}")

    elif cmd == "remove":
        if len(sys.argv) < 3:
            print("Usage: qai model remove <name> [--version <ver>]")
            sys.exit(1)
        name = sys.argv[2]
        version = None
        for i, arg in enumerate(sys.argv[3:], 3):
            if arg == "--version" and i + 1 < len(sys.argv):
                version = sys.argv[i + 1]
        ok = remove(name, version)
        print(f"{'Removed' if ok else 'Not found'}: {name}" + (f":{version}" if version else ""))

    else:
        print(f"Unknown command: {cmd}")
        print("Usage: qai model <push|pull|list|remove> [args]")
        sys.exit(1)


if __name__ == "__main__":
    main()

__all__ = ["push", "pull", "list_models", "remove", "main"]
