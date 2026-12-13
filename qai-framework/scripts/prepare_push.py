#!/usr/bin/env python3
"""Prepare changed files for GitHub push via MCP push_files API.

Reads all files changed between origin/main and HEAD, and writes them
as a JSON array of {path, content} objects. The JSON is split into
batches small enough for the MCP push_files tool.
"""
import json
import subprocess
import os
import sys

def main():
    repo_root = "/home/z/my-project"
    os.chdir(repo_root)

    # Get the list of changed files
    result = subprocess.run(
        ["git", "diff", "--name-only", "origin/main..HEAD"],
        capture_output=True, text=True, check=True,
    )
    files = [f.strip() for f in result.stdout.strip().split("\n") if f.strip()]

    print(f"Total changed files: {len(files)}", file=sys.stderr)

    # Read each file and build the {path, content} array
    all_files = []
    for path in files:
        full_path = os.path.join(repo_root, path)
        if not os.path.exists(full_path):
            print(f"  SKIP (deleted): {path}", file=sys.stderr)
            continue
        try:
            with open(full_path, "r", encoding="utf-8") as f:
                content = f.read()
            all_files.append({"path": path, "content": content})
            size = len(content)
            if size > 50000:
                print(f"  LARGE ({size:>7} bytes): {path}", file=sys.stderr)
        except Exception as e:
            print(f"  ERROR reading {path}: {e}", file=sys.stderr)

    # Write to a JSON file for inspection
    out_path = "/tmp/push_files.json"
    with open(out_path, "w") as f:
        json.dump(all_files, f)

    total_size = sum(len(f["content"]) for f in all_files)
    print(f"\nTotal files to push: {len(all_files)}", file=sys.stderr)
    print(f"Total content size: {total_size:,} bytes ({total_size/1024:.0f} KB)", file=sys.stderr)
    print(f"JSON written to: {out_path}", file=sys.stderr)

    # Split into batches of ~10 files or ~100KB, whichever is smaller
    batches = []
    current_batch = []
    current_size = 0
    for f in all_files:
        f_size = len(f["content"])
        if current_batch and (len(current_batch) >= 10 or current_size + f_size > 200000):
            batches.append(current_batch)
            current_batch = []
            current_size = 0
        current_batch.append(f)
        current_size += f_size
    if current_batch:
        batches.append(current_batch)

    print(f"Split into {len(batches)} batches:", file=sys.stderr)
    for i, b in enumerate(batches):
        bsize = sum(len(f["content"]) for f in b)
        print(f"  batch {i+1}: {len(b)} files, {bsize:,} bytes", file=sys.stderr)

    # Write batch metadata
    batch_meta = [{"index": i+1, "count": len(b), "size": sum(len(f["content"]) for f in b),
                   "files": [f["path"] for f in b]} for i, b in enumerate(batches)]
    with open("/tmp/push_batches.json", "w") as f:
        json.dump(batch_meta, f, indent=2)

if __name__ == "__main__":
    main()
