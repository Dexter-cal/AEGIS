#!/usr/bin/env python3
"""kgctl — Kaggle control for AEGIS (Bearer auth, KGAT_ tokens).

The stock kaggle CLI (2.x) only does basic-auth / OAuth; KGAT_ tokens need
`Authorization: Bearer`. This helper wraps the v1 REST API directly.

Usage:
  kgctl.py kernel push   <owner> <slug> <script.py> [--gpu] [--datasets a/b,c/d] [--title T]
  kgctl.py kernel status <owner> <slug>
  kgctl.py kernel output <owner> <slug> <dest.zip>
  kgctl.py kernel list   [search]
  kgctl.py data upload   <owner> <slug> <title> <file1> [file2 ...]  (creates or updates)
  kgctl.py data status   <owner> <slug>
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import requests

BASE = "https://www.kaggle.com/api/v1"
CREDS = os.environ.get("KAGGLE_CREDS", "/home/z/my-project/secrets/kaggle.json")


def _auth() -> tuple[str, str]:
    with open(CREDS) as f:
        c = json.load(f)
    return c["username"], c["key"]


def _hdr() -> dict:
    _, key = _auth()
    return {"Authorization": f"Bearer {key}"}


def _user() -> str:
    return _auth()[0]


def _get(path: str, **params):
    r = requests.get(f"{BASE}{path}", headers=_hdr(), params=params, timeout=120)
    if r.status_code == 401:
        # Bearer tokens from new kaggle UI work via basic auth too in some
        # deployments — try the legacy combo before giving up.
        user, key = _auth()
        rr = requests.get(f"{BASE}{path}", auth=(user, key), params=params,
                          timeout=120)
        if rr.status_code < 400:
            return rr
    r.raise_for_status()
    return r


def _post(path: str, payload: dict | None = None, **params):
    r = requests.post(f"{BASE}{path}", headers=_hdr(), json=payload,
                      params=params, timeout=300)
    r.raise_for_status()
    return r


# --------------------------------------------------------------- kernels
def kernel_push(owner: str, slug: str, script_path: str, gpu: bool = False,
                datasets: list[str] | None = None,
                kernel_sources: list[str] | None = None, title: str = "",
                internet: bool = True) -> dict:
    """2026-12-18: Kaggle changed the /kernels/push schema.
    OLD (broken now): {"ID": {"userName","kernelSlug"}, "title", "source"}
    -> 400 "Invalid value for 'ID'" / "Invalid slug".
    NEW (matches official kaggle-cli ApiSaveKernelRequest):
      slug = "owner/kernelSlug" full string, newTitle = title, text = source.
    2026-12-19: kernelDataSources added — mount another kernel's output
    (e.g. "owner/slug") as an input so packed data can be resumed."""
    with open(script_path, encoding="utf-8") as f:
        source = f.read()
    payload = {
        "slug": f"{owner}/{slug}",
        "newTitle": title or slug.replace("-", " "),
        "text": source,
        "language": "python",
        "kernelType": "script",
        "enableGpu": gpu,
        "enableTpu": False,
        "enableInternet": internet,
        "isPrivate": True,
        "datasetDataSources": datasets or [],
        "competitionDataSources": [],
        "kernelDataSources": kernel_sources or [],
        "categoryIds": [],
    }
    r = _post("/kernels/push", payload)
    return r.json()


def kernel_status(owner: str, slug: str) -> dict:
    return _get("/kernels/status", userName=owner, kernelSlug=slug).json()


def kernel_output(owner: str, slug: str, dest: str) -> str:
    r = requests.get(f"{BASE}/kernels/output", headers=_hdr(),
                     params={"userName": owner, "kernelSlug": slug},
                     stream=True, timeout=600)
    r.raise_for_status()
    with open(dest, "wb") as f:
        for chunk in r.iter_content(1 << 20):
            f.write(chunk)
    return dest


def kernel_list(search: str = "") -> list:
    # NOTE: API v1 now wants `user` for /kernels/list (userName → 400),
    # while /kernels/status still takes `userName`. Verified 2026-12-16.
    p = {"user": _user(), "pageSize": 20}
    if search:
        p["search"] = search
    return _get("/kernels/list", **p).json()


# -------------------------------------------------------------- datasets
def data_upload(owner: str, slug: str, title: str, files: list[str]) -> dict:
    """Create (or version) a dataset with the given local files.

    Flow: POST /datasets/create/new (or /datasets/create/version) with file
    metadata -> returns createUrl + token -> POST file bytes to createUrl.
    """
    import datetime
    metas = []
    for fp in files:
        st = os.stat(fp)
        metas.append({
            "fileName": os.path.basename(fp),
            "contentLength": st.st_size,
            "lastModifiedDateUtc": int(st.st_mtime),
        })
    # does the dataset exist?
    exists = True
    try:
        _get(f"/datasets/list/{owner}", slug=slug)
        # /datasets/list/{owner} filters by search; presence check via status
    except Exception:
        exists = False
    try:
        st = _get("/datasets/status", ownerSlug=owner, datasetSlug=slug)
        exists = (st.status_code == 200)
    except Exception:
        exists = False

    endpoint = "/datasets/create/version" if exists else "/datasets/create/new"
    payload = {
        "title": title,
        "slug": slug,
        "isPrivate": True,
        "files": metas,
    }
    if not exists:
        payload["licenseName"] = "ODC-BY-1.0"
        payload["categoryIds"] = []
        payload["subtitle"] = title[:115]
        payload["convertToCsv"] = False
    r = _post(endpoint, payload)
    body = r.json()
    token = body.get("token")
    if not token:
        raise RuntimeError(f"upload init failed: {json.dumps(body)[:400]}")
    # upload each file
    out = []
    for fp in files:
        st = os.stat(fp)
        fname = os.path.basename(fp)
        url = body.get("createUrl", "").replace("${FileName}", fname)
        if not url:
            raise RuntimeError("no createUrl returned")
        with open(fp, "rb") as f:
            data = f.read()
        ur = requests.post(url, data=data, headers={
            "X-Kaggle-Api-Token": token,
            "Content-Type": "application/octet-stream",
        }, timeout=1800)
        ur.raise_for_status()
        out.append((fname, st.st_size, ur.status_code))
    return {"files": out, "token": token, "mode": "version" if exists else "new"}


def data_status(owner: str, slug: str) -> dict:
    return _get("/datasets/status", ownerSlug=owner, datasetSlug=slug).json()


def data_list_files(owner: str, slug: str) -> list:
    return _get("/datasets/list-files", ownerSlug=owner, datasetSlug=slug).json()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("args", nargs="*")
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--datasets", default="")
    ap.add_argument("--kernels", default="")
    ap.add_argument("--title", default="")
    a = ap.parse_args()

    if a.cmd == "kernel" and a.args[0] == "push":
        owner, slug, script = a.args[1:4]
        dsets = [d for d in a.datasets.split(",") if d]
        ksrcs = [k for k in a.kernels.split(",") if k]
        res = kernel_push(owner, slug, script, gpu=a.gpu, datasets=dsets,
                          kernel_sources=ksrcs, title=a.title)
        print(json.dumps(res, indent=2))
    elif a.cmd == "kernel" and a.args[0] == "status":
        print(json.dumps(kernel_status(a.args[1], a.args[2]), indent=2))
    elif a.cmd == "kernel" and a.args[0] == "output":
        dest = kernel_output(a.args[1], a.args[2], a.args[3])
        print("saved:", dest, os.path.getsize(dest), "bytes")
    elif a.cmd == "kernel" and a.args[0] == "list":
        search = a.args[1] if len(a.args) > 1 else ""
        for k in kernel_list(search):
            print(k.get("ref", "?"), "|", k.get("title", "?")[:60], "|",
                  k.get("lastRunTime", ""), k.get("bestScore", ""))
    elif a.cmd == "data" and a.args[0] == "upload":
        owner, slug, title = a.args[1:4]
        print(json.dumps(data_upload(owner, slug, title, a.args[4:]),
                         indent=2, default=str))
    elif a.cmd == "data" and a.args[0] == "status":
        print(json.dumps(data_status(a.args[1], a.args[2]), indent=2))
    elif a.cmd == "data" and a.args[0] == "files":
        print(json.dumps(data_list_files(a.args[1], a.args[2]), indent=2))
    else:
        print(__doc__)
        sys.exit(2)


if __name__ == "__main__":
    main()
