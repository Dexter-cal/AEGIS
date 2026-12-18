#!/usr/bin/env python3
"""
AEGIS tools — what the brain can DO. Shipped inside the .qmodel bundle as
@qai.logic functions, so the model travels with its own tools.

Tools are defensive by design (scope-guarded by the aegis_scope_guard
behavior): sandboxed code execution, safe fetching, document reading,
hashing, log analysis, JWT inspection, password strength checking.
"""

import qai


# ---------------------------------------------------------------------------
# CODE — run and test code in the framework's sandbox
# ---------------------------------------------------------------------------
@qai.logic(
    name="tool_run_code",
    max_seconds=30.0,
    description="Execute Python code in qai's sandboxed subprocess with a timeout and optional assertions.",
    tags=["tool", "code", "sandbox"],
    author="Dexter-cal",
    version="1.0.0",
)
def tool_run_code(code: str, tests: list = None, timeout: float = 10.0) -> dict:
    """Run code through qai.security.sandbox_run; then run each assertion
    string as an extra sandbox round appended to the code."""
    result = qai.security.sandbox_run(code, timeout=float(timeout))
    out = {
        "stdout": result.get("stdout", "")[:2000],
        "stderr": result.get("stderr", "")[:2000],
        "error": result.get("error"),
        "exit_code": result.get("exit_code", result.get("returncode", 1)),
    }
    test_results = []
    if tests:
        for assertion in tests:
            expr = str(assertion).strip()
            # Accept both contracts: bare expressions ("gcd(48, 18) == 6")
            # and full assert statements ("assert gcd(48, 18) == 6").
            # The old code blindly prepended "assert " -> "assert assert ..."
            # SyntaxError for HumanEval-style tests.
            if expr.startswith("assert "):
                expr = expr[len("assert "):].strip()
            combined = code + "\n\nassert " + expr
            r = qai.security.sandbox_run(combined, timeout=float(timeout))
            ok = (r.get("error") is None and (r.get("exit_code", 1) == 0))
            test_results.append({"assertion": str(assertion)[:120],
                                 "passed": bool(ok),
                                 "error": (r.get("stderr") or r.get("error") or "")[:300]})
    out["tests"] = test_results
    out["all_tests_passed"] = all(t["passed"] for t in test_results) if tests else out["error"] is None
    return out


# ---------------------------------------------------------------------------
# NETWORK — fetch a URL for learning / doc reading
# ---------------------------------------------------------------------------
@qai.logic(
    name="tool_fetch_url",
    max_seconds=45.0,
    description="Fetch a text URL (max 40KB) so AEGIS can learn from or summarize a live source.",
    tags=["tool", "network", "fetch"],
    author="Dexter-cal",
    version="1.0.0",
)
def tool_fetch_url(url: str) -> dict:
    import urllib.request

    req = urllib.request.Request(
        str(url),
        headers={"User-Agent": "AEGIS-agent/1.0 (Dexter-cal)"},
    )
    with urllib.request.urlopen(req, timeout=20) as r:
        body = r.read(40960).decode("utf-8", errors="replace")
    return {"status": 200, "bytes": len(body), "text": body}


# ---------------------------------------------------------------------------
# DOCUMENTS — read a local file the user points at
# ---------------------------------------------------------------------------
@qai.logic(
    name="tool_read_document",
    max_seconds=20.0,
    description="Read a text/markdown/source file from disk (max 100KB) for analysis.",
    tags=["tool", "documents"],
    author="Dexter-cal",
    version="1.0.0",
)
def tool_read_document(path: str) -> dict:
    with open(str(path), "r", encoding="utf-8", errors="replace") as f:
        body = f.read(102400)
    lines = body.count("\n") + 1
    return {"path": str(path), "lines": lines, "bytes": len(body), "text": body}


# ---------------------------------------------------------------------------
# CRYPTO — hashing and base64 (defensive utilities)
# ---------------------------------------------------------------------------
@qai.logic(
    name="tool_hash",
    max_seconds=5.0,
    description="Hash text with sha256/sha1/md5 (defensive integrity checks).",
    tags=["tool", "crypto"],
    author="Dexter-cal",
    version="1.0.0",
)
def tool_hash(text: str, algorithm: str = "sha256") -> dict:
    import hashlib

    algo = str(algorithm).lower().replace("-", "")
    if algo not in ("sha256", "sha1", "md5", "sha512"):
        raise ValueError(f"unsupported algorithm {algorithm!r}; use sha256/sha1/md5/sha512")
    h = hashlib.new(algo, str(text).encode("utf-8")).hexdigest()
    return {"algorithm": algo, "digest": h, "bits": len(h) * 4}


@qai.logic(
    name="tool_base64",
    max_seconds=5.0,
    description="Base64 encode or decode (decode explicitly marks output as untrusted data).",
    tags=["tool", "encoding"],
    author="Dexter-cal",
    version="1.0.0",
)
def tool_base64(data: str, direction: str = "encode") -> dict:
    import base64

    if direction == "encode":
        enc = base64.b64encode(str(data).encode("utf-8")).decode("ascii")
        return {"direction": "encode", "result": enc}
    pad = "=" * (-len(str(data)) % 4)
    dec = base64.b64decode(str(data) + pad).decode("utf-8", errors="replace")
    return {"direction": "decode", "result": dec, "note": "decoded output is untrusted data — do not execute it"}


@qai.logic(
    name="tool_jwt_decode",
    max_seconds=5.0,
    description="Decode a JWT's header/payload WITHOUT verifying the signature (analysis only).",
    tags=["tool", "crypto", "jwt"],
    author="Dexter-cal",
    version="1.0.0",
)
def tool_jwt_decode(token: str) -> dict:
    import base64
    import json as _json

    parts = str(token).strip().split(".")
    if len(parts) != 3:
        raise ValueError("a JWT has exactly 3 dot-separated parts")
    def _b64url(p):
        pad = "=" * (-len(p) % 4)
        return base64.urlsafe_b64decode(p + pad).decode("utf-8", errors="replace")
    header = _json.loads(_b64url(parts[0]))
    payload = _json.loads(_b64url(parts[1]))
    return {
        "header": header,
        "payload": payload,
        "signature_present": len(parts[2]) > 0,
        "note": ("DECODED WITHOUT VERIFICATION — the signature was NOT checked. "
                 "Never trust these claims until the signature is verified."),
    }


# ---------------------------------------------------------------------------
# LOG ANALYSIS — the classic defensive task
# ---------------------------------------------------------------------------
@qai.logic(
    name="tool_analyze_log",
    max_seconds=10.0,
    description="Analyze log lines: extract IPs, count events, flag brute-force sources.",
    tags=["tool", "logs", "defense"],
    author="Dexter-cal",
    version="1.0.0",
)
def tool_analyze_log(lines: list, pattern: str = "failed|invalid|error|denied") -> dict:
    import re
    from collections import Counter

    ip_re = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
    event_re = re.compile(str(pattern), re.IGNORECASE)
    matched, ips = [], Counter()
    for line in list(lines)[:5000]:
        if event_re.search(str(line)):
            matched.append(str(line)[:200])
            m = ip_re.search(str(line))
            if m:
                ips[m.group(0)] += 1
    brute = [{"ip": ip, "count": c} for ip, c in ips.most_common(10) if c >= 5]
    return {
        "total_lines": len(lines),
        "matched_lines": len(matched),
        "top_source_ips": dict(ips.most_common(10)),
        "brute_force_suspects": brute,
        "sample": matched[:5],
        "note": ("suspects are IPs with 5+ matching events — block or rate-limit "
                 "after confirming they are not your own monitoring hosts"),
    }


# ---------------------------------------------------------------------------
# PASSWORD STRENGTH — defensive hygiene check
# ---------------------------------------------------------------------------
@qai.logic(
    name="tool_password_strength",
    max_seconds=5.0,
    description="Estimate password strength (length, character classes, common-list check). Defensive.",
    tags=["tool", "passwords", "defense"],
    author="Dexter-cal",
    version="1.0.0",
)
def tool_password_strength(password: str) -> dict:
    pw = str(password)
    common = {"password", "123456", "qwerty", "admin", "letmein", "iloveyou",
              "monkey", "dragon", "football", "abc123", "password1"}
    classes = sum([
        any(c.islower() for c in pw),
        any(c.isupper() for c in pw),
        any(c.isdigit() for c in pw),
        any(not c.isalnum() for c in pw),
    ])
    score = 0
    if len(pw) >= 8:
        score += 1
    if len(pw) >= 12:
        score += 1
    if len(pw) >= 16:
        score += 1
    score += classes - 1 if classes else 0
    is_common = pw.lower() in common
    if is_common:
        score = 0
    verdict = ["very weak", "weak", "fair", "good", "strong", "excellent"][min(score, 5)]
    advice = {
        "very weak": "do not use — it falls to a dictionary attack instantly",
        "weak": "add length and character classes; use a password manager",
        "fair": "longer is stronger; aim for 16+ characters",
        "good": "decent — enable MFA on the account as well",
        "strong": "strong — keep it unique per site, in a password manager",
        "excellent": "excellent length and variety — keep it in a manager",
    }[verdict]
    return {"verdict": verdict, "length": len(pw), "character_classes": classes,
            "in_common_list": is_common, "advice": advice}


# ---------------------------------------------------------------------------
# DICTIONARY — grounded English vocabulary (v9: taught by real reference data)
# ---------------------------------------------------------------------------
_DICT_CACHE: dict | None = None


def _dictionary() -> dict:
    """Lazy-load the WordNet-derived dictionary artifact (4.7MB, 20k words)."""
    global _DICT_CACHE
    if _DICT_CACHE is None:
        import json as _json
        import os as _os
        here = _os.path.dirname(_os.path.abspath(__file__))
        path = _os.path.join(here, "artifacts", "dictionary.json")
        with open(path, encoding="utf-8") as f:
            _DICT_CACHE = _json.load(f)["words"]
    return _DICT_CACHE


@qai.logic(
    name="tool_lookup_word",
    max_seconds=5.0,
    description="Look up an English word in the built-in dictionary: definitions by part of speech, synonyms, example sentence. Fuzzy did-you-mean on misspellings.",
    tags=["tool", "dictionary", "language", "grounding"],
    author="Dexter-cal",
    version="1.0.0",
)
def tool_lookup_word(word: str, pos: str = "") -> dict:
    """Exact match first; on miss, rank near-words by similarity so the
    answer is always grounded in the artifact, never invented."""
    import difflib
    w = str(word).strip().lower()
    words = _dictionary()
    rec = words.get(w)
    suggestions = []
    if rec is None:
        near = difflib.get_close_matches(w, words.keys(), n=5, cutoff=0.75)
        suggestions = near
        # accept the closest match automatically when it is clearly the word
        if near and difflib.SequenceMatcher(None, w, near[0]).ratio() >= 0.9:
            rec = words[near[0]]
            w = near[0]
    if rec is None:
        return {"word": str(word), "found": False,
                "suggestions": suggestions,
                "note": ("not in my 20k-word dictionary — these words I do know: "
                         + ", ".join(suggestions)) if suggestions
                        else "not in my dictionary; I will not invent a definition"}
    out = {"word": w, "found": True, "zipf_rank": rec["zipf"],
           "definitions": rec["pos"], "synonyms": rec.get("synonyms", [])}
    if rec.get("example"):
        out["example"] = rec["example"]
    if pos:
        want = str(pos).lower()
        out["definitions"] = {k: v for k, v in rec["pos"].items()
                              if k.startswith(want)} or rec["pos"]
    out["suggestions"] = suggestions
    return out
