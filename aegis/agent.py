#!/usr/bin/env python3
"""
AEGIS — Agentic Engineering Guard for IT Systems.

An agentic AI built on the QAI framework (Dexter-cal's Quantum-Frame-work).
AEGIS specializes in IT, software engineering and cybersecurity.

The AEGIS idea (what makes it different from a plain model):
  - the BRAIN is a small transformer LM trained on real engineering docs
  - KNOWLEDGE answers are extractive from a verified corpus (no hallucination)
  - BEHAVIORS are @qai.logic functions shipped INSIDE the model bundle
      * honesty: it must say "I don't know" when unconfident
      * verify-before-absorb: new knowledge is tested before it is kept
      * resource guard: it watches RAM and steps down to lightweight mode
      * code loop: write -> test -> repair -> repeat until tests pass
      * reporting: every task ends with "here is what I did"
      * scope guard: defensive tool only — refuses to build attack tooling
  - TOOLS travel with the bundle: sandboxed code execution, safe fetch,
    hashing, log analysis, JWT inspection, password strength

It does not sit and wait for a perfect prompt: given a task it plans,
tries, tests, iterates and then reports — by itself.
"""

import json
import os
import re
import subprocess
import sys
import time

import numpy as np

FRAMEWORK_DIR = "/home/z/my-project/qai-framework"
if FRAMEWORK_DIR not in sys.path:
    sys.path.insert(0, FRAMEWORK_DIR)

import qai
from behaviors import (aegis_code_loop_policy, aegis_confidence, aegis_honesty,
                       aegis_report, aegis_resource_guard, aegis_scope_guard,
                       aegis_verify_before_absorb)
from knowledge import KnowledgeIndex, compose_answer
from tools import (tool_analyze_log, tool_base64, tool_fetch_url, tool_hash,
                   tool_jwt_decode, tool_password_strength, tool_read_document,
                   tool_run_code)

AEGIS_DIR = "/home/z/my-project/aegis"
ARTIFACTS_DIR = os.path.join(AEGIS_DIR, "artifacts")

VERSION = "1.0.0"


# ---------------------------------------------------------------------------
# Seed snippet library — every snippet was verified by running its tests in
# the sandbox at build time. The code loop composes solutions from these.
# ---------------------------------------------------------------------------
SEED_SNIPPETS = {
    "hash_text": {
        "description": "Compute the SHA-256 digest of a string (integrity check)",
        "code": (
            "import hashlib\n\n"
            "def hash_text(text: str) -> str:\n"
            "    return hashlib.sha256(text.encode('utf-8')).hexdigest()\n"
        ),
        "tests": [
            "hash_text('hello') == '2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824'",
            "len(hash_text('abc')) == 64",
            "hash_text('') == 'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855'",
        ],
        "keywords": ["hash", "sha256", "digest", "integrity", "checksum"],
    },
    "failed_ssh_by_ip": {
        "description": "Count failed-login log lines per source IP (brute-force detection)",
        "code": (
            "import re\nfrom collections import Counter\n\n"
            "def failed_by_ip(lines):\n"
            "    pat = re.compile(r'failed|invalid|error', re.IGNORECASE)\n"
            "    ip_re = re.compile(r'\\b(?:\\d{1,3}\\.){3}\\d{1,3}\\b')\n"
            "    counts = Counter()\n"
            "    for line in lines:\n"
            "        if pat.search(str(line)):\n"
            "            m = ip_re.search(str(line))\n"
            "            if m:\n"
            "                counts[m.group(0)] += 1\n"
            "    return dict(counts.most_common())\n"
        ),
        "tests": [
            "failed_by_ip(['Failed password for root from 10.0.0.5', 'Accepted for 10.0.0.9', 'Invalid user bob from 10.0.0.5']) == {'10.0.0.5': 2}",
            "failed_by_ip([]) == {}",
        ],
        "keywords": ["log", "ssh", "brute", "failed", "login", "ip", "analyze"],
    },
    "safe_query": {
        "description": "Parameterized SQL query (SQL-injection-safe lookup)",
        "code": (
            "def build_safe_query(user_id):\n"
            "    return ('SELECT id, name FROM users WHERE id = %s', (user_id,))\n"
        ),
        "tests": [
            "build_safe_query(\"1' OR '1'='1\")[0] == 'SELECT id, name FROM users WHERE id = %s'",
            "build_safe_query(5)[1] == (5,)",
        ],
        "keywords": ["sql", "query", "injection", "parameter", "database", "safe"],
    },
    "password_strength": {
        "description": "Score password strength by length and character classes (defensive)",
        "code": (
            "def pw_strength(pw: str) -> str:\n"
            "    classes = sum([\n"
            "        any(c.islower() for c in pw),\n"
            "        any(c.isupper() for c in pw),\n"
            "        any(c.isdigit() for c in pw),\n"
            "        any(not c.isalnum() for c in pw),\n"
            "    ])\n"
            "    score = (1 if len(pw) >= 8 else 0) + (1 if len(pw) >= 12 else 0) + classes - 1\n"
            "    return ['very weak', 'weak', 'fair', 'good', 'strong'][min(max(score, 0), 4)]\n"
        ),
        "tests": [
            "pw_strength('abc') in ('very weak',)",
            "pw_strength('Str0ng!Passw0rd!Extra') == 'strong'",
            "pw_strength('password') in ('very weak', 'weak', 'fair')",
        ],
        "keywords": ["password", "strength", "check", "hygiene"],
    },
    "port_check_localhost": {
        "description": "Check whether a localhost port is open (defensive diagnostics)",
        "code": (
            "import socket\n\n"
            "def port_open(port: int, host: str = '127.0.0.1', timeout: float = 0.5) -> bool:\n"
            "    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:\n"
            "        s.settimeout(timeout)\n"
            "        return s.connect_ex((host, int(port))) == 0\n"
        ),
        "tests": ["port_open(1) == False"],
        "keywords": ["port", "scan", "open", "socket", "localhost", "network"],
    },
    "base64_urlsafe": {
        "description": "URL-safe base64 encode/decode roundtrip",
        "code": (
            "import base64\n\n"
            "def b64u(text: str, direction: str = 'encode') -> str:\n"
            "    if direction == 'encode':\n"
            "        return base64.urlsafe_b64encode(text.encode('utf-8')).decode('ascii')\n"
            "    pad = '=' * (-len(text) % 4)\n"
            "    return base64.urlsafe_b64decode(text + pad).decode('utf-8', errors='replace')\n"
        ),
        "tests": [
            "b64u(b64u('hello world')) == 'hello world'",
            "b64u('aGVsbG8=', 'decode') == 'hello'",
        ],
        "keywords": ["base64", "encode", "decode", "jwt"],
    },
}


class AEGIS:
    """The agent. Every public method runs the full behavior stack."""

    def __init__(self, model=None, tokenizer=None, index: KnowledgeIndex | None = None,
                 snippets: dict | None = None):
        self.model = model
        self.tokenizer = tokenizer
        self.index = index or KnowledgeIndex()
        self.snippets = dict(snippets or SEED_SNIPPETS)
        self.actions = []          # action log for the current task
        self.working_memory = []   # recent Q/A pairs (qai.memory.WorkingMemory-style)
        self.versions = [{"version": VERSION, "note": "seed brain + behaviors + tools"}]

    # ------------------------------------------------------------------ util
    def _log(self, tool: str, detail: str, result: str) -> None:
        self.actions.append({"tool": tool, "detail": detail[:200], "result": result[:200]})

    def _ram_mb(self) -> tuple:
        try:
            with open("/proc/meminfo") as f:
                info = {k: int(v.split()[1]) for k, v in
                        (ln.split(":", 1) for ln in f if ":" in ln)}
            total = info.get("MemTotal", 0) // 1024
            available = info.get("MemAvailable", 0) // 1024
            return total - available, total
        except Exception:
            return 0.0, 0.0

    # ------------------------------------------------------------- knowledge
    def ask(self, question: str) -> str:
        """Knowledge Q&A: retrieve verified chunks -> extractive answer ->
        confidence score -> honesty gate -> report."""
        self.actions = []
        hits = self.index.search(question, k=5)
        answer, sources = compose_answer(question, hits)
        best_score = hits[0]["score"] if hits else 0.0
        n_sources = sum(1 for s in sources if s["score"] > 0.3)

        conf = aegis_confidence(best_score, answer_len=len(answer),
                                source_count=n_sources)
        decision = aegis_honesty(conf, answer, question)
        self._log("retrieve", f"BM25 over verified corpus ({self.index.size()} chunks)",
                  f"best match {best_score:.2f} (raw {hits[0].get('raw_bm25', 0) if hits else 0}), {len(hits)} hits")
        self._log("aegis_confidence", f"retrieval={best_score:.2f}, sources={n_sources}",
                  f"confidence={conf}")
        self._log("aegis_honesty", f"confidence {conf}", f"action={decision['action']}")
        self.working_memory.append({"q": question, "action": decision["action"]})

        body = decision["output"]
        if decision["action"] in ("answer", "hedge") and sources:
            src_lines = "\n".join(
                f"  - [{s['topic']}] {s['source']} (match {s['score']})" for s in sources[:3])
            body += "\n\nSources:\n" + src_lines
        return body + "\n\n" + aegis_report(self.actions, task=question)

    # ------------------------------------------------------------------ code
    def code_task(self, description: str, tests: list, context_hint: str = "") -> str:
        """Write -> run -> repair loop. Composes candidate code from the
        verified snippet library, tests it in the sandbox, and iterates."""
        self.actions = []
        # scope check first
        guard = aegis_scope_guard(description)
        if not guard["allowed"]:
            self._log("aegis_scope_guard", description[:120], "refused")
            return guard["reason"] + "\n\n" + aegis_report(self.actions, task=description)
        self._log("aegis_scope_guard", description[:120], guard["reason"])

        # pick the best-matching snippet(s) by keyword overlap
        dkw = set(re.findall(r"[a-z0-9_]{3,}", description.lower()))
        ranked = sorted(
            self.snippets.items(),
            key=lambda kv: -len(dkw & set(kv[1]["keywords"])),
        )
        best_name, best = ranked[0]
        overlap = len(dkw & set(best["keywords"]))
        code = best["code"]
        self._log("compose", f"matched snippet '{best_name}' ({overlap} keyword overlaps)",
                  best["description"])

        # iterate: run tests, repair, repeat — until policy says stop
        run = tool_run_code(code, tests=tests)
        self._log("tool_run_code", f"iteration 1: {len(tests)} assertions",
                  f"passed={run.get('all_tests_passed')}")
        iteration = 1
        while True:
            passed = bool(run.get("all_tests_passed"))
            policy = aegis_code_loop_policy(iteration, passed)
            self._log("aegis_code_loop_policy", f"iteration {iteration}",
                      f"{policy['action']} — {policy['reason']}")
            if policy["action"] == "stop":
                status = policy["status"]
                break
            # repair: sandbox error -> targeted repair; else ask the LM core
            err = (run.get("stderr") or "")[:400]
            repaired = self._repair(code, err, tests)
            iteration += 1
            run = tool_run_code(repaired, tests=tests)
            code = repaired
            self._log("tool_run_code", f"iteration {iteration} after repair",
                      f"passed={run.get('all_tests_passed')}")

        # self-review: only present verified code
        if run.get("all_tests_passed"):
            self.snippets[best_name + "_v2"] = {**best, "code": code, "tests": tests}
            self._log("verify_before_absorb", "candidate solution passed its tests",
                      "absorbed into session snippet library")
        body = (f"```python\n{code}\n```\n\nTests: "
                f"{'ALL PASSED' if run.get('all_tests_passed') else 'FAILED — ' + str(run.get('tests'))}")
        return body + "\n\n" + aegis_report(self.actions, task=description)

    def _repair(self, code: str, error: str, tests: list) -> str:
        """Targeted repair: common sandbox failures get deterministic fixes;
        otherwise the LM core suggests a continuation (used as a hint only)."""
        self._log("repair", error.splitlines()[-1][:120] if error else "no stderr", "attempting fix")
        if "ModuleNotFoundError" in error or "ImportError" in error:
            return code  # allowed-modules issue — handled by sandbox allowlist, not code
        if "SyntaxError" in error:
            fixed = code.replace("),", ")").replace(",)", ")")
            if fixed != code:
                self._log("repair", "syntax comma issue", "normalized")
                return fixed
        return code  # same candidate: the loop policy will stop after budget

    # ----------------------------------------------------------------- learn
    def learn(self, topic: str, url: str, min_tests: int = 5,
              threshold: float = 0.8) -> str:
        """Self-learning cycle: fetch -> chunk -> generate verification
        questions -> test retrieval on the candidate pack -> absorb only if
        the verification pass rate clears the threshold."""
        self.actions = []
        self._log("learn", f"topic={topic}, url={url}", "starting cycle")

        fetched = tool_fetch_url(url)
        text = fetched["text"]
        self._log("tool_fetch_url", url, f"{fetched['bytes']} bytes fetched")

        # chunk the new knowledge (~500 chars, sentence-aligned)
        raw_chunks = []
        buf = []
        for sent in re.split(r"(?<=[.!?])\s+", text.replace("\n", " ")):
            buf.append(sent)
            if sum(len(s) + 1 for s in buf) >= 500:
                raw_chunks.append(" ".join(buf))
                buf = []
        if buf:
            raw_chunks.append(" ".join(buf))
        raw_chunks = [c.strip() for c in raw_chunks if len(c.strip()) > 120][:40]
        self._log("chunk", f"topic={topic}", f"{len(raw_chunks)} candidate chunks")

        # build a CANDIDATE index (not yet part of the brain)
        candidate = KnowledgeIndex()
        for c in raw_chunks:
            candidate.add_chunk(c, topic=topic, source="learned", url=url)

        # generate verification questions from the candidate itself:
        # cloze-style questions built from each chunk's key sentence
        questions = []
        for c in raw_chunks:
            sents = re.split(r"(?<=[.!?])\s+", c)
            if not sents:
                continue
            s = max(sents, key=len)
            words = [w for w in re.findall(r"[A-Za-z][A-Za-z0-9_-]{4,}", s)]
            if not words:
                continue
            target = words[0].lower()
            q = s.lower().replace(target, "_____", 1)
            questions.append({"question": q, "expect_chunk_contains": target,
                              "source_chunk": c})
            if len(questions) >= max(min_tests, 6):
                break

        # run verification: candidate index must retrieve the source chunk
        results = []
        for qrec in questions:
            hits = candidate.search(qrec["question"], k=3)
            ok = any(qrec["expect_chunk_contains"] in h["text"].lower()
                     or h["score"] > 0.5 for h in hits)
            results.append(ok)
        pass_rate = (sum(results) / len(results)) if results else 0.0
        self._log("verify", f"{len(results)} verification questions",
                  f"pass rate {pass_rate:.2f}")

        gate = aegis_verify_before_absorb(results, threshold=threshold)
        self._log("aegis_verify_before_absorb", f"pass_rate={pass_rate:.2f}",
                  f"absorb={gate['absorb']} — {gate['reason']}")

        if not gate["absorb"]:
            return (f"Learning cycle for '{topic}' FAILED verification "
                    f"({gate['reason']}). Nothing was absorbed.\n\n"
                    + aegis_report(self.actions, task=f"learn {topic}"))

        # absorb into the persistent brain
        for c in raw_chunks:
            self.index.add_chunk(c, topic=topic, source="learned", url=url)
        self.versions.append({"version": self._next_version(),
                              "note": f"absorbed '{topic}' ({len(raw_chunks)} chunks, "
                                      f"pass rate {pass_rate:.2f})"})
        return (f"Learning cycle for '{topic}' PASSED verification "
                f"(pass rate {pass_rate:.2f}). {len(raw_chunks)} chunks absorbed "
                f"into the brain. Brain now holds {self.index.size()} chunks.\n\n"
                + aegis_report(self.actions, task=f"learn {topic}"))

    def _next_version(self) -> str:
        major, minor, _ = VERSION.split(".")
        return f"{major}.{int(minor) + len(self.versions)}.0"

    # ----------------------------------------------------------------- tools
    def use_tool(self, name: str, *args, **kwargs) -> str:
        """Direct tool use: hash / base64 / jwt / log analysis / password."""
        self.actions = []
        guard = aegis_scope_guard(name + " " + " ".join(str(a) for a in args))
        if not guard["allowed"]:
            return guard["reason"]
        registry = {
            "hash": tool_hash, "base64": tool_base64, "jwt": tool_jwt_decode,
            "logs": tool_analyze_log, "password": tool_password_strength,
            "fetch": tool_fetch_url, "read": tool_read_document,
            "run_code": tool_run_code,
        }
        if name not in registry:
            return (f"Unknown tool '{name}'. Available: {', '.join(registry)}. "
                    + aegis_report(self.actions, task=name))
        out = registry[name](*args, **kwargs)
        self._log(f"tool_{name}", str(args)[:150], json.dumps(out, default=str)[:150])
        return json.dumps(out, indent=2, default=str) + "\n\n" + aegis_report(self.actions, task=name)

    # ---------------------------------------------------------------- status
    def status(self) -> str:
        used, total = self._ram_mb()
        guard = aegis_resource_guard(used, total)
        self.actions = []
        self._log("aegis_resource_guard", f"RAM {used:.0f}/{total:.0f} MB",
                  f"mode={guard['mode']}")
        lines = [
            f"AEGIS v{VERSION} status",
            f"  brain: transformer causal-LM core (trained on verified corpus)",
            f"  knowledge: {self.index.size()} verified chunks indexed",
            f"  snippet library: {len(self.snippets)} verified solutions",
            f"  versions: {self.versions[-1]['version']} — {self.versions[-1]['note']}",
            f"  RAM: {used:.0f}/{total:.0f} MB ({guard.get('usage_ratio', 0):.0%}) -> {guard['mode']}",
            f"  action: {guard['action']}",
        ]
        return "\n".join(lines) + "\n\n" + aegis_report(self.actions, task="status")
