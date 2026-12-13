#!/usr/bin/env python3
"""
AEGIS corpus v2 builder — Hugging Face streaming edition.

Uses the framework's own qai.streaming.stream_dataset feature to pull REAL
training data from the HuggingFace Hub on-the-fly (no full downloads):

  - HuggingFaceH4/no_robots                     -> CHAT + PLAN + CODE(chat-side)
        human-written conversations, buckets by category
        (Chat/Generation/OpenQA/Brainstorm -> CHAT, Planning -> PLAN,
         Coding -> CODE)
  - iamtarun/python_code_instructions_18k_alpaca -> CODE
        instruction -> python solution pairs
  - google-research-datasets/mbpp (sanitized)    -> CODE
        text->code->test triples (the HumanEval-style diet)

On top of the v1 IT/security corpus (OWASP/CPython/Linux/Git docs + curated
facts) this gives the MoE diet: CODE / CHAT / PLAN / IT-SECURITY.

Outputs (in aegis/corpus/):
  corpus_v2.jsonl      training records {domain, topic, source, url, text}
  chunks_v2.jsonl      retrieval chunks (~600 chars, tagged)
  router_data.jsonl    labeled samples for the MoE router {label, text}
  v2_manifest.json     honest counts, chars, per-source stats
"""

import json
import os
import re
import sys
import time

FRAMEWORK_DIR = "/home/z/my-project/qai-framework"
if FRAMEWORK_DIR not in sys.path:
    sys.path.insert(0, FRAMEWORK_DIR)

import qai
from qai.streaming import stream_dataset

AEGIS_DIR = "/home/z/my-project/aegis"
CORPUS_DIR = os.path.join(AEGIS_DIR, "corpus")
os.makedirs(CORPUS_DIR, exist_ok=True)

# char budgets per domain (training docs)
BUDGET = {
    "code": 1_050_000,
    "chat": 500_000,
    "plan": 320_000,
    "it-security": 10**9,   # v1 base, always kept
}

MAX_SAMPLES = {
    "no_robots": 4500,
    "py_code_instructions": 3000,
    "mbpp": 1200,
    "gsm8k": 2500,
}

# Curated planning scenarios: goal -> concrete step-by-step IT/ops plans.
# These teach the PLAN expert to decompose goals (verified engineering practice).
PLAN_CURATED = [
    ("Deploy a web service with HTTPS", [
        "1. Provision a server and create a non-root deploy user with SSH keys only.",
        "2. Install the runtime (python) and the app with its pinned dependencies.",
        "3. Run the app behind a process manager so it restarts on failure.",
        "4. Put a reverse proxy (nginx) in front; terminate TLS 1.2+ with a real certificate.",
        "5. Open only 80/443 in the firewall (default deny inbound); enable fail2ban.",
        "6. Point DNS, verify the certificate chain, then run smoke tests.",
        "7. Set up log shipping and uptime alerts before announcing launch.",
    ]),
    ("Respond to a suspected brute-force SSH attack", [
        "1. Confirm: count failed authentications per source IP in auth logs for the window.",
        "2. Contain: rate-limit or block offending IPs at the firewall; keep your own access safe.",
        "3. Assess: check for any SUCCESSFUL logins from those IPs; if found, treat as compromise.",
        "4. Harden: disable password auth, require keys, disable direct root login.",
        "5. Monitor: alert on future failure spikes; document the incident and the fix.",
    ]),
    ("Fix a slow web endpoint", [
        "1. Measure first: reproduce the slowness and record latency breakdowns.",
        "2. Profile: find whether the cost is CPU, database queries, or external calls.",
        "3. Fix the top cost: add the missing index, cache the hot result, or parallelize I/O.",
        "4. Verify: re-measure; the fix must show in numbers, not feel.",
        "5. Guard: add a regression test and monitoring so the slowness cannot return silently.",
    ]),
    ("Secure a leaked API key", [
        "1. Revoke/rotate the key immediately at the provider - rotation beats deletion.",
        "2. Audit usage logs for abuse while the old key was live.",
        "3. Remove the key from code AND from git history; history rewrite alone is not enough.",
        "4. Move secrets to a manager/env vars; add secret scanning to CI to prevent repeats.",
        "5. Review what the key could reach and apply least-privilege scopes to its replacement.",
    ]),
    ("Design a data backup strategy", [
        "1. Classify data: what may never be lost, and what the recovery time objective is.",
        "2. Automate daily encrypted backups; keep some copies off-site or in another account.",
        "3. Version backups so ransomware or mistakes cannot overwrite every generation.",
        "4. TEST restores on a schedule; an untested backup is not a backup.",
        "5. Document the restore runbook and who executes it during an incident.",
    ]),
    ("Migrate a monolith toward services", [
        "1. Map the monolith: modules, database tables, and real traffic paths.",
        "2. Choose the highest-change, lowest-risk module as the first extraction candidate.",
        "3. Define its API contract and add integration tests BEFORE moving code.",
        "4. Extract with strangler pattern: route traffic gradually, keep rollback ready.",
        "5. Only then move its data, with dual writes during the transition.",
    ]),
]


def _plan_docs():
    for goal, steps in PLAN_CURATED:
        yield ("plan", "planning-curated", "curated", "aegis://plan-curated",
               f"Goal: {goal}\n" + "\n".join(steps))


def norm_ws(t: str) -> str:
    return re.sub(r"[ \t]+", " ", t).strip()


def clean_code(t: str) -> str:
    """Strip markdown fences from model-written code answers."""
    t = re.sub(r"^```[a-zA-Z]*\n?", "", t.strip())
    t = re.sub(r"```$", "", t.strip())
    return t.strip()


def main() -> None:
    t0 = time.time()
    stats = {}
    records = []          # (domain, topic, source, url, text)

    # ------------------------------------------------------------------ v1 base
    v1_path = os.path.join(CORPUS_DIR, "corpus.jsonl")
    if os.path.exists(v1_path):
        n = 0
        with open(v1_path, encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                # v1 curated facts were written 4x for curriculum; keep 1x here
                if rec["source"] == "curated":
                    continue
                records.append(("it-security", rec["topic"], rec["source"],
                                rec["url"], rec["text"]))
                n += 1
        print(f"[v2] v1 internet docs kept: {n}")
        # re-add curated facts 2x (they are the verified backbone)
        with open(v1_path, encoding="utf-8") as f:
            seen = set()
            for line in f:
                rec = json.loads(line)
                if rec["source"] != "curated" or rec["text"] in seen:
                    continue
                seen.add(rec["text"])
                for _ in range(2):
                    records.append(("it-security", rec["topic"], "curated",
                                    rec["url"], rec["text"]))
        print(f"[v2] v1 curated facts re-added 2x")

    # ------------------------------------------------------------ no_robots chat
    print("[v2] streaming HuggingFaceH4/no_robots ...")
    chars = {"code": 0, "chat": 0, "plan": 0}
    counts = {"code": 0, "chat": 0, "plan": 0}
    seen_texts = set()

    def add(domain, topic, source, url, text):
        text = norm_ws(text)
        if len(text) < 60 or len(text) > 2200:
            return False
        key = text[:180]
        if key in seen_texts:
            return False
        if chars[domain] + len(text) > BUDGET[domain]:
            return False
        seen_texts.add(key)
        records.append((domain, topic, source, url, text))
        chars[domain] += len(text)
        counts[domain] += 1
        return True

    n_seen = 0
    for batch in stream_dataset("HuggingFaceH4/no_robots", split="train",
                                batch_size=50, max_samples=MAX_SAMPLES["no_robots"]):
        for s in batch["batch"]:
            n_seen += 1
            cat = (s.get("category") or "").strip().lower()
            msgs = s.get("messages") or []
            if not msgs:
                continue
            # build a conversation transcript; assistant speaks as AEGIS
            parts = []
            for m in msgs:
                role = m.get("role", "?")
                content = norm_ws(str(m.get("content", "")))
                if not content:
                    continue
                who = "USER" if role in ("user", "system") else "AEGIS"
                parts.append(f"{who}: {content}")
            convo = "\n".join(parts)
            if cat == "coding":
                add("code", "chat-coding", "hf:no_robots", "hf://HuggingFaceH4/no_robots", convo)
            elif cat == "planning":
                add("plan", "planning", "hf:no_robots", "hf://HuggingFaceH4/no_robots", convo)
            elif cat in ("chat", "generation", "open qa", "openqa", "brainstorm",
                         "rewrite", "summarize", "classify", "closed qa", "closedqa",
                         "extract", "easy nlp"):
                add("chat", f"cat-{cat.replace(' ', '-')}", "hf:no_robots",
                    "hf://HuggingFaceH4/no_robots", convo)
    stats["no_robots"] = {"seen": n_seen, "kept": sum(counts.values())}
    print(f"[v2] no_robots: seen {n_seen}, kept {sum(counts.values())} "
          f"(code {counts['code']}, chat {counts['chat']}, plan {counts['plan']})")

    # --------------------------------------------- python code instructions (HF)
    print("[v2] streaming iamtarun/python_code_instructions_18k_alpaca ...")
    n_seen = 0
    for batch in stream_dataset("iamtarun/python_code_instructions_18k_alpaca",
                                split="train", batch_size=50,
                                max_samples=MAX_SAMPLES["py_code_instructions"]):
        for s in batch["batch"]:
            n_seen += 1
            instr = norm_ws(str(s.get("instruction", "")))
            inp = norm_ws(str(s.get("input", "")))
            out = clean_code(str(s.get("output", "")))
            if not instr or not out:
                continue
            q = instr + (f" Input: {inp}" if inp and inp.lower() != "nan" else "")
            text = f"Instruction: {q}\nPython solution:\n{out}"
            add("code", "py-instructions", "hf:python_code_instructions_18k_alpaca",
                "hf://iamtarun/python_code_instructions_18k_alpaca", text)
    stats["py_code_instructions"] = {"seen": n_seen, "kept": counts["code"]}
    print(f"[v2] py_code_instructions: seen {n_seen}, code kept total {counts['code']}")

    # ------------------------------------------------------------------- MBPP
    print("[v2] streaming google-research-datasets/mbpp (sanitized) ...")
    n_seen = 0
    code_before = counts["code"]
    try:
        for batch in stream_dataset("google-research-datasets/mbpp", config="sanitized",
                                    split="train", batch_size=50,
                                    max_samples=MAX_SAMPLES["mbpp"]):
            for s in batch["batch"]:
                n_seen += 1
                prompt = norm_ws(str(s.get("prompt", "")))
                code = clean_code(str(s.get("code", "")))
                test = str(s.get("test_list", "") or "")
                if not prompt or not code:
                    continue
                text = (f"Task: {prompt}\nPython solution:\n{code}\n"
                        f"Test cases: {test[:220]}")
                add("code", "mbpp", "hf:mbpp-sanitized",
                    "hf://google-research-datasets/mbpp", text)
    except Exception as e:
        print(f"[v2] mbpp stream failed: {type(e).__name__}: {str(e)[:120]}")
    stats["mbpp"] = {"seen": n_seen, "kept": counts["code"] - code_before}
    print(f"[v2] mbpp: seen {n_seen}, kept {stats['mbpp']['kept']}")

    # -------------------------------------------------- GSM8K reasoning (PLAN)
    print("[v2] streaming openai/gsm8k (step-by-step reasoning) ...")
    n_seen = 0
    plan_before = counts["plan"]
    try:
        for batch in stream_dataset("openai/gsm8k", config="main",
                                    split="train", batch_size=50,
                                    max_samples=MAX_SAMPLES["gsm8k"]):
            for s in batch["batch"]:
                n_seen += 1
                q = norm_ws(str(s.get("question", "")))
                a = str(s.get("answer", ""))
                a = re.sub(r"<<[^>]*>>", "", a)          # drop calculator annotations
                a = a.replace("####", "Final answer:").strip()
                if not q or not a:
                    continue
                text = f"Problem: {q}\nReasoning step by step:\n{a}"
                add("plan", "math-reasoning", "hf:gsm8k", "hf://openai/gsm8k", text)
    except Exception as e:
        print(f"[v2] gsm8k stream failed: {type(e).__name__}: {str(e)[:120]}")
    stats["gsm8k"] = {"seen": n_seen, "kept": counts["plan"] - plan_before}
    print(f"[v2] gsm8k: seen {n_seen}, kept {stats['gsm8k']['kept']}")

    # ----------------------------------------------- curated planning scenarios
    n_plan_cur = 0
    for domain, topic, source, url, text in _plan_docs():
        for _ in range(3):   # curated backbone gets repetition like v1
            records.append((domain, topic, source, url, text))
            chars["plan"] += len(text)
            counts["plan"] += 1
            n_plan_cur += 1
    print(f"[v2] planning curated: {n_plan_cur} docs ({len(PLAN_CURATED)} unique plans)")

    # ---------------------------------------------------------------- write out
    corpus_path = os.path.join(CORPUS_DIR, "corpus_v2.jsonl")
    total_chars = 0
    dom_chars = {}
    with open(corpus_path, "w", encoding="utf-8") as f:
        for domain, topic, source, url, text in records:
            f.write(json.dumps({"domain": domain, "topic": topic, "source": source,
                                "url": url, "text": text}, ensure_ascii=False) + "\n")
            total_chars += len(text)
            dom_chars[domain] = dom_chars.get(domain, 0) + len(text)
    print(f"[v2] corpus_v2.jsonl: {len(records)} docs, {total_chars:,} chars")
    for d, c in sorted(dom_chars.items()):
        print(f"      {d}: {c:,} chars")

    # retrieval chunks (~600 chars) for the verified index
    chunks_path = os.path.join(CORPUS_DIR, "chunks_v2.jsonl")
    n_chunks = 0
    with open(chunks_path, "w", encoding="utf-8") as f:
        for domain, topic, source, url, text in records:
            words, chunk, size = text.split(), [], 0
            for w in words:
                chunk.append(w)
                size += len(w) + 1
                if size >= 600:
                    f.write(json.dumps({"domain": domain, "topic": topic,
                                        "source": source, "url": url,
                                        "text": " ".join(chunk)}, ensure_ascii=False) + "\n")
                    n_chunks += 1
                    chunk, size = [], 0
            if chunk:
                f.write(json.dumps({"domain": domain, "topic": topic,
                                    "source": source, "url": url,
                                    "text": " ".join(chunk)}, ensure_ascii=False) + "\n")
                n_chunks += 1
    print(f"[v2] chunks_v2.jsonl: {n_chunks} retrieval chunks")

    # router training data: sample text -> domain label
    router_path = os.path.join(CORPUS_DIR, "router_data.jsonl")
    by_domain = {}
    for domain, topic, source, url, text in records:
        by_domain.setdefault(domain, []).append(text)
    n_router = 0
    with open(router_path, "w", encoding="utf-8") as f:
        for domain, texts in sorted(by_domain.items()):
            take = texts[: min(len(texts), 1500)]
            for t in take:
                f.write(json.dumps({"label": domain, "text": t[:1200]},
                                   ensure_ascii=False) + "\n")
                n_router += 1
    print(f"[v2] router_data.jsonl: {n_router} labeled samples across {len(by_domain)} domains")

    manifest = {
        "version": "corpus-v2",
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "build_seconds": round(time.time() - t0, 1),
        "streaming_backend": f"qai.streaming.stream_dataset (QAI {qai.__version__})",
        "sources": stats,
        "docs": len(records),
        "total_chars": total_chars,
        "chars_by_domain": dom_chars,
        "retrieval_chunks": n_chunks,
        "router_samples": n_router,
    }
    with open(os.path.join(CORPUS_DIR, "v2_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"[v2] manifest written; total build {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
