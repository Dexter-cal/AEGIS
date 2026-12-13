#!/usr/bin/env python3
"""
AEGIS v2.5 — self-prompting, analogical connection, prove-and-keep.

The three abilities requested by the creator:

1. SELF-PROMPTING (SelfPromptEngine)
   The model sends prompts back to itself: it decomposes a task into probing
   questions, then routes every question through its OWN pipeline (retrieval
   index, snippet library, sandbox) — never an external model. Every
   self-question and self-answer is recorded in the visible ThoughtLog.

2. CONNECTIONS (ConnectionEngine) — "this is similar to this"
   Proposes analogies between a new task and (a) previously proven insights,
   (b) the verified snippet library, (c) knowledge chunks. Similarity is
   computed from real signals: shared content words (bridges) + BM25 scores.

3. PROVE-AND-KEEP (InsightLedger)
   Every proposed connection carries a proof obligation:
     - code connection  -> the template must PASS the task's tests in the
       sandbox (no green run, no claim);
     - knowledge connection -> BM25 evidence above threshold AND no polarity
       conflict (reuses the contradiction engine's polarity rules).
   Only proven connections are KEPT — persisted to insight_ledger.jsonl with
   provenance — and consulted on future tasks, so verified knowledge makes
   future work measurably faster. Refuted ideas are kept as negative
   knowledge (also valuable: "tried, proven wrong, do not retry").

4. IDENTITY — the model knows its creator (Henry Calvin), registered as a
   verified curated fact with provenance, answerable through retrieval.

Nothing here is theatrical: each self-answer is computed from actual state,
same principle as thoughts.py.
"""

import json
import os
import re
import sys
import time

FRAMEWORK_DIR = "/home/z/my-project/qai-framework"
AEGIS_DIR = "/home/z/my-project/aegis"
for p in (FRAMEWORK_DIR, AEGIS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from thoughts import extract_input_features
from knowledge import content_words
from contradictions import polarity_of

V2_ARTIFACTS = os.path.join(AEGIS_DIR, "artifacts", "v2")
LEDGER_PATH = os.path.join(V2_ARTIFACTS, "insight_ledger.jsonl")

# --------------------------------------------------------------------------
# IDENTITY — registered by the creator, provenance-backed
# --------------------------------------------------------------------------
IDENTITY = {
    "name": "AEGIS",
    "creator": "Henry Calvin",
    "creator_github": "Dexter-cal",
    "framework": "Quantum-Frame-work (QAI) v1.8.30",
    "nature": "self-improving defensive coding / IT agent",
    "provenance": "creator-registered fact (not a guess; recorded with provenance)",
}


def is_identity_question(text: str) -> bool:
    t = text.lower()
    return bool(re.search(
        r"(who|what)\s+(created|made|built|designed|trained)\s+you|"
        r"your\s+(creator|maker|author|owner)|who\s+are\s+you|"
        r"what\s+is\s+your\s+name|who\s+is\s+henry\s+calvin|"
        r"who\s+made\s+aegis|who\s+built\s+aegis", t))


def identity_answer() -> str:
    i = IDENTITY
    return (f"I am {i['name']}, a {i['nature']}, built on the {i['framework']}.\n"
            f"My creator is {i['creator']} (github.com/{i['creator_github']}).\n"
            f"({i['provenance']}.)")


def ensure_identity_corpus(chunks_path: str) -> int:
    """Write identity facts into the verified corpus once (idempotent), so
    retrieval AND the contradiction engine can both see them."""
    facts = [
        ("AEGIS is a self-improving defensive coding and IT-security agent. "
         "AEGIS was created by Henry Calvin.", "identity"),
        ("AEGIS runs on the Quantum-Frame-work (QAI) framework version 1.8.30. "
         "The creator of AEGIS is Henry Calvin (github user Dexter-cal).", "identity"),
        ("AEGIS keeps only proven knowledge: ideas must pass a proof "
         "(sandbox tests or cited evidence) before they are kept in the "
         "insight ledger.", "identity"),
    ]
    existing = ""
    if os.path.exists(chunks_path):
        existing = open(chunks_path, encoding="utf-8").read()
    n = 0
    with open(chunks_path, "a", encoding="utf-8") as f:
        for text, topic in facts:
            key = text[:60]
            if key in existing:
                continue
            f.write(json.dumps({"domain": "identity", "topic": "identity",
                                "source": "curated:creator", "url": "",
                                "text": text}, ensure_ascii=False) + "\n")
            existing += key
            n += 1
    return n


# --------------------------------------------------------------------------
# INSIGHT LEDGER — proven knowledge that is KEPT and REUSED
# --------------------------------------------------------------------------
class InsightLedger:
    """Append-only ledger of insights with proof verdicts. Proven insights
    are consulted on every new task; refuted ones prevent wasted retries."""

    def __init__(self, path: str = LEDGER_PATH):
        self.path = path
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.entries = []
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        try:
                            self.entries.append(json.loads(line))
                        except Exception:
                            pass

    def keep(self, kind: str, claim: str, bridge: list, proof: dict,
             status: str = "proven", trace_id: str = "") -> dict:
        rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "trace_id": trace_id,
               "kind": kind, "claim": claim[:300], "bridge": bridge[:8],
               "proof": proof, "status": status, "uses": 0}
        self.entries.append(rec)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec

    def consult(self, task: str, k: int = 3, min_score: float = 0.12) -> list:
        """Proven insights relevant to a task, ranked by bridge/claim overlap."""
        tk = set(content_words(task))
        scored = []
        for e in self.entries:
            if e["status"] != "proven":
                continue
            ek = set(content_words(e["claim"])) | set(e.get("bridge", []))
            inter = tk & ek
            if not inter:
                continue
            score = len(inter) / (len(tk | ek) ** 0.5)
            if score >= min_score:
                scored.append({"entry": e, "score": round(score, 3),
                               "shared": sorted(inter)[:6]})
        scored.sort(key=lambda x: -x["score"])
        top = scored[:k]
        for t in top:
            t["entry"]["uses"] += 1
        return top

    def stats(self) -> dict:
        by_status = {}
        for e in self.entries:
            by_status[e["status"]] = by_status.get(e["status"], 0) + 1
        return {"total": len(self.entries), "by_status": by_status,
                "path": os.path.basename(self.path)}


# --------------------------------------------------------------------------
# CONNECTION ENGINE — "this is similar to this"
# --------------------------------------------------------------------------
class ConnectionEngine:
    """Propose analogies between a task and prior experience. Sources:
    (1) proven insights (ledger), (2) verified snippet library, (3) knowledge
    chunks. Every analogy exposes its BRIDGE (shared terms) so the model can
    reason about WHY things are similar."""

    def __init__(self, agent, ledger: InsightLedger):
        self.agent = agent
        self.ledger = ledger

    def propose(self, task: str, k: int = 3) -> list:
        tk = set(content_words(task))
        out = []

        # (1) previously proven insights — experience reuse
        for hit in self.ledger.consult(task, k=k):
            e = hit["entry"]
            out.append({"kind": "insight", "target": e["claim"][:90],
                        "bridge": sorted(set(tk & (set(content_words(e["claim"])) | set(e.get("bridge", []))))),
                        "score": hit["score"],
                        "why": f"proven before ({e['proof'].get('method', '?')})"})

        # (2) verified snippet library
        dkw = tk
        best = []
        for name, snip in getattr(self.agent, "snippets", {}).items():
            sk = set(snip.get("keywords", []))
            inter = dkw & sk
            if len(inter) >= 1:
                union = len(dkw | sk)
                best.append({"kind": "snippet", "target": name,
                             "bridge": sorted(inter)[:6],
                             "score": round(len(inter) / (union ** 0.5), 3),
                             "why": "in verified template library"})
        best.sort(key=lambda x: -x["score"])
        out.extend(best[:k])

        # (3) knowledge chunks
        for h in self.agent.index.search(task, k=k):
            if h["score"] >= 0.25:
                ck = set(content_words(h["text"]))
                out.append({"kind": "knowledge", "target": h["text"][:90],
                            "bridge": sorted(tk & ck)[:6],
                            "score": h["score"],
                            "why": f"BM25 evidence ({h['topic']})"})
        # dedupe by target text, keep best
        seen, uniq = set(), []
        for c in sorted(out, key=lambda x: -x["score"]):
            key = (c["kind"], c["target"][:60])
            if key not in seen:
                seen.add(key)
                uniq.append(c)
        return uniq[:k]

    def prove(self, task: str, conn: dict, tests: list | None = None) -> dict:
        """Proof obligation. Returns a verdict dict — never a guess."""
        if conn["kind"] == "snippet":
            if not tests:
                return {"method": "sandbox", "verdict": "flagged",
                        "detail": "no tests supplied — cannot prove a code connection without them"}
            snip = self.agent.snippets.get(conn["target"])
            if not snip:
                return {"method": "sandbox", "verdict": "refuted",
                        "detail": "template missing"}
            from tools import tool_run_code
            code = snip["code"]
            names = re.findall(r"assert\s+(\w+)\s*\(", " ".join(tests))
            entry = max(set(names), key=names.count) if names else None
            if entry:
                m = re.search(r"def\s+(\w+)\s*\(", code)
                if m and m.group(1) != entry:
                    code = re.sub(rf"\b{re.escape(m.group(1))}\b", entry, code)
            run = tool_run_code(code, tests=tests, timeout=6.0)
            ok = bool(run.get("all_tests_passed"))
            return {"method": "sandbox", "verdict": "proven" if ok else "refuted",
                    "detail": ("template passed all supplied tests" if ok
                               else f"template failed: {(run.get('stderr') or run.get('error') or '')[:120]}")}
        if conn["kind"] == "knowledge":
            ev = conn.get("score", 0.0)
            pol = polarity_of(task)
            conn_pol = polarity_of(conn["target"])
            conflict = (pol and conn_pol and pol != conn_pol)
            if conflict:
                return {"method": "evidence+polarity", "verdict": "refuted",
                        "detail": f"polarity conflict: task '{pol}' vs source '{conn_pol}'"}
            if ev >= 0.3:
                return {"method": "evidence+polarity", "verdict": "proven",
                        "detail": f"BM25 evidence {ev:.2f} >= 0.30, no polarity conflict"}
            return {"method": "evidence+polarity", "verdict": "flagged",
                    "detail": f"evidence too weak ({ev:.2f} < 0.30) — needs more data, not a guess"}
        return {"method": "none", "verdict": "flagged",
                "detail": f"no proof procedure for kind '{conn['kind']}' yet"}


# --------------------------------------------------------------------------
# SELF-PROMPT ENGINE — the model sends prompts back to itself
# --------------------------------------------------------------------------
class SelfPromptEngine:
    """A visible round of self-questioning: the engine writes probing
    prompts, the AGENT answers them from its own real pipeline signals."""

    def __init__(self, agent, ledger: InsightLedger, connections: ConnectionEngine):
        self.agent = agent
        self.ledger = ledger
        self.connections = connections

    def run(self, task: str, tests: list | None = None) -> dict:
        a = self.agent
        th = a.thoughts
        feats = extract_input_features(task)

        # Q1: what is this really about?
        key_terms = content_words(task)
        th.think("Q-SELF: What is this task really about?",
                 f"content terms: {key_terms[:8]}; {feats['question_type']}, "
                 f"{feats['complexity']}", "input feature frame")

        # Q2: what do I already know?
        hits = a.index.search(task, k=3)
        top = hits[0] if hits else None
        th.think("Q-SELF: What do I already know about it?",
                 (f"{len(hits)} chunks, best {top['score']:.2f} ({top['topic']})"
                  if top and top["score"] > 0 else
                  "nothing above threshold — honest gap"),
                 (top["text"][:110] if top and top["score"] > 0 else ""))

        # Q3: what is this similar to? (this is similar to this ...)
        conns = self.connections.propose(task, k=3)
        th.think("Q-SELF: What is this similar to in my experience?",
                 ("; ".join(f"{c['kind']}:{c['target'][:40]} (bridge {c['bridge'][:3]}, "
                            f"score {c['score']})" for c in conns)
                  if conns else "no analogy above threshold — I am on new ground"),
                 "connections from ledger + template library + knowledge")

        # Q4: can the best connection be proven?
        proof = None
        if conns:
            proof = self.connections.prove(task, conns[0], tests=tests)
            th.think("Q-SELF: Can the best connection be PROVEN?",
                     f"{proof['verdict']} via {proof['method']}: {proof['detail']}",
                     f"candidate: {conns[0]['target'][:60]}")
        else:
            th.think("Q-SELF: Can the best connection be PROVEN?",
                     "no candidate to prove",
                     "need data or a template first")

        # Q5: keep it if it worked
        kept = None
        if proof and proof["verdict"] == "proven":
            kept = self.ledger.keep(kind=conns[0]["kind"],
                                    claim=task,
                                    bridge=conns[0]["bridge"],
                                    proof=proof,
                                    trace_id=getattr(th, "trace_id", ""))
            th.think("Q-SELF: It worked - do I keep that knowledge?",
                     f"KEPT as insight #{len(self.ledger.entries)} "
                     f"(bridge {kept['bridge'][:4]}) — future tasks reuse it",
                     "insight ledger, provenance recorded")
        elif proof:
            self.ledger.keep(kind=(conns[0]["kind"] if conns else "unknown"),
                             claim=task,
                             bridge=conns[0]["bridge"] if conns else [],
                             proof=proof, status=proof["verdict"],
                             trace_id=getattr(th, "trace_id", ""))
            th.think("Q-SELF: It did not work - what now?",
                     f"recorded as {proof['verdict']} negative knowledge "
                     f"({proof['detail'][:80]}) — I will not silently retry this",
                     "insight ledger, negative-knowledge entry")

        return {"key_terms": key_terms[:8], "known": top["score"] if top else 0.0,
                "connections": conns, "proof": proof, "kept": kept,
                "ledger": self.ledger.stats()}
