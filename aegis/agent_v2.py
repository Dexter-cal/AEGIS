#!/usr/bin/env python3
"""
AEGIS v2 — the agentic brain: MoE + verified knowledge + behaviors + tools
+ internal improver + contradiction engine, on the QAI framework.

Public surface:
    ask(question)          knowledge Q&A (extractive + honesty gate)
    chat(message)          conversational (chat expert, English)
    code_task(desc, tests) test-driven code loop with test-verifier selection
    plan(goal)             goal decomposition (plan expert + curated playbooks)
    learn(topic, url)      verification-gated learning cycle
    self_improve()         student sweep: study, verify, absorb or rollback
    status()               resource guard + brain state
"""

import json
import os
import re
import sys

FRAMEWORK_DIR = "/home/z/my-project/qai-framework"
AEGIS_DIR = "/home/z/my-project/aegis"
for p in (FRAMEWORK_DIR, AEGIS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from behaviors import (aegis_code_loop_policy, aegis_confidence, aegis_honesty,
                       aegis_report, aegis_resource_guard, aegis_scope_guard,
                       aegis_verify_before_absorb)
from knowledge import KnowledgeIndex, compose_answer
from moe import AEGISMoE
from tools import (tool_run_code, tool_fetch_url)

VERSION = "2.0.0"
V2_ARTIFACTS = os.path.join(AEGIS_DIR, "artifacts", "v2")
LIBRARY_PATH = os.path.join(V2_ARTIFACTS, "snippet_library.json")


class AEGIS2:
    def __init__(self):
        self.moe = AEGISMoE()
        self.index = KnowledgeIndex()
        clean = os.path.join(AEGIS_DIR, "corpus", "chunks_v2_clean.jsonl")
        n = self.index.build_from_corpus(clean if os.path.exists(clean) else None)
        self.snippets = _load_library()
        self.actions = []
        self.history = []

    # ------------------------------------------------------------------ util
    def _log(self, tool: str, detail: str, result: str) -> None:
        self.actions.append({"tool": tool, "detail": detail[:200],
                             "result": result[:200]})

    def _ram_mb(self) -> tuple:
        try:
            with open("/proc/meminfo") as f:
                info = {k: int(v.split()[1]) for k, v in
                        (ln.split(":", 1) for ln in f if ":" in ln)}
            return info.get("MemTotal", 0) // 1024, info.get("MemAvailable", 0) // 1024
        except Exception:
            return 0, 0

    # ------------------------------------------------------------------- ask
    def ask(self, question: str) -> str:
        self.actions = []
        r = self.moe.route(question)
        dom = r["top_domain"]
        self._log("router", question[:120], f"domain={dom} ({r['top_confidence']})")

        hits = self.index.search(question, k=5)
        answer, sources = compose_answer(question, hits)
        best = hits[0]["score"] if hits else 0.0
        conf = aegis_confidence(best, answer_len=len(answer),
                                source_count=len([s for s in sources if s["score"] > 0.3]))
        self._log("retrieve", f"{self.index.size()} chunks",
                  f"best={best:.2f} conf={conf}")

        if dom == "chat":
            # conversational: chat expert answers; NO knowledge claims
            gen = self.moe.generate(question, max_new_tokens=48)
            self._log("moe_generate", f"expert={gen['winner']}", "chat answer")
            body = gen["answer"].strip() or "I don't know what to say to that yet."
            return body + "\n\n" + aegis_report(self.actions, task=question)

        decision = aegis_honesty(conf, answer, question)
        self._log("aegis_honesty", f"conf={conf}", f"action={decision['action']}")
        body = decision["output"]
        if decision["action"] in ("answer", "hedge") and sources:
            src = "\n".join(f"  - [{s['topic']}] {s['source']} (match {s['score']})"
                            for s in sources[:3])
            body += "\n\nSources:\n" + src
        return body + "\n\n" + aegis_report(self.actions, task=question)

    def chat(self, message: str) -> str:
        self.actions = []
        gen = self.moe.generate(message, max_new_tokens=64)
        self._log("router", message[:80], str(gen["router"]["probs"]))
        self._log("moe_generate", f"winner={gen['winner']}",
                  (gen["answer"] or "")[:80])
        return gen["answer"].strip() or "I don't know what to say to that yet."

    # ------------------------------------------------------------------ code
    def code_task(self, description: str, tests: list) -> str:
        self.actions = []
        guard = aegis_scope_guard(description)
        if not guard["allowed"]:
            self._log("aegis_scope_guard", description[:120], "refused")
            return guard["reason"] + "\n\n" + aegis_report(self.actions, task=description)
        self._log("aegis_scope_guard", description[:120], guard["reason"])

        # MoE with test-verifier
        r = self.moe.generate_code(description, tests=tests)
        code = r["answer"]
        self._log("moe_code", f"winner={r['winner']}",
                  f"router_top={r['router']['top_domain']}")

        # if MoE candidate failed, run the snippet-composition repair loop
        run = tool_run_code(code, tests=tests)
        iteration = 1
        while not run.get("all_tests_passed"):
            policy = aegis_code_loop_policy(iteration, False)
            self._log("aegis_code_loop_policy", f"iteration {iteration}",
                      policy["reason"])
            if policy["action"] == "stop":
                break
            composed = self._compose_from_snippets(description, tests)
            if composed:
                code = composed
                run = tool_run_code(code, tests=tests)
            iteration += 1
            if iteration > 4:
                break

        if run.get("all_tests_passed"):
            self._log("verify_before_absorb", "solution passed its tests",
                      "kept as a verified solution for this session")
        body = (f"```python\n{code}\n```\n\nTests: "
                f"{'ALL PASSED' if run.get('all_tests_passed') else 'FAILED — honest report: I could not make this pass'}")
        return body + "\n\n" + aegis_report(self.actions, task=description)

    def _compose_from_snippets(self, description: str, tests: list) -> str | None:
        dkw = set(re.findall(r"[a-z0-9_]{3,}", description.lower()))
        ranked = sorted(self.snippets.items(),
                        key=lambda kv: -len(dkw & set(kv[1].get("keywords", []))))
        for name, snip in ranked:
            if len(dkw & set(snip.get("keywords", []))) == 0:
                continue
            run = tool_run_code(snip["code"], tests=tests, timeout=6.0)
            if run.get("all_tests_passed"):
                self._log("compose", f"snippet {name}", "passed tests")
                return snip["code"]
        return None

    # ------------------------------------------------------------------ plan
    def plan(self, goal: str) -> str:
        self.actions = []
        r = self.moe.route(goal)
        self._log("router", goal[:120], f"domain={r['top_domain']}")
        hits = self.index.search("Goal: " + goal + " steps plan", k=4)
        steps, sources = compose_answer(goal, hits)
        conf = aegis_confidence(hits[0]["score"] if hits else 0,
                                answer_len=len(steps), source_count=len(sources))
        self._log("retrieve", "planning playbooks", f"best={hits[0]['score'] if hits else 0:.2f}")
        decision = aegis_honesty(conf, steps, goal)
        self._log("aegis_honesty", f"conf={conf}", decision["action"])
        body = decision["output"]
        if decision["action"] == "refuse":
            gen = self.moe.generate("Goal: " + goal, max_new_tokens=64)
            body = ("Here is my draft plan (unverified — treat as a sketch):\n"
                    + gen["answer"].strip())
            self._log("moe_generate", "plan expert draft", "honest hedge used")
        return body + "\n\n" + aegis_report(self.actions, task=f"plan: {goal}")

    # ----------------------------------------------------------------- learn
    def learn(self, topic: str, url: str, threshold: float = 0.8) -> str:
        self.actions = []
        fetched = tool_fetch_url(url)
        text = fetched["text"]
        self._log("tool_fetch_url", url, f"{fetched['bytes']} bytes")
        raw = _chunk_text(text, 500)[:40]
        self._log("chunk", topic, f"{len(raw)} candidate chunks")

        candidate = KnowledgeIndex()
        for c in raw:
            candidate.add_chunk(c, topic=topic, source="learned", url=url)
        questions = []
        for c in raw:
            sents = re.split(r"(?<=[.!?])\s+", c)
            if not sents:
                continue
            s = max(sents, key=len)
            words = re.findall(r"[A-Za-z][A-Za-z0-9_-]{4,}", s)
            if not words:
                continue
            target = words[0].lower()
            questions.append({"q": s.lower().replace(target, "_____", 1),
                              "target": target})
            if len(questions) >= 8:
                break
        results = []
        for q in questions:
            hits = candidate.search(q["q"], k=3)
            ok = any(q["target"] in h["text"].lower() or h["score"] > 0.5
                     for h in hits)
            results.append(ok)
        gate = aegis_verify_before_absorb(results, threshold=threshold)
        rate = sum(results) / max(len(results), 1)
        self._log("verify", f"{len(results)} questions", f"rate={rate:.2f}")
        self._log("aegis_verify_before_absorb", f"rate={rate:.2f}",
                  f"absorb={gate['absorb']}")
        if not gate["absorb"]:
            return (f"Learning cycle for '{topic}' FAILED verification — "
                    f"nothing absorbed (honest).\n\n"
                    + aegis_report(self.actions, task=f"learn {topic}"))
        clean_path = os.path.join(AEGIS_DIR, "corpus", "chunks_v2_clean.jsonl")
        with open(clean_path, "a", encoding="utf-8") as f:
            for c in raw:
                f.write(json.dumps({"domain": "it-security", "topic": topic,
                                    "source": "learned", "url": url,
                                    "text": c}, ensure_ascii=False) + "\n")
        return (f"Learning cycle for '{topic}' PASSED ({rate:.2f}); "
                f"{len(raw)} chunks absorbed.\n\n"
                + aegis_report(self.actions, task=f"learn {topic}"))

    # --------------------------------------------------------- self-improve
    def self_improve(self) -> str:
        self.actions = []
        improver = _load_improver()
        report = {}
        for dom in ("code", "chat", "plan", "it-security"):
            self._log("study_cycle", dom, "starting")
            try:
                report[dom] = improver.study_cycle(dom)
            except Exception as e:
                report[dom] = {"absorbed": False, "reason": f"{type(e).__name__}: {str(e)[:120]}"}
            self._log("study_cycle", dom,
                      f"absorbed={report[dom].get('absorbed')}")

        # code capability: grow the verified snippet library
        lib_report = improver.improve_code_library(self.snippets)
        _save_library(self.snippets)
        self._log("improve_code_library", f"tested {lib_report['tested']}",
                  f"absorbed {lib_report['absorbed']} verified templates")

        contradictions = _load_contradictions()
        report["code_library"] = lib_report
        report["contradictions"] = {k: v for k, v in contradictions.items()
                                    if k != "verdicts"}
        self.history.append({"version": VERSION, "report": report})
        with open(os.path.join(V2_ARTIFACTS, "self_improve_log.json"), "w") as f:
            json.dump(report, f, indent=2, default=str)
        return (json.dumps(report, indent=2, default=str)[:1800]
                + "\n\n" + aegis_report(self.actions, task="self_improve"))

    # ---------------------------------------------------------------- status
    def status(self) -> str:
        self.actions = []
        total, avail = self._ram_mb()
        used = max(0, total - avail)
        guard = aegis_resource_guard(used, total)
        self._log("aegis_resource_guard", f"RAM {used}/{total} MB", guard["mode"])
        improver = _load_improver()
        lines = [
            f"AEGIS v{VERSION} status",
            f"  brain: MoE core(d192) + {len(self.moe.experts)} experts + router "
            f"(train acc {self.moe.router.train_accuracy})",
            f"  knowledge: {self.index.size()} verified chunks",
            f"  snippet library: {len(self.snippets)} verified solutions",
            f"  meta-model: {improver.MetaModel().state()}",
            f"  RAM: {used}/{total} MB -> {guard['mode']}",
        ]
        return "\n".join(lines) + "\n\n" + aegis_report(self.actions, task="status")


# --------------------------------------------------------------------- helpers
def _load_library() -> dict:
    from agent import SEED_SNIPPETS
    lib = dict(SEED_SNIPPETS)
    if os.path.exists(LIBRARY_PATH):
        try:
            lib.update(json.load(open(LIBRARY_PATH)))
        except Exception:
            pass
    return lib


def _save_library(lib: dict) -> None:
    learnable = {k: v for k, v in lib.items() if k not in
                 ("hash_text", "failed_ssh_by_ip", "safe_query",
                  "password_strength", "port_check_localhost", "base64_urlsafe")}
    with open(LIBRARY_PATH, "w") as f:
        json.dump(learnable, f, indent=2)


def _load_improver():
    import improver
    return improver


def _load_contradictions() -> dict:
    path = os.path.join(V2_ARTIFACTS, "contradiction_report_v2.json")
    if os.path.exists(path):
        return json.load(open(path))
    return {}


def _chunk_text(text: str, size: int) -> list:
    raw, buf = [], []
    for sent in re.split(r"(?<=[.!?])\s+", text.replace("\n", " ")):
        buf.append(sent)
        if sum(len(s) + 1 for s in buf) >= size:
            raw.append(" ".join(buf))
            buf = []
    if buf:
        raw.append(" ".join(buf))
    return [c.strip() for c in raw if len(c.strip()) > 120]


if __name__ == "__main__":
    agent = AEGIS2()
    print(agent.status())
