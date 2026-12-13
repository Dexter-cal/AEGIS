#!/usr/bin/env python3
"""
AEGIS v2.4 — visible thinking + input/output feature schema.

ThoughtLog:
    Before answering, the agent asks itself planning questions ("What is being
    asked?", "Do I have evidence?", "Which brain should answer?", "Did it
    pass?") and answers them from REAL pipeline signals: router probabilities,
    retrieval scores, verifier NLL, sandbox test verdicts. The full log is
    rendered into the response, so every thought is inspectable.

Feature frames:
    extract_input_features(text)  -> structured description of the request
    extract_output_features(...)  -> structured description of the response

Nothing here is theatrical: each self-answer is computed from actual state.
"""

import re
import time
import uuid

_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_CODE_RE = re.compile(
    r"\bdef\s+\w+|function|python|code|script|bug|error|exception|compile|"
    r"test|class\s+\w+|api|sql|http|regex", re.IGNORECASE)
_SEC_RE = re.compile(
    r"\battack|breach|firewall|encryption|password|phish|malware|vulnerab|"
    r"exploit|injection|ssh|jwt|hash|tls|ssl|security\b", re.IGNORECASE)
_QTYPE_RE = re.compile(r"\b(how|what|why|when|where|who|which|can|should|is|are|does|do)\b",
                       re.IGNORECASE)


def extract_input_features(text: str) -> dict:
    """Input feature frame: what KIND of request is this, structurally?"""
    words = re.findall(r"[A-Za-z0-9'_-]+", text)
    n = len(words)
    qm = _QTYPE_RE.search(text)
    return {
        "chars": len(text),
        "words": n,
        "complexity": "short" if n <= 8 else ("medium" if n <= 40 else "long"),
        "question_type": (qm.group(1).lower() + "-question") if qm else
                         ("task" if re.match(r"\s*(write|build|make|create|fix|plan|deploy|harden)", text, re.I) else "statement"),
        "mentions_code": bool(_CODE_RE.search(text)),
        "mentions_security": bool(_SEC_RE.search(text)),
        "mentions_url": bool(_URL_RE.search(text)),
        "language": "en",
    }


def repetition_ratio(text: str) -> float:
    """1.0 = every word unique; low values flag degenerate/looping text."""
    words = re.findall(r"[a-z']+", text.lower())
    if len(words) < 6:
        return 1.0
    return round(len(set(words)) / len(words), 3)


class ThoughtLog:
    """The model's visible self-questioning: planned, answered, timestamped."""

    def __init__(self, request: str):
        self.request = request
        self.trace_id = uuid.uuid4().hex[:12]
        self.t_start = time.time()
        self.entries = []

    def think(self, question: str, answer: str, evidence: str = "") -> str:
        """Record one self-question + its evidence-derived answer."""
        self.entries.append({"question": question, "answer": answer,
                             "evidence": evidence[:160]})
        return answer

    # ---------------------------------------------------------------- render
    def render(self) -> str:
        dt = time.time() - self.t_start
        lines = [f"THOUGHT LOG (trace {self.trace_id}) — visible self-questioning:",
                 f'  request: "{self.request[:90]}"']
        for i, e in enumerate(self.entries, 1):
            lines.append(f"  Q{i}: {e['question']}")
            lines.append(f"      A{i}: {e['answer']}")
            if e["evidence"]:
                lines.append(f"      evidence: {e['evidence']}")
        lines.append(f"  (thought for {dt:.2f}s, {len(self.entries)} self-questions)")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {"trace_id": self.trace_id, "request": self.request,
                "entries": self.entries,
                "seconds": round(time.time() - self.t_start, 3)}


def extract_output_features(answer: str, winner: str | None = None,
                            confidence: float | None = None,
                            n_actions: int = 0, n_thoughts: int = 0,
                            trace_id: str = "", seconds: float = 0.0,
                            tests_passed: bool | None = None) -> dict:
    """Output feature frame: what did the response look like, structurally?"""
    ans = (answer or "").strip()
    feats = {
        "trace_id": trace_id,
        "answer_chars": len(ans),
        "answer_words": len(re.findall(r"[A-Za-z0-9'_-]+", ans)),
        "repetition_ratio": repetition_ratio(ans),
        "quality_flag": ("degenerate-text" if repetition_ratio(ans) < 0.55
                         and len(ans) > 120 else "ok"),
        "has_code_block": "```" in ans,
        "expert_used": winner,
        "confidence": round(confidence, 3) if isinstance(confidence, float) else confidence,
        "pipeline_actions": n_actions,
        "self_questions": n_thoughts,
        "seconds": round(seconds, 2),
    }
    if tests_passed is not None:
        feats["tests_passed"] = tests_passed
    return feats
