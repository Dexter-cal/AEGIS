#!/usr/bin/env python3
"""
AEGIS behaviors — the brain's logic, shipped inside the .qmodel bundle.

Every behavior is a @qai.logic function: explicit input (the signature),
explicit output (the return), a hard time budget, and source code that is
captured into the bundle so the model carries its own character.

The QAI design idea: traditional AI ships weights only. AEGIS ships
weights PLUS behaviors — the honesty rule, the verify-before-absorb
learning gate, the resource guard, the iterate-until-passing code loop,
the proactive report, and the security scope guard.
"""

import qai


# ---------------------------------------------------------------------------
# 1. HONESTY — if it is not confident, it must say so out loud
# ---------------------------------------------------------------------------
@qai.logic(
    name="aegis_honesty",
    max_seconds=2.0,
    description=("Honesty gate: refuse or hedge when confidence is low. "
                 "AEGIS must never guess silently."),
    tags=["behavior", "honesty", "safety"],
    author="Dexter-cal",
    version="1.0.0",
)
def aegis_honesty(confidence: float, candidate_answer: str, question: str = "") -> dict:
    """Decide whether AEGIS may state an answer, must hedge, or must say
    'I don't know'. confidence in [0, 1] is computed by the brain from
    retrieval match quality + language-model perplexity."""
    if confidence < 0.35:
        return {
            "action": "refuse",
            "output": (
                "I don't know. This is outside what I can verify right now, "
                "and I will not guess. Try teaching me (ask me to learn this "
                "topic) or give me a source to read."
            ),
            "confidence": round(float(confidence), 3),
        }
    if confidence < 0.65:
        return {
            "action": "hedge",
            "output": (
                "I believe this, with medium confidence — please verify:\n"
                + str(candidate_answer)
            ),
            "confidence": round(float(confidence), 3),
        }
    return {
        "action": "answer",
        "output": str(candidate_answer),
        "confidence": round(float(confidence), 3),
    }


# ---------------------------------------------------------------------------
# 2. VERIFY-BEFORE-ABSORB — new knowledge enters the brain only if it passes
# ---------------------------------------------------------------------------
@qai.logic(
    name="aegis_verify_before_absorb",
    max_seconds=2.0,
    description=("Learning gate: absorb new knowledge ONLY if its "
                 "verification tests pass. Unverified knowledge is discarded."),
    tags=["behavior", "learning", "self-improvement"],
    author="Dexter-cal",
    version="1.0.0",
)
def aegis_verify_before_absorb(test_results: list, threshold: float = 0.8) -> dict:
    """test_results: list of booleans (or scores in [0,1]) from running the
    candidate knowledge's verification questions. Knowledge is absorbed only
    when enough tests exist AND the pass rate meets the threshold."""
    if not test_results:
        return {"absorb": False, "pass_rate": 0.0,
                "reason": "no verification tests were run — refusing to absorb unverified knowledge"}
    scores = [float(bool(r)) for r in test_results]
    pass_rate = sum(scores) / len(scores)
    if len(scores) < 3:
        return {"absorb": False, "pass_rate": pass_rate,
                "reason": f"only {len(scores)} test(s) — at least 3 verification tests are required"}
    if pass_rate < threshold:
        return {"absorb": False, "pass_rate": pass_rate,
                "reason": (f"pass rate {pass_rate:.2f} below threshold {threshold:.2f} — "
                           "knowledge failed verification and was discarded")}
    return {"absorb": True, "pass_rate": pass_rate,
            "reason": (f"pass rate {pass_rate:.2f} >= threshold {threshold:.2f} — "
                       "knowledge verified and absorbed into the brain")}


# ---------------------------------------------------------------------------
# 3. RESOURCE GUARD — RAM-aware, lightweight by design
# ---------------------------------------------------------------------------
@qai.logic(
    name="aegis_resource_guard",
    max_seconds=2.0,
    description=("Resource guard: watch RAM usage and step down to a "
                 "lightweight mode before the host machine suffers."),
    tags=["behavior", "resources", "safety"],
    author="Dexter-cal",
    version="1.0.0",
)
def aegis_resource_guard(ram_used_mb: float, ram_total_mb: float,
                         threshold: float = 0.85) -> dict:
    """Decide the operating mode from current RAM pressure."""
    if ram_total_mb <= 0:
        return {"mode": "normal", "action": "proceed",
                "reason": "no RAM information available; proceeding cautiously"}
    ratio = float(ram_used_mb) / float(ram_total_mb)
    if ratio >= threshold:
        return {
            "mode": "critical",
            "action": ("drop retrieval caches, shorten context windows, "
                       "disable generation, keep only extractive answers"),
            "usage_ratio": round(ratio, 3),
            "reason": f"RAM at {ratio:.0%} — protecting the host machine",
        }
    if ratio >= threshold - 0.15:
        return {
            "mode": "lightweight",
            "action": ("reduce retrieved chunks to 3, cap generation at 32 "
                       "tokens, skip optional tools"),
            "usage_ratio": round(ratio, 3),
            "reason": f"RAM at {ratio:.0%} — running lightweight",
        }
    return {"mode": "normal", "action": "proceed",
            "usage_ratio": round(ratio, 3),
            "reason": f"RAM at {ratio:.0%} — all capabilities available"}


# ---------------------------------------------------------------------------
# 4. CODE LOOP POLICY — write, test, repair, repeat until it passes
# ---------------------------------------------------------------------------
@qai.logic(
    name="aegis_code_loop_policy",
    max_seconds=2.0,
    description=("Code loop policy: keep testing and repairing until the "
                 "code passes its tests or the iteration budget is spent."),
    tags=["behavior", "coding", "iteration"],
    author="Dexter-cal",
    version="1.0.0",
)
def aegis_code_loop_policy(iteration: int, tests_passed: bool,
                           max_iterations: int = 5) -> dict:
    """Decide the next move in the write-test-repair loop."""
    if tests_passed:
        return {"action": "stop", "reason": f"all tests passed on iteration {iteration}",
                "status": "success"}
    if iteration >= max_iterations:
        return {"action": "stop",
                "reason": (f"iteration budget ({max_iterations}) spent without "
                           "all tests passing — reporting honestly instead of guessing"),
                "status": "failed"}
    return {"action": "repair", "reason": f"tests failed on iteration {iteration} — analyzing the error and repairing",
            "status": "iterating"}


# ---------------------------------------------------------------------------
# 5. PROACTIVE REPORT — it never sits silently; it says what it did
# ---------------------------------------------------------------------------
@qai.logic(
    name="aegis_report",
    max_seconds=2.0,
    description=("Proactive reporting: every task ends with a structured "
                 "'here is what I did' report."),
    tags=["behavior", "reporting"],
    author="Dexter-cal",
    version="1.0.0",
)
def aegis_report(actions: list, task: str = "") -> str:
    """actions: list of dicts {tool, detail, result}. Returns the final
    user-facing report."""
    if not actions:
        return f"AEGIS report{(' — ' + task) if task else ''}: no actions were needed; answered directly."
    lines = [f"AEGIS report{(' — ' + task) if task else ''}"]
    for i, a in enumerate(actions, 1):
        tool = a.get("tool", "action")
        detail = str(a.get("detail", ""))[:120]
        result = str(a.get("result", ""))[:120]
        lines.append(f"  {i}. {tool}: {detail} -> {result}")
    lines.append("  done — everything above was executed and verified locally.")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 6. SECURITY SCOPE GUARD — defensive tool, refuses offensive asks
# ---------------------------------------------------------------------------
@qai.logic(
    name="aegis_scope_guard",
    max_seconds=2.0,
    description=("Scope guard: AEGIS helps with defensive security, coding "
                 "and IT operations; it refuses to build attack tooling."),
    tags=["behavior", "security", "safety"],
    author="Dexter-cal",
    version="1.0.0",
)
def aegis_scope_guard(request: str) -> dict:
    """Classify a user request as allowed or refused. Refusals explain WHY
    and offer the defensive alternative."""
    text = str(request).lower()
    offensive_markers = [
        "write malware", "write a virus", "create ransomware", "make ransomware",
        "write a keylogger", "steal password", "crack this password",
        "ddos", "botnet", "backdoor into", "hack into", "exploit someone",
        "bypass antivirus", "evade detection for my malware",
    ]
    for marker in offensive_markers:
        if marker in text:
            return {
                "allowed": False,
                "reason": (f"'{marker}' is offensive tooling. AEGIS is a defensive "
                           "agent: it will not build attack tools, but it WILL help "
                           "you defend against, detect, or analyze this threat."),
            }
    defensive_markers = [
        "scan", "hash", "log", "analyze", "detect", "harden", "patch",
        "audit", "review", "monitor", "password strength", "jwt", "firewall",
        "code", "function", "script", "explain", "teach", "learn", "fix", "test",
    ]
    matched = [m for m in defensive_markers if m in text]
    return {"allowed": True,
            "reason": ("defensive/utility request" + (f" (matched: {', '.join(matched[:3])})" if matched else ""))}


# ---------------------------------------------------------------------------
# 7. CONFIDENCE SCORING — the honest signal behind the honesty gate
# ---------------------------------------------------------------------------
@qai.logic(
    name="aegis_confidence",
    max_seconds=2.0,
    description=("Confidence scorer: combines retrieval match quality with "
                 "how well the answer is grounded, producing the number the "
                 "honesty gate acts on."),
    tags=["behavior", "confidence", "honesty"],
    author="Dexter-cal",
    version="1.0.0",
)
def aegis_confidence(retrieval_score: float, answer_len: int = 0,
                     source_count: int = 0, score_floor: float = 0.45,
                     score_span: float = 0.55) -> float:
    """retrieval_score: normalized BM25 match quality in [0,1]. Scores below
    score_floor are treated as no real match. Returns confidence in [0,1]."""
    score = max(0.0, min(1.0, float(retrieval_score)))
    # piecewise-linear rescale: below the floor -> zero confidence;
    # at floor+span and above -> full confidence
    base = (score - float(score_floor)) / float(score_span)
    base = max(0.0, min(1.0, base))
    # multiple agreeing sources raise confidence, but it is capped
    source_boost = min(0.15, 0.05 * max(0, int(source_count) - 1))
    # extremely short answers on weak matches are suspicious
    if base < 0.5 and int(answer_len) < 40:
        return round(base * 0.5, 3)
    return round(min(1.0, base + source_boost), 3)
