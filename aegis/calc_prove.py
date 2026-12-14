#!/usr/bin/env python3
"""
AEGIS calc-prove — ConsciousLoop PROVE stage for math.

The plan expert THINKS (writes step-by-step reasoning with expressions),
the SANDBOX PROVES (recomputes every arithmetic step with exact Python
evaluation). Any step the model got wrong is corrected; the final answer
comes from the last proven step. This is the "model writes code/expressions
and tests them" loop the creator asked for, applied to the math gate.

Usage:
    from calc_prove import prove_math
    fixed, proof, answer = prove_math(model_reasoning_text)
"""

import ast
import operator
import re

BIN_OPS = {ast.Add: operator.add, ast.Sub: operator.sub,
           ast.Mult: operator.mul, ast.Div: operator.truediv,
           ast.Pow: operator.pow, ast.Mod: operator.mod,
           ast.FloorDiv: operator.floordiv}

_STEP_RE = re.compile(
    r"(-?\d[\d,]*(?:\.\d+)?)\s*([+\-*/x×÷%]|\bdivided by\b|\btimes\b|\bmultiplied by\b|\bminus\b|\bplus\b)\s*"
    r"(-?\d[\d,]*(?:\.\d+)?)\s*=\s*(-?\d[\d,]*(?:\.\d+)?)",
    re.IGNORECASE)


def _num(s: str) -> float:
    return float(s.strip(".,!?:;").replace(",", ""))


def safe_eval(expr: str):
    """Restricted AST eval: numbers, + - * / ** % parentheses only."""
    try:
        node = ast.parse(expr, mode="eval").body
    except Exception:
        return None

    def ev(n):
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return float(n.value)
        if isinstance(n, ast.BinOp) and type(n.op) in BIN_OPS:
            a, b = ev(n.left), ev(n.right)
            if a is None or b is None:
                return None
            try:
                return BIN_OPS[type(n.op)](a, b)
            except Exception:
                return None
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.UAdd, ast.USub)):
            v = ev(n.operand)
            return -v if v is not None and isinstance(n.op, ast.USub) else v
        return None

    return ev(node)


def _op_symbol(op: str):
    op = op.strip().lower()
    return {"divided by": "/", "times": "*", "multiplied by": "*",
            "minus": "-", "plus": "+", "x": "*", "×": "*", "÷": "/"}.get(op, op)


def extract_steps(text: str):
    """All 'a op b = c' steps, in order."""
    steps = []
    for m in _STEP_RE.finditer(text):
        a, op, b, claimed = m.groups()
        steps.append({"expr": f"{a} {_op_symbol(op)} {b}",
                      "claimed": _num(claimed),
                      "span": m.span(),
                      "groups": (a, op, b, claimed)})
    return steps


def prove_math(text: str):
    """Recompute every step as a CHAIN; fix wrong ones; propagate corrections
    into later steps that consume them; return (fixed_text, proof, answer).

    Dataflow: if a later step's operand equals an earlier step's claimed
    result, it is replaced by that step's proven value before recomputing.
    answer = value of the LAST proven step (the model's final computation),
    falling back to its stated 'Answer: N' if no steps parse.
    """
    steps = extract_steps(text)
    proof = {"n_steps": len(steps), "correct": 0, "fixed": 0,
             "propagated": 0, "details": []}
    if not steps:
        m = re.search(r"answer\s*[:is]*\s*(-?\d[\d,\.]*)", text.lower())
        stated = _num(m.group(1)) if m else None
        if stated is None:
            nums = re.findall(r"-?\d[\d,\.]*", text)
            stated = _num(nums[-1]) if nums else None
            proof["source"] = "last-number-fallback"
        else:
            proof["source"] = "stated-answer"
        return text, proof, stated

    # ---- chain evaluation with propagation
    proven = []          # (claimed_original, computed_value)
    corrections = []     # (step_index, new_a, new_b, new_value)
    for i, s in enumerate(steps):
        a, b = _num(s["groups"][0]), _num(s["groups"][2])
        for claimed, val in proven:
            if a == claimed:
                a = val
            if b == claimed:
                b = val
        op = _op_symbol(s["groups"][1])
        got = safe_eval(f"{_fmt(a)} {op} {_fmt(b)}")
        if got is None:
            got = s["claimed"]
        if abs(got - s["claimed"]) > 1e-6:
            corrections.append((i, a, b, got))
        else:
            proof["correct"] += 1
        proven.append((s["claimed"], got))

    # ---- rewrite text (reverse order so spans stay valid)
    fixed_text = text
    for i, a, b, v in reversed(corrections):
        s = steps[i]
        st, en = s["span"]
        rep = f"{_fmt(a)} {_op_symbol(s['groups'][1])} {_fmt(b)} = {_fmt(v)}"
        fixed_text = fixed_text[:st] + rep + fixed_text[en:]
        proof["fixed"] += 1
        proof["details"].append({"expr": rep, "claimed": s["claimed"],
                                 "computed": round(v, 6), "ok": False})
    last_value = proven[-1][1]
    proof["source"] = "proven-final-step"
    proof["details"].reverse()
    return fixed_text, proof, last_value


def _fmt(v: float) -> str:
    if abs(v - round(v)) < 1e-9:
        return str(int(round(v)))
    return f"{v:g}"


def answer_str(answer) -> str:
    if answer is None:
        return "Answer: 0"
    return f"Answer: {_fmt(answer)}"


if __name__ == "__main__":
    demo = ("Q: Natalia sold clips to 48 friends in April, then half as many "
            "in May. How many altogether?\nReasoning: April 48. May: 48 / 2 = 20. "
            "Total: 48 + 20 = 68.\nAnswer: 68")
    fixed, proof, ans = prove_math(demo)
    print(fixed)
    print(proof)
    print(answer_str(ans))
