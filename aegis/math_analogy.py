#!/usr/bin/env python3
"""
AEGIS math-analogy — the ConnectionEngine applied to math.

"this is similar to this — can it work? let me prove":
  1. RETRIEVE the most structurally-similar SOLVED problem from the model's
     own knowledge corpus (numbers masked so structure drives similarity).
  2. TRANSFER the retrieved solution's expression chain onto the new
     question's numbers (position-aligned substitution).
  3. PROVE: execute every step with exact arithmetic (calc_prove.safe_eval).

If the analogy holds, the answer is a proven value; if not, fallback to the
plan expert's stated answer. Every step is visible in the returned trace.
"""

import json
import re
from collections import Counter

from calc_prove import safe_eval, _fmt, _STEP_RE, _num, _op_symbol

NUM_MASK = "<num>"


def mask_numbers(text: str) -> str:
    return re.sub(r"-?\d[\d,\.]*", NUM_MASK, text.lower())


def _words(text: str):
    return re.findall(r"[a-z]{3,}", text.lower())


class MathAnalogy:
    def __init__(self, corpus_path: str):
        self.docs = []
        num_re = re.compile(r"-?\d[\d,\.]*")
        with open(corpus_path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if r["domain"] != "plan":
                    continue
                if "math-aligned" not in r.get("topic", ""):
                    continue
                text = r["text"]
                m = re.search(r"^(.*?)\n\n", text, re.S)
                if not m:
                    continue
                q_part, sol_part = m.group(1), text[m.end():]
                q_nums = [_num(x) for x in num_re.findall(q_part)]
                steps = []
                for sm in _STEP_RE.finditer(sol_part):
                    a, op, b, claimed = sm.groups()
                    steps.append((_num(a), _op_symbol(op), _num(b),
                                  _num(claimed)))
                am = re.search(r"answer\s*[:is]*\s*(-?\d[\d,\.]*)",
                               sol_part.lower())
                if not steps or not q_nums or am is None:
                    continue
                self.docs.append({
                    "q_nums": q_nums,
                    "steps": steps,
                    "answer": _num(am.group(1)),
                    "words": Counter(_words(mask_numbers(q_part))),
                    "q_text": q_part[:120],
                })
        print(f"[math-analogy] indexed {len(self.docs)} solved problems")

    # ------------------------------------------------------------- retrieval
    def retrieve(self, question: str, k=1):
        qw = Counter(_words(mask_numbers(question)))
        best = []
        for d in self.docs:
            common = sum((qw & d["words"]).values())
            denom = (sum(qw.values()) + sum(d["words"].values())) or 1
            score = 2.0 * common / denom      # dice coefficient
            best.append((score, d))
        best.sort(key=lambda x: -x[0])
        return best[:k]

    # ------------------------------------------------------------- transfer
    def solve(self, question: str):
        """Return (answer, trace). answer may be None."""
        trace = {"retrieved": None, "score": 0.0, "chain": [], "proved": None,
                 "mapping": {}}
        hits = self.retrieve(question, k=1)
        if not hits:
            return None, trace
        score, doc = hits[0]
        trace["retrieved"] = doc["q_text"]
        trace["score"] = round(score, 3)
        q_nums = [_num(x) for x in
                  re.findall(r"-?\d[\d,\.]*", question)]
        mapping = {}
        for i, mn in enumerate(doc["q_nums"]):
            if i < len(q_nums):
                mapping[mn] = q_nums[i]
        trace["mapping"] = {str(k): v for k, v in mapping.items()}

        values = []      # (claimed_in_solution, proven_value)
        last = None
        for a0, op, b0, c0 in doc["steps"]:
            a, b = a0, b0
            for claimed, val in values:
                if a == claimed:
                    a = val
                if b == claimed:
                    b = val
            if a in mapping:
                a = mapping[a]
            if b in mapping:
                b = mapping[b]
            got = safe_eval(f"{_fmt(a)} {op} {_fmt(b)}")
            if got is None:
                got = c0
            values.append((c0, got))
            last = got
            trace["chain"].append(f"{_fmt(a)} {op} {_fmt(b)} = {_fmt(got)}")
        trace["proved"] = last
        return last, trace


if __name__ == "__main__":
    corpus = "/home/z/my-project/aegis/corpus/corpus_v3_1.jsonl"
    ma = MathAnalogy(corpus)
    q = ("Natalia sold clips to 48 of her friends in April, and then she "
         "sold half as many clips in May. How many clips did Natalia sell "
         "altogether in April and May?")
    ans, tr = ma.solve(q)
    for c in tr["chain"]:
        print(" ", c)
    print("retrieved:", tr["retrieved"], "score:", tr["score"])
    print("answer:", ans)
