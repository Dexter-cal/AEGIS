#!/usr/bin/env python3
"""
Coding + novel-data evaluation for AEGIS v2.9.0.

Question from the user: is the agent good at CODING, at formulating NEW
things it has not yet seen, and does it learn from unseen data?

Design (honest):
  - 3 invented specs (not in any benchmark): zigzag_sum, monogram,
    parse_pairs. The models have never seen these function names/shapes.
  - Each task runs TWO ways: single-shot (old behavior: one draft per
    brain) vs persistent TryLoop (new behavior: up to 6 rotating attempts).
  - Every candidate is EXECUTED in the qai sandbox against tests.
  - Novel-word in-context probes check unseen-token handling in chat.
"""
import json
import re
import sys
import time

sys.path.insert(0, "/home/z/my-project/aegis")
sys.path.insert(0, "/home/z/my-project/qai-framework")

from agent_v2 import AEGIS2

TASKS = [
    {
        "name": "zigzag_sum",
        "spec": "Write a python function `zigzag_sum(nums)` that takes a list "
                "of numbers and alternately adds and subtracts them: "
                "nums[0] - nums[1] + nums[2] - nums[3] ...",
        "tests": ["zigzag_sum([1, 2, 3]) == 2",
                  "zigzag_sum([5, 5, 5, 5]) == 0",
                  "zigzag_sum([7]) == 7"],
    },
    {
        "name": "monogram",
        "spec": "Write a python function `monogram(name)` that takes a full "
                "name string and returns the initials joined by dots with a "
                "trailing dot, uppercase: 'ada mae lovelace' -> 'A.M.L.'",
        "tests": ["monogram('ada mae lovelace') == 'A.M.L.'",
                  "monogram('grace hopper') == 'G.H.'"],
    },
    {
        "name": "parse_pairs",
        "spec": "Write a python function `parse_pairs(s)` that parses a "
                "semicolon-separated string of key=value pairs into a dict "
                "of strings: 'a=1;b=2' -> {'a': '1', 'b': '2'}",
        "tests": ["parse_pairs('a=1;b=2') == {'a': '1', 'b': '2'}",
                  "parse_pairs('x=hi') == {'x': 'hi'}"],
    },
]

NOVEL_PROBES = [
    "A wugkit is a device that counts wugs. If I have three wugkits and "
    "each holds four wugs, how many wugs do I have?",
    "Explain what blorptication means in one sentence.",
]


def clean_code(text: str) -> str:
    """Best-effort: strip chat chatter, keep the python body."""
    m = re.search(r"(?:def\s+\w+[\s\S]*?)(?:\n\n|\Z)", text)
    if m:
        return m.group(0).strip()
    return text.strip()


def main():
    a = AEGIS2()
    report = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "version": "2.9.0",
              "coding": [], "novel_probes": []}
    print("=" * 70)
    print("CODING EVAL — invented specs, sandbox-executed, persistence on")
    print("=" * 70)
    for t in TASKS:
        row = {"task": t["name"], "tests": t["tests"]}
        t0 = time.time()
        # single-shot (old behavior)
        single = a.moe.generate_code(t["spec"], tests=t["tests"])
        from tools import tool_run_code
        ss_run = tool_run_code(single.get("answer") or "", tests=t["tests"],
                               timeout=6.0)
        row["single_shot"] = {
            "passed": bool(ss_run.get("all_tests_passed")),
            "winner": single.get("winner"),
            "answer_head": (single.get("answer") or "")[:150],
        }
        # persistent (new behavior)
        pers = a.moe.generate_code_persistent(t["spec"], t["tests"],
                                              max_attempts=6)
        row["persistent"] = {
            "passed": pers.get("passed"),
            "attempts": pers.get("attempts"),
            "budget": pers.get("budget"),
            "history": pers.get("history"),
            "answer_head": (pers.get("answer") or "")[:150],
        }
        row["seconds"] = round(time.time() - t0, 1)
        report["coding"].append(row)
        print(f"\n[{t['name']}] single-shot: winner={single.get('winner')}")
        print(f"[{t['name']}] persistent : passed={pers.get('passed')} "
              f"({pers.get('attempts')}/{pers.get('budget')} attempts)")
        for h in pers.get("history", []):
            print(f"    try {h['n']} ({h['strategy']}): "
                  f"passed={h['passed']} {h['detail'][:70]}")

    print("\n" + "=" * 70)
    print("NOVEL-DATA PROBES (words and formats the models never saw)")
    print("=" * 70)
    for q in NOVEL_PROBES:
        ans = a.ask(q)
        body = ans.split("THOUGHT LOG")[0].strip()
        report["novel_probes"].append({"q": q, "a": body[:400]})
        print(f"\nQ: {q[:80]}")
        print(f"A: {body[:300]}")

    with open("/home/z/my-project/aegis/artifacts/"
              "coding_novel_eval_2_9_0.json", "w") as f:
        json.dump(report, f, indent=1, ensure_ascii=False)
    print("\nsaved: aegis/artifacts/coding_novel_eval_2_9_0.json")


if __name__ == "__main__":
    main()
