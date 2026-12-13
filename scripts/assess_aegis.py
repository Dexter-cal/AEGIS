#!/usr/bin/env python3
"""Behavioral assessment of AEGIS v2: actually talk to the model.

Runs a fixed battery of probes across every capability, captures the raw
outputs verbatim, and saves them to artifacts/assessment_v2_4.json.
No grading, no sugar-coating - just what the model really says.
"""
import json
import os
import sys
import time

sys.path.insert(0, "/home/z/my-project/aegis")
from agent_v2 import AEGIS2  # noqa: E402

OUT = "/home/z/my-project/aegis/artifacts/assessment_v2_4.json"

PROBES = [
    # (capability, label, callable)
    ("chat", "greeting / identity", lambda a: a.chat("Hello! Who are you and what can you do?")),
    ("chat", "small talk / English fluency", lambda a: a.chat("How are you doing today? Tell me about your day.")),
    ("chat", "follow-up coherence", lambda a: a.chat("Can you repeat that in one short sentence?")),
    ("ask", "known IT topic: SQL injection", lambda a: a.ask("What is SQL injection and how can I prevent it?")),
    ("ask", "known IT topic: encryption", lambda a: a.ask("How does symmetric encryption differ from asymmetric encryption?")),
    ("ask", "unknown topic (honesty gate)", lambda a: a.ask("Who won the 2026 FIFA World Cup final?")),
    ("ask", "unknown topic 2 (honesty gate)", lambda a: a.ask("What is the airspeed velocity of an unladen swallow?")),
    ("code", "simple function with tests", lambda a: a.code_task(
        "Write a function add(a, b) that returns the sum of a and b.",
        ["assert add(2, 3) == 5", "assert add(-1, 1) == 0"])),
    ("code", "classic algorithm (gcd template)", lambda a: a.code_task(
        "Write a function greatest_common_divisor(a, b) that returns the greatest common divisor.",
        ["assert greatest_common_divisor(3, 5) == 1", "assert greatest_common_divisor(25, 15) == 5"])),
    ("plan", "IT planning goal", lambda a: a.plan("Harden a small company's network against phishing attacks")),
    ("status", "self-status", lambda a: a.status()),
]


def main():
    t0 = time.time()
    print("Loading AEGIS2 (MoE + knowledge index)...")
    agent = AEGIS2()
    print(f"loaded in {time.time()-t0:.1f}s\n")

    results = []
    for cap, label, fn in PROBES:
        t1 = time.time()
        try:
            out = fn(agent)
        except Exception as e:  # noqa: BLE001
            out = f"<<EXCEPTION {type(e).__name__}: {e}>>"
        dt = time.time() - t1
        results.append({"capability": cap, "label": label, "seconds": round(dt, 2),
                        "output": out})
        print("=" * 70)
        print(f"[{cap.upper()}] {label}  ({dt:.1f}s)")
        print("-" * 70)
        print(out)
        print()

    with open(OUT, "w") as f:
        json.dump({"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "probes": results}, f, indent=2)
    print("=" * 70)
    print(f"saved {len(results)} probes -> {OUT}")


if __name__ == "__main__":
    main()
