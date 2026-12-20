#!/usr/bin/env python3
"""AEGIS learning journal — one append-only line per learning event.

Every real thing that happens to the agent's knowledge lands here:
learned, clipped, corrected, bridged, probed. This is the "watch it
grow" window: inspectable, never rewritten (append-only), honest.
"""
import json
import os
import time

AEGIS_DIR = "/home/z/my-project/aegis"
JOURNAL = os.path.join(AEGIS_DIR, "artifacts", "learning_journal.jsonl")


def log_event(kind: str, **fields) -> dict:
    """Append one event. kind in: learned, clip-out, correction,
    bridge, word-mastery, brain-merged, brain-quarantined, probe."""
    ev = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "event": kind}
    ev.update(fields)
    os.makedirs(os.path.dirname(JOURNAL), exist_ok=True)
    with open(JOURNAL, "a", encoding="utf-8") as f:
        f.write(json.dumps(ev, ensure_ascii=False) + "\n")
    return ev


def tail(n: int = 20) -> list:
    if not os.path.exists(JOURNAL):
        return []
    lines = open(JOURNAL, encoding="utf-8").read().strip().splitlines()
    return [json.loads(l) for l in lines[-n:]]


if __name__ == "__main__":
    import sys
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    for ev in tail(n):
        print(json.dumps(ev, ensure_ascii=False)[:220])
