#!/usr/bin/env python3
"""
7th study brain: phishing attack prevention (defensive-IT core knowledge).

Runs the full learn-brain pipeline LIVE on three independent sources:
NCSC (UK gov authority), Kaspersky (vendor encyclopedia), phishing.org
(dedicated educational site). The round exercises every law wired this
cycle: learning-time contradiction clip (BUG-030 fix), QAI quality audit,
cross-verification with the new fuzzy tier (BUG-034 fix), held-out quiz
gates, quarantine-on-failure.

Run:  python /home/z/my-project/scripts/run_learnbrain_phishing.py
"""
import json
import sys
import time

sys.path.insert(0, "/home/z/my-project/aegis")
sys.path.insert(0, "/home/z/my-project/qai-framework")

from learnbrain import LearnBrain

TOPIC = "phishing attack prevention"
URLS = [
    "https://www.ibm.com/topics/phishing",
    "https://www.crowdstrike.com/cybersecurity-101/phishing/",
    "https://www.paloaltonetworks.com/cyberpedia/what-is-phishing",
    "https://www.fortinet.com/resources/cyberglossary/phishing",
]


def main():
    t0 = time.time()
    lb = LearnBrain()
    result = lb.learn(TOPIC, urls=URLS)
    result["wall_seconds"] = round(time.time() - t0, 1)
    out = "/home/z/my-project/aegis/artifacts/learnbrain_phishing_run.json"
    with open(out, "w") as f:
        json.dump(result, f, indent=1, default=str)
    print(json.dumps({k: v for k, v in result.items()
                      if k not in ("extract", "fetch")}, indent=1,
                     default=str)[:3000])
    print("\nsaved:", out)
    return result


if __name__ == "__main__":
    main()
