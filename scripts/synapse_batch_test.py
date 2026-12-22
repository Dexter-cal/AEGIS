#!/usr/bin/env python3
"""Batch-test untested synapse bridge hypotheses (honest before/after).

Takes the top-N untested hypotheses from artifacts/synapse_bridges.jsonl,
runs synapse.Synapse.test_hypothesis() on each (transfer test: study the
role neighborhood, probe sentences held out — confirmed only if post NLL
< pre NLL by >=10%), and rewrites the bridges file with honest statuses.
"""
import json
import os
import sys

sys.path.insert(0, "/home/z/my-project/aegis")
AEGIS = "/home/z/my-project/aegis"
BRIDGES = os.path.join(AEGIS, "artifacts", "synapse_bridges.jsonl")

N = int(sys.argv[1]) if len(sys.argv) > 1 else 12
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 11

from synapse import Synapse  # noqa: E402

rows = [json.loads(l) for l in open(BRIDGES, encoding="utf-8")]
untested = [r for r in rows
            if r.get("type") == "cross_domain_hypothesis"
            and "untested" in str(r.get("status", ""))
            and not r.get("tested")
            and not r.get("weak")]
print(f"untested (non-weak) hypotheses: {len(untested)}")
if not untested:
    print("nothing to do")
    sys.exit(0)

import random  # noqa: E402
rng = random.Random(SEED)
batch = rng.sample(untested, min(N, len(untested)))

# older hypothesize() rounds did not persist the "domains" field; recover
# it from the bridge label "concept (domain) <-> concept (domain)"
import re  # noqa: E402
for hyp in batch:
    if not hyp.get("domains"):
        m = re.search(r"\(([^)]+)\)\s*<->.*?\(([^)]+)\)",
                      str(hyp.get("bridge", "")))
        if m:
            hyp["domains"] = [m.group(1), m.group(2)]

eng = Synapse()
confirmed = no_transfer = skipped = 0


def _flush():
    # incremental rewrite so a timeout mid-batch never loses statuses
    with open(BRIDGES, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


for i, hyp in enumerate(batch):
    res = eng.test_hypothesis(hyp, epochs=60)
    if not res.get("ok"):
        skipped += 1
        print(f"[{i+1}/{len(batch)}] SKIP {hyp.get('bridge','?')[:60]} "
              f"({res.get('why','?')[:60]})")
        continue
    tag = "CONFIRMED" if res["transfer_confirmed"] else "no-transfer"
    confirmed += tag == "CONFIRMED"
    no_transfer += tag != "CONFIRMED"
    print(f"[{i+1}/{len(batch)}] {tag:9s} {hyp.get('bridge','?')[:60]} "
          f"pre {res['pre_nll']} -> post {res['post_nll']} "
          f"(gain {res['gain']:+.0%})")
    _flush()

# rewrite the file with updated statuses (rows mutated in place by
# test_hypothesis are the SAME dicts from `batch`)
with open(BRIDGES, "w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

summary = {"batch": len(batch), "confirmed": confirmed,
           "no_transfer": no_transfer, "skipped": skipped, "seed": SEED}
print("SUMMARY:", json.dumps(summary))
with open(os.path.join(AEGIS, "artifacts", "synapse_test_batch.json"),
          "w") as f:
    json.dump(summary, f, indent=1)
