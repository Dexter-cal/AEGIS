#!/usr/bin/env python3
"""One-off: mark synapse hypotheses honestly as 'not testable' when their
role neighborhood has < 4 study sentences (the same gate synapse.test_hypothesis
applies). Prevents future batches from retrying dead hypotheses forever."""
import json
import sys

sys.path.insert(0, "/home/z/my-project/aegis")
from synapse import Synapse  # noqa: E402

BRIDGES = "/home/z/my-project/aegis/artifacts/synapse_bridges.jsonl"
rows = [json.loads(l) for l in open(BRIDGES, encoding="utf-8")]
eng = Synapse()
marked = 0
for r in rows:
    if r.get("type") != "cross_domain_hypothesis":
        continue
    if str(r.get("status", "")).startswith("tested"):
        continue
    role = r.get("role")
    a_dom, b_dom = r.get("domains") or (None, None)
    probe_sents = list(r.get("evidence", []))
    if not a_dom or not b_dom:
        r["status"] = "not testable: no domain pair"
        marked += 1
        continue
    if role and role != "sim-only":
        study = [c["def"] for c in eng.concepts
                 if c["domain"] in (a_dom, b_dom)
                 and c["def"] not in probe_sents
                 and role in c["roles"]]
    else:
        study = [c["def"] for c in eng.concepts
                 if c["domain"] in (a_dom, b_dom)
                 and c["def"] not in probe_sents]
    if len(study) < 4:
        r["status"] = f"not testable: only {len(study)} study sentences"
        marked += 1
with open(BRIDGES, "w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
from collections import Counter
hyp = [r for r in rows if r.get("type") == "cross_domain_hypothesis"]
c = Counter("confirmed" if "transfer confirmed" in str(r.get("status", ""))
            else "no-transfer" if "no transfer" in str(r.get("status", ""))
            else "not testable" if "not testable" in str(r.get("status", ""))
            else "untested" for r in hyp)
print("marked not-testable now:", marked)
print("final ledger:", dict(c), "total:", len(hyp))
