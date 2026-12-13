#!/usr/bin/env python3
"""v2.4 training round B: heavier student cycles (chat + plan)."""
import json
import sys
import time

sys.path.insert(0, "/home/z/my-project/qai-framework")
sys.path.insert(0, "/home/z/my-project/aegis")

import improver  # noqa: E402

OUT_PATH = "/home/z/my-project/aegis/artifacts/v2/improver_v24b.json"
report = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "cycles": {}}

for domain, kw in [("chat", {"epochs": 4, "n_new": 500}),
                   ("plan", {"epochs": 3, "n_new": 400})]:
    print(f"\n[study] {domain} cycle {kw}...", flush=True)
    t0 = time.time()
    try:
        rep = improver.study_cycle(domain, **kw)
        report["cycles"][domain] = rep
        print(f"[study] {domain}: absorbed={rep.get('absorbed')} "
              f"ppl {rep.get('ppl_before')} -> {rep.get('ppl_after')} "
              f"({time.time()-t0:.0f}s)", flush=True)
    except Exception as e:  # noqa: BLE001
        report["cycles"][domain] = {"absorbed": False,
                                    "reason": f"{type(e).__name__}: {str(e)[:200]}"}
        print(f"[study] {domain} FAILED: {e}", flush=True)

json.dump(report, open(OUT_PATH, "w"), indent=2, default=str)
print(f"\nsaved -> {OUT_PATH}", flush=True)
