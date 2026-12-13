#!/usr/bin/env python3
"""Final check: absorbed weights on disk, agent status, one live chat probe."""
import os
import sys
import time

sys.path.insert(0, "/home/z/my-project/aegis")

exp = "/home/z/my-project/aegis/artifacts/v2/expert_chat.qmodel"
st = os.stat(exp)
print(f"expert_chat.qmodel mtime: {time.strftime('%H:%M:%S', time.localtime(st.st_mtime))} "
      f"size {st.st_size/1e6:.1f} MB (absorbed round should be fresh)")

from agent_v2 import AEGIS2  # noqa: E402
a = AEGIS2()
print("\n" + a.status().split("AEGIS report")[0])

t0 = time.time()
out = a.chat("What should I learn first to become a good programmer?")
print(f"\n--- live chat probe ({time.time()-t0:.1f}s) ---")
print(out.split("AEGIS report")[0].strip()[:700])
