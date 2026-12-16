#!/usr/bin/env python3
"""
AEGIS <-> QAI tools_runtime bridge (v8 wiring).

Henry's requirement: the framework ships tools with models (qai.tools_runtime,
new in v1.10.1) so any model can act, not just answer. This bridge:

  1. registers every real AEGIS tool with qai.tools_runtime (@tool registry),
  2. serializes the registry (ship-with-model JSON — travels inside a bundle),
  3. renders the tool prompt the MoE injects for tool-use queries,
  4. parses a model tool-call and dispatches it through the SAME sandboxed
     AEGIS implementations (never a reimplementation).

Zero tool duplication: qai.tools_runtime holds references to aegis.tools.
"""
from __future__ import annotations

import json
import os
import sys

_AEGIS_DIR = os.path.dirname(os.path.abspath(__file__))
_FRAMEWORK = os.path.join(_AEGIS_DIR, "..", "qai-framework")
for p in (_FRAMEWORK, _AEGIS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from qai.tools_runtime import (  # noqa: E402
    tool, list_tools, get_tool, call_tool, serialize_tools,
    deserialize_tools, tools_to_prompt, parse_tool_call,
)

# ------------------------------------------------------------- register --
# Every real AEGIS tool is bound below by _register(); the docstring of each
# aegis.tools function is the tool description the agent reads.

def _register() -> dict:
    """Bind the real aegis.tools implementations into the registry."""
    import aegis.tools as T

    out = {"registered": [], "errors": []}

    def _bind(fn):
        try:
            tool(fn)
            out["registered"].append(fn.__name__)
        except Exception as e:                    # double-registration is fine
            out["errors"].append(f"{fn.__name__}: {type(e).__name__}: {e}")

    _bind(T.tool_run_code)
    _bind(T.tool_fetch_url)
    _bind(T.tool_read_document)
    _bind(T.tool_hash)
    _bind(T.tool_base64)
    _bind(T.tool_jwt_decode)
    _bind(T.tool_analyze_log)
    _bind(T.tool_password_strength)
    return out

_REGISTER = _register()

# ship-with-model blob: persists the registry for bundles / cold boots
SHIP_PATH = os.path.join(_AEGIS_DIR, "artifacts", "v2", "tools_runtime_ship.json")

def ship() -> str:
    blob = serialize_tools(list_tools())   # BUG-012 fix makes names acceptable
    os.makedirs(os.path.dirname(SHIP_PATH), exist_ok=True)
    with open(SHIP_PATH, "w") as f:
        f.write(blob)
    return SHIP_PATH

def tool_prompt() -> str:
    names = list_tools()
    defs = {n: get_tool(n) for n in names}
    return tools_to_prompt(defs)

def dispatch(tool_name: str, kwargs: dict):
    return call_tool(tool_name, **kwargs)

def parse_and_dispatch(model_text: str, max_calls: int = 1):
    """Parse `TOOL_CALL: name {json args}` style output and run it."""
    parsed = parse_tool_call(model_text)
    if not parsed:
        return None
    name, kwargs = parsed
    return {"tool": name, "args": kwargs,
            "result": dispatch(name, kwargs)}

if __name__ == "__main__":
    print(json.dumps({"registered": _REGISTER["registered"],
                      "errors": _REGISTER["errors"][:3],
                      "list_tools": list_tools()}, indent=2))
    p = ship()
    print("ship file:", p, os.path.getsize(p), "bytes")
