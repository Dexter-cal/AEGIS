"""
qai.tools_runtime -- Ship tools with models so they can do agentic work
without an external harness or inference engine.

A "tool" is a Python function the model can call during inference.
When you bundle tools with a model, the .qmodel file includes the
tool definitions and the model can invoke them at runtime — no
separate agent framework, no external API server, no harness.

This is the "agentic model in a box" approach: the bundle IS the agent.

Usage:
    import qai

    # Define tools.
    @qai.tool
    def search_web(query: str) -> str:
        \"\"\"Search the web and return the top result.\"\"\"
        # ... real implementation ...
        return "Result for: " + query

    @qai.tool
    def run_sql(query: str) -> str:
        \"\"\"Run a SQL query and return the result as a table.\"\"\"
        # ... real implementation ...
        return "query result"

    # Build and train a model.
    m = qai.build(technique="transformer", vocab_size=10000)
    m.train(corpus)

    # Save with tools — the bundle now carries its own tools.
    qai.save_bundle(m, "agent.qmodel", tools=[search_web, run_sql])

    # Load and use — the model can call its own tools.
    bundle = qai.load_bundle("agent.qmodel")
    result = bundle.call_with_tools("What is the weather in Tokyo?")
    # The model decides to call search_web("weather Tokyo"), gets the
    # result, and returns a natural-language answer.
"""
from __future__ import annotations
import inspect
import json
import os
import textwrap
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple


# ============================================================================
# Tool registry
# ============================================================================

@dataclass
class ToolDefinition:
    """A tool the model can call during inference.

    Attributes:
        name: The tool's function name (e.g. "search_web").
        description: What the tool does (from the docstring).
        parameters: Dict describing the function's parameters
            (name → type annotation).
        returns: The return type annotation.
        source: The function's source code (so it can be rebundled).
        fn: The actual callable (available after load, not during save).
    """
    name: str
    description: str
    parameters: Dict[str, str]
    returns: str
    source: str
    fn: Optional[Callable] = None


# Global tool registry.
_TOOLS: Dict[str, ToolDefinition] = {}


def tool(fn: Callable) -> Callable:
    """Register a function as a tool the model can call.

    Usage:
        @qai.tool
        def search_web(query: str) -> str:
            \"\"\"Search the web.\"\"\"
            return results

    The tool's name, docstring, parameter types, and source code are
    captured so they can be bundled with a model and reloaded at
    inference time.
    """
    sig = inspect.signature(fn)
    params = {}
    for pname, p in sig.parameters.items():
        ann = p.annotation if p.annotation != inspect.Parameter.empty else "Any"
        params[pname] = str(ann)
    ret = str(sig.return_annotation) if sig.return_annotation != inspect.Signature.empty else "Any"

    try:
        source = inspect.getsource(fn)
    except (OSError, TypeError):
        source = f"# source unavailable for {fn.__name__}"

    tool_def = ToolDefinition(
        name=fn.__name__,
        description=fn.__doc__ or "",
        parameters=params,
        returns=ret,
        source=source,
        fn=fn,
    )
    _TOOLS[fn.__name__] = tool_def
    # Keep the original function callable.
    fn._qai_tool = tool_def
    return fn


def get_tool(name: str) -> Optional[ToolDefinition]:
    """Look up a registered tool by name."""
    return _TOOLS.get(name)


def list_tools() -> List[str]:
    """List all registered tool names."""
    return sorted(_TOOLS.keys())


def serialize_tools(tools: List[Callable]) -> str:
    """Serialize a list of tool functions to JSON for bundling.

    Captures each tool's name, description, parameters, returns, and
    source code so the tools can be reloaded in a fresh process.

    BUG-012 FIX: accept registered tool NAMES as well as callables —
    `serialize_tools(list_tools())` is the natural flow (list_tools()
    returns names) and previously crashed with
    "TypeError: 'run_code' is not a callable object" inside inspect.
    """
    resolved: List[Callable] = []
    tool_defs_extra: List[dict] = []
    for item in tools:
        if callable(item):
            resolved.append(item)
        elif isinstance(item, str) and item in _TOOLS:
            fn = _TOOLS[item].fn
            if fn is not None:
                resolved.append(fn)
            else:
                # name-only definition (deserialized registry): ship as-is
                td = _TOOLS[item]
                tool_defs_extra.append({
                    "name": td.name,
                    "description": td.description,
                    "parameters": td.parameters,
                    "returns": td.returns,
                    "source": td.source,
                })
        else:
            raise TypeError(f"serialize_tools: {item!r} is neither a callable "
                            "nor a registered tool name")
    tool_defs = []
    for fn in resolved:
        td = getattr(fn, "_qai_tool", None)
        if td is None:
            # Auto-register if not already.
            tool(fn)
            td = fn._qai_tool
        tool_defs.append({
            "name": td.name,
            "description": td.description,
            "parameters": td.parameters,
            "returns": td.returns,
            "source": td.source,
        })
    tool_defs.extend(tool_defs_extra)
    return json.dumps(tool_defs, indent=2)


def deserialize_tools(tools_json: str) -> Dict[str, ToolDefinition]:
    """Reload tools from their serialized form.

    Returns a dict mapping tool name → ToolDefinition. The `fn`
    attribute is populated by exec-ing the source code in a fresh
    namespace.
    """
    tool_defs = json.loads(tools_json)
    result = {}
    for td_dict in tool_defs:
        # Execute the source to get the callable.
        namespace: Dict[str, Any] = {}
        try:
            exec(td_dict["source"], namespace)
            fn = namespace.get(td_dict["name"])
        except Exception:
            fn = None
        td = ToolDefinition(
            name=td_dict["name"],
            description=td_dict["description"],
            parameters=td_dict["parameters"],
            returns=td_dict["returns"],
            source=td_dict["source"],
            fn=fn,
        )
        result[td.name] = td
        # Also register in the global tool registry.
        _TOOLS[td.name] = td
    return result


def call_tool(tool_name: str, **kwargs) -> Any:
    """Call a registered tool by name with the given arguments.

    Args:
        tool_name: The name of the tool to call.
        **kwargs: Keyword arguments to pass to the tool.

    Returns:
        Whatever the tool returns.

    Raises:
        KeyError: if the tool is not registered.
        RuntimeError: if the tool's function is not available (e.g.
            loaded from a bundle but the source failed to exec).
    """
    td = _TOOLS.get(tool_name)
    if td is None:
        raise KeyError(f"tool {tool_name!r} not registered")
    if td.fn is None:
        raise RuntimeError(
            f"tool {tool_name!r} has no callable (source may have failed to load)")
    return td.fn(**kwargs)


def tools_to_prompt(tools: Dict[str, ToolDefinition]) -> str:
    """Format the available tools as a prompt for the model.

    Generates a text description of each tool that the model can read
    to decide which tool to call. This is injected into the model's
    system prompt when using call_with_tools.
    """
    lines = ["You have access to the following tools:"]
    for name, td in tools.items():
        params_str = ", ".join(f"{k}: {v}" for k, v in td.parameters.items())
        lines.append(f"\n  {name}({params_str}) -> {td.returns}")
        if td.description:
            lines.append(f"    {td.description.strip()}")
    lines.append("\nTo call a tool, respond with: TOOL_CALL: <name>(<args>)")
    lines.append("The system will execute the tool and return the result.")
    return "\n".join(lines)


def parse_tool_call(text: str) -> Optional[Tuple[str, Dict[str, Any]]]:
    """Parse a TOOL_CALL: name(args) line from the model's output.

    Returns (tool_name, kwargs) if the text contains a tool call,
    None otherwise.
    """
    for line in text.strip().splitlines():
        line = line.strip()
        if line.startswith("TOOL_CALL:"):
            # Parse: TOOL_CALL: name(key=value, key2=value2)
            call_str = line[len("TOOL_CALL:"):].strip()
            # Find the function name and the args.
            paren_idx = call_str.find("(")
            if paren_idx < 0:
                continue
            name = call_str[:paren_idx].strip()
            args_str = call_str[paren_idx + 1:].rstrip(")")
            # Parse key=value pairs.
            kwargs = {}
            if args_str.strip():
                for pair in args_str.split(","):
                    if "=" in pair:
                        k, v = pair.split("=", 1)
                        k = k.strip()
                        v = v.strip().strip('"').strip("'")
                        kwargs[k] = v
            return name, kwargs
    return None


__all__ = [
    "ToolDefinition", "tool", "get_tool", "list_tools",
    "serialize_tools", "deserialize_tools",
    "call_tool", "tools_to_prompt", "parse_tool_call",
]
