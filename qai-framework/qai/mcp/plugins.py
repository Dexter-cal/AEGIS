"""
qai.mcp.plugins — Plugin system for MCP tools and services.

Lets users create custom MCP tools/plugins that extend the framework's
agentic capabilities. Plugins are Python modules that register tools
with the MCP server.

Three ways to create plugins:

1. **Inline plugin** (quickest):
   ```python
   from qai.mcp.plugins import plugin, ToolPlugin

   @plugin("my_tool")
   class MyTool(ToolPlugin):
       def execute(self, params):
           return {"result": "hello"}
   ```

2. **File-based plugin** (for sharing):
   ```python
   # my_plugin.py
   from qai.mcp.plugins import ToolPlugin, register

   class WeatherTool(ToolPlugin):
       name = "weather"
       description = "Get weather for a city"
       def execute(self, params):
           city = params.get("city", "")
           return {"city": city, "temp": "22C"}

   register(WeatherTool)
   ```
   Then load it: `qai.mcp.plugins.load_plugin("my_plugin.py")`

3. **Directory-based plugin** (for packages):
   Drop .py files in `~/.qai/plugins/` and they auto-load on startup.

Usage:
   from qai.mcp.plugins import load_plugin, load_all_plugins, list_plugins

   # Load a specific plugin file.
   load_plugin("my_plugin.py")

   # Load all plugins from ~/.qai/plugins/.
   load_all_plugins()

   # List loaded plugins.
   print(list_plugins())

   # Use with MCPServer.
   from qai.mcp import MCPServer
   server = MCPServer()
   load_all_plugins()  # auto-registers all tools
   server.serve_stdio()
"""
from __future__ import annotations
import importlib.util
import os
import sys
from typing import Any, Callable, Dict, List, Optional, Type
from dataclasses import dataclass, field


# ============================================================================
# Plugin registry
# ============================================================================

@dataclass
class PluginInfo:
    """Metadata about a loaded plugin."""
    name: str
    version: str = "1.0"
    description: str = ""
    author: str = ""
    tools: List[str] = field(default_factory=list)
    source_path: str = ""


# Global plugin registry.
_PLUGINS: Dict[str, PluginInfo] = {}
_TOOL_CLASSES: Dict[str, Type] = {}  # tool_name -> Tool subclass


class ToolPlugin:
    """Base class for MCP tool plugins.

    Subclass this to create a custom tool, then register it with
    @plugin or register().

    Attributes to override:
        name: the tool name (string, used in MCP calls)
        description: what the tool does (string)
        version: plugin version (string, default "1.0")

    Methods to override:
        execute(params: dict) -> dict: the tool's action
        get_schema() -> dict: optional, the MCP tool schema

    Example:
        class MyTool(ToolPlugin):
            name = "my_tool"
            description = "Does something cool"

            def execute(self, params):
                return {"result": params["input"] * 2}

        register(MyTool)
    """
    name: str = "plugin"
    description: str = "A custom plugin"
    version: str = "1.0"

    def execute(self, params: dict) -> dict:
        """Execute the tool. Override this."""
        return {"error": "not implemented"}

    def get_schema(self) -> dict:
        """Return the MCP tool schema. Override for custom schemas."""
        return {
            "name": self.name,
            "description": self.description,
            "inputSchema": {
                "type": "object",
                "properties": {},
                "required": []
            }
        }


def plugin(name: str = None):
    """Decorator to register a ToolPlugin subclass.

    Usage:
        @plugin("weather")
        class WeatherTool(ToolPlugin):
            def execute(self, params):
                return {"temp": "22C"}
    """
    def decorator(cls):
        tool_name = name or getattr(cls, "name", cls.__name__)
        cls.name = tool_name
        _TOOL_CLASSES[tool_name] = cls
        _PLUGINS[tool_name] = PluginInfo(
            name=tool_name,
            description=getattr(cls, "description", ""),
            tools=[tool_name],
        )
        return cls
    return decorator


def register(cls: Type[ToolPlugin]) -> Type[ToolPlugin]:
    """Register a ToolPlugin subclass.

    Usage:
        class MyTool(ToolPlugin):
            name = "my_tool"
            ...
        register(MyTool)
    """
    tool_name = getattr(cls, "name", cls.__name__)
    _TOOL_CLASSES[tool_name] = cls
    _PLUGINS[tool_name] = PluginInfo(
        name=tool_name,
        description=getattr(cls, "description", ""),
        tools=[tool_name],
    )
    # Also register with the MCP tool_registry so MCPServer can find it.
    try:
        from . import tool_registry, Tool
        # Create a wrapper that adapts ToolPlugin to the MCP Tool interface.
        class _PluginToolWrapper(Tool):
            name = tool_name
            description = getattr(cls, "description", "")

            def __init__(self):
                self._plugin = cls()

            def get_schema(self):
                return self._plugin.get_schema()

            def execute(self, params):
                try:
                    return self._plugin.execute(params)
                except Exception as e:
                    return {"error": f"plugin {tool_name!r} failed: {type(e).__name__}: {e}"}

        tool_registry.register_class(tool_name, _PluginToolWrapper)
    except Exception:
        pass  # MCP not available, but plugin still registered
    return cls


def load_plugin(path: str) -> PluginInfo:
    """Load a plugin from a Python file.

    Args:
        path: Path to a .py file containing one or more ToolPlugin
            subclasses with @plugin decorator or register() calls.

    Returns:
        PluginInfo for the loaded plugin.

    Raises:
        FileNotFoundError: if the file doesn't exist.
        ImportError: if the file has syntax errors or import failures.

    Example:
        load_plugin("my_weather_plugin.py")
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"plugin file not found: {path}")

    # Load the module from file path.
    module_name = f"qai_plugin_{os.path.basename(path).replace('.py', '')}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load plugin from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except Exception as e:
        del sys.modules[module_name]
        raise ImportError(f"plugin {path} failed to load: {e}") from e

    # Find all ToolPlugin subclasses that were registered.
    info = PluginInfo(
        name=os.path.basename(path).replace(".py", ""),
        source_path=path,
    )
    return info


def load_all_plugins(plugin_dir: str = None) -> List[str]:
    """Load all plugins from a directory.

    By default, loads from ~/.qai/plugins/. Creates the directory if
    it doesn't exist. Each .py file in the directory is loaded as a
    plugin.

    Args:
        plugin_dir: directory to load from (default: ~/.qai/plugins/).

    Returns:
        List of loaded plugin names.
    """
    if plugin_dir is None:
        plugin_dir = os.path.expanduser("~/.qai/plugins")
    if not os.path.exists(plugin_dir):
        os.makedirs(plugin_dir, exist_ok=True)
        return []

    loaded = []
    for name in sorted(os.listdir(plugin_dir)):
        if name.endswith(".py") and not name.startswith("_"):
            path = os.path.join(plugin_dir, name)
            try:
                load_plugin(path)
                loaded.append(name.replace(".py", ""))
            except Exception as e:
                print(f"[qai.mcp.plugins] failed to load {name}: {e}")
    return loaded


def list_plugins() -> Dict[str, PluginInfo]:
    """List all registered plugins."""
    return dict(_PLUGINS)


def get_plugin_tool(name: str) -> Optional[ToolPlugin]:
    """Get an instance of a registered plugin tool.

    Args:
        name: the tool name.

    Returns:
        A ToolPlugin instance, or None if not found.
    """
    cls = _TOOL_CLASSES.get(name)
    if cls is None:
        return None
    return cls()


def unregister(name: str) -> bool:
    """Unregister a plugin tool.

    Args:
        name: the tool name.

    Returns:
        True if the plugin was found and removed, False otherwise.
    """
    removed = False
    if name in _TOOL_CLASSES:
        del _TOOL_CLASSES[name]
        removed = True
    if name in _PLUGINS:
        del _PLUGINS[name]
    # Also remove from MCP tool_registry.
    try:
        from . import tool_registry
        if name in tool_registry._classes:
            del tool_registry._classes[name]
    except Exception:
        pass
    return removed


__all__ = [
    "ToolPlugin", "PluginInfo",
    "plugin", "register", "unregister",
    "load_plugin", "load_all_plugins",
    "list_plugins", "get_plugin_tool",
]
