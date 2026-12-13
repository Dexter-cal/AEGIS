"""
qai.agent_planner -- the ONE planner behind qai's tool-using agents.

Since v1.8.12 this is the canonical home of agent planning for
``qai.advanced.AIAgent`` (and anything else that wants to decide
"which tool next, with which arguments, or is the task done?").

One feature, one implementation, one entry point:

    decision = planner.next_action(task, tools, context, history, step)

A decision is a plain dict, one of:

    {"tool": "calculator", "args": {"expression": "2 + 3"},
     "source": "llm", "rationale": "model chose calculator"}
    {"complete": True, "reason": "the file was written",
     "source": "llm", "rationale": "model said complete"}

Two ways to plan, ONE code path:

1. LLM-backed (default when a model is given) -- works with ANY qai
   language model that exposes the standard causal-LM interface
   ``model.generate(prompt, ...) -> str`` (qai Transformer, Mamba, ...).
   The model reads the task, the tool signatures and the execution
   history, and answers with one JSON object: the tool to call with its
   arguments, or a completion verdict. Output is parsed leniently
   (prompt echoes, code fences and whitespace are tolerated) and
   validated strictly (unknown tools, non-dict args, template echoes
   and unparsable answers are all rejected).

2. Heuristic fallback (default when no model is given, and whenever the
   model's answer is unusable) -- the deterministic keyword matcher that
   drove AIAgent before v1.8.12, kept here as the offline path so the
   agent never crashes because an LLM rambled. It is the SAME class and
   the SAME entry point; ``source`` in the decision records which path
   produced it.

Example:
    import qai
    model = qai.build(technique="transformer", task_type="causal_lm")
    model.train(corpus, tokenizer=qai.CharTokenizer(corpus))
    agent = qai.AIAgent(tools={...}, model=model, tokenizer=qai.CharTokenizer(corpus))
    result = agent.run("Calculate 15% tip on 47.50 and save it to /tmp/tip.txt")

Without a model the same call plans heuristically -- no other change.
"""
from __future__ import annotations

import inspect
import json
import re
from typing import Any, Callable, Dict, List, Optional

__all__ = ["AgentPlanner"]

# <placeholder> tokens used inside prompt templates -- a parsed object that
# still carries one is a verbatim echo of the template, never a decision.
_PLACEHOLDER_RE = re.compile(r"<[a-z][a-z0-9 _\-]*>")


def _is_template_echo(obj: Dict[str, Any]) -> bool:
    """True when a parsed object is a verbatim echo of a prompt template.

    The planning prompt shows JSON examples containing ``<placeholder>``
    tokens; real model decisions carry actual values, never placeholders.
    Rejecting echoes is what stops an unanswered "is it complete?" prompt
    example from being mistaken for a genuine completion verdict.
    """
    for value in obj.values():
        if isinstance(value, str) and _PLACEHOLDER_RE.search(value):
            return True
        if isinstance(value, dict):
            for inner in value.values():
                if isinstance(inner, str) and _PLACEHOLDER_RE.search(inner):
                    return True
    return False


class AgentPlanner:
    """The ONE planner for qai tool-using agents.

    LLM-backed when ``model`` is supplied (any qai causal LM exposing
    ``generate(prompt, ...) -> str``); the deterministic keyword heuristic
    is the offline fallback -- used directly when no model is given, and
    automatically whenever the model's answer is missing, unparsable or
    invalid (``last_fallback`` records why).
    """

    def __init__(
        self,
        model: Any = None,
        tokenizer: Any = None,
        temperature: float = 0.0,
        max_new_tokens: int = 150,
        max_history_entries: int = 5,
        max_result_chars: int = 160,
    ):
        """
        Args:
            model: Any qai language model exposing
                ``generate(prompt, ...) -> str`` (e.g. a trained
                ``qai.techniques.Transformer`` with task_type="causal_lm").
                None = heuristic-only (offline mode).
            tokenizer: Tokenizer passed through to generate() (as qai LMs
                expect for string prompts). None omits the kwarg.
            temperature: Sampling temperature for generate() calls.
                0.0 (default) = greedy, deterministic planning.
            max_new_tokens: Generation budget for each planning call.
            max_history_entries: How many recent execution-log entries are
                shown to the model (most recent ones win).
            max_result_chars: Truncation length for results echoed into
                the prompt.
        """
        self.model = model
        self.tokenizer = tokenizer
        self.temperature = temperature
        self.max_new_tokens = max_new_tokens
        self.max_history_entries = max_history_entries
        self.max_result_chars = max_result_chars
        # Why the last LLM answer was rejected (None = LLM path unused or
        # succeeded). Read by agents to audit fallbacks.
        self.last_fallback: Optional[str] = None

    # ------------------------------------------------------------------
    # THE one entry point
    # ------------------------------------------------------------------
    def next_action(
        self,
        task: str,
        tools: Dict[str, Callable],
        context: Optional[Dict] = None,
        history: Optional[List[Dict]] = None,
        step: int = 0,
    ) -> Dict[str, Any]:
        """Decide the next action for a tool-using agent.

        Args:
            task: The task string the agent is working on.
            tools: The agent's toolkit, {tool_name: callable}.
            context: The agent's running context (may carry last_result,
                last_error, ...). Read-only for the planner.
            history: The agent's execution log so far (list of entries
                with step/tool/args/result/error).
            step: Zero-based planning step (step 0 = first decision).

        Returns:
            A decision dict -- either a tool call
            ``{"tool": ..., "args": {...}, "source": ..., "rationale": ...}``
            or a completion verdict
            ``{"complete": True, "reason": ..., "source": ..., "rationale": ...}``.
            Never raises for planner-level reasons: an unusable model
            answer falls back to the heuristic path.
        """
        context = context or {}
        history = history or []
        self.last_fallback = None

        if self.model is not None:
            decision = self._llm_action(task, tools, context, history)
            if decision is not None:
                return decision
            # Unusable model answer -- fall through to the heuristic,
            # keeping last_fallback for the audit log.
            return self._heuristic_action(task, tools, context, history, step)

        return self._heuristic_action(task, tools, context, history, step)

    # ------------------------------------------------------------------
    # LLM path
    # ------------------------------------------------------------------
    def _llm_action(
        self,
        task: str,
        tools: Dict[str, Callable],
        context: Dict,
        history: List[Dict],
    ) -> Optional[Dict[str, Any]]:
        """Ask the model for one JSON decision. None = unusable answer."""
        prompt = self._build_prompt(task, tools, context, history)
        try:
            generate = self.model.generate
            kwargs: Dict[str, Any] = {
                "max_new_tokens": self.max_new_tokens,
                "temperature": self.temperature,
            }
            if self.tokenizer is not None:
                kwargs["tokenizer"] = self.tokenizer
            raw = generate(prompt, **kwargs)
        except Exception as exc:  # noqa: BLE001 -- planner must never crash the agent
            self.last_fallback = f"model raised {type(exc).__name__}: {exc}"
            return None

        if raw is None:
            self.last_fallback = "model returned None"
            return None

        parsed = self._parse_decision(str(raw))
        if parsed is None:
            self.last_fallback = "no usable JSON decision in model output"
            return None

        if parsed.get("complete"):
            reason = str(parsed.get("reason") or "model decided the task is complete")
            return {
                "complete": True,
                "reason": reason,
                "source": "llm",
                "rationale": reason,
            }

        tool = parsed.get("tool")
        args = parsed.get("args")
        if not isinstance(tool, str) or tool not in tools:
            self.last_fallback = f"model chose unknown tool {tool!r}"
            return None
        if not isinstance(args, dict):
            self.last_fallback = f"model args for {tool!r} are not a dict"
            return None
        return {
            "tool": tool,
            "args": args,
            "source": "llm",
            "rationale": f"model chose {tool} with {len(args)} argument(s)",
        }

    def _build_prompt(
        self,
        task: str,
        tools: Dict[str, Callable],
        context: Dict,
        history: List[Dict],
    ) -> str:
        """Render the planning prompt (task + tool signatures + history)."""
        lines = [
            "You are the planner of a tool-using agent. Decide the next single action.",
            "",
            f"Task: {task}",
            "",
            "Available tools (call with keyword arguments matching these names):",
        ]
        if tools:
            for name, fn in tools.items():
                lines.append(f"- {self._describe_tool(name, fn)}")
        else:
            lines.append("- (no tools available)")

        ctx_view = {k: v for k, v in context.items() if k != "task"}
        if ctx_view:
            lines.append("")
            lines.append(f"Context: {self._brief(ctx_view)}")

        if history:
            lines.append("")
            lines.append("Actions already taken (oldest first):")
            for entry in history[-self.max_history_entries:]:
                outcome = entry.get("error") if entry.get("error") else entry.get("result")
                lines.append(
                    f"- step {entry.get('step')}: {entry.get('tool')}"
                    f"({entry.get('args')}) -> {self._brief(outcome)}"
                )

        lines += [
            "",
            "Reply with exactly ONE JSON object and nothing else:",
            '{"tool": "<tool-name>", "args": {<values-taken-from-the-task>}}',
            "or, if nothing is left to do:",
            '{"complete": true, "reason": "<one-short-sentence>"}',
        ]
        return "\n".join(lines)

    def _describe_tool(self, name: str, fn: Callable) -> str:
        """One-line tool signature for the prompt: ``name(param, param)``."""
        try:
            params = [p.name for p in inspect.signature(fn).parameters.values()
                      if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD,
                                    p.KEYWORD_ONLY)]
        except (TypeError, ValueError):
            return f"{name}(...)"
        return f"{name}({', '.join(params)})"

    def _parse_decision(self, raw: str) -> Optional[Dict[str, Any]]:
        """Extract the model's final JSON decision from raw output.

        qai ``generate()`` returns prompt + completion, models may wrap the
        answer in code fences, and the prompt itself contains JSON examples.
        So: scan ``{`` positions from the END of the text backwards (the
        model's answer is the last JSON it emitted) and accept the first
        object that parses AND is not a verbatim echo of a prompt template
        (template echoes contain ``<placeholder>`` strings).
        """
        decoder = json.JSONDecoder()
        text = raw
        for idx in range(len(text) - 1, -1, -1):
            if text[idx] != "{":
                continue
            try:
                obj, _end = decoder.raw_decode(text[idx:])
            except ValueError:
                continue
            if not isinstance(obj, dict):
                continue
            if _is_template_echo(obj):
                continue
            if obj.get("complete"):
                return {"complete": True, "reason": obj.get("reason")}
            if isinstance(obj.get("tool"), str):
                return {"tool": obj["tool"], "args": obj.get("args")}
            # Valid JSON but not a decision shape -- keep scanning.
        return None

    # ------------------------------------------------------------------
    # Heuristic path (offline fallback -- behavior preserved from
    # AIAgent._plan/_extract_args before v1.8.12)
    # ------------------------------------------------------------------
    def _heuristic_action(
        self,
        task: str,
        tools: Dict[str, Callable],
        context: Dict,
        history: List[Dict],
        step: int,
    ) -> Dict[str, Any]:
        """Deterministic keyword planning (the pre-1.8.12 behavior)."""
        task_lower = task.lower()

        # Step 0: match task keywords to tool names.
        if step == 0:
            tool_scores: Dict[str, int] = {}
            for name in tools:
                score = 0
                if name in task_lower:
                    score += 10
                for kw in name.split("_"):
                    if kw in task_lower:
                        score += 5
                tool_scores[name] = score
            best_tool = max(tool_scores, key=tool_scores.get) if tool_scores else None
            if best_tool:
                # Always try the best-matching tool, even if score is 0
                # (the tool might still be useful -- the planner is a heuristic)
                args = self._heuristic_args(task, best_tool, tools)
                return {
                    "tool": best_tool,
                    "args": args,
                    "source": "heuristic",
                    "rationale": "keyword match (offline fallback)",
                }

        # Follow a tool chain requested by the previous tool's result.
        last = context.get("last_result")
        if isinstance(last, dict) and "next_tool" in last:
            next_tool = last["next_tool"]
            if next_tool in tools:
                return {
                    "tool": next_tool,
                    "args": last.get("next_args", {}),
                    "source": "heuristic",
                    "rationale": "previous result requested next_tool",
                }

        # Data in hand + a write/save keyword in the task -> writer tool.
        if last is not None and any(
            kw in task_lower for kw in ["write", "save", "store", "file"]
        ):
            for name in tools:
                if any(kw in name for kw in ["write", "save", "store", "file", "filesystem"]):
                    return {
                        "tool": name,
                        "args": {"content": str(last), "path": "/tmp/agent_output.txt"},
                        "source": "heuristic",
                        "rationale": "task mentions saving and a writer tool exists",
                    }

        return {
            "complete": True,
            "reason": "no more tools to call (or stuck)",
            "source": "heuristic",
            "rationale": "heuristic exhausted",
        }

    def _heuristic_args(
        self, task: str, tool_name: str, tools: Dict[str, Callable]
    ) -> Dict[str, Any]:
        """Extract simple arguments from the task string for a given tool.

        Same rules as pre-1.8.12 AIAgent._extract_args, but parameter names
        come from ``inspect.signature`` (the old ``co_varnames`` trick also
        matched local variables -- a latent bug, not a feature).
        """
        fn = tools.get(tool_name)
        if fn is None:
            return {}
        params = self._param_names(fn)
        if "expression" in params:
            # Try to find a math expression
            match = re.search(r"[\d\+\-\*\/\(\)\.\s]+", task)
            if match:
                return {"expression": match.group().strip()}
        if "query" in params:
            return {"query": task}
        return {}

    # ------------------------------------------------------------------
    # Shared helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _param_names(fn: Callable) -> List[str]:
        try:
            sig = inspect.signature(fn)
        except (TypeError, ValueError):
            return []
        return [
            p.name
            for p in sig.parameters.values()
            if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)
        ]

    def _brief(self, value: Any) -> str:
        """Compact, single-line rendering of a value for the prompt."""
        try:
            text = json.dumps(value)
        except (TypeError, ValueError):
            text = str(value)
        text = text.replace("\n", " ")
        if len(text) > self.max_result_chars:
            text = text[: self.max_result_chars] + "..."
        return text

    def __repr__(self):
        kind = "llm" if self.model is not None else "heuristic-only"
        return f"<AgentPlanner mode={kind} temp={self.temperature}>"
