"""Tests for qai.agent_planner — the ONE planner behind qai's tool-using agents.

v1.8.12: AIAgent._extract_args (regex/keyword stub) and the lightweight
_plan are replaced by ONE canonical AgentPlanner: LLM-backed when a model
is given (any qai causal LM exposing generate(prompt, ...) -> str), the
deterministic keyword heuristic as the offline fallback.

The LLM path is tested against ScriptedLM, a stand-in that reproduces the
exact contract every qai causal LM honours (qai.techniques.Transformer.
generate): generate(prompt, **kwargs) -> str returning prompt + completion.
That contract is what the planner codes against; the planner's prompt
construction, lenient parsing, strict validation and fallback behavior are
what these tests verify.
"""
import inspect
import json
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import qai
from qai.agent_planner import AgentPlanner


class ScriptedLM:
    """Stand-in for any qai causal LM: generate(prompt, **kw) -> prompt + reply.

    Mirrors qai.techniques.Transformer.generate, which RETURNS THE PROMPT
    as part of its output — so the planner must parse the decision out of
    text that also contains the whole prompt (including its JSON template
    examples).
    """

    def __init__(self, replies):
        if isinstance(replies, str):
            replies = [replies]
        self.replies = list(replies)
        self.prompts = []
        self.kwargs = []

    def generate(self, prompt, **kwargs):
        self.prompts.append(prompt)
        self.kwargs.append(kwargs)
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        return prompt + reply  # prompt + completion, like qai Transformer.generate


def calc(expression):
    try:
        return {"value": eval(expression), "done": False}
    except Exception:
        return {"error": "bad expression"}


def write_file(content, path):
    return {"written": True, "path": path, "done": True}


def search(query):
    return {"hits": [query], "done": False}


class TestHeuristicPath(unittest.TestCase):
    """No model attached — the deterministic offline planner."""

    def setUp(self):
        self.planner = AgentPlanner()  # no model
        self.tools = {"calculator": calc, "write_file": write_file, "search": search}

    def test_extracts_expression_for_math_tool(self):
        d = self.planner.next_action("Calculate 2 + 3", self.tools, step=0)
        self.assertEqual(d["tool"], "calculator")
        self.assertEqual(d["args"], {"expression": "2 + 3"})
        self.assertEqual(d["source"], "heuristic")

    def test_query_tool_gets_whole_task(self):
        d = self.planner.next_action("search the web for qai", self.tools, step=0)
        self.assertEqual(d["tool"], "search")
        self.assertEqual(d["args"], {"query": "search the web for qai"})

    def test_tool_without_matching_params_gets_empty_args(self):
        d = self.planner.next_action("do something", {"write_file": write_file}, step=0)
        self.assertEqual(d["tool"], "write_file")
        self.assertEqual(d["args"], {})

    def test_builtin_without_signature_does_not_crash(self):
        d = self.planner.next_action("count things", {"len": len, "abs": abs}, step=0)
        self.assertIn(d["tool"], ("len", "abs"))
        self.assertEqual(d["args"], {})

    def test_zero_score_tie_breaks_on_insertion_order(self):
        tools = {"alpha": lambda: 1, "beta": lambda: 2}
        d = self.planner.next_action("zzz unrelated task", tools, step=0)
        self.assertEqual(d["tool"], "alpha")

    def test_follows_next_tool_chain_from_context(self):
        d = self.planner.next_action(
            "any task",
            {"a": calc, "b": write_file},
            context={"last_result": {"next_tool": "b", "next_args": {"content": "x"}}},
            step=1,
        )
        self.assertEqual(d["tool"], "b")
        self.assertEqual(d["args"], {"content": "x"})

    def test_write_chain_when_task_mentions_saving(self):
        d = self.planner.next_action(
            "save this for me",
            {"save_text": write_file},
            context={"last_result": "some data"},
            step=1,
        )
        self.assertEqual(d["tool"], "save_text")
        self.assertEqual(d["args"]["content"], "some data")
        self.assertEqual(d["args"]["path"], "/tmp/agent_output.txt")

    def test_exhausted_returns_complete_verdict(self):
        d = self.planner.next_action("any task", {"a": calc}, context={}, step=1)
        self.assertTrue(d["complete"])
        self.assertEqual(d["source"], "heuristic")

    def test_step0_with_tools_never_completes_immediately(self):
        d = self.planner.next_action("zzz", {"a": calc}, step=0)
        self.assertFalse(d.get("complete", False))
        self.assertIn("tool", d)


class TestLLMPath(unittest.TestCase):
    """A model is attached — plan through it, validate strictly."""

    def setUp(self):
        self.tools = {"calculator": calc, "write_file": write_file, "search": search}

    def test_llm_happy_path_tool_call(self):
        lm = ScriptedLM(['{"tool": "calculator", "args": {"expression": "15 * 47.50"}}'])
        d = AgentPlanner(model=lm).next_action("Calculate 15% tip on 47.50", self.tools, step=0)
        self.assertEqual(d["source"], "llm")
        self.assertEqual(d["tool"], "calculator")
        self.assertEqual(d["args"], {"expression": "15 * 47.50"})

    def test_llm_complete_decision(self):
        lm = ScriptedLM(['{"complete": true, "reason": "the file was written"}'])
        d = AgentPlanner(model=lm).next_action("any task", self.tools, step=1)
        self.assertTrue(d["complete"])
        self.assertEqual(d["source"], "llm")
        self.assertEqual(d["reason"], "the file was written")

    def test_llm_parses_answer_after_prompt_echo_and_fences(self):
        # generate() returns prompt + completion; the model fences its JSON.
        lm = ScriptedLM(['```json\n{"tool": "search", "args": {"query": "qai"}}\n```'])
        d = AgentPlanner(model=lm).next_action("look up qai", self.tools, step=0)
        self.assertEqual(d["source"], "llm")
        self.assertEqual(d["tool"], "search")
        self.assertEqual(d["args"], {"query": "qai"})

    def test_llm_prompt_contains_task_tools_and_history(self):
        lm = ScriptedLM(['{"complete": true, "reason": "nothing to do"}'])
        planner = AgentPlanner(model=lm)
        planner.next_action(
            "Calculate 2 + 3",
            self.tools,
            context={"last_result": {"value": 5}},
            history=[{"step": 1, "tool": "calculator", "args": {"expression": "2 + 3"},
                      "result": {"value": 5, "done": False}}],
            step=1,
        )
        prompt = lm.prompts[0]
        self.assertIn("Calculate 2 + 3", prompt)
        self.assertIn("calculator(expression)", prompt)
        self.assertIn("write_file(content, path)", prompt)
        self.assertIn("search(query)", prompt)
        self.assertIn("calculator({'expression': '2 + 3'})", prompt)
        self.assertIn("JSON", prompt)

    def test_llm_generate_receives_lm_kwargs(self):
        lm = ScriptedLM(['{"complete": true, "reason": "r"}'])
        tok = object()
        planner = AgentPlanner(model=lm, tokenizer=tok, temperature=0.25, max_new_tokens=77)
        planner.next_action("t", self.tools, step=0)
        kw = lm.kwargs[0]
        self.assertEqual(kw["temperature"], 0.25)
        self.assertEqual(kw["max_new_tokens"], 77)
        self.assertIs(kw["tokenizer"], tok)

    def test_llm_unknown_tool_falls_back_to_heuristic(self):
        lm = ScriptedLM(['{"tool": "teleport", "args": {}}'])
        planner = AgentPlanner(model=lm)
        d = planner.next_action("Calculate 2 + 3", self.tools, step=0)
        self.assertEqual(d["source"], "heuristic")
        self.assertEqual(d["tool"], "calculator")
        self.assertIn("unknown tool", planner.last_fallback)

    def test_llm_non_dict_args_fall_back(self):
        lm = ScriptedLM(['{"tool": "calculator", "args": "2+3"}'])
        planner = AgentPlanner(model=lm)
        d = planner.next_action("Calculate 2 + 3", self.tools, step=0)
        self.assertEqual(d["source"], "heuristic")
        self.assertIn("not a dict", planner.last_fallback)

    def test_llm_garbage_falls_back(self):
        lm = ScriptedLM(["I think you should maybe try something else entirely."])
        planner = AgentPlanner(model=lm)
        d = planner.next_action("Calculate 2 + 3", self.tools, step=0)
        self.assertEqual(d["source"], "heuristic")
        self.assertIn("no usable JSON", planner.last_fallback)

    def test_llm_exception_falls_back_without_crashing(self):
        class ExplodingLM:
            def generate(self, prompt, **kwargs):
                raise RuntimeError("OOM")

        planner = AgentPlanner(model=ExplodingLM())
        d = planner.next_action("Calculate 2 + 3", self.tools, step=0)
        self.assertEqual(d["source"], "heuristic")
        self.assertIn("RuntimeError", planner.last_fallback)

    def test_template_echo_is_not_accepted_as_complete(self):
        # The model just echoes the prompt's completion example verbatim —
        # accepting it would fake a completion verdict out of thin air.
        lm = ScriptedLM(['{"complete": true, "reason": "<one-short-sentence>"}'])
        planner = AgentPlanner(model=lm)
        d = planner.next_action("Calculate 2 + 3", self.tools, step=0)
        self.assertEqual(d["source"], "heuristic")

    def test_tool_template_echo_is_not_accepted_as_call(self):
        lm = ScriptedLM(['{"tool": "<tool-name>", "args": {}}'])
        planner = AgentPlanner(model=lm)
        d = planner.next_action("Calculate 2 + 3", self.tools, step=0)
        self.assertEqual(d["source"], "heuristic")

    def test_complete_without_reason_gets_default_reason(self):
        lm = ScriptedLM(['{"complete": true}'])
        d = AgentPlanner(model=lm).next_action("any task", self.tools, step=1)
        self.assertTrue(d["complete"])
        self.assertTrue(d["reason"])

    def test_no_model_never_touches_generate(self):
        planner = AgentPlanner()
        d = planner.next_action("Calculate 2 + 3", self.tools, step=0)
        self.assertEqual(d["source"], "heuristic")
        self.assertIsNone(planner.last_fallback)


class TestAIAgentIntegration(unittest.TestCase):
    """AIAgent delegates every planning decision to the one planner."""

    def test_llm_planned_run_end_to_end(self):
        lm = ScriptedLM([
            '{"tool": "calculator", "args": {"expression": "2 + 3"}}',
            '{"complete": true, "reason": "the sum was computed"}',
        ])
        agent = qai.AIAgent(name="llm-agent", tools={"calculator": calc}, model=lm)
        result = agent.run("Calculate 2 + 3")
        self.assertTrue(result["completed"])
        self.assertEqual(result["result"]["value"], 5)
        self.assertEqual(agent.execution_log()[0]["args"], {"expression": "2 + 3"})
        self.assertTrue(any("Planner (llm)" in line for line in agent.thinking()))

    def test_agent_falls_back_when_llm_rambles(self):
        lm = ScriptedLM(["Well, have you tried turning it off and on again?"])
        agent = qai.AIAgent(name="ramble", tools={"calculator": calc}, model=lm)
        result = agent.run("Calculate 2 + 3")
        self.assertTrue(result["completed"])
        self.assertEqual(result["result"]["value"], 5)  # heuristic still solved it
        self.assertTrue(
            any("heuristic fallback" in line for line in agent.thinking())
        )

    def test_llm_mode_completion_is_the_planners_decision(self):
        # Two tool calls, then the planner says done — the loop must stop at
        # the planner's verdict (n_steps == 2), NOT at the old count-based
        # rule (3+) which would truncate a still-working LLM plan.
        lm = ScriptedLM([
            '{"tool": "calculator", "args": {"expression": "1 + 1"}}',
            '{"tool": "calculator", "args": {"expression": "2 + 2"}}',
            '{"complete": true, "reason": "both sums computed"}',
        ])
        agent = qai.AIAgent(name="llm", tools={"calculator": calc},
                            model=lm, max_steps=10)
        result = agent.run("add numbers")
        self.assertTrue(result["completed"])
        self.assertEqual(result["n_steps"], 2)

    def test_llm_mode_without_verdict_runs_to_max_steps(self):
        # A model that always wants another call is bounded by max_steps
        # alone — no silent 3-call cut-off in LLM mode.
        lm = ScriptedLM(['{"tool": "calculator", "args": {"expression": "1 + 1"}}'])
        agent = qai.AIAgent(name="loop", tools={"calculator": calc},
                            model=lm, max_steps=6)
        result = agent.run("add numbers")
        self.assertEqual(result["n_steps"], 6)
        self.assertFalse(result["completed"])

    def test_heuristic_mode_keeps_3_call_completion_rule(self):
        # The count-based completion rule is preserved for heuristic mode:
        # a self-chaining tool keeps the loop going and the agent stops
        # after the 3rd call, exactly as before v1.8.12.
        def chain_tool():
            return {"value": 1, "next_tool": "chain_tool", "next_args": {}}

        agent = qai.AIAgent(name="heuristic",
                            tools={"chain_tool": chain_tool}, max_steps=10)
        result = agent.run("process data")
        self.assertTrue(result["completed"])
        self.assertEqual(result["n_steps"], 3)  # the preserved pre-1.8.12 rule

    def test_custom_planner_object_is_used(self):
        class MyPlanner:
            def __init__(self):
                self.calls = 0

            def next_action(self, task, tools, context, history, step):
                self.calls += 1
                if step == 0:
                    return {"tool": "calculator",
                            "args": {"expression": "10 * 10"},
                            "source": "custom", "rationale": "mine"}
                return {"complete": True, "reason": "custom done",
                        "source": "custom", "rationale": "mine"}

        p = MyPlanner()
        agent = qai.AIAgent(name="duck", tools={"calculator": calc}, planner=p)
        result = agent.run("anything")
        self.assertEqual(p.calls, 2)
        self.assertEqual(result["result"]["value"], 100)
        self.assertTrue(any("Planner (custom)" in line for line in agent.thinking()))

    def test_bad_planner_object_is_rejected(self):
        with self.assertRaises(TypeError) as ctx:
            qai.AIAgent(tools={"a": calc}, planner="not-a-planner")
        msg = str(ctx.exception)
        for tag in ("[WHAT]", "[WHY]", "[FIX]"):
            self.assertIn(tag, msg)

    def test_extract_args_backward_compat_delegate(self):
        agent = qai.AIAgent(tools={"calculator": calc, "write_file": write_file})
        self.assertEqual(
            agent._extract_args("Calculate 2 + 3", "calculator"),
            {"expression": "2 + 3"},
        )
        self.assertEqual(agent._extract_args("any", "write_file"), {})

    def test_repr_shows_planner_mode(self):
        self.assertIn("planner=heuristic", repr(qai.AIAgent()))
        lm = ScriptedLM(['{"complete": true, "reason": "r"}'])
        self.assertIn("planner=llm", repr(qai.AIAgent(model=lm)))


class TestOneImplementation(unittest.TestCase):
    """API fragmentation: one planner implementation, one entry point."""

    def test_agent_planner_exported_from_top_level(self):
        self.assertIs(qai.AgentPlanner, AgentPlanner)

    def test_advanced_has_no_second_parser(self):
        import qai.advanced as adv

        src = inspect.getsource(adv)
        self.assertNotIn("raw_decode", src)          # JSON parsing lives in agent_planner
        self.assertNotIn("co_varnames", src)         # the old fragile param sniffing is gone
        plan_src = inspect.getsource(adv.AIAgent._plan)
        self.assertIn("next_action", plan_src)       # _plan is a pure delegate
        self.assertNotIn("tool_scores", plan_src)    # no heuristic logic left behind

    def test_agent_planner_is_the_only_decision_maker(self):
        src = inspect.getsource(AgentPlanner)
        for needed in ("_parse_decision", "_heuristic_action", "_llm_action",
                       "next_action", "_build_prompt"):
            self.assertIn(needed, src)


if __name__ == "__main__":
    unittest.main()
