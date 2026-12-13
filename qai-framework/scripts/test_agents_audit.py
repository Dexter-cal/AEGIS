#!/usr/bin/env python3
"""Test the qai.agents module for bugs found during audit.

Run:
    python scripts/test_agents_audit.py
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import warnings; warnings.filterwarnings("ignore")

from qai.agents import (
    Tool, ReAct, Reflexion, PlanAndExecute, TreeOfThoughts,
    SelfAsk, Agent, MultiAgentOrchestrator, A2AMessage, A2AProtocol,
)

passed = 0
failed = 0

def test(name, fn):
    global passed, failed
    try:
        fn()
        print(f"  PASS  {name}")
        passed += 1
    except Exception as e:
        print(f"  FAIL  {name}: {type(e).__name__}: {e}")
        failed += 1

# --- Bug 1: MultiAgentOrchestrator with no agents crashes ---
def test_empty_orchestrator():
    orch = MultiAgentOrchestrator(agents=[], mode="router")
    try:
        orch.run("hello")
        assert False, "should have raised"
    except ValueError as e:
        assert "No agents" in str(e) or "empty" in str(e).lower(), f"wrong error: {e}"

test("MultiAgentOrchestrator empty agents list", test_empty_orchestrator)

# --- Bug 2: ReAct with multi-line JSON action_input ---
def test_react_multiline_json():
    # Simulate an LLM that returns Action Input with multi-line JSON
    def fake_llm(prompt):
        if "Reply:" in prompt:
            return ('Thought: I need to search\n'
                    'Action: search\n'
                    'Action Input: {"query": "hello",\n"filters": ["a","b"]}')
        return "Final Answer: done"

    tool = Tool("search", "search things", lambda **kw: str(kw))
    agent = ReAct(fake_llm, [tool], max_steps=3)
    result = agent.run("test")
    # The multi-line JSON should be parsed correctly, not truncated
    assert "filters" in str(result.get("steps", "")), \
        f"multi-line JSON was truncated: {result}"

test("ReAct multi-line JSON action_input", test_react_multiline_json)

# --- Bug 3: TreeOfThoughts with branching=0 ---
def test_tot_zero_branching():
    def fake_llm(prompt): return "thought"
    tot = TreeOfThoughts(fake_llm, branching=0, depth=2, beam_width=1)
    try:
        result = tot.run("test")
        # Should not crash — beam stays as initial
        assert "answer" in result
    except IndexError as e:
        assert False, f"TreeOfThoughts crashes with branching=0: {e}"

test("TreeOfThoughts branching=0", test_tot_zero_branching)

# --- Bug 4: A2AProtocol request to unregistered agent ---
def test_a2a_unknown_recipient():
    proto = A2AProtocol()
    agent = Agent("a1", "test", lambda msg: "ok")
    proto.register(agent)
    try:
        proto.request("a1", "nonexistent", "hello")
        assert False, "should have raised"
    except ValueError as e:
        assert "nonexistent" in str(e) or "Unknown" in str(e)

test("A2A request to unknown recipient", test_a2a_unknown_recipient)

# --- Bug 5: Tool type-check silently swallows errors ---
def test_tool_silent_conversion():
    calls = []
    def my_fn(value):
        calls.append(value)
        return value
    # args_schema says value should be int, but we pass a dict
    tool = Tool("test", "test", my_fn, args_schema={"value": int})
    result = tool(value={"not": "an int"})
    # The dict should either be converted to int (fails) or passed through
    # The old behavior: silently passes the dict through
    assert calls[0] == {"not": "an int"}, f"unexpected: {calls[0]}"

test("Tool silent type conversion", test_tool_silent_conversion)

# --- Normal path tests ---
def test_react_normal():
    def fake_llm(prompt):
        if "Reply:" in prompt:
            return ('Thought: I know this\n'
                    'Final Answer: 42')
        return "unknown"
    agent = ReAct(fake_llm, [], max_steps=3)
    result = agent.run("what is the answer")
    assert result["answer"] == "42"

test("ReAct normal path", test_react_normal)

def test_orchestrator_router():
    a1 = Agent("math", "math expert", lambda m: "2+2=4")
    a2 = Agent("code", "code expert", lambda m: "print('hello')")
    orch = MultiAgentOrchestrator([a1, a2], mode="router")
    result = orch.run("what is 2+2")
    assert result["chosen_agent"] == "math"

test("Orchestrator router mode", test_orchestrator_router)

def test_a2a_normal():
    proto = A2AProtocol()
    a1 = Agent("alice", "assistant", lambda m: f"reply to: {m}")
    proto.register(a1)
    response = proto.request("bob", "alice", "hello")
    assert "hello" in response

test("A2A normal request/response", test_a2a_normal)

print(f"\n{'='*50}")
print(f"Results: {passed} passed, {failed} failed")
sys.exit(1 if failed > 0 else 0)
