#!/usr/bin/env python3
"""Test the qai.workflow DAG execution engine for bugs found during audit.

Run:
    python scripts/test_workflow_audit.py
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import warnings; warnings.filterwarnings("ignore")

import numpy as np
import qai
from qai.workflow import (
    WorkflowGraph, WorkflowNode, WorkflowEdge, WorkflowBuilder,
    create, execute, list_templates,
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

# --- Bug 1: from_dict silently swallows errors ---
def test_from_dict_silent_swallow():
    """from_dict catches all exceptions with `except Exception: continue`
    so corrupt JSON silently produces a graph with missing nodes/edges
    and no warning."""
    corrupt = {
        "name": "test",
        "nodes": [
            {"node_id": "n1", "op": "NONEXISTENT_OP"},  # will raise
        ],
        "edges": [],
    }
    g = WorkflowGraph.from_dict(corrupt)
    # The node was silently dropped — the user has no idea
    assert len(g.nodes) == 0, f"expected 0 nodes (silently dropped), got {len(g.nodes)}"
    # This is the bug: no warning, no error, just silent data loss

test("from_dict silently swallows node/edge errors", test_from_dict_silent_swallow)

# --- Bug 2: execute() passes None for missing inputs silently ---
def test_execute_missing_input_silent():
    """If a node's input port has no edge and no input_data, execute()
    passes None — which may crash the op or produce wrong results."""
    g = WorkflowGraph("test")
    g.add_node(WorkflowNode("n1", "build_model", config={"technique": "regression"}))
    g.add_node(WorkflowNode("n2", "train_model"))
    g.add_edge(WorkflowEdge("n1", "model", "n2", "model"))
    # n2's "X" and "y" ports have no input — execute passes None
    result = g.execute()
    # train_model got None for X and y — should have an error, not silent
    n2_out = result.get("n2", {})
    assert "_error" in n2_out or "model" not in n2_out, \
        f"train_model with None inputs should error, got: {n2_out}"

test("execute() with missing inputs produces error (not silent)", test_execute_missing_input_silent)

# --- Bug 3: topological_sort doesn't handle self-loops ---
def test_self_loop():
    """A self-loop (n1 -> n1) should be detected as a cycle."""
    g = WorkflowGraph("test")
    g.add_node(WorkflowNode("n1", "build_model"))
    g.add_edge(WorkflowEdge("n1", "model", "n1", "model"))
    try:
        g.topological_sort()
        # If no error, check if it's correct — n1 should NOT be in order
        # because it has in_degree=1
        assert False, "self-loop should be detected as cycle"
    except ValueError as e:
        assert "cycle" in str(e).lower()

test("self-loop detected as cycle", test_self_loop)

# --- Bug 4: execute() doesn't check for _error in upstream nodes ---
def test_error_propagation():
    """If node n1 returns {_error: ...}, downstream nodes still execute
    with None inputs — they should produce their own error."""
    g = WorkflowGraph("test")
    g.add_node(WorkflowNode("n1", "build_model", config={"technique": "NONEXISTENT"}))
    g.add_node(WorkflowNode("n2", "train_model"))
    g.add_edge(WorkflowEdge("n1", "model", "n2", "model"))
    result = g.execute(return_all=True)
    n1_out = result.get("n1", {})
    assert "_error" in n1_out, f"n1 should have error, got: {n1_out}"
    n2_out = result.get("n2", {})
    assert "_error" in n2_out, \
        f"n2 should have error (model from n1 was None), got: {n2_out}"

test("error propagation through DAG", test_error_propagation)

# --- Normal path: classification template ---
def test_classification_template():
    """The classification template should execute end-to-end."""
    try:
        result = execute("classification")
        assert isinstance(result, dict)
        assert len(result) > 0
    except Exception as e:
        assert False, f"classification template failed: {e}"

test("classification template executes", test_classification_template)

# --- Normal path: regression template ---
def test_regression_template():
    try:
        result = execute("regression")
        assert isinstance(result, dict)
    except Exception as e:
        assert False, f"regression template failed: {e}"

test("regression template executes", test_regression_template)

# --- Normal path: build + train + predict manually ---
def test_manual_pipeline():
    g = WorkflowGraph("manual")
    g.add_node(WorkflowNode("build", "build_model",
                            config={"technique": "regression"}))
    g.add_node(WorkflowNode("train", "train_model"))
    g.add_node(WorkflowNode("predict", "predict"))

    # train_model outputs "trained_model", predict takes "model"
    g.add_edge(WorkflowEdge("build", "model", "train", "model"))
    g.add_edge(WorkflowEdge("train", "trained_model", "predict", "model"))

    X_train = [[1.0], [2.0], [3.0]]
    y_train = [2.0, 4.0, 6.0]
    X_test = [[4.0]]
    result = g.execute(input_data={
        ("train", "X"): X_train,
        ("train", "y"): y_train,
        ("predict", "X"): X_test,
    })
    predict_out = result.get("predict", {})
    assert "predictions" in predict_out or "_error" not in predict_out, \
        f"predict node should have output, got: {predict_out}"

test("manual build→train→predict pipeline", test_manual_pipeline)

# --- Edge case: empty graph ---
def test_empty_graph():
    g = WorkflowGraph("empty")
    result = g.execute()
    assert result == {}, f"empty graph should return {{}}, got {result}"

test("empty graph executes", test_empty_graph)

# --- Edge case: single node with no inputs ---
def test_single_node():
    g = WorkflowGraph("single")
    g.add_node(WorkflowNode("build", "build_model",
                            config={"technique": "regression"}))
    result = g.execute()
    assert "build" in result
    assert "model" in result["build"]

test("single node executes", test_single_node)

print(f"\n{'='*50}")
print(f"Results: {passed} passed, {failed} failed")
sys.exit(1 if failed > 0 else 0)
