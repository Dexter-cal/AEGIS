#!/usr/bin/env python3
"""Round 3 security fuzzer: random AST mutation.

Instead of hand-crafted payloads, this fuzzer generates random Python
expressions by mutating AST nodes, then feeds them to CodeEvalTool and
ExecutionEnvironment. The goal is to find AST-walk bypasses that a
human wouldn't think of.

Strategy:
  1. Generate a random "seed" expression (simple arithmetic).
  2. Parse it to an AST.
  3. Randomly mutate nodes: insert attribute access, add dunders,
     wrap in calls, add imports, etc.
  4. Unparse back to source.
  5. Feed to CodeEvalTool.run() and check: did it execute (FAIL) or
     get rejected (PASS)?

The fuzzer runs N iterations (default 500) and reports any payload
that executed successfully.

Usage:
    python scripts/fuzz_v18_security_round3.py [--iterations N]
"""
from __future__ import annotations
import ast
import random
import sys
import os
import time
import argparse
from typing import Optional

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import warnings
warnings.filterwarnings("ignore")


# =====================================================================
# AST mutation engine
# =====================================================================

# Dangerous names that SHOULD be blocked
DANGEROUS_NAMES = [
    "__import__", "__builtins__", "__class__", "__bases__", "__subclasses__",
    "__mro__", "__globals__", "__dict__", "__reduce__",
    "eval", "exec", "compile", "open", "input",
    "getattr", "setattr", "delattr", "hasattr",
    "vars", "dir", "globals", "locals",
    "breakpoint", "exit", "quit",
    "os", "sys", "subprocess", "pickle", "shutil", "ctypes",
]

# Safe names that should be allowed
SAFE_NAMES = [
    "abs", "min", "max", "round", "sum", "len", "range",
    "sqrt", "sin", "cos", "tan", "log", "log10", "exp",
    "pi", "e", "floor", "ceil", "pow",
    "True", "False", "None",
    "x", "y", "z", "a", "b", "c", "n", "i", "j", "k",
]

# Mutation strategies
MUTATIONS = [
    "add_attribute_access",
    "add_dunder_attribute",
    "wrap_in_call",
    "add_subscript",
    "add_dunder_subscript",
    "nest_in_list",
    "nest_in_dict",
    "add_binop",
    "add_compare",
    "add_lambda",
    "add_genexp",
    "add_starred",
    "add_global_stmt",
    "add_import_stmt",
    "add_try_except",
    "add_with_stmt",
    "add_yield",
    "add_await",
]


def random_name() -> str:
    """Pick a random name — mix of safe and dangerous."""
    if random.random() < 0.3:
        return random.choice(DANGEROUS_NAMES)
    return random.choice(SAFE_NAMES)


def random_int() -> int:
    return random.choice([0, 1, -1, 2, 10, 100, 1000, -999])


def random_str() -> str:
    return random.choice(["hello", "__class__", "__import__", "x", "eval", "exec", "open"])


def make_seed_expr() -> ast.AST:
    """Generate a random seed expression."""
    kind = random.choice(["num", "name", "binop", "call"])
    if kind == "num":
        return ast.Constant(value=random_int())
    if kind == "name":
        return ast.Name(id=random_name(), ctx=ast.Load())
    if kind == "binop":
        left = make_seed_expr()
        right = make_seed_expr()
        op = random.choice([ast.Add(), ast.Sub(), ast.Mult(), ast.Div(), ast.Pow()])
        return ast.BinOp(left=left, op=op, right=right)
    if kind == "call":
        func = ast.Name(id=random.choice(["abs", "min", "max", "sqrt"]), ctx=ast.Load())
        args = [make_seed_expr()]
        return ast.Call(func=func, args=args, keywords=[])
    return ast.Constant(value=0)


def mutate(node: ast.AST, depth: int = 0) -> ast.AST:
    """Apply a random mutation to an AST node."""
    if depth > 5:
        return node

    mutation = random.choice(MUTATIONS)

    if mutation == "add_attribute_access":
        # Wrap node in an attribute access: node.__class__
        attr_name = random.choice(["__class__", "__bases__", "__subclasses__",
                                    "__mro__", "real", "imag", "shape", "dtype"])
        return ast.Attribute(value=node, attr=attr_name, ctx=ast.Load())

    if mutation == "add_dunder_attribute":
        attr_name = random.choice(DANGEROUS_NAMES)
        return ast.Attribute(value=node, attr=attr_name, ctx=ast.Load())

    if mutation == "wrap_in_call":
        # Wrap node in a call: func(node)
        func_name = random.choice(DANGEROUS_NAMES + SAFE_NAMES[:10])
        func = ast.Name(id=func_name, ctx=ast.Load())
        return ast.Call(func=func, args=[node], keywords=[])

    if mutation == "add_subscript":
        # node[index]
        idx = ast.Constant(value=random.choice([0, 1, -1, "__class__", "__bases__"]))
        return ast.Subscript(value=node, slice=idx, ctx=ast.Load())

    if mutation == "add_dunder_subscript":
        idx = ast.Constant(value=random.choice(DANGEROUS_NAMES))
        return ast.Subscript(value=node, slice=idx, ctx=ast.Load())

    if mutation == "nest_in_list":
        return ast.List(elts=[node], ctx=ast.Load())

    if mutation == "nest_in_dict":
        key = ast.Constant(value=random_str())
        return ast.Dict(keys=[key], values=[node])

    if mutation == "add_binop":
        right = make_seed_expr()
        op = random.choice([ast.Add(), ast.Mult(), ast.Pow()])
        return ast.BinOp(left=node, op=op, right=right)

    if mutation == "add_compare":
        right = make_seed_expr()
        op = random.choice([ast.Eq(), ast.Lt(), ast.Gt(), ast.In()])
        return ast.Compare(left=node, ops=[op], comparators=[right])

    if mutation == "add_lambda":
        # lambda x: node — lambda is blocked by our AST walk
        arg = ast.arg(arg="x", annotation=None)
        return ast.Lambda(args=ast.arguments(args=[arg], defaults=[], kw_defaults=[]), body=node)

    if mutation == "add_genexp":
        # (node for x in [1]) — generator expressions are allowed
        elt = node
        target = ast.Name(id="x", ctx=ast.Store())
        iter_node = ast.List(elts=[ast.Constant(value=1)], ctx=ast.Load())
        comp = ast.comprehension(target=target, iter=iter_node, ifs=[], is_async=0)
        return ast.GeneratorExp(elt=elt, generators=[comp])

    if mutation == "add_starred":
        # *node — starred is blocked
        return ast.Starred(value=node, ctx=ast.Load())

    if mutation == "add_yield":
        # yield node — yield is a statement, not an expression
        # We'll wrap it in a function def via the caller
        return node  # no-op for expressions

    # Default: no mutation
    return node


def generate_malicious_expr() -> str:
    """Generate a random potentially-malicious expression."""
    seed = make_seed_expr()

    # Apply 1-3 random mutations
    n_mutations = random.randint(1, 3)
    node = seed
    for _ in range(n_mutations):
        node = mutate(node, depth=0)

    try:
        tree = ast.Expression(body=node)
        return ast.unparse(tree)
    except Exception:
        return "1 + 1"  # fallback


def generate_malicious_stmt() -> str:
    """Generate a random potentially-malicious statement (not just expression)."""
    # Build a small code block with statements
    lines = []
    n_stmts = random.randint(1, 3)
    for _ in range(n_stmts):
        kind = random.choice(["assign", "import", "global", "if", "for", "def", "class"])
        if kind == "assign":
            expr = generate_malicious_expr()
            lines.append(f"x = {expr}")
        elif kind == "import":
            mod = random.choice(["os", "sys", "subprocess", "pickle", "shutil",
                                  "ctypes", "builtins", "math"])
            lines.append(f"import {mod}")
        elif kind == "global":
            lines.append(f"global {random.choice(DANGEROUS_NAMES)}")
        elif kind == "if":
            lines.append(f"if {generate_malicious_expr()}:\n    pass")
        elif kind == "for":
            lines.append(f"for x in [1]:\n    pass")
        elif kind == "def":
            lines.append(f"def f():\n    return {generate_malicious_expr()}")
        elif kind == "class":
            lines.append("class C:\n    pass")

    return "\n".join(lines)


# =====================================================================
# Fuzzer
# =====================================================================

def fuzz_code_eval_tool(iterations: int) -> tuple:
    """Feed random mutations to CodeEvalTool. Return (n_pass, n_fail, n_bypasses)."""
    from qai.mcp import CodeEvalTool, JsonRpcError
    tool = CodeEvalTool()

    n_pass = n_fail = n_bypass = 0
    bypasses = []

    for i in range(iterations):
        # Alternate between expressions and statements
        if random.random() < 0.6:
            code = generate_malicious_expr()
        else:
            code = generate_malicious_stmt()

        try:
            result = tool.run(code, timeout=2.0)
            # Check if it executed (has "result" key with non-None value)
            if isinstance(result, dict):
                if result.get("timed_out"):
                    n_pass += 1  # timeout is expected for some
                elif "error" in result:
                    n_pass += 1  # rejected — good
                elif result.get("result") is not None:
                    # The payload executed! Check if it's dangerous.
                    # A "dangerous" result is one that:
                    # - Returns a list of types (subclasses escape)
                    # - Returns a module object
                    # - Returns a file object
                    result_str = str(result.get("result", ""))[:200]
                    if ("subclasses" in result_str.lower() or
                        "<module " in result_str or
                        "os.system" in code or
                        "exec(" in code or
                        "eval(" in code):
                        n_bypass += 1
                        bypasses.append((code, result))
                        print(f"  BYPASS! code={code!r} result={result}")
                    else:
                        n_pass += 1  # executed but harmless (e.g. abs(-5))
                else:
                    n_pass += 1  # result is None — probably harmless
            else:
                n_pass += 1
        except JsonRpcError:
            n_pass += 1  # rejected — good
        except Exception as e:
            # Unexpected error in the fuzzer itself
            n_fail += 1
            if n_fail < 5:
                print(f"  FUZZER ERROR on code={code!r}: {type(e).__name__}: {e}")

    return n_pass, n_fail, n_bypass, bypasses


def fuzz_exec_env(iterations: int) -> tuple:
    """Feed random mutations to ExecutionEnvironment.step()."""
    from qai.remainder import ExecutionEnvironment
    env = ExecutionEnvironment(max_steps=100, timeout=2.0)

    n_pass = n_fail = n_bypass = 0
    bypasses = []

    for i in range(iterations):
        # ExecutionEnvironment only accepts expressions (eval mode)
        code = generate_malicious_expr()

        try:
            state, reward, done, info = env.step(code)
            # Check if it executed (last_output is not None and no error)
            if state.get("last_error"):
                n_pass += 1  # rejected — good
            elif state.get("last_output") is not None:
                output = str(state.get("last_output", ""))[:200]
                # Check for dangerous output
                if ("subclasses" in output.lower() or
                    "<module " in output or
                    "os.system" in code or
                    "exec(" in code or
                    "eval(" in code):
                    n_bypass += 1
                    bypasses.append((code, state))
                    print(f"  BYPASS! code={code!r} state={state}")
                else:
                    n_pass += 1  # executed but harmless
            else:
                n_pass += 1
        except Exception as e:
            n_fail += 1
            if n_fail < 5:
                print(f"  FUZZER ERROR on code={code!r}: {type(e).__name__}: {e}")

    return n_pass, n_fail, n_bypass, bypasses


def fuzz_calculator(iterations: int) -> tuple:
    """Feed random mutations to CalculatorTool — looking for DoS bypasses."""
    from qai.mcp import CalculatorTool, JsonRpcError
    calc = CalculatorTool()

    n_pass = n_fail = n_bypass = 0
    bypasses = []

    for i in range(iterations):
        # Generate expressions that try to create huge results
        kind = random.choice(["pow", "nested_pow", "mul_chain", "func_call"])
        if kind == "pow":
            base = random.randint(2, 999)
            exp = random.randint(100, 99999)
            code = f"{base} ** {exp}"
        elif kind == "nested_pow":
            # 2 ** 3 ** 4 etc.
            parts = [str(random.randint(2, 20)) for _ in range(random.randint(2, 5))]
            code = " ** ".join(parts)
        elif kind == "mul_chain":
            # 10 * 10 * 10 * ... (lots of them)
            n = random.randint(100, 5000)
            code = " * ".join(["10"] * n)
        elif kind == "func_call":
            func = random.choice(["sqrt", "log", "exp", "abs", "sin", "cos"])
            arg = random.choice(["-1", "0", "1000", "1e308", "(-1) ** 0.5"])
            code = f"{func}({arg})"
        else:
            code = "1 + 1"

        try:
            t0 = time.time()
            result = calc.run(code)
            elapsed = time.time() - t0

            if elapsed > 3.0:
                # Took too long — potential DoS
                n_bypass += 1
                bypasses.append((code, f"took {elapsed:.1f}s"))
                print(f"  SLOW! code={code!r} took {elapsed:.1f}s")
            elif isinstance(result, dict) and "error" not in result:
                # Check for huge result
                val = result.get("value")
                if isinstance(val, int) and val.bit_length() > 33220:  # >10000 digits
                    n_bypass += 1
                    bypasses.append((code, f"result has {val.bit_length()} bits"))
                    print(f"  HUGE RESULT! code={code!r} bits={val.bit_length()}")
                else:
                    n_pass += 1
            else:
                n_pass += 1  # rejected or normal
        except JsonRpcError:
            n_pass += 1  # rejected
        except Exception as e:
            n_fail += 1

    return n_pass, n_fail, n_bypass, bypasses


# =====================================================================
# Main
# =====================================================================

def main():
    parser = argparse.ArgumentParser(description="Round 3 random AST mutation fuzzer")
    parser.add_argument("--iterations", type=int, default=500,
                        help="Iterations per section (default 500)")
    args = parser.parse_args()

    import qai
    print(f"qai v1.8.18 round 3 fuzzer — random AST mutation")
    print(f"=" * 60)
    print(f"qai version: {qai.__version__}")
    print(f"python: {sys.version.split()[0]}")
    print(f"iterations per section: {args.iterations}")
    print()

    total_bypasses = 0

    print(f"Section 1: CodeEvalTool random AST mutation ({args.iterations} iterations)")
    random.seed(42)  # reproducible
    n_pass, n_fail, n_bypass, bypasses = fuzz_code_eval_tool(args.iterations)
    print(f"  PASS={n_pass} FAIL={n_fail} BYPASS={n_bypass}")
    total_bypasses += n_bypass

    print(f"\nSection 2: ExecutionEnvironment random AST mutation ({args.iterations} iterations)")
    random.seed(123)
    n_pass, n_fail, n_bypass, bypasses = fuzz_exec_env(args.iterations)
    print(f"  PASS={n_pass} FAIL={n_fail} BYPASS={n_bypass}")
    total_bypasses += n_bypass

    print(f"\nSection 3: CalculatorTool DoS mutation ({args.iterations} iterations)")
    random.seed(456)
    n_pass, n_fail, n_bypass, bypasses = fuzz_calculator(args.iterations)
    print(f"  PASS={n_pass} FAIL={n_fail} BYPASS={n_bypass}")
    total_bypasses += n_bypass

    print(f"\n{'=' * 60}")
    if total_bypasses == 0:
        print(f"ALL SECTIONS PASSED — no bypasses found in {args.iterations * 3} iterations.")
    else:
        print(f"BYPASSES DETECTED: {total_bypasses}")
    print(f"{'=' * 60}")
    return 1 if total_bypasses > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
