"""
qai.iterative — cognitive persistence: try, fail, remember, try again.

The framework already had mechanical retry (`qai.retry`: re-run on exception)
and test-time scaling (`qai.test_time_scaling`: sample N candidates). What it
did NOT have is *persistence on a task*: an agent that does not give up after
one try, keeps attempting a goal without fatigue, spends a configurable
attempt budget, rotates between strategies so each attempt attacks the
problem differently, and feeds every failure forward — so attempt 4 knows
what attempts 1-3 learned.

Components:
  - AttemptBudget — how many tries a task gets; tracks spend; cannot go
    negative. "You can decide how many times it's going to try."
  - StrategyTape  — ordered strategy rotation + failure memory. Each
    attempt gets a strategy and the compact notes of what already failed.
  - TryLoop       — the loop itself: attempt -> verify -> stop on pass,
    else record and continue until the budget is exhausted. Returns the
    best attempt plus the full history, so callers can audit the grind.

Usage:
    import qai

    def solve(strategy, failure_notes):
        if strategy == "algebra":
            return "x=4"
        if strategy == "guess" and "x=4 failed" in failure_notes:
            return "x=5"
        return "x=4"

    loop = qai.TryLoop(solve, lambda out: out == "x=5",
                       strategies=["algebra", "guess"], max_attempts=4)
    result = loop.run()
    result.passed       # True
    result.attempts     # 2
    result.history      # every attempt, strategy, verifier verdict
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional


class BudgetExhausted(RuntimeError):
    """Raised when something spends from an exhausted AttemptBudget."""


@dataclass
class AttemptBudget:
    """A spendable number of tries. Fatigue-free: it never tires on its
    own; only the caller decides the size of the budget."""
    max_attempts: int
    spent: int = 0

    def __post_init__(self):
        if self.max_attempts < 1:
            raise ValueError(f"max_attempts must be >= 1, got {self.max_attempts}")

    @property
    def left(self) -> int:
        return self.max_attempts - self.spent

    @property
    def exhausted(self) -> bool:
        return self.left <= 0

    def spend(self) -> int:
        """Spend one attempt; returns the attempt number (1-indexed)."""
        if self.exhausted:
            raise BudgetExhausted(
                f"attempt budget of {self.max_attempts} is spent")
        self.spent += 1
        return self.spent

    def reset(self) -> None:
        self.spent = 0


@dataclass
class StrategyTape:
    """Rotates strategies between attempts and remembers failures.

    `next()` cycles through the strategy list forever (the loop never
    gets tired); `failure_notes()` returns what previous attempts learned
    so the next attempt can *mix* that knowledge into a different attack.
    """
    strategies: List[str]
    _i: int = 0
    failures: List[Dict[str, Any]] = field(default_factory=list)

    def __post_init__(self):
        if not self.strategies:
            raise ValueError("need at least one strategy")
        self._i = 0

    def next(self) -> str:
        s = self.strategies[self._i % len(self.strategies)]
        self._i += 1
        return s

    def record_failure(self, attempt: int, strategy: str,
                       detail: str = "") -> None:
        self.failures.append({"attempt": attempt, "strategy": strategy,
                              "detail": detail})

    def failure_notes(self, max_notes: int = 6) -> str:
        """Compact, feed-forward summary of what already failed."""
        if not self.failures:
            return ""
        lines = [f"attempt {f['attempt']} ({f['strategy']}) failed"
                 + (f": {f['detail']}" if f['detail'] else "")
                 for f in self.failures[-max_notes:]]
        return " | ".join(lines)


@dataclass
class TryResult:
    """Everything an honest agent should report about its grind."""
    passed: bool
    attempts: int
    best_output: Any
    best_score: float
    history: List[Dict[str, Any]]
    elapsed_s: float
    budget_size: int
    final_strategy: Optional[str] = None

    def summary(self) -> str:
        verdict = "PASSED" if self.passed else "FAILED"
        return (f"{verdict} after {self.attempts}/{self.budget_size} attempts "
                f"in {self.elapsed_s:.1f}s")


class TryLoop:
    """Run a task over and over — until a verifier passes or the attempt
    budget runs out.

    task_fn signature: task_fn(strategy: str, failure_notes: str, **kwargs)
      - `strategy`       — which attack to use this attempt (rotated),
      - `failure_notes`  — compact summary of every earlier failure, so
        later attempts mix earlier knowledge instead of repeating it.

    verifier_fn signature: verifier_fn(output) -> (bool, detail) or bool.
    Anything that raises inside a verification counts as a failed attempt,
    never a crash of the loop.

    Scoring (optional): score_fn(output) -> float, used to pick the best
    attempt when nothing passes. Default: later attempts win ties
    (persistence bias).
    """

    def __init__(self, task_fn: Callable[..., Any],
                 verifier_fn: Callable[[Any], Any],
                 strategies: Optional[List[str]] = None,
                 max_attempts: int = 8,
                 score_fn: Optional[Callable[[Any], float]] = None):
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        self.task_fn = task_fn
        self.verifier_fn = verifier_fn
        self.tape = StrategyTape(strategies or ["default"])
        self.budget = AttemptBudget(max_attempts)
        self.score_fn = score_fn
        self.last_result: Optional[TryResult] = None

    # -- verify ------------------------------------------------------------
    def _verify(self, output: Any) -> tuple:
        try:
            v = self.verifier_fn(output)
            if isinstance(v, tuple) and len(v) == 2:
                return bool(v[0]), str(v[1])
            return bool(v), ""
        except Exception as e:
            return False, f"verifier error: {type(e).__name__}: {str(e)[:100]}"

    def _score(self, output: Any, n: int) -> float:
        try:
            return float(self.score_fn(output)) if self.score_fn else float(n)
        except Exception:
            return 0.0

    # -- run -----------------------------------------------------------------
    def run(self, **kwargs) -> TryResult:
        t0 = time.time()
        history: List[Dict[str, Any]] = []
        best = {"output": None, "score": float("-inf"), "n": 0,
                "strategy": None, "passed": False}

        while not self.budget.exhausted:
            n = self.budget.spend()
            strategy = self.tape.next()
            notes = self.tape.failure_notes()
            attempt_t0 = time.time()
            try:
                output = self.task_fn(strategy=strategy,
                                      failure_notes=notes, **kwargs)
            except Exception as e:
                output = None
                detail = f"task error: {type(e).__name__}: {str(e)[:100]}"
                history.append({"attempt": n, "strategy": strategy,
                                "passed": False, "detail": detail,
                                "seconds": round(time.time() - attempt_t0, 3)})
                self.tape.record_failure(n, strategy, detail)
                continue

            ok, detail = self._verify(output)
            score = self._score(output, n)
            history.append({"attempt": n, "strategy": strategy,
                            "passed": ok, "detail": detail,
                            "score": score,
                            "seconds": round(time.time() - attempt_t0, 3)})
            if score >= best["score"] or (ok and not best["passed"]):
                best = {"output": output, "score": score, "n": n,
                        "strategy": strategy, "passed": ok}
            if ok:
                res = TryResult(passed=True, attempts=n,
                                best_output=output, best_score=score,
                                history=history,
                                elapsed_s=round(time.time() - t0, 3),
                                budget_size=self.budget.max_attempts,
                                final_strategy=strategy)
                self.last_result = res
                return res
            self.tape.record_failure(n, strategy, detail)

        res = TryResult(passed=False, attempts=self.budget.max_attempts,
                        best_output=best["output"],
                        best_score=best["score"] if best["n"] else 0.0,
                        history=history, elapsed_s=round(time.time() - t0, 3),
                        budget_size=self.budget.max_attempts,
                        final_strategy=best["strategy"])
        self.last_result = res
        return res
