"""Regression tests for qai.iterative — cognitive persistence.

Covers the AEGIS-driven requirements:
  - configurable attempt budget ("you decide how many times it tries"),
  - fatigue-free repetition (loops until budget, never gives up early),
  - strategy rotation between attempts (mixes knowledge / attack angles),
  - failure notes fed forward (later attempts know earlier failures),
  - verifier verdicts (incl. verifier exceptions) recorded honestly,
  - best-attempt reporting when nothing passes.
"""
import pytest

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from qai.iterative import (
    AttemptBudget, StrategyTape, TryLoop, TryResult, BudgetExhausted,
)
import qai


# --------------------------------------------------------------- budget
def test_budget_spend_and_exhaust():
    b = AttemptBudget(max_attempts=3)
    assert b.left == 3
    assert b.spend() == 1
    assert b.spend() == 2
    assert b.spend() == 3
    assert b.exhausted
    with pytest.raises(BudgetExhausted):
        b.spend()
    b.reset()
    assert b.left == 3 and not b.exhausted


def test_budget_rejects_zero():
    with pytest.raises(ValueError):
        AttemptBudget(max_attempts=0)


# ----------------------------------------------------------------- tape
def test_tape_rotates_forever():
    t = StrategyTape(["a", "b"])
    seq = [t.next() for _ in range(5)]
    assert seq == ["a", "b", "a", "b", "a"]  # never tires, keeps cycling


def test_tape_failure_notes_feed_forward():
    t = StrategyTape(["x", "y"])
    t.next()
    t.record_failure(1, "x", "wrong sign")
    assert "attempt 1 (x) failed: wrong sign" in t.failure_notes()
    assert t.next() == "y"  # rotation continues despite failure


def test_tape_needs_strategies():
    with pytest.raises(ValueError):
        StrategyTape([])


# -------------------------------------------------------------- tryloop
def test_tryloop_passes_after_rotating_and_mixing():
    """The canonical story: attempt 1 (algebra) fails; attempt 2 must KNOW
    that and try a different strategy — and passes."""
    calls = []

    def task(strategy, failure_notes, target=5):
        calls.append({"strategy": strategy, "notes": failure_notes})
        if strategy == "algebra":
            return "x=4"          # wrong
        if "x=4" in failure_notes:  # mixed earlier knowledge
            return f"x={target}"   # right
        return "x=0"

    loop = TryLoop(task, lambda out: (out == "x=5", out),
                   strategies=["algebra", "pivot"], max_attempts=4)
    res = loop.run(target=5)

    assert isinstance(res, TryResult)
    assert res.passed is True
    assert res.attempts == 2
    assert res.best_output == "x=5"
    assert len(res.history) == 2
    assert calls[0]["strategy"] == "algebra"
    assert calls[1]["strategy"] == "pivot"
    assert "x=4" in calls[1]["notes"]          # knowledge mixed forward
    assert res.summary().startswith("PASSED")


def test_tryloop_uses_full_budget_when_never_passing():
    def task(strategy, failure_notes):
        return "nope"

    loop = TryLoop(task, lambda out: False, strategies=["s1", "s2"],
                   max_attempts=7)
    res = loop.run()
    assert res.passed is False
    assert res.attempts == 7                    # did not give up early
    assert res.best_output == "nope"
    assert len(res.history) == 7
    assert all(h["passed"] is False for h in res.history)


def test_tryloop_records_verifier_exceptions_as_failures():
    def task(strategy, failure_notes):
        return 42

    def verifier(out):
        raise RuntimeError("boom")

    loop = TryLoop(task, verifier, max_attempts=3)
    res = loop.run()
    assert res.passed is False
    assert all("verifier error: RuntimeError" in h["detail"]
               for h in res.history)


def test_tryloop_task_exceptions_do_not_crash_loop():
    n = {"i": 0}

    def task(strategy, failure_notes):
        n["i"] += 1
        if n["i"] < 3:
            raise ValueError("not yet")
        return "ok"

    loop = TryLoop(task, lambda out: out == "ok", max_attempts=5)
    res = loop.run()
    assert res.passed is True
    assert res.attempts == 3
    assert res.history[0]["detail"].startswith("task error")


def test_tryloop_score_fn_picks_best_failed_attempt():
    scores = iter([0.2, 0.9, 0.5])

    def task(strategy, failure_notes):
        return next(scores)

    loop = TryLoop(task, lambda out: False, max_attempts=3,
                   score_fn=lambda out: out)
    res = loop.run()
    assert res.passed is False
    assert res.best_score == pytest.approx(0.9)
    assert res.best_output == 0.9
    assert res.final_strategy == "default"  # the 0.9 attempt's strategy


def test_tryloop_strategy_single_default():
    def task(strategy, failure_notes):
        assert strategy == "default"
        return "yes"

    res = TryLoop(task, lambda o: True, max_attempts=1).run()
    assert res.passed and res.final_strategy == "default"


# ------------------------------------------------------------ exported
def test_exported_from_qai():
    for name in ("AttemptBudget", "StrategyTape", "TryLoop",
                 "TryResult", "BudgetExhausted"):
        assert hasattr(qai, name), f"qai.{name} missing"
