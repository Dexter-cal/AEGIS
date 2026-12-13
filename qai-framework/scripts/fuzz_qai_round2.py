"""Aggressive fuzzer round 2: stateful API sequences and type confusion.

Round 1 (fuzz_qai.py) threw single malformed inputs at single calls.
Round 2 goes further:
  - Type confusion: pass a Model where data is expected, a tokenizer
    where a model is expected, etc.
  - Stateful sequences: random sequences of build → train → predict →
    save → load → predict on the SAME object (state-machine fuzzing).
  - Boundary values: NaN, inf, -inf, 1e38, -1e38, denormals.
  - Reuse-after-free: use a model after its bundle was loaded elsewhere.
"""
import sys, os, tempfile, traceback
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import qai

import warnings
warnings.filterwarnings("ignore")

CLEAN_ERROR_TYPES = (ValueError, TypeError, RuntimeError, ImportError,
                     NotImplementedError, KeyError, IndexError,
                     FileNotFoundError, NotADirectoryError, PermissionError,
                     OSError, ArithmeticError, UnicodeDecodeError, AssertionError)
CRASH_TYPES = (AttributeError, RecursionError, MemoryError, StopIteration)

BUGS, CLEAN, TOTAL = [], [], 0


def _classify(label, fn):
    global TOTAL
    TOTAL += 1
    try:
        fn()
        CLEAN.append(label)
    except CLEAN_ERROR_TYPES:
        CLEAN.append(label)
    except CRASH_TYPES as e:
        msg = str(e)
        if "[WHAT]" in msg or "[WHY]" in msg or "[FIX]" in msg:
            CLEAN.append(label)
        else:
            BUGS.append((label, f"{type(e).__name__}: {msg[:150]}"))
    except Exception as e:
        msg = str(e)
        if "[WHAT]" in msg and ("[WHY]" in msg or "[FIX]" in msg):
            CLEAN.append(label)
        else:
            BUGS.append((label, f"{type(e).__name__}: {msg[:150]}"))


def fuzz_type_confusion():
    """Pass a Model where data is expected, and vice versa."""
    rng = np.random.default_rng(2000)
    X = rng.normal(size=(10, 3)).astype(np.float32)
    y = rng.normal(size=10).astype(np.float32)
    m = qai.build(type="regression")
    m.train(X, y, verbose=False)
    tok = qai.CharTokenizer()
    tok.fit(["hello"])

    def f_model_as_data():
        m.predict(m)  # a Model where data is expected
    _classify("predict(model) — Model as data", f_model_as_data)

    def f_tokenizer_as_data():
        m.predict(tok)  # a tokenizer as data
    _classify("predict(tokenizer) — Tokenizer as data", f_tokenizer_as_data)

    def f_dict_as_data():
        m.predict({"x": 1, "y": 2, "z": 3})
    _classify("predict(dict) — dict as data", f_dict_as_data)

    def f_model_as_save_target():
        qai.save_bundle(X, "/tmp/fuzz_typeconf.qmodel")  # raw array as model
    _classify("save_bundle(ndarray) — array as model", f_model_as_save_target)

    def f_str_as_model():
        qai.save_bundle("just a string", "/tmp/fuzz_typeconf2.qmodel")
    _classify("save_bundle(str) — string as model", f_str_as_model)

    def f_model_as_clip_images():
        qai.clip_score(m, ["text"])  # a Model as images
    _classify("clip_score(model) — Model as images", f_model_as_clip_images)

    def f_int_as_tokenizer():
        # int where a tokenizer is expected
        try:
            mm = qai.build(technique="transformer", vocab_size=16, d_model=8,
                           n_heads=2, n_layers=1, max_seq_len=8, epochs=1)
            mm.train(["hello"], tokenizer=42, verbose=False)
        except ImportError:
            pass  # torch missing is clean
    _classify("train(tokenizer=42) — int as tokenizer", f_int_as_tokenizer)


def fuzz_boundary_values():
    """Boundary values: NaN, inf, -inf, 1e38, -1e38, denormals."""
    rng = np.random.default_rng(2100)
    boundary_vals = [
        np.float32(np.nan), np.float32(np.inf), np.float32(-np.inf),
        np.float32(1e38), np.float32(-1e38), np.float32(1e-38),
        np.float32(0.0), np.float32(-0.0),
    ]
    for i, val in enumerate(boundary_vals):
        def f(v=val):
            m = qai.build(type="regression")
            X = np.full((5, 2), v, dtype=np.float32)
            y = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float32)
            m.train(X, y, verbose=False)
        _classify(f"train() with all-{val} X", f)

        def f2(v=val):
            m = qai.build(type="regression")
            X = rng.normal(size=(5, 2)).astype(np.float32)
            y = np.full(5, v, dtype=np.float32)
            m.train(X, y, verbose=False)
        _classify(f"train() with all-{val} y", f2)


def fuzz_stateful_sequences():
    """Random sequences of API calls on the SAME object (state-machine)."""
    rng = np.random.default_rng(2200)
    X = rng.normal(size=(15, 3)).astype(np.float32)
    y = rng.integers(0, 2, 15).astype(np.float32)

    def f_seq1():
        m = qai.build(type="classifier")
        m.train(X, y, verbose=False)
        m.predict(X[0])
        # save, then continue using the original
        with tempfile.NamedTemporaryFile(suffix=".qmodel", delete=False) as fp:
            path = fp.name
        try:
            m.save(path)
            # use original after save
            m.predict(X[0])
            # load into a NEW model, then use BOTH
            m2 = qai.Model()
            m2.load(path)
            m.predict(X[0])
            m2.predict(X[0])
        finally:
            os.unlink(path)
    _classify("save→use original→load→use both", f_seq1)

    def f_seq2():
        # Retrain the same model with different feature counts
        m = qai.build(type="classifier")
        m.train(X, y, verbose=False)              # 3 features
        m.predict(X[0])
        X2 = rng.normal(size=(15, 5)).astype(np.float32)  # 5 features
        m.train(X2, y, verbose=False)
        m.predict(X2[0])
        # predict with the OLD shape after retraining
        m.predict(X[0])
    _classify("retrain with different shape, then predict old shape", f_seq2)

    def f_seq3():
        # explain → predict → explain → predict on same model
        m = qai.build(type="classifier")
        m.train(X, y, verbose=False)
        for _ in range(3):
            m.explain(X[0])
            m.predict(X[0])
    _classify("explain→predict interleaved x3", f_seq3)

    def f_seq4():
        # train → train again (double-train)
        m = qai.build(type="classifier")
        m.train(X, y, verbose=False)
        m.train(X, y, verbose=False)
        m.predict(X[0])
    _classify("double-train then predict", f_seq4)

    def f_seq5():
        # predict_proba immediately after train (classification)
        m = qai.build(type="classifier")
        m.train(X, y, verbose=False)
        proba = m.predict_proba(X[0])
        # then predict the same input (mixed calls)
        m.predict(X[0])
        m.predict_proba(X[0])
    _classify("predict_proba→predict→predict_proba", f_seq5)


def fuzz_deeply_nested():
    """Deeply nested / pathological structures."""
    rng = np.random.default_rng(2300)

    def f_deep_list():
        m = qai.build(type="regression")
        m.train([[[[[1.0]]]]], [1.0], verbose=False)  # 5-level nested
    _classify("train() with 5-level nested list", f_deep_list)

    def f_list_of_models():
        m = qai.build(type="regression")
        m.train([qai.build(type="regression")], [1.0], verbose=False)
    _classify("train() with list of Models", f_list_of_models)

    def f_self_referential():
        d = {}
        d["self"] = d
        m = qai.build(type="regression")
        m.train([d], [1.0], verbose=False)
    _classify("train() with self-referential dict", f_self_referential)

    def f_long_string():
        m = qai.build(type="regression")
        m.predict("x" * 100000)
    _classify("predict() with 100KB string", f_long_string)

    def f_bytes():
        m = qai.build(type="regression")
        m.predict(b"raw bytes input")
    _classify("predict() with bytes", f_bytes)


def fuzz_tool_surface():
    """Fuzz the agent-planner tool surface with malformed tool definitions."""
    rng = np.random.default_rng(2400)

    def f_none_tools():
        agent = qai.AIAgent()
        agent.run("do something")  # no tools registered
    _classify("AIAgent.run with no tools", f_none_tools)

    def f_bad_tool():
        agent = qai.AIAgent()
        # register a non-callable as a tool
        try:
            agent.register_tool("bad", "not callable")
        except (AttributeError, TypeError):
            pass
    _classify("AIAgent.register_tool with non-callable", f_bad_tool)


ROUND2_FUZZERS = [
    ("type confusion", fuzz_type_confusion),
    ("boundary values", fuzz_boundary_values),
    ("stateful sequences", fuzz_stateful_sequences),
    ("deeply nested", fuzz_deeply_nested),
    ("tool surface", fuzz_tool_surface),
]


def main():
    print("=" * 70)
    print("FUZZER ROUND 2: type confusion, stateful sequences, boundaries")
    print("=" * 70)
    for name, fn in ROUND2_FUZZERS:
        before = len(BUGS)
        fn()
        new = len(BUGS) - before
        status = f"{new} new bugs" if new else "clean"
        print(f"  [{status:>11s}]  {name}", flush=True)

    print()
    print("=" * 70)
    print(f"FUZZ ROUND 2 SUMMARY: {TOTAL} cases, {len(CLEAN)} clean, {len(BUGS)} potential bugs")
    print("=" * 70)
    if BUGS:
        print("\nPOTENTIAL BUGS:")
        for i, (label, err) in enumerate(BUGS, 1):
            print(f"  {i}. {label}")
            print(f"     {err}")
    sys.exit(1 if BUGS else 0)


if __name__ == "__main__":
    main()
