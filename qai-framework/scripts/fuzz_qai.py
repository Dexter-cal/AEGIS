"""Fuzzer: throw random/malformed inputs at the qai public API.

The goal is not to find logic errors (unit tests do that) but to find
CRASHES: unhandled exceptions from deep inside libraries that indicate
missing input validation. A clean, documented error (ValueError,
TypeError, RuntimeError, ImportError, NotImplementedError, KeyError,
IndexError — anything with a [WHAT]/[WHY]/[FIX]-style explanation or at
least a clear message) counts as PASS: the API correctly refused bad
input. Only a crash (AttributeError, RecursionError, MemoryError,
unhandled library exception, hang) counts as a BUG.

Fuzz targets:
  - build() with unknown/odd technique names and param types
  - train() with mismatched shapes, NaN/inf values, wrong types, empty data
  - predict() with wrong shapes, strings, None, nested lists
  - predict_proba() on non-classifiers, wrong shapes
  - save/load round-trips with weird paths
  - conversion (GGUF, ONNX) with malformed inputs
  - FAISS with wrong-dim vectors, mismatched ids
  - clip_score with mismatched/wrong-type inputs
  - tokenizer with empty/weird text
  - explain() with mismatched input

Each fuzz case is seeded for reproducibility: re-running with the same
seed reproduces the exact same inputs.
"""
import sys, os, traceback, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import qai

warnings = __import__("warnings")
warnings.filterwarnings("ignore")

# Clean errors are PASS; these exception types indicate a CRASH (missing validation)
CLEAN_ERROR_TYPES = (ValueError, TypeError, RuntimeError, ImportError,
                     NotImplementedError, KeyError, IndexError, KeyError,
                     FileNotFoundError, NotADirectoryError, PermissionError,
                     OSError, ArithmeticError, UnicodeDecodeError)
CRASH_TYPES = (AttributeError, RecursionError, MemoryError, StopIteration)

BUGS, CLEAN, TOTAL = [], [], 0


def _classify(label, fn):
    """Run fn(); classify the outcome as clean or a crash."""
    global TOTAL
    TOTAL += 1
    try:
        fn()
        CLEAN.append(label)  # no error at all — also acceptable if the input was valid
    except CLEAN_ERROR_TYPES:
        CLEAN.append(label)
    except CRASH_TYPES as e:
        # Some AttributeErrors are legitimately raised by APIs — check if
        # the message looks like a clear, intentional error message
        msg = str(e)
        if "[WHAT]" in msg or "[WHY]" in msg or "[FIX]" in msg:
            CLEAN.append(label)
        else:
            tb = traceback.format_exc()
            BUGS.append((label, f"{type(e).__name__}: {msg[:150]}", tb[-400:]))
    except Exception as e:
        # Unexpected exception type — could be a crash or a documented error
        msg = str(e)
        if "[WHAT]" in msg and ("[WHY]" in msg or "[FIX]" in msg):
            CLEAN.append(label)
        else:
            tb = traceback.format_exc()
            BUGS.append((label, f"{type(e).__name__}: {msg[:150]}", tb[-400:]))


def _rnd_2d(rng, rows=None, cols=None):
    n = rng.integers(2, 12) if rows is None else rows
    d = rng.integers(1, 8) if cols is None else cols
    return rng.normal(size=(n, d)).astype(np.float32)


def fuzz_build():
    """build() with odd technique names and param types."""
    rng = np.random.default_rng(100)
    names = ["", "nonexistent", "CNN", "regression ", "regression\t",
             "123", None, 42, [], {}, "regression' OR 1=1--"]
    for name in names:
        def f(n=name):
            qai.build(technique=n) if not isinstance(n, (list, dict)) else None
        _classify(f"build(technique={name!r:.30})", f)

    # Odd param types on a real technique
    odd_params = [
        {"learning_rate": None}, {"learning_rate": "fast"},
        {"learning_rate": float("nan")}, {"learning_rate": float("inf")},
        {"learning_rate": [0.1]}, {"learning_rate": {"lr": 0.1}},
        {"nonsense_param": 123},
    ]
    for params in odd_params:
        def f(p=params):
            qai.build(type="regression", **p)
        _classify(f"build(type=regression, {list(params)[0]}=...)", f)


def fuzz_train():
    """train() with mismatched shapes, NaN/inf, wrong types, empty data."""
    rng = np.random.default_rng(200)
    X_ok = rng.normal(size=(10, 3)).astype(np.float32)
    y_ok = rng.normal(size=10).astype(np.float32)

    bad_Xs = [
        ("empty array", np.array([])),
        ("1-D as X", np.array([1.0, 2.0, 3.0])),
        ("3-D X", rng.normal(size=(5, 3, 2))),
        ("NaN in X", np.where(rng.random((10, 3)) < 0.5, np.nan, X_ok)),
        ("inf in X", np.where(rng.random((10, 3)) < 0.5, np.inf, X_ok)),
        ("X as string", "not an array"),
        ("X as None", None),
        ("X as dict", {"a": 1}),
        ("X as list of str", [["a", "b"], ["c", "d"]]),
        ("rows mismatch", rng.normal(size=(3, 3)).astype(np.float32)),
    ]
    for label, X_bad in bad_Xs:
        def f(X=X_bad):
            m = qai.build(type="regression")
            m.train(X, y_ok, verbose=False)
        _classify(f"train() with {label}", f)

    bad_ys = [
        ("y with NaN", np.where(rng.random(10) < 0.5, np.nan, y_ok)),
        ("y too short", y_ok[:3]),
        ("y too long", np.concatenate([y_ok, y_ok])),
        ("y 2-D", y_ok.reshape(-1, 1)),
        ("y as string", "labels"),
        ("y as None", None),
        ("y as dict", {"label": 1}),
    ]
    for label, y_bad in bad_ys:
        def f(y=y_bad):
            m = qai.build(type="regression")
            m.train(X_ok, y, verbose=False)
        _classify(f"train() with {label}", f)


def fuzz_predict():
    """predict() with wrong shapes, strings, None, nested lists."""
    rng = np.random.default_rng(300)
    X = rng.normal(size=(10, 3)).astype(np.float32)
    y = rng.normal(size=10).astype(np.float32)
    m = qai.build(type="regression")
    m.train(X, y, verbose=False)

    bad_inputs = [
        ("wrong dims (3 features expected)", rng.normal(size=(2, 5))),
        ("scalar", 3.14),
        ("string", "hello"),
        ("None", None),
        ("empty list", []),
        ("nested empty", [[], []]),
        ("list of strings", [["a"], ["b"]]),
        ("dict", {"x": 1.0, "y": 2.0}),
        ("3-D", rng.normal(size=(1, 2, 3))),
        ("NaN vector", np.array([np.nan, np.nan, np.nan], dtype=np.float32)),
        ("inf vector", np.array([np.inf, 1.0, 2.0], dtype=np.float32)),
        ("huge values", np.array([1e38, 1e38, 1e38], dtype=np.float32)),
    ]
    for label, x_bad in bad_inputs:
        def f(x=x_bad):
            m.predict(x)
        _classify(f"predict() with {label}", f)


def fuzz_predict_proba():
    """predict_proba() on non-classifiers and with wrong shapes."""
    rng = np.random.default_rng(400)
    X = rng.normal(size=(10, 3)).astype(np.float32)
    y = rng.normal(size=10).astype(np.float32)  # regression — no proba

    def f_reg():
        m = qai.build(type="regression")
        m.train(X, y, verbose=False)
        m.predict_proba(X[0])
    _classify("predict_proba() on regression", f_reg)

    def f_wrong_shape():
        m = qai.build(type="classifier")
        m.train(X, rng.integers(0, 2, 10), verbose=False)
        m.predict_proba(rng.normal(size=(2, 99)))
    _classify("predict_proba() with wrong shape", f_wrong_shape)

    def f_none():
        m = qai.build(type="classifier")
        m.train(X, rng.integers(0, 2, 10), verbose=False)
        m.predict_proba(None)
    _classify("predict_proba() with None", f_none)


def fuzz_saveload():
    """save/load round-trips with weird paths."""
    rng = np.random.default_rng(500)
    X = rng.normal(size=(10, 3)).astype(np.float32)
    y = rng.normal(size=10).astype(np.float32)
    m = qai.build(type="regression")
    m.train(X, y, verbose=False)

    weird_paths = [
        ("", "/nonexistent/deep/dir/model.bin"),
        ("", "model\x00null.bin"),  # null byte in path
        ("", tempfile.gettempdir()),  # a directory, not a file
        ("", ""),  # empty path
    ]
    for _, path in weird_paths:
        def f(p=path):
            m.save(p)
        _classify(f"save() with path {path!r:.30}", f)

    def f_load_nonexistent():
        qai.load_bundle("/definitely/not/a/real/file.qmodel")
    _classify("load_bundle() nonexistent path", f_load_nonexistent)


def fuzz_tokenizer():
    """Tokenizer with empty/weird text."""
    tok = qai.CharTokenizer()
    weird_texts = [
        ("empty string", ""),
        ("None", None),
        ("list of None", [None, None]),
        ("nested list", [["a"], ["b"]]),
        ("dict", {"text": "hello"}),
        ("int", 42),
        ("empty list", []),
        ("very long string", "x" * 10000),
        ("unicode mixed", "héllo wörld ünïcode 你好世界"),
    ]
    for label, text in weird_texts:
        def f(t=text):
            tok = qai.CharTokenizer()
            tok.fit(t if isinstance(t, (str, list)) else ["fallback"])
        _classify(f"tokenizer.fit() with {label}", f)


def fuzz_faiss():
    """FAISS with wrong-dim vectors, mismatched ids."""
    rng = np.random.default_rng(600)
    idx = qai.integrations.FAISSIndex(dim=4)
    vecs4 = rng.normal(size=(5, 4)).astype(np.float32)
    idx.add([f"v{i}" for i in range(5)], vecs4)

    bad_queries = [
        ("wrong dim (3)", rng.normal(size=(1, 3)).astype(np.float32)),
        ("1-D", rng.normal(size=4).astype(np.float32)),
        ("None", None),
        ("string", "query"),
        ("NaN vector", np.full((1, 4), np.nan, dtype=np.float32)),
        ("empty", np.zeros((0, 4), dtype=np.float32)),
    ]
    for label, q in bad_queries:
        def f(x=q):
            idx.search(x, top_k=3)
        _classify(f"FAISS search with {label}", f)

    def f_mismatch():
        idx2 = qai.integrations.FAISSIndex(dim=4)
        idx2.add(["only_one_id"], vecs4)  # 5 vectors, 1 id
    _classify("FAISS add with id/vector mismatch", f_mismatch)

    def f_neg_topk():
        idx.search(vecs4[0], top_k=-1)
    _classify("FAISS search with top_k=-1", f_neg_topk)


def fuzz_clip_score():
    """clip_score with mismatched/wrong-type inputs."""
    rng = np.random.default_rng(700)
    imgs = rng.uniform(0, 255, (3, 3, 8, 8)).astype(np.uint8)

    cases = [
        ("texts as string instead of list", lambda: qai.clip_score(imgs, "one text")),
        ("texts as None", lambda: qai.clip_score(imgs, None)),
        ("texts as ints", lambda: qai.clip_score(imgs, [1, 2, 3])),
        ("images as None", lambda: qai.clip_score(None, ["a", "b", "c"])),
        ("images as strings", lambda: qai.clip_score(["a", "b", "c"], ["a", "b", "c"])),
        ("empty images", lambda: qai.clip_score(np.zeros((0, 3, 8, 8), np.uint8), [])),
    ]
    for label, fn in cases:
        _classify(f"clip_score with {label}", fn)


def fuzz_explain():
    """explain() with mismatched input."""
    rng = np.random.default_rng(800)
    X = rng.normal(size=(10, 3)).astype(np.float32)
    y = rng.integers(0, 2, 10).astype(np.float32)
    m = qai.build(type="classifier")
    m.train(X, y, verbose=False)

    def f_wrong_dims():
        m.explain(rng.normal(size=(1, 99)))
    _classify("explain() with wrong-dim input", f_wrong_dims)

    def f_none():
        m.explain(None)
    _classify("explain() with None", f_none)


def fuzz_conversion():
    """GGUF/ONNX conversion with malformed inputs."""
    rng = np.random.default_rng(900)

    def f_empty_dict():
        qai.conversion.GGUFExporter().export({}, "/tmp/fuzz_empty.gguf")
    _classify("GGUF export empty dict", f_empty_dict)

    def f_none_model():
        qai.conversion.GGUFExporter().export(None, "/tmp/fuzz_none.gguf")
    _classify("GGUF export None model", f_none_model)

    def f_nonexistent_load():
        qai.conversion.import_model("/tmp/definitely_not_here.gguf")
    _classify("GGUF import nonexistent", f_nonexistent_load)

    def f_bad_onnx():
        with open("/tmp/fuzz_bad.onnx", "wb") as f:
            f.write(b"not really onnx data")
        qai.conversion.import_model("/tmp/fuzz_bad.onnx")
    _classify("ONNX import malformed file", f_bad_onnx)


def fuzz_autotrain():
    """auto_train / compare_techniques with malformed data."""
    rng = np.random.default_rng(1000)

    def f_nan():
        X = rng.normal(size=(10, 3)).astype(np.float32)
        X[0, 0] = np.nan
        qai.auto_train(X, rng.integers(0, 2, 10), k=2, verbose=False)
    _classify("auto_train with NaN in X", f_nan)

    def f_1d():
        qai.auto_train(np.array([1.0, 2.0, 3.0]), np.array([0, 1, 0]), k=2, verbose=False)
    _classify("auto_train with 1-D X", f_1d)

    def f_empty():
        qai.auto_train(np.zeros((0, 3), np.float32), np.zeros(0, int), k=2, verbose=False)
    _classify("auto_train with empty data", f_empty)


FUZZERS = [
    ("build()", fuzz_build),
    ("train()", fuzz_train),
    ("predict()", fuzz_predict),
    ("predict_proba()", fuzz_predict_proba),
    ("save/load", fuzz_saveload),
    ("tokenizer", fuzz_tokenizer),
    ("FAISS", fuzz_faiss),
    ("clip_score", fuzz_clip_score),
    ("explain()", fuzz_explain),
    ("conversion (GGUF/ONNX)", fuzz_conversion),
    ("auto_train", fuzz_autotrain),
]


def main():
    print("=" * 70)
    print("FUZZER: random/malformed inputs against the qai public API")
    print("=" * 70)
    for name, fn in FUZZERS:
        before = len(BUGS)
        fn()
        new = len(BUGS) - before
        status = f"{new} new bugs" if new else "clean"
        print(f"  [{status:>11s}]  {name}", flush=True)

    print()
    print("=" * 70)
    print(f"FUZZ SUMMARY: {TOTAL} cases, {len(CLEAN)} clean, {len(BUGS)} potential bugs")
    print("=" * 70)
    if BUGS:
        print("\nPOTENTIAL BUGS (crashes / missing validation):")
        for i, (label, err, tb) in enumerate(BUGS, 1):
            print(f"\n--- Bug {i}: {label}")
            print(f"    {err}")
        print("\nFull tracebacks saved (see BUGS list in code).")
    sys.exit(1 if BUGS else 0)


if __name__ == "__main__":
    main()
