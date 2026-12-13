"""Tests for the runtime import hinges (focus-list item 6, v1.8.13).

import_model() now returns predict-wrappers for tflite / openvino /
tensorrt. Two layers of tests:

1. REAL error surfaces -- in any environment lacking the runtimes,
   import_model(..., format=...) must raise an ImportError with an honest
   [WHAT]/[WHY]/[FIX] message (tests skip cleanly where a runtime exists).
2. API-CONTRACT fakes -- the happy paths are verified against fake modules
   that reproduce each runtime's DOCUMENTED API (tensorflow.lite.Interpreter,
   openvino Core/compile_model/infer, tensorrt binding APIs, pycuda driver).
   This tests qai's wrapper logic (buffer flow, batch handling, output
   normalisation), not the runtimes; the sandbox that authored these tests
   has none of the three installed. Environments with the real runtimes
   exercise the identical code paths.
"""
import sys
import types

import numpy as np
import pytest

import qai
from qai import conversion
from qai.conversion import (TFLiteModel, OpenVINOModel, TensorRTModel,
                            import_model, _run_converted_file)


def _runtime_missing(name):
    try:
        __import__(name)
        return False
    except ImportError:
        return True


# =====================================================================
# 1. Real error surfaces (no runtimes in this sandbox)
# =====================================================================

@pytest.mark.skipif(not (_runtime_missing("tensorflow")
                        and _runtime_missing("tflite_runtime")),
                    reason="a TFLite runtime is installed")
def test_tflite_missing_runtime_import_error(tmp_path):
    p = tmp_path / "m.tflite"
    p.write_bytes(b"\x00" * 16)
    with pytest.raises(ImportError, match=r"(?s)WHAT.*WHY.*FIX"):
        import_model(str(p), format="tflite")


@pytest.mark.skipif(not (_runtime_missing("tensorflow")
                        and _runtime_missing("tflite_runtime")),
                    reason="a TFLite runtime is installed")
def test_tflite_error_names_both_runtimes(tmp_path):
    p = tmp_path / "m.tflite"
    p.write_bytes(b"\x00" * 16)
    with pytest.raises(ImportError) as ei:
        import_model(str(p), format="tflite")
    assert "tflite-runtime" in str(ei.value)


@pytest.mark.skipif(not _runtime_missing("openvino"),
                    reason="openvino is installed")
def test_openvino_missing_runtime_import_error(tmp_path):
    p = tmp_path / "m.xml"
    p.write_text("<net/>")
    with pytest.raises(ImportError, match=r"(?s)WHAT.*WHY.*FIX"):
        import_model(str(p), format="openvino")


@pytest.mark.skipif(not _runtime_missing("tensorrt"),
                    reason="tensorrt is installed")
def test_tensorrt_missing_runtime_import_error(tmp_path):
    p = tmp_path / "m.engine"
    p.write_bytes(b"\x00" * 16)
    with pytest.raises(ImportError, match=r"(?s)WHAT.*WHY.*FIX"):
        import_model(str(p), format="tensorrt")


def test_missing_file_checked_before_runtime(tmp_path):
    # A non-existent path fails with FileNotFoundError regardless of which
    # runtimes are installed.
    with pytest.raises(FileNotFoundError):
        import_model(str(tmp_path / "nope.tflite"), format="tflite")


# =====================================================================
# 2. Fake-module API-contract tests -- TFLite
# =====================================================================

class _FakeTFLiteInterpreter:
    """Reproduces the documented tensorflow.lite.Interpreter contract.

    The fake model computes x @ W + b so tests can assert on real numbers.
    """

    def __init__(self, model_path="m.tflite", *,
                 in_shape=(1, 4), out_shape=(1, 3), n_inputs=1, n_outputs=1):
        if not model_path.endswith(".tflite"):
            raise ValueError("model_path must be a .tflite file")
        self.rng = np.random.default_rng(11)
        self.W = self.rng.normal(size=(in_shape[-1], out_shape[-1])).astype(np.float32)
        self.b = self.rng.normal(size=out_shape[-1]).astype(np.float32)
        self._tensors = {}
        self._input_details = [
            {"index": 10 * i, "shape": list(in_shape), "dtype": np.float32}
            for i in range(n_inputs)
        ]
        self._output_details = [
            {"index": 100 + 10 * i, "shape": list(out_shape), "dtype": np.float32}
            for i in range(n_outputs)
        ]
        self.allocated = False
        self.invoked = 0

    def allocate_tensors(self):
        self.allocated = True

    def get_input_details(self):
        return self._input_details

    def get_output_details(self):
        return self._output_details

    def set_tensor(self, index, value):
        self._tensors[index] = np.asarray(value)

    def invoke(self):
        self.invoked += 1
        x = self._tensors[self._input_details[0]["index"]]
        self._tensors[self._output_details[0]["index"]] = x @ self.W + self.b

    def get_tensor(self, index):
        return self._tensors[index]


@pytest.fixture
def fake_tflite(tmp_path, monkeypatch):
    """Install a fake tensorflow exposing Interpreter; return the interp."""
    interp = _FakeTFLiteInterpreter()
    tf = types.ModuleType("tensorflow")
    tf.lite = types.SimpleNamespace(
        Interpreter=lambda model_path: interp)
    monkeypatch.setitem(sys.modules, "tensorflow", tf)
    (tmp_path / "m.tflite").write_bytes(b"fake")
    return interp


def test_tflite_predict_computes_forward_pass(fake_tflite, tmp_path):
    m = TFLiteModel(str(tmp_path / "m.tflite"))
    assert isinstance(m, TFLiteModel)
    x = np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32)
    out = m.predict(x)
    np.testing.assert_allclose(out, x @ fake_tflite.W + fake_tflite.b,
                               rtol=1e-5)
    assert fake_tflite.allocated and fake_tflite.invoked == 1


def test_tflite_batch_dim_added_automatically(fake_tflite, tmp_path):
    # Docstring promise: pass a flat vector for a (1, d) input.
    m = TFLiteModel(str(tmp_path / "m.tflite"))
    out = m.predict(np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32))
    assert out.shape == (1, 3)


def test_tflite_shape_mismatch_raises_value_error(fake_tflite, tmp_path):
    m = TFLiteModel(str(tmp_path / "m.tflite"))
    with pytest.raises(ValueError, match="shape mismatch"):
        m.predict(np.zeros((7, 7), dtype=np.float32))


def test_tflite_multi_input_requires_list(tmp_path, monkeypatch):
    interp = _FakeTFLiteInterpreter(n_inputs=2)
    tf = types.ModuleType("tensorflow")
    tf.lite = types.SimpleNamespace(
        Interpreter=lambda model_path: interp)
    monkeypatch.setitem(sys.modules, "tensorflow", tf)
    (tmp_path / "m2.tflite").write_bytes(b"fake")
    m = TFLiteModel(str(tmp_path / "m2.tflite"))
    with pytest.raises(ValueError, match="2 inputs"):
        m.predict(np.zeros((1, 4), dtype=np.float32))


def test_tflite_call_alias_repr_input_shape(fake_tflite, tmp_path):
    m = TFLiteModel(str(tmp_path / "m.tflite"))
    x = np.ones((1, 4), dtype=np.float32)
    np.testing.assert_allclose(m(x), m.predict(x))
    assert m.input_shape == (1, 4)
    assert "TFLiteModel" in repr(m) and "tensorflow" in repr(m)


def test_tflite_import_model_returns_wrapper(fake_tflite, tmp_path):
    loaded = import_model(str(tmp_path / "m.tflite"), format="tflite")
    assert isinstance(loaded, TFLiteModel)
    assert loaded.predict(np.ones((1, 4), dtype=np.float32)).shape == (1, 3)


# =====================================================================
# 3. Fake-module API-contract tests -- OpenVINO
# =====================================================================

class _FakeOVPort:
    def __init__(self, name, shape):
        self._name = name
        self.shape = shape

    def get_any_name(self):
        return self._name


class _FakeOVCompiled:
    def __init__(self, model, device):
        self.model = model
        self.device = device
        self.inputs = model["inputs"]
        self.outputs = model["outputs"]
        self.rng = np.random.default_rng(7)
        self.W = self.rng.normal(size=(self.inputs[0].shape[-1],
                                       self.outputs[0].shape[-1])).astype(np.float32)

    def create_infer_request(self):
        compiled = self

        class _Req:
            def infer(self, feeds):
                compiled.last_feeds = feeds
                arr = np.asarray(feeds[compiled.inputs[0].get_any_name()])
                return {compiled.outputs[0].get_any_name(): arr @ compiled.W}
        return _Req()


class _FakeOVCore:
    def __init__(self, model):
        self._model = model

    def read_model(self, path):
        if not str(path).endswith(".xml"):
            raise ValueError("expected .xml")
        return self._model

    def compile_model(self, model, device):
        self.last_device = device
        return _FakeOVCompiled(model, device)


@pytest.fixture
def fake_openvino():
    model = {
        "inputs": [_FakeOVPort("in0", [1, 4])],
        "outputs": [_FakeOVPort("out0", [1, 3])],
    }
    core = _FakeOVCore(model)
    ov = types.ModuleType("openvino")
    ov.Core = lambda: core
    return core


def _install_ov(monkeypatch, core):
    ov = types.ModuleType("openvino")
    ov.Core = lambda: core
    monkeypatch.setitem(sys.modules, "openvino", ov)


def test_openvino_predict_single_input(fake_openvino, tmp_path, monkeypatch):
    _install_ov(monkeypatch, fake_openvino)
    p = tmp_path / "m.xml"
    p.write_text("<net/>")
    m = OpenVINOModel(str(p))
    x = np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32)
    out = m.predict(x)
    assert out.shape == (1, 3)
    np.testing.assert_allclose(out, x @ m.compiled.W, rtol=1e-5)
    assert m.device == "CPU" and fake_openvino.last_device == "CPU"
    assert m.input_shape == (1, 4)


def test_openvino_device_passthrough(fake_openvino, tmp_path, monkeypatch):
    _install_ov(monkeypatch, fake_openvino)
    p = tmp_path / "m.xml"
    p.write_text("<net/>")
    loaded = import_model(str(p), format="openvino", device="GPU")
    assert isinstance(loaded, OpenVINOModel)
    assert loaded.device == "GPU" and fake_openvino.last_device == "GPU"


def test_openvino_multi_input_list_form(tmp_path, monkeypatch):
    model = {
        "inputs": [_FakeOVPort("in0", [1, 4]), _FakeOVPort("in1", [1, 4])],
        "outputs": [_FakeOVPort("out0", [1, 3])],
    }
    _install_ov(monkeypatch, _FakeOVCore(model))
    p = tmp_path / "m.xml"
    p.write_text("<net/>")
    m = OpenVINOModel(str(p))
    out = m.predict([np.ones((1, 4)), np.ones((1, 4))])
    assert out.shape == (1, 3)


def test_openvino_multi_input_rejects_raw_array(tmp_path, monkeypatch):
    model = {
        "inputs": [_FakeOVPort("in0", [1, 4]), _FakeOVPort("in1", [1, 4])],
        "outputs": [_FakeOVPort("out0", [1, 3])],
    }
    _install_ov(monkeypatch, _FakeOVCore(model))
    p = tmp_path / "m.xml"
    p.write_text("<net/>")
    m = OpenVINOModel(str(p))
    with pytest.raises(ValueError, match="2 inputs"):
        m.predict(np.ones((1, 4)))


# =====================================================================
# 4. Fake-module API-contract tests -- TensorRT
# =====================================================================

class _FakeCudaBuffer:
    """Fake pycuda DeviceAllocation: int() yields a unique pointer id,
    and _PTR_REGISTRY maps ids back to buffers (the fake kernel needs it)."""

    _NEXT = [1000]
    _REGISTRY = {}

    def __init__(self, nbytes):
        self.nbytes = nbytes
        self.host = None  # what memcpy_htod deposited
        _FakeCudaBuffer._NEXT[0] += 1
        self._ptr = _FakeCudaBuffer._NEXT[0]
        _FakeCudaBuffer._REGISTRY[self._ptr] = self

    def __int__(self):
        return self._ptr


class _FakeCudaDriver:
    def __init__(self):
        self.htod = []
        self.dtoh = []

    def mem_alloc(self, nbytes):
        return _FakeCudaBuffer(nbytes)

    def memcpy_htod(self, buf, arr):
        buf.host = np.array(arr)  # copy
        self.htod.append(buf)

    def memcpy_dtoh(self, out, buf):
        out[...] = buf.host
        self.dtoh.append(buf)


TRT_W = np.array([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0],
                  [0.0, 0.0, 3.0], [1.0, 1.0, 1.0]], dtype=np.float32)


def _make_trt8():
    """Fake tensorrt (TRT 8 binding API) + pycuda per documented contract."""
    driver = _FakeCudaDriver()

    class _Ctx:
        def __init__(self):
            self.executed = 0

        def get_binding_shape(self, name):
            return [1, 4] if name == "input" else [1, 3]

        def execute_v2(self, ptr_list):
            self.executed += 1
            reg = _FakeCudaBuffer._REGISTRY
            in_buf = reg[ptr_list[0]]
            out_buf = reg[ptr_list[1]]
            out_buf.host = (in_buf.host @ TRT_W).astype(np.float32)

    class _Engine:
        num_bindings = 2

        def get_binding_name(self, i):
            return "input" if i == 0 else "output"

        def binding_is_input(self, i):
            return i == 0

        def get_binding_shape(self, i):
            return [1, 4] if i == 0 else [1, 3]

        def get_binding_dtype(self, i):
            return "float32"

        def create_execution_context(self):
            self.ctx = _Ctx()
            return self.ctx

    class _Runtime:
        def __init__(self, logger):
            pass

        def deserialize_cuda_engine(self, blob):
            if blob != b"FAKE-ENGINE":
                return None
            self.engine = _Engine()
            return self.engine

    class _FakeTrtLogger:
        WARNING = 1

        def __init__(self, level=None):
            self.level = level

    trt = types.ModuleType("tensorrt")
    trt.Logger = _FakeTrtLogger
    trt.Runtime = _Runtime
    trt.nptype = lambda dt: np.float32
    pycuda = types.ModuleType("pycuda")
    pycuda.driver = driver
    pycuda.autoinit = types.ModuleType("pycuda.autoinit")
    return trt, pycuda, driver


def _install_pycuda(monkeypatch, pycuda):
    monkeypatch.setitem(sys.modules, "pycuda", pycuda)
    monkeypatch.setitem(sys.modules, "pycuda.driver", pycuda.driver)
    monkeypatch.setitem(sys.modules, "pycuda.autoinit",
                        types.ModuleType("pycuda.autoinit"))


def _install_trt8(monkeypatch):
    trt, pycuda, driver = _make_trt8()
    monkeypatch.setitem(sys.modules, "tensorrt", trt)
    _install_pycuda(monkeypatch, pycuda)
    return driver


def test_trt_predict_runs_engine(tmp_path, monkeypatch):
    driver = _install_trt8(monkeypatch)
    p = tmp_path / "m.engine"
    p.write_bytes(b"FAKE-ENGINE")
    m = TensorRTModel(str(p))
    x = np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32)
    out = m.predict(x)
    np.testing.assert_allclose(out, x @ TRT_W, rtol=1e-5)
    assert m.context.executed == 1
    assert len(driver.htod) == 1 and len(driver.dtoh) == 1
    assert m.input_shape == (1, 4)
    assert "TensorRTModel" in repr(m)


def test_trt_undecryptable_engine_raises(tmp_path, monkeypatch):
    _install_trt8(monkeypatch)
    p = tmp_path / "bad.engine"
    p.write_bytes(b"garbage")
    with pytest.raises(RuntimeError, match="deserialize"):
        TensorRTModel(str(p))


def test_trt_pycuda_missing_import_error(tmp_path, monkeypatch):
    trt, pycuda, _ = _make_trt8()
    monkeypatch.setitem(sys.modules, "tensorrt", trt)
    monkeypatch.setitem(sys.modules, "pycuda", None)
    monkeypatch.setitem(sys.modules, "pycuda.driver", None)
    monkeypatch.setitem(sys.modules, "pycuda.autoinit", None)
    p = tmp_path / "m.engine"
    p.write_bytes(b"FAKE-ENGINE")
    with pytest.raises(ImportError, match=r"(?s)WHAT.*WHY.*FIX.*pycuda"):
        TensorRTModel(str(p))


def test_trt_import_model_returns_wrapper(tmp_path, monkeypatch):
    _install_trt8(monkeypatch)
    p = tmp_path / "m.engine"
    p.write_bytes(b"FAKE-ENGINE")
    loaded = import_model(str(p), format="tensorrt")
    assert isinstance(loaded, TensorRTModel)


def test_trt_new_api_predict(tmp_path, monkeypatch):
    """The TRT 9/10 tensor-name API branch (no num_bindings attribute)."""
    driver = _FakeCudaDriver()
    W = np.eye(3, 4).T.astype(np.float32)  # (4, 3)

    class _Mode:
        name = "INPUT"

    class _Ctx:
        def get_tensor_shape(self, name):
            return [1, 4] if name == "in" else [1, 3]

        def set_tensor_address(self, name, ptr):
            self._addrs = getattr(self, "_addrs", {})
            self._addrs[name] = ptr

        def execute_async_v3(self):
            reg = _FakeCudaBuffer._REGISTRY
            in_buf = reg[self._addrs["in"]]
            out_buf = reg[self._addrs["out"]]
            out_buf.host = (in_buf.host @ W).astype(np.float32)

    class _Engine:
        num_io_tensors = 2

        def get_tensor_name(self, i):
            return "in" if i == 0 else "out"

        def get_tensor_mode(self, name):
            return (_Mode() if name == "in"
                    else types.SimpleNamespace(name="OUTPUT"))

        def get_tensor_shape(self, name):
            return [1, 4] if name == "in" else [1, 3]

        def get_tensor_dtype(self, name):
            return "f32"

        def create_execution_context(self):
            return _Ctx()

    class _Runtime:
        def __init__(self, logger):
            pass

        def deserialize_cuda_engine(self, blob):
            return _Engine()

    class _FakeTrtLogger2:
        WARNING = 1

        def __init__(self, level=None):
            self.level = level

    trt = types.ModuleType("tensorrt")
    trt.Logger = _FakeTrtLogger2
    trt.Runtime = _Runtime
    trt.nptype = lambda dt: np.float32
    pycuda = types.ModuleType("pycuda")
    pycuda.driver = driver
    pycuda.autoinit = types.ModuleType("pycuda.autoinit")
    monkeypatch.setitem(sys.modules, "tensorrt", trt)
    _install_pycuda(monkeypatch, pycuda)

    p = tmp_path / "new.engine"
    p.write_bytes(b"x")
    m = TensorRTModel(str(p))
    x = np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32)
    np.testing.assert_allclose(m.predict(x), x @ W, rtol=1e-5)


# =====================================================================
# 5. compare() dispatch + one-implementation source checks
# =====================================================================

def test_run_converted_file_uses_wrapper_predict(tmp_path):
    p = tmp_path / "m.tflite"
    p.write_bytes(b"x")
    fake = types.SimpleNamespace(
        predict=lambda x: np.array([[1.0, 2.0, 3.0]]))
    vec = _run_converted_file(str(p), "tflite", np.zeros((1, 4)),
                              loaded=fake)
    np.testing.assert_allclose(vec, [1.0, 2.0, 3.0])


def test_import_model_has_no_notimplemented_tail():
    src = open(conversion.__file__).read()
    assert "import_model for format" not in src, (
        "import_model grew back its NotImplementedError tail")


def test_wrapper_classes_defined_once():
    import subprocess
    from pathlib import Path
    repo = Path(conversion.__file__).parent.parent
    out = subprocess.run(
        ["grep", "-rn",
         "-e", "class TFLiteModel", "-e", "class OpenVINOModel",
         "-e", "class TensorRTModel",
         "qai/"],
        capture_output=True, text=True, cwd=str(repo)).stdout
    assert out.count("class TFLiteModel") == 1
    assert out.count("class OpenVINOModel") == 1
    assert out.count("class TensorRTModel") == 1


def test_top_level_exports():
    assert qai.TFLiteModel is TFLiteModel
    assert qai.OpenVINOModel is OpenVINOModel
    assert qai.TensorRTModel is TensorRTModel


if __name__ == "__main__":
    import unittest
    unittest.main()
