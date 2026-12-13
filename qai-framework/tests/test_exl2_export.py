"""Tests for the exllamav2-backed save_exl2 (focus-list item 11, v1.8.13).

EXL2 creation is orchestrated through exllamav2's own official convert.py
(there is no pip-stable writer API), so these tests verify:

- the honest error ladder (library missing -> ImportError; bad source ->
  TypeError; converter not found -> FileNotFoundError) -- the ImportError
  case also lives in tests/test_gguf_formats.py from v1.8.9;
- the subprocess orchestration itself, using a REAL tiny convert.py
  script that records its argv, honours the documented -i/-o/-cf/-b
  flags, and writes real output files -- this exercises qai's command
  construction, failure propagation, and output verification end to end.

The sandbox that authored these tests has no exllamav2 and no GPU; the
fake library module is injected to pass the dependency check, exactly
like the documented contract of the real package (import succeeds).
"""
import sys
import types

import pytest

from qai.quantization import save_exl2


# A real convert.py stand-in: records argv, honours -i/-o/-cf/-b, and
# writes output.safetensors + config.json into the -cf directory.
GOOD_CONVERT = '''\
import json, os, sys

argv = sys.argv[1:]
def flag(name):
    return argv[argv.index(name) + 1]

with open(os.path.join(flag("-cf"), "argv.json"), "w") as f:
    json.dump(argv, f)

src = flag("-i")
if not os.path.isfile(os.path.join(src, "config.json")):
    print("source has no config.json", file=sys.stderr)
    sys.exit(1)

out = flag("-cf")
os.makedirs(out, exist_ok=True)
with open(os.path.join(out, "output.safetensors"), "wb") as f:
    f.write(b"EXL2-payload")
with open(os.path.join(out, "config.json"), "w") as f:
    json.dump({"bpw": float(flag("-b"))}, f)
print("conversion done")
'''

FAILING_CONVERT = '''\
import sys
print("boom: calibration failed", file=sys.stderr)
sys.exit(3)
'''

EMPTY_SUCCESS_CONVERT = '''\
import sys
print("pretend success, write nothing")
'''


@pytest.fixture
def fake_exllamav2(monkeypatch):
    """Make `import exllamav2` succeed, like the real package would."""
    mod = types.ModuleType("exllamav2")
    monkeypatch.setitem(sys.modules, "exllamav2", mod)
    monkeypatch.delenv("EXLLAMAV2_REPO", raising=False)
    return mod


@pytest.fixture
def hf_source(tmp_path):
    d = tmp_path / "hf_model"
    d.mkdir()
    (d / "config.json").write_text('{"arch": "llama"}')
    (d / "model.safetensors").write_bytes(b"weights")
    (d / "tokenizer.json").write_text("{}")
    return d


@pytest.fixture
def repo(tmp_path):
    r = tmp_path / "exllamav2_repo"
    r.mkdir()
    return r


def _write_convert(repo, body):
    (repo / "convert.py").write_text(body)


# =====================================================================
# Error ladder
# =====================================================================

def test_library_missing_import_error(tmp_path):
    # Also covered in test_gguf_formats.py since v1.8.9; kept here for the
    # full ladder in one place.
    with pytest.raises(ImportError, match=r"(?s)WHAT.*WHY.*FIX.*save_gguf"):
        save_exl2({}, str(tmp_path / "out"))


def test_non_directory_source_type_error(fake_exllamav2, tmp_path):
    with pytest.raises(TypeError, match=r"(?s)WHAT.*WHY.*FIX"):
        save_exl2({}, str(tmp_path / "out"))


def test_directory_without_config_json_type_error(fake_exllamav2, tmp_path):
    d = tmp_path / "not_hf"
    d.mkdir()
    (d / "random.txt").write_text("nope")
    with pytest.raises(TypeError, match=r"(?s)WHAT.*WHY.*FIX"):
        save_exl2(str(d), str(tmp_path / "out"))


def test_converter_not_found_file_not_found(fake_exllamav2, hf_source,
                                            tmp_path):
    with pytest.raises(FileNotFoundError, match=r"(?s)WHAT.*WHY.*FIX"):
        save_exl2(str(hf_source), str(tmp_path / "out"))


# =====================================================================
# Orchestration with a real convert.py stand-in
# =====================================================================

def test_successful_conversion(fake_exllamav2, hf_source, repo, tmp_path):
    _write_convert(repo, GOOD_CONVERT)
    out = tmp_path / "out"
    ret = save_exl2(str(hf_source), str(out), 4.0,
                    exllamav2_repo=str(repo))
    assert ret == str(out)
    # Output really written and verified.
    assert (out / "output.safetensors").read_bytes() == b"EXL2-payload"
    assert (out / "config.json").is_file()
    # Documented flags forwarded.
    import json
    argv = json.loads((out / "argv.json").read_text())
    assert argv[argv.index("-i") + 1] == str(hf_source)
    assert argv[argv.index("-cf") + 1] == str(out)
    assert argv[argv.index("-b") + 1] == "4.0"
    assert "-o" in argv  # scratch dir flag
    # Scratch dir cleaned up.
    assert not (tmp_path / "out.work").exists()


def test_env_var_repo_location(fake_exllamav2, hf_source, repo, tmp_path,
                               monkeypatch):
    _write_convert(repo, GOOD_CONVERT)
    monkeypatch.setenv("EXLLAMAV2_REPO", str(repo))
    ret = save_exl2(str(hf_source), str(tmp_path / "out2"))
    assert ret == str(tmp_path / "out2")
    assert (tmp_path / "out2" / "output.safetensors").is_file()


def test_exl2_suffix_path_treated_as_directory(fake_exllamav2, hf_source,
                                               repo, tmp_path):
    _write_convert(repo, GOOD_CONVERT)
    out = tmp_path / "model.exl2"
    save_exl2(str(hf_source), str(out), 3.5, exllamav2_repo=str(repo))
    assert out.is_dir()
    assert (out / "output.safetensors").is_file()


def test_converter_failure_raises_with_stderr(fake_exllamav2, hf_source,
                                              repo, tmp_path):
    _write_convert(repo, FAILING_CONVERT)
    with pytest.raises(RuntimeError, match=r"boom: calibration failed"):
        save_exl2(str(hf_source), str(tmp_path / "out"),
                  exllamav2_repo=str(repo))
    # Scratch dir cleaned up even on failure.
    assert not (tmp_path / "out.work").exists()


def test_converter_silent_success_without_output_refused(
        fake_exllamav2, hf_source, repo, tmp_path):
    # convert.py exits 0 but writes nothing: qai must not claim success.
    _write_convert(repo, EMPTY_SUCCESS_CONVERT)
    with pytest.raises(RuntimeError, match="no .safetensors output"):
        save_exl2(str(hf_source), str(tmp_path / "out"),
                  exllamav2_repo=str(repo))


def test_extra_args_forwarded(fake_exllamav2, hf_source, repo, tmp_path):
    _write_convert(repo, GOOD_CONVERT)
    out = tmp_path / "out3"
    save_exl2(str(hf_source), str(out), 4.0,
              exllamav2_repo=str(repo), extra_args=["--keep-identity"])
    import json
    argv = json.loads((out / "argv.json").read_text())
    assert "--keep-identity" in argv


def test_bits_per_weight_forwarded(fake_exllamav2, hf_source, repo, tmp_path):
    _write_convert(repo, GOOD_CONVERT)
    out = tmp_path / "out4"
    save_exl2(str(hf_source), str(out), 2.75, exllamav2_repo=str(repo))
    import json
    assert json.loads((out / "config.json").read_text())["bpw"] == 2.75


# =====================================================================
# One-implementation discipline
# =====================================================================

def test_no_counterfeit_writer_came_back():
    import inspect
    from qai import quantization
    src = inspect.getsource(quantization)
    # The old counterfeit path (GGUF magic under an EXL2 name) must stay
    # gone; the writer must orchestrate the official converter.
    assert "GGUF_MAGIC" not in src
    assert "convert.py" in src


if __name__ == "__main__":
    import unittest
    unittest.main()
