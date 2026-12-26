# SPDX-License-Identifier: Apache-2.0
"""The C library (onnxsim_c) built with ONNXSIM_RUNTIME_ORT=ON, called through
ctypes. Such a build contains and links no ONNX Runtime; it opens the shared
library that ONNXSIM_ORT_LIBRARY names, here the one of the pip package.

Set ONNXSIM_C_LIBRARY to the built library to run these tests. Each call runs in
a process of its own, because a loaded ONNX Runtime stays loaded.
"""

import glob
import json
import os
import subprocess
import sys

import onnx
import pytest
from _gguf_file import needs_oversized_memory, write_oversized_gguf
from onnx import numpy_helper, parser

LIBRARY = os.environ.get("ONNXSIM_C_LIBRARY")
pytestmark = pytest.mark.skipif(not LIBRARY, reason="ONNXSIM_C_LIBRARY is not set")

# argv: the library, then "simplify" and 0 or 1 for constant folding, or
# "run_pass", its name and its JSON options. The model is stdin. Writes the
# result to stdout, or the error message to stderr with exit status 3.
# ONNXSIM_ORT_LIBRARY_RETRY sets ONNXSIM_ORT_LIBRARY for a second try.
CHILD = """
import ctypes as C, os, sys
lib = C.CDLL(sys.argv[1])
model = sys.stdin.buffer.read()
text = lambda i: sys.argv[i].encode()
def call():
    out, size, error = C.c_void_p(), C.c_size_t(), C.c_char_p()
    if sys.argv[2] == "simplify":
        status = lib.onnxsim_simplify(
            model, C.c_size_t(len(model)), None, C.c_size_t(0), 0, int(sys.argv[3]),
            1, C.c_size_t(2**62), 0, None, C.c_size_t(0), None, None, None,
            C.byref(out), C.byref(size), C.byref(error))
    else:
        status = lib.onnxsim_run_pass(
            text(3), C.byref(C.c_char_p(model)), C.byref(C.c_size_t(len(model))),
            C.c_size_t(1), text(4), None, C.c_size_t(0), None, None, None,
            C.byref(out), C.byref(size), None, C.byref(error))
    return status, C.string_at(out, size.value) if not status else error.value
status, result = call()
if status and "ONNXSIM_ORT_LIBRARY_RETRY" in os.environ:
    os.environ["ONNXSIM_ORT_LIBRARY"] = os.environ["ONNXSIM_ORT_LIBRARY_RETRY"]
    status, result = call()
(sys.stderr if status else sys.stdout).buffer.write(result)
sys.stdout.flush()
sys.exit(3 if status else 0)
"""

MODEL = """
<ir_version: 8, opset_import: ["" : 17]>
agraph (float[2] x) => (float[2] y) {
  a = Constant <value = float[2] {1.0, 2.0}> ()
  b = Constant <value = float[2] {10.0, 20.0}> ()
  c = Mul(a, b)
  y = Add(x, c)
}
"""


def _pip_ort_library():
    ort = pytest.importorskip("onnxruntime")
    found = glob.glob(
        os.path.join(os.path.dirname(ort.__file__), "capi", "libonnxruntime.so*")
    )
    if not found:
        pytest.skip("this onnxruntime package has no separate shared library")
    return found[0]


def _call(*args, model=None, **env):
    if model is None:
        model = parser.parse_model(MODEL)
    return subprocess.run(
        [sys.executable, "-c", CHILD, LIBRARY, *args],
        input=model.SerializeToString(),
        env={**os.environ, **env},
        capture_output=True,
    )


def _check_folded(result):
    assert result.returncode == 0, result.stderr.decode()
    model = onnx.load_from_string(result.stdout)
    assert [n.op_type for n in model.graph.node if n.op_type != "Constant"] == ["Add"]
    values = [numpy_helper.to_array(t) for t in model.graph.initializer]
    values += [
        numpy_helper.to_array(n.attribute[0].t)
        for n in model.graph.node
        if n.op_type == "Constant"
    ]
    assert [v.tolist() for v in values] == [[10.0, 40.0]]


def test_folds_with_the_library_named_by_the_environment():
    _check_folded(_call("simplify", "1", ONNXSIM_ORT_LIBRARY=_pip_ort_library()))


def test_a_library_that_cannot_be_used_is_an_error(tmp_path):
    missing = _call("simplify", "1", ONNXSIM_ORT_LIBRARY=str(tmp_path / "no.so"))
    assert missing.returncode == 3
    assert b"no.so" in missing.stderr
    assert b"Set ONNXSIM_ORT_LIBRARY" in missing.stderr

    other = _call("simplify", "1", ONNXSIM_ORT_LIBRARY=LIBRARY)
    assert other.returncode == 3
    assert b"not an ONNX Runtime library" in other.stderr


def test_a_later_call_can_load_it_after_a_failure(tmp_path):
    _check_folded(
        _call(
            "simplify",
            "1",
            ONNXSIM_ORT_LIBRARY=str(tmp_path / "no.so"),
            ONNXSIM_ORT_LIBRARY_RETRY=_pip_ort_library(),
        )
    )


def test_no_onnx_runtime_is_needed_without_constant_folding(tmp_path):
    result = _call("simplify", "0", ONNXSIM_ORT_LIBRARY=str(tmp_path / "no.so"))
    assert result.returncode == 0, result.stderr.decode()
    graph = onnx.load_from_string(result.stdout).graph
    assert [n.op_type for n in graph.node if n.op_type != "Constant"] == ["Mul", "Add"]


@needs_oversized_memory
def test_oversized_pass_result_is_an_error(tmp_path):
    path = tmp_path / "big.gguf"
    write_oversized_gguf(path)
    result = _call(
        "run_pass",
        "gguf_reconstruct",
        json.dumps({"gguf_path": str(path)}),
        model=onnx.ModelProto(),
    )
    assert result.returncode == 3
    assert b"failed to serialize the resulting ModelProto" in result.stderr
