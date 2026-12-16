"""The C++ ``fold_view_chains`` pass (``onnxsim/ported_view_lattice.cpp`` over
``onnxsim/view_lattice_core.cpp``), through ``onnxsim.run_pass`` and through
``onnxsim.view_lattice.fold_view_chains``, which delegates to it.

Static chains must agree with the pure-Python reference ``fold_view_chains_py``; dynamic-shape
chains (a symbolic batch / sequence dim) are checked numerically against onnxruntime at
several concrete sizes.
"""

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from onnx import helper, parser

from onnxsim import view_lattice as vl
from onnxsim.passes import list_passes, run_pass
from test_view_lattice import _random_chain_model


def _model(body, inits=(), opset=17, ir_version=8):
    m = parser.parse_model(
        f'<ir_version: {ir_version}, opset_import: ["" : {opset}]> {body}'
    )
    m.graph.initializer.extend(
        helper.make_tensor(name, onnx.TensorProto.INT64, [len(v)], v)
        for name, v in inits
    )
    return m


def _run(model, feeds):
    sess = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    return sess.run(None, feeds)


def _fold_and_check(model, make_feeds, sizes, kinds, ops):
    folded, reports = vl.fold_view_chains(model)
    onnx.checker.check_model(folded)
    assert [r.kind for r in reports] == kinds
    assert [n.op_type for n in folded.graph.node] == ops
    for n in sizes:
        feeds = make_feeds(n)
        for a, b in zip(_run(model, feeds), _run(folded, feeds)):
            np.testing.assert_array_equal(a, b)
    return folded, reports


def test_pass_is_registered():
    (p,) = [p for p in list_passes() if p["name"] == "fold_view_chains"]
    assert p["returns_model"]
    assert [o["name"] for o in p["options"]] == ["max_elements"]


def test_dynamic_batch_nchw_round_trip_is_identity():
    m = _model(
        """g (float[N,3,4,5] x) => (float[N,3,4,5] y) {
          t = Transpose<perm=[0,2,3,1]>(x)
          r = Reshape(t, s1)
          r2 = Reshape(r, s2)
          y = Transpose<perm=[0,3,1,2]>(r2)
        }""",
        [("s1", [0, 20, 3]), ("s2", [0, 4, 5, 3])],
    )
    _fold_and_check(
        m,
        lambda n: {"x": np.random.rand(n, 3, 4, 5).astype(np.float32)},
        (1, 3, 5),
        ["identity"],
        ["Identity"],
    )


def test_attention_head_split_merge_is_identity():
    m = _model(
        """g (float[N,S,512] x) => (float[N,S,512] y) {
          a = Reshape(x, s1)
          b = Transpose<perm=[0,2,1,3]>(a)
          c = Transpose<perm=[0,2,1,3]>(b)
          y = Reshape(c, s2)
        }""",
        [("s1", [0, 0, 8, 64]), ("s2", [0, 0, 512])],
    )
    _fold_and_check(
        m,
        lambda n: {"x": np.random.rand(n, 7, 512).astype(np.float32)},
        (1, 2, 5),
        ["identity"],
        ["Identity"],
    )


def test_dynamic_reshape_outcome_gets_a_minus_one_shape():
    m = _model(
        """g (float[N,3,4] x) => (float[N,12] y) {
          t = Transpose<perm=[0,2,1]>(x)
          u = Transpose<perm=[0,2,1]>(t)
          y = Reshape(u, s)
        }""",
        [("s", [0, 12])],
    )
    folded, _ = _fold_and_check(
        m,
        lambda n: {"x": np.random.rand(n, 3, 4).astype(np.float32)},
        (1, 3),
        ["reshape"],
        ["Reshape"],
    )
    (shape,) = [t for t in folded.graph.initializer if t.name.endswith("_view_shape")]
    assert list(onnx.numpy_helper.to_array(shape)) == [-1, 12]


def test_dynamic_copying_reshape_is_skipped():
    m = _model(
        """g (float[N,3,4] x) => (float[N,12] y) {
          t = Transpose<perm=[0,2,1]>(x)
          y = Reshape(t, s)
        }""",
        [("s", [0, 12])],
    )
    _fold_and_check(
        m,
        lambda n: {"x": np.random.rand(n, 3, 4).astype(np.float32)},
        (1, 3),
        ["skipped"],
        ["Transpose", "Reshape"],
    )


def test_double_reverse_of_a_dynamic_axis_is_identity():
    m = _model(
        """g (float[N,4] x) => (float[N,4] y) {
          a = Slice(x, st, en, ax, sp)
          y = Slice(a, st, en, ax, sp)
        }""",
        [("st", [-1]), ("en", [-(2**63)]), ("ax", [0]), ("sp", [-1])],
    )
    _fold_and_check(
        m,
        lambda n: {"x": np.random.rand(n, 4).astype(np.float32)},
        (1, 3),
        ["identity"],
        ["Identity"],
    )


def test_max_elements_option_caps_the_static_copy_fallback():
    m = _model(
        """g (float[2,3] x) => (float[2,3] y) {
          t = Transpose<perm=[1,0]>(x)
          a = Reshape(t, s)
          b = Reshape(a, s2)
          y = Transpose<perm=[1,0]>(b)
        }""",
        [("s", [6]), ("s2", [3, 2])],
    )
    assert [r.kind for r in vl.fold_view_chains(m)[1]] == ["identity"]
    assert [r.kind for r in vl.fold_view_chains(m, max_elements=4)[1]] == ["skipped"]


@pytest.mark.parametrize("seed", range(5))
def test_static_random_chains_agree_with_the_python_reference(seed):
    rng = np.random.default_rng(seed)
    checked = 0
    for _ in range(40):
        m, shape = _random_chain_model(rng)
        if m is None:
            continue
        py_model, py_reports = vl.fold_view_chains_py(m)
        cc_model, cc_reports = vl.fold_view_chains(m)
        onnx.checker.check_model(cc_model)
        assert [(r.kind, r.replaced) for r in cc_reports] == [
            (r.kind, r.replaced) for r in py_reports
        ]
        assert [n.op_type for n in cc_model.graph.node] == [
            n.op_type for n in py_model.graph.node
        ]
        x = rng.standard_normal(shape).astype(np.float32)
        np.testing.assert_array_equal(_run(m, {"x": x})[0], _run(cc_model, {"x": x})[0])
        checked += 1
    assert checked > 0
