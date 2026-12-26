"""Unrolling a ``Loop``: one that applies the same weights on every pass, as in a
weight-shared ("looped") network, one that is controlled by a counter as in what
``torch.while_loop`` is exported to, and ``fix_inputs``, which makes a trip count
that is a model input known."""

import collections
import subprocess
import sys

import numpy as np
import onnx
import onnx.reference
import pytest
from onnx import parser

import onnxsim


def _f32(shape, name):
    values = np.random.default_rng(0).standard_normal(shape).astype(np.float32)
    return onnx.numpy_helper.from_array(values, name)


def _looped_linear(weights_in_body, trip_count_input=False):
    inputs = "float[2,3,4] x" + (", int64 r" if trip_count_input else "")
    constants = "" if trip_count_input else "<int64 r = {3}>"
    model = parser.parse_model(
        f"""
        <ir_version: 10, opset_import: ["": 17]>
        g ({inputs}) => (float[2,3,4] y) {constants}
        {{
          y = Loop <body = b (int64 i, bool cond, float[2,3,4] z)
                        => (bool cond_out, float[2,3,4] z_out) {{
            cond_out = Identity(cond)
            h = MatMul(z, W)
            z_out = Add(h, B)
          }}> (r, , x)
        }}
        """
    )
    graph = model.graph
    owner = graph.node[0].attribute[0].g if weights_in_body else graph
    owner.initializer.extend([_f32((4, 4), "W"), _f32((4,), "B")])
    onnx.checker.check_model(model)
    return model


def _ops(model):
    return collections.Counter(n.op_type for n in model.graph.node)


def _assert_unrolled_with_shared_weights(sim, passes):
    ops = _ops(sim)
    assert ops["Loop"] == 0
    # The fusion needs to see that the weights are constants.
    assert ops["Gemm"] == passes
    assert ops["MatMul"] == 0
    shapes = [tuple(t.dims) for t in sim.graph.initializer if t.data_type == 1]
    assert sorted(shapes) == [(4,), (4, 4)], "each weight must be stored once"


@pytest.mark.parametrize("weights_in_body", [False, True])
def test_unrolled_loop_shares_weights_and_is_simplified_in_one_run(weights_in_body):
    sim, ok = onnxsim.simplify(_looped_linear(weights_in_body), check_n=3)
    assert ok
    _assert_unrolled_with_shared_weights(sim, passes=3)
    again, ok = onnxsim.simplify(sim, check_n=3)
    assert ok
    assert _ops(again) == _ops(sim)


def test_unrolled_loop_body_can_capture_a_graph_input():
    model = parser.parse_model(
        """
        <ir_version: 10, opset_import: ["": 17]>
        g (float[4] x, float[4] step) => (float[4] y) <int64 r = {2}>
        {
          y = Loop <body = b (int64 i, bool cond, float[4] z)
                        => (bool cond_out, float[4] z_out) {
            cond_out = Identity(cond)
            z_out = Mul(z, step)
          }> (r, , x)
        }
        """
    )
    sim, ok = onnxsim.simplify(model, check_n=3)
    assert ok
    assert _ops(sim) == {"Mul": 2}


@pytest.mark.parametrize("weights_in_body", [False, True])
def test_fix_inputs_unrolls_loop_with_input_trip_count(weights_in_body):
    model = _looped_linear(weights_in_body, trip_count_input=True)
    before = model.SerializeToString()

    sim, _ = onnxsim.simplify(model)
    assert _ops(sim)["Loop"] == 1

    sim, ok = onnxsim.simplify(model, fix_inputs={"r": 2}, check_n=3)
    assert ok
    assert [i.name for i in sim.graph.input] == ["x"]
    _assert_unrolled_with_shared_weights(sim, passes=2)
    assert model.SerializeToString() == before, "the caller's model must not change"


def test_fix_inputs_with_external_data_and_cli(tmp_path):
    model = _looped_linear(False, trip_count_input=True)
    path, out = str(tmp_path / "m.onnx"), str(tmp_path / "out.onnx")
    onnx.save(model, path, save_as_external_data=True, size_threshold=0)
    sim, ok = onnxsim.simplify(path, fix_inputs={"r": 2}, check_n=3)
    assert ok
    _assert_unrolled_with_shared_weights(sim, passes=2)

    cli = [sys.executable, "-m", "onnxsim", path, out, "--fix-input"]
    subprocess.run(cli + ["r=2"], check=True)
    _assert_unrolled_with_shared_weights(onnx.load(out), passes=2)
    assert subprocess.run(cli + ["r"], capture_output=True).returncode == 2


def _fixed_value(declared, value):
    model = parser.parse_model(
        f"""
        <ir_version: 10, opset_import: ["": 17]>
        g ({declared} v, float[1] x) => (float[1] y) {{ y = Identity(x) }}
        """
    )
    fixed = onnxsim.run_pass("fix_inputs", model, values=[["v", value]]).model
    onnx.checker.check_model(fixed)
    assert [i.name for i in fixed.graph.input] == ["x"]
    return onnx.numpy_helper.to_array(fixed.graph.node[0].attribute[0].t)


@pytest.mark.parametrize(
    "declared, value, expected",
    [
        ("int64", "4", np.array(4, np.int64)),
        ("int32[1]", "-4", np.array([-4], np.int32)),
        ("float[2,2]", "1, 2.5, -3e1, 4", np.float32([[1, 2.5], [-30, 4]])),
        ("double[4]", "+1., .5, 1E2, 4.9e-324", np.float64([1, 0.5, 100, 5e-324])),
        ("float[3]", "inf, -inf, 0", np.float32([np.inf, -np.inf, 0])),
        ("float[2,2]", "0.5", np.full((2, 2), 0.5, np.float32)),
        ("double[2,N]", "1,2,3,4", np.float64([[1, 2], [3, 4]])),
        ("bool", "true", np.array(True)),
        ("uint8[2]", "0,255", np.uint8([0, 255])),
        ("uint64", str(2**64 - 1), np.array(2**64 - 1, np.uint64)),
    ],
)
def test_fix_inputs_values(declared, value, expected):
    actual = _fixed_value(declared, value)
    assert actual.dtype == expected.dtype
    np.testing.assert_array_equal(actual, expected)
    assert actual.shape == expected.shape


@pytest.mark.parametrize(
    "declared, value, message",
    [
        ("int64", "4.5", "not an integer"),
        ("int64", "", "not an integer"),
        ("uint8", "256", "does not fit"),
        ("uint32", "-1", "not an unsigned integer"),
        ("float", "1x", "not a number"),
        ("float", "", "not a number"),
        ("float", ".", "not a number"),
        ("float", "1e", "not a number"),
        ("float", "--1", "not a number"),
        ("float", "0x10", "not a number"),
        ("double", "1e400", "not a number"),
        ("float", "1e39", "does not fit"),
        ("float[3]", "1,2", "expected 3"),
        ("float[2,N]", "1,2,3", "do not match"),
        ("float[M,N]", "1", "more than one unknown dim"),
        ("float16", "1", "unsupported element type"),
    ],
)
def test_fix_inputs_rejects_bad_values(declared, value, message):
    with pytest.raises(ValueError, match=message):
        _fixed_value(declared, value)


def test_fix_inputs_rejects_unknown_input_and_output_path(tmp_path):
    model = _looped_linear(False, trip_count_input=True)
    with pytest.raises(ValueError, match="no such input"):
        onnxsim.simplify(model, fix_inputs={"nope": 1})
    with pytest.raises(ValueError, match="flat, row-major"):
        onnxsim.simplify(model, fix_inputs={"r": [[1]]})
    path = str(tmp_path / "m.onnx")
    onnx.save(model, path)
    with pytest.raises(ValueError, match="output_path"):
        onnxsim.simplify(path, fix_inputs={"r": 1}, output_path=path + ".out")


def test_fix_inputs_drops_the_default_value():
    # An initializer named like an input is that input's default.
    model = _looped_linear(False, trip_count_input=True)
    model.graph.initializer.append(
        onnx.numpy_helper.from_array(np.array(5, np.int64), "r")
    )
    sim, ok = onnxsim.simplify(model, fix_inputs={"r": 2}, check_n=3)
    assert ok
    _assert_unrolled_with_shared_weights(sim, passes=2)


def _while(limit, start=0, step=1, compare="Less", update="Add", trips="", declare=""):
    """``while i < limit: x = MatMul(x, W) + i; i = i + 1``"""
    limit_input = "" if limit is not None else ", int64 limit"
    limit_const = "" if limit is None else f", int64 limit = {{{limit}}}"
    model = parser.parse_model(
        f"""
        <ir_version: 10, opset_import: ["": 17]>
        g (float[2,4] x{limit_input}{declare}) => (int64 n, float[2,4] y)
          <int64 start = {{{start}}}, int64 step = {{{step}}}{limit_const}>
        {{
          go = {compare}(start, limit)
          n, y = Loop <body = b (int64 k, bool c, int64 i, float[2,4] z)
                           => (bool c_out, int64 i_out, float[2,4] z_out) {{
            f = Cast<to = 1>(i)
            h = MatMul(z, W)
            z_out = Add(h, f)
            i_out = {update}(i, step)
            c_out = {compare}(i_out, limit)
          }}> ({trips}, go, start, x)
        }}
        """
    )
    model.graph.initializer.append(_f32((4, 4), "W"))
    onnx.checker.check_model(model)
    return model


def _passes(model):
    ops = _ops(model)
    return ops["MatMul"] + ops["Gemm"]


@pytest.mark.parametrize(
    "kwargs, passes",
    [
        (dict(limit=4), 4),
        (dict(limit=1), 1),
        (dict(limit=0), 0),
        (dict(limit=7, step=3), 3),
        (dict(limit=6, step=3), 2),
        (dict(limit=6, step=3, compare="LessOrEqual"), 3),
        (dict(limit=0, start=5, step=2, compare="Greater", update="Sub"), 3),
        (dict(limit=0, start=4, step=-2, compare="GreaterOrEqual"), 3),
    ],
)
def test_while_loop_with_a_counter_is_unrolled(kwargs, passes):
    # check_n compares the outputs, the final counter included.
    sim, ok = onnxsim.simplify(_while(**kwargs), check_n=3)
    assert ok
    assert _ops(sim)["Loop"] == 0
    assert _passes(sim) == passes


def test_while_loop_limit_as_input_needs_fix_inputs():
    model = _while(None)
    sim, _ = onnxsim.simplify(model)
    assert _ops(sim)["Loop"] == 1
    sim, ok = onnxsim.simplify(model, fix_inputs={"limit": 3}, check_n=3)
    assert ok
    assert _ops(sim)["Loop"] == 0
    assert _passes(sim) == 3


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(limit=5000),  # over the pass's limit
        dict(limit=100, start=1, step=2, update="Mul"),  # not a constant step
        dict(limit=4, trips="m", declare=", int64 m"),  # may stop earlier
    ],
)
def test_while_loop_that_must_stay(kwargs):
    sim, _ = onnxsim.simplify(_while(**kwargs))
    assert _ops(sim)["Loop"] == 1


def test_while_loop_stopped_by_data_must_stay():
    model = parser.parse_model(
        """
        <ir_version: 10, opset_import: ["": 17]>
        g (float x) => (float y) <float top = {8}, bool go = {1}>
        {
          y = Loop <body = b (int64 k, bool c, float z)
                        => (bool c_out, float z_out) {
            z_out = Add(z, z)
            c_out = Less(z_out, top)
          }> (, go, x)
        }
        """
    )
    sim, _ = onnxsim.simplify(model)
    assert _ops(sim)["Loop"] == 1


@pytest.mark.parametrize("limit_input", [False, True])
def test_nested_while_loops(limit_input):
    # As exported: every constant is in the main graph, two graphs up from the
    # inner loop's body.
    extra_input = ", int64 limit" if limit_input else ""
    extra_const = "" if limit_input else ", int64 limit = {3}"
    model = parser.parse_model(
        f"""
        <ir_version: 10, opset_import: ["": 17]>
        g (float[2] x{extra_input}) => (float[2] y)
          <int64 zero = {{0}}, int64 one = {{1}}, int64 inner = {{2}}{extra_const}>
        {{
          go = Less(zero, limit)
          go2 = Less(zero, inner)
          n, y = Loop <body = b (int64 k, bool c, int64 i, float[2] z)
                           => (bool c_out, int64 i_out, float[2] z_out) {{
            m, z_out = Loop <body = b2 (int64 k2, bool c2, int64 j, float[2] v)
                                 => (bool c2_out, int64 j_out, float[2] v_out) {{
              v_out = Sin(v)
              j_out = Add(j, one)
              c2_out = Less(j_out, inner)
            }}> (, go2, zero, z)
            i_out = Add(i, one)
            c_out = Less(i_out, limit)
          }}> (, go, zero, x)
        }}
        """
    )
    onnx.checker.check_model(model)
    fixed = {"limit": 3} if limit_input else None
    sim, ok = onnxsim.simplify(model, fix_inputs=fixed, check_n=3)
    assert ok
    assert _ops(sim) == {"Sin": 6}


def _nested_for(outer_trips, inner_trips, inputs=""):
    # The factors are powers of two, so folding their products is exact. With a
    # 3, the outer Sin magnified the rounding by 64 and the comparison of the
    # outputs failed for one random input in 240.
    return parser.parse_model(
        f"""
        <ir_version: 10, opset_import: ["": 17]>
        g (float[2,4] x{inputs}) => (float[2,4] y)
          <int64 two = {{2}}, int64 three = {{3}}, float[4] s = {{1, 2, 0.5, 4}}>
        {{
          y = Loop <body = b (int64 k, bool c, float[2,4] z)
                        => (bool c_out, float[2,4] z_out) {{
            c_out = Identity(c)
            h = Sin(z)
            z_out = Loop <body = b2 (int64 k2, bool c2, float[2,4] v)
                              => (bool c2_out, float[2,4] v_out) {{
              c2_out = Identity(c2)
              v_out = Mul(v, s)
            }}> ({inner_trips}, , h)
          }}> ({outer_trips}, , x)
        }}
        """
    )


def test_nested_loops_with_trip_counts_in_the_main_graph():
    sim, ok = onnxsim.simplify(_nested_for("two", "three"), check_n=3)
    assert ok
    assert _ops(sim)["Loop"] == 0
    assert _ops(sim)["Sin"] == 2


def test_inner_loop_is_unrolled_when_the_outer_one_must_stay():
    model = _nested_for("r", "three", inputs=", int64 r")
    sim, ok = onnxsim.simplify(model)
    assert ok
    (loop,) = [n for n in sim.graph.node if n.op_type == "Loop"]
    body = loop.attribute[0].g
    assert "Loop" not in [n.op_type for n in body.node]
    x = np.random.default_rng(0).standard_normal((2, 4)).astype(np.float32)
    feeds = {"x": x, "r": np.array(2, np.int64)}
    expected, actual = (
        onnx.reference.ReferenceEvaluator(m).run(None, feeds)[0] for m in (model, sim)
    )
    np.testing.assert_allclose(actual, expected, rtol=1e-5)


def test_loop_that_never_runs_keeps_input_and_output_names():
    model = parser.parse_model(
        """
        <ir_version: 10, opset_import: ["": 17]>
        g (float[2] x) => (float[2] y, float[2] w) <int64 r = {0}>
        {
          y, w = Loop <body = b (int64 k, bool c, float[2] z, float[2] q)
                           => (bool c_out, float[2] z_out, float[2] q_out) {
            c_out = Identity(c)
            z_out = Sin(z)
            q_out = Cos(q)
          }> (r, , x, x)
        }
        """
    )
    sim, ok = onnxsim.simplify(model, check_n=3)
    assert ok
    assert _ops(sim) == {"Identity": 2}
    assert [i.name for i in sim.graph.input] == ["x"]
    assert [o.name for o in sim.graph.output] == ["y", "w"]


def _assert_exported_while_loop_unrolls(model):
    assert _ops(model)["Loop"] == 1
    sim, ok = onnxsim.simplify(model, fix_inputs={"r": 3}, check_n=3)
    assert ok
    assert _ops(sim) == {"Gemm": 3, "Tanh": 3}


def test_graph_that_torch_while_loop_is_exported_to():
    # What test_exported_torch_while_loop gets from torch 2.16, with shorter
    # names, for the torch versions that cannot export it.
    model = parser.parse_model(
        """
        <ir_version: 10, opset_import: ["": 18]>
        g (float[2,4] x, int64 r) => (float[2,4] output)
          <int64 zeros = {0}, int64 one = {1}>
        {
          go = Less(zeros, r)
          n, output = Loop <body = b (int64 k, bool c, int64 i, float[2,4] z)
                                => (bool lt, int64 add, float[2,4] tanh) {
            add = Add(i, one)
            linear = Gemm<transB = 1>(z, W, B)
            tanh = Tanh(linear)
            lt = Less(add, r)
          }> (, go, zeros, x)
        }
        """
    )
    model.graph.initializer.extend([_f32((4, 4), "W"), _f32((4,), "B")])
    onnx.checker.check_model(model)
    _assert_exported_while_loop_unrolls(model)


def test_exported_torch_while_loop(tmp_path):
    # Before 2.11 the exporter fails on every torch.while_loop: "'Node' object is
    # not iterable" for the condition's single output.
    torch = pytest.importorskip("torch", minversion="2.11")
    pytest.importorskip("onnxscript")
    from onnxsim.export_torch import export_torch_model

    class Looped(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.block = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Tanh())

        def forward(self, x, r):
            i = torch.zeros((), dtype=torch.int64)
            return torch.while_loop(
                lambda i, z: i < r, lambda i, z: (i + 1, self.block(z)), (i, x)
            )[1]

    path = str(tmp_path / "looped.onnx")
    example = (torch.randn(2, 4), torch.tensor(3))
    export_torch_model(
        Looped(), example, path, input_names=["x", "r"], opset_version=18
    )
    _assert_exported_while_loop_unrolls(onnx.load(path))
