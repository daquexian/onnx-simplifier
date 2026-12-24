"""Unrolling a ``Loop`` that applies the same weights on every pass, as in a
weight-shared ("looped") network, and ``fix_inputs``, which makes a trip count
that is a model input known."""

import collections
import subprocess
import sys

import numpy as np
import onnx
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
