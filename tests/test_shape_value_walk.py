"""Shapes that need values that need shapes, and rules that must not guess."""

import numpy as np
import onnxruntime as ort
import pytest
from onnx import parser

import onnxsim


def _model(body, opset=17):
    return parser.parse_model(f'<ir_version: 8, opset_import: ["": {opset}]> {body}')


def _run(model, feeds):
    return ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    ).run(None, feeds)


def _simplify(model, feeds):
    simplified, _ = onnxsim.simplify(model)
    for a, b in zip(_run(model, feeds), _run(simplified, feeds)):
        np.testing.assert_array_equal(a, b)
    return simplified


def test_long_chain_of_dynamic_reshapes_resolves_in_few_rounds(monkeypatch):
    # GroupNorm as exported, then half of the channels, computed at runtime.
    # Every step hides the shape of the next. Five rounds are far fewer than
    # there are steps.
    steps = "".join(
        f"""
        s{i} = Shape(x{i})
        flat{i} = Reshape(x{i}, groups)
        norm{i} = InstanceNormalization(flat{i}, scale, bias)
        back{i} = Reshape(norm{i}, s{i})
        c{i} = Gather<axis = 0>(s{i}, one)
        d{i} = Add(c{i}, one)
        half{i} = Div(d{i}, two)
        low{i} = Slice(back{i}, zero, half{i}, one)
        x{i + 1} = Concat<axis = 1>(low{i}, low{i})
        """
        for i in range(30)
    )
    model = _model(
        f"""
        g (float[1, 4, 6, 6] x0) => (float[A, B, C, D] x30)
        <int64[3] groups = {{0, 2, -1}}, float[2] scale = {{1, 1}},
         float[2] bias = {{0, 0}}, int64[1] zero = {{0}}, int64[1] one = {{1}},
         int64[1] two = {{2}}>
        {{ {steps} }}
        """
    )
    monkeypatch.setenv("ONNXSIM_FIXED_POINT_ITERS", "5")
    simplified = _simplify(
        model, {"x0": np.random.default_rng(0).random((1, 4, 6, 6), np.float32)}
    )
    ops = {n.op_type for n in simplified.graph.node}
    assert not ops & {"Shape", "Gather", "Div", "Add"}


@pytest.mark.parametrize("h", ["8", "H"])
@pytest.mark.parametrize(
    "op",
    [
        'Conv<auto_pad = "SAME_UPPER">(x, w)',
        'Conv<auto_pad = "NOTSET", pads = [1, 0, 1, 2]>(x, w)',
        'MaxPool<auto_pad = "SAME_LOWER", kernel_shape = [3, 3], strides = [2, 2]>(x)',
        "ConvTranspose<strides = [2, 3], output_padding = [1, 0]>(x, w)",
        "ConvTranspose<strides = [2, 2], pads = [1, 0, 1, 1]>(x, w)",
        "ConvTranspose<strides = [2, 2], output_shape = [16, 16]>(x, w)",
        "ConvTranspose<dilations = [2, 1]>(x, w)",
    ],
)
def test_window_op_sizes(op, h):
    model = _model(
        f"""
        g (float[1, 1, {h}, 8] x) => (float[A, B] y, int64[4] s)
        <float[1, 1, 3, 3] w = {{1, 2, 3, 4, 5, 6, 7, 8, 9}},
         int64[1] three = {{3}}, int64[1] minus = {{-1}}>
        {{
            c = {op}
            s = Shape(c)
            last = Gather<axis = 0>(s, three)
            target = Concat<axis = 0>(minus, last)
            y = Reshape(c, target)
        }}
        """
    )
    _simplify(model, {"x": np.arange(64, dtype=np.float32).reshape(1, 1, 8, 8)})


def test_slice_with_runtime_axes_keeps_its_shape_unknown():
    model = _model(
        """
        g (float[1, 1, 8, 8] x, int64[1] axes) => (int64[4] s)
        <int64[1] start = {0}, int64[1] end = {4}>
        {
            y = Slice(x, start, end, axes)
            s = Shape(y)
        }
        """
    )
    x = np.zeros((1, 1, 8, 8), np.float32)
    simplified = _simplify(model, {"x": x, "axes": np.array([2])})
    np.testing.assert_array_equal(
        _run(simplified, {"x": x, "axes": np.array([3])})[0], [1, 1, 8, 4]
    )


@pytest.mark.parametrize("numerator", [-7, 7, 8])
def test_integer_division_truncates(numerator):
    model = _model(
        f"""
        g (float[1, 3] x) => (int64[1] y)
        <int64[1] n = {{{numerator}}}, int64[1] one = {{1}}>
        {{
            s = Shape(x)
            three = Gather<axis = 0>(s, one)
            y = Div(n, three)
        }}
        """
    )
    _simplify(model, {"x": np.zeros((1, 3), np.float32)})
