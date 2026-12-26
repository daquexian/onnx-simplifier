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


def _ops(model):
    return [n.op_type for n in model.graph.node if n.op_type != "Constant"]


def test_equal_windows_over_equal_sizes_give_equal_sizes():
    # Two streams downsampled alike. The second is flattened and shaped back with
    # the size of the first, so its number of channels, here -1, is only known if
    # both are seen to have the same height and width.
    model = _model(
        """
        g (float[1, 3, H, W] a, float[1, 3, H, W] b) => (float[A, B, C] y)
        <int64 axis1 = {1}, int64 two = {2}, int64 three = {3},
         int64[1] front = {0}, int64[1] one = {1}, int64[1] rest = {-1},
         int64[3] flat = {0, 0, -1}>
        {
            pa = MaxPool<kernel_shape = [3, 3], strides = [2, 2]>(a)
            pb = MaxPool<kernel_shape = [3, 3], strides = [2, 2]>(b)
            size = Shape(pa)
            h0 = Gather(size, two)
            h = Unsqueeze(h0, front)
            w0 = Gather(size, three)
            w = Unsqueeze(w0, front)
            back = Concat<axis = 0>(one, h, w, rest)
            fb = Reshape(pb, flat)
            tb = Transpose<perm = [0, 2, 1]>(fb)
            rb = Reshape(tb, back)
            nb = Transpose<perm = [0, 3, 1, 2]>(rb)
            smooth = AveragePool<kernel_shape = [3, 3], pads = [1, 1, 1, 1]>(nb)
            sum = Add(pa, smooth)
            sizes = Shape(smooth)
            channels0 = Gather(sizes, axis1)
            channels = Unsqueeze(channels0, front)
            target = Concat<axis = 0>(one, channels, rest)
            y = Reshape(sum, target)
        }
        """
    )
    rng = np.random.default_rng(0)
    for h, w in ((9, 12), (16, 7)):
        feeds = {k: rng.random((1, 3, h, w), np.float32) for k in "ab"}
        simplified = _simplify(model, feeds)
    # What is left computes the target of the first Reshape back.
    assert _ops(simplified).count("Shape") == 1


def test_expand_to_the_shape_it_has():
    # x.expand(*y.shape) as PyTorch exports it, on an index grid.
    model = _model(
        """
        g (float[N, M] x) => (int64[A, B] y)
        <int64[2] ones = {1, 1}, int64[2] keep = {-1, -1}, int64 zero = {0},
         int64 one = {1}, int64[2] column = {-1, 1}>
        {
            s = Shape(x)
            blank = ConstantOfShape(s)
            bs = Shape(blank)
            n = Gather(bs, zero)
            m = Gather(bs, one)
            rows0 = Range(zero, n, one)
            rows = Reshape(rows0, column)
            cols = Range(zero, m, one)
            grid = Add(rows, cols)
            gs = Shape(grid)
            unset = Equal(gs, keep)
            target = Where(unset, ones, gs)
            y = Expand(grid, target)
        }
        """
    )
    for shape in ((2, 3), (1, 4), (0, 3)):
        simplified = _simplify(model, {"x": np.zeros(shape, np.float32)})
    assert not {"Expand", "Where", "Equal"} & set(_ops(simplified))


def test_size_is_not_assumed_to_be_nonzero():
    model = _model(
        """
        g (float[N] x) => (int64[1] y)
        <int64[1] zero = {0}, int64[1] empty = {5}, int64[1] some = {7}>
        {
            s = Shape(x)
            c = Equal(s, zero)
            y = Where(c, empty, some)
        }
        """
    )
    for n in (0, 1, 2):
        _simplify(model, {"x": np.zeros(n, np.float32)})


def test_range_to_a_size_that_may_be_negative():
    # No elements for N < 2, rather than N - 2.
    model = _model(
        """
        g (float[N] x) => (int64[1] y, int64[A] z)
        <int64 zero = {0}, int64 one = {1}, int64 two = {2}>
        {
            s = Shape(x)
            n = Squeeze(s)
            less = Sub(n, two)
            z = Range(zero, less, one)
            y = Shape(z)
        }
        """
    )
    for n in (0, 2, 5):
        _simplify(model, {"x": np.zeros(n, np.float32)})


@pytest.mark.parametrize("known", ["unk__7", "?"])
@pytest.mark.parametrize("node", ["Expand(t, size)", "Identity(t)"])
def test_inputs_keep_their_dimension_names(node, known):
    # Removing the no-op node must not rename the input after its output.
    model = _model(
        f"""
        g (float[batch, c] x, float[batch] t) => (float[batch, c] y)
        <float[{known}] same, int64[1] zero = {{0}}, int64[1] one = {{1}}>
        {{
            shape = Shape(x)
            size = Gather(shape, zero)
            same = {node}
            column = Unsqueeze(same, one)
            y = Add(x, column)
        }}
        """
    )
    x = np.random.rand(3, 4).astype(np.float32)
    t = np.random.rand(3).astype(np.float32)
    simplified = _simplify(model, {"x": x, "t": t})
    assert [n.op_type for n in simplified.graph.node] == ["Unsqueeze", "Add"]
    assert simplified.graph.input == model.graph.input


def test_overwritten_input_shape_is_kept():
    model = _model("g (float[batch, c] x) => (float[batch, c] y) { y = Abs(x) }")
    simplified, _ = onnxsim.simplify(model, overwrite_input_shapes={"x": [2, 3]})
    dims = simplified.graph.input[0].type.tensor_type.shape.dim
    assert [d.dim_value for d in dims] == [2, 3]
