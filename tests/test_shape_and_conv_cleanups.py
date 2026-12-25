"""Rewrites that a comparison against onnxslim over PINTO_model_zoo showed were
missing: Reshape targets built from the input's own Shape, no-op Slices, Pads
shared by several Convs, Conv biases, Transposes that only move unit axes, and
the Where/Equal that ``torch.Tensor.expand`` exports.

Every test compares the simplified model with the original in ONNX Runtime, and
each rewrite has cases it must decline.
"""

import collections

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from onnx import numpy_helper, parser

import onnxsim


def _model(body, initializer=(), opset=13, ir_version=8):
    model = parser.parse_model(
        f'<ir_version: {ir_version}, opset_import: ["": {opset}]> {body}'
    )
    model.graph.initializer.extend(
        numpy_helper.from_array(value, name) for name, value in initializer
    )
    return model


def _run(model, feeds):
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = ort.InferenceSession(
        model.SerializeToString(), options, providers=["CPUExecutionProvider"]
    )
    return session.run(None, feeds)


def _simplify(model, *shapes):
    """Simplify, check the outputs for inputs X of `shapes`, count the ops."""
    simplified, ok = onnxsim.simplify(model)
    assert ok
    onnx.checker.check_model(simplified, full_check=True)
    for shape in shapes:
        x = np.random.default_rng(0).standard_normal(shape).astype(np.float32)
        for a, b in zip(_run(model, {"X": x}), _run(simplified, {"X": x})):
            assert a.shape == b.shape
            np.testing.assert_allclose(a, b, rtol=1e-4, atol=1e-5)
    ops = collections.Counter(n.op_type for n in simplified.graph.node)
    del ops["Constant"]
    return simplified, ops


def _weights(*shape):
    return np.random.default_rng(1).standard_normal(shape).astype(np.float32)


# Reshape(X, <from Shape(X)>)


def test_reshape_target_from_own_shape():
    model = _model(
        """
        g (float[N,C,H,W] X) => (float[N,C,L] Z)
        <int64[1] zero = {0}, int64[1] two = {2}, int64[1] minus = {-1}>
        {
          s = Shape(X)
          nc = Slice(s, zero, two)
          t = Concat<axis = 0>(nc, minus)
          Z = Reshape(X, t)
        }
        """
    )
    _, ops = _simplify(model, (2, 3, 4, 5), (1, 7, 2, 2))
    assert ops == {"Reshape": 1}


def test_reshape_target_from_gathered_dims():
    model = _model(
        """
        g (float[N,8,H,W] X) => (float[N,M] Z)
        <int64 zero = {0}, int64[1] axes = {0}, int64[1] minus = {-1}>
        {
          s = Shape(X)
          d = Gather<axis = 0>(s, zero)
          n = Unsqueeze(d, axes)
          t = Concat<axis = 0>(n, minus)
          Z = Reshape(X, t)
        }
        """
    )
    _, ops = _simplify(model, (2, 8, 4, 5))
    assert ops == {"Reshape": 1}


def test_reshape_to_own_shape_is_removed():
    # -1 can only be 16 here, since the target already names the other two.
    model = _model(
        """
        g (float[1,H,16] X) => (float[1,H,16] Z)
        <int64[1] zero = {0}, int64[1] two = {2}, int64[1] minus = {-1}>
        {
          a = Relu(X)
          s = Shape(a)
          nh = Slice(s, zero, two)
          t = Concat<axis = 0>(nh, minus)
          r = Reshape(a, t)
          Z = Neg(r)
        }
        """
    )
    _, ops = _simplify(model, (1, 5, 16))
    assert ops == {"Relu": 1, "Neg": 1}


@pytest.mark.parametrize("allowzero", [0, 1])
def test_reshape_target_with_moved_dims_is_kept(allowzero):
    # [W, H] is neither a copy of X's dims in place nor inferable by one -1.
    model = _model(
        f"""
        g (float[H,W] X) => (float[P,Q] Z)
        <int64[2] order = {{1, 0}}>
        {{
          s = Shape(X)
          t = Gather<axis = 0>(s, order)
          Z = Reshape<allowzero = {allowzero}>(X, t)
        }}
        """,
        opset=14,
    )
    _, ops = _simplify(model, (2, 6), (3, 3))
    assert ops["Shape"] == 1


def test_reshape_of_empty_tensor_with_allowzero():
    model = _model(
        """
        g (float[N,W] X) => (float[N,W] Z)
        {
          s = Shape(X)
          Z = Reshape<allowzero = 1>(X, s)
        }
        """,
        opset=14,
    )
    _simplify(model, (0, 6), (2, 6))


def test_partly_constant_target_gives_static_dims():
    # Nothing says what `h` and `w` are, but the channel count is still known.
    model = _model(
        """
        g (float[1,L,16] X, int64[1] h, int64[1] w) => (int64[1] Z)
        <int64[1] one = {1}, int64[1] ch = {16}, int64 three = {3}, int64[1] axes = {0}>
        {
          t = Concat<axis = 0>(one, h, w, ch)
          r = Reshape(X, t)
          s = Shape(r)
          c = Gather<axis = 0>(s, three)
          Z = Unsqueeze(c, axes)
        }
        """
    )
    simplified, ok = onnxsim.simplify(model)
    assert ok
    assert not {n.op_type for n in simplified.graph.node} & {"Reshape", "Shape"}
    feeds = {
        "X": np.zeros((1, 6, 16), np.float32),
        "h": np.array([2], np.int64),
        "w": np.array([3], np.int64),
    }
    used = {i.name for i in simplified.graph.input}
    assert _run(simplified, {k: v for k, v in feeds.items() if k in used})[0] == [16]


# Slice


_SLICE = """
g (float[N,6,W] X) => (float[N,C,V] Z)
<int64[2] starts = {{{starts}}}, int64[2] ends = {{{ends}}},
 int64[2] axes = {{{axes}}}, int64[2] steps = {{{steps}}}>
{{
  a = Relu(X)
  b = Slice(a, starts, ends, axes, steps)
  Z = Neg(b)
}}
"""


@pytest.mark.parametrize(
    "starts, ends, axes",
    [
        ("0, 0", "2147483647, 2147483647", "1, 2"),
        ("0, 0", "6, 9223372036854775807", "1, -1"),
        ("-6, 0", "7, 2147483647", "1, 2"),
    ],
)
def test_nop_slice_is_removed(starts, ends, axes):
    model = _model(_SLICE.format(starts=starts, ends=ends, axes=axes, steps="1, 1"))
    _, ops = _simplify(model, (2, 6, 4))
    assert ops == {"Relu": 1, "Neg": 1}


@pytest.mark.parametrize(
    "starts, ends, axes, steps",
    [
        ("0, 1", "2147483647, 2147483647", "1, 2", "1, 1"),
        ("0, 0", "5, 2147483647", "1, 2", "1, 1"),
        ("0, 0", "2147483647, -1", "1, 2", "1, 1"),
        ("0, 0", "2147483647, 2147483647", "1, 2", "1, 2"),
        # W is unknown: 100 may or may not reach its end.
        ("0, 0", "2147483647, 100", "1, 2", "1, 1"),
    ],
)
def test_effective_slice_is_kept(starts, ends, axes, steps):
    model = _model(_SLICE.format(starts=starts, ends=ends, axes=axes, steps=steps))
    _, ops = _simplify(model, (2, 6, 4), (1, 6, 120))
    assert ops["Slice"] == 1


# Pad shared by several Convs


def test_pad_shared_by_convs():
    model = _model(
        """
        g (float[1,3,8,8] X) => (float[1,4,8,8] Y, float[1,2,10,10] Z)
        <int64[8] pads = {0, 0, 1, 1, 0, 0, 1, 1}>
        {
          p = Pad(X, pads)
          Y = Conv(p, W1)
          Z = Conv<pads = [1, 1, 1, 1]>(p, W2)
        }
        """,
        [("W1", _weights(4, 3, 3, 3)), ("W2", _weights(2, 3, 3, 3))],
    )
    _, ops = _simplify(model, (1, 3, 8, 8))
    assert ops == {"Conv": 2}


def test_pad_with_another_use_is_kept():
    model = _model(
        """
        g (float[1,3,8,8] X) => (float[1,4,8,8] Y, float[1,3,10,10] Z)
        <int64[8] pads = {0, 0, 1, 1, 0, 0, 1, 1}>
        {
          p = Pad(X, pads)
          Y = Conv(p, W1)
          Z = Relu(p)
        }
        """,
        [("W1", _weights(4, 3, 3, 3))],
    )
    simplified, ops = _simplify(model, (1, 3, 8, 8))
    assert ops["Pad"] == 1
    conv = next(n for n in simplified.graph.node if n.op_type == "Conv")
    assert not [a for a in conv.attribute if a.name == "pads" and any(a.ints)]


# Conv + constant


@pytest.mark.parametrize("shape", [(1, 4, 1, 1), (4, 1, 1), (1,), ()])
@pytest.mark.parametrize("swapped", [False, True])
def test_add_into_existing_conv_bias(shape, swapped):
    model = _model(
        f"""
        g (float[1,3,8,8] X) => (float[1,4,6,6] Z)
        {{
          c = Conv(X, W, B)
          Z = Add({"A, c" if swapped else "c, A"})
        }}
        """,
        [("W", _weights(4, 3, 3, 3)), ("B", _weights(4)), ("A", _weights(*shape))],
    )
    _, ops = _simplify(model, (1, 3, 8, 8))
    assert ops == {"Conv": 1}


@pytest.mark.parametrize("shape", [(1, 1, 6, 6), (1, 4, 6, 6), (6,)])
def test_spatial_add_is_kept(shape):
    model = _model(
        """
        g (float[1,3,8,8] X) => (float[1,4,6,6] Z)
        {
          c = Conv(X, W, B)
          Z = Add(c, A)
        }
        """,
        [("W", _weights(4, 3, 3, 3)), ("B", _weights(4)), ("A", _weights(*shape))],
    )
    _, ops = _simplify(model, (1, 3, 8, 8))
    assert ops == {"Conv": 1, "Add": 1}


# Square weights, so that scaling the wrong axis would go unnoticed by shape.
@pytest.mark.parametrize("group, expected", [(1, {"ConvTranspose": 1}), (2, None)])
def test_affine_after_conv_transpose(group, expected):
    model = _model(
        f"""
        g (float[1,4,8,8] X) => (float[1,4,10,10] Z)
        {{
          c = ConvTranspose<group = {group}>(X, W, B)
          m = Mul(c, S)
          Z = Add(m, A)
        }}
        """,
        [
            ("W", _weights(4, 4 // group, 3, 3)),
            ("B", _weights(4)),
            ("S", _weights(1, 4, 1, 1)),
            ("A", _weights(1, 4, 1, 1)[:, ::-1].copy()),
        ],
    )
    _, ops = _simplify(model, (1, 4, 8, 8))
    if expected is None:
        assert ops["Mul"] == 1
    else:
        assert ops == expected


# Transpose + Reshape


def test_transpose_of_unit_axes_before_reshape():
    model = _model(
        """
        g (float[1,1,H,20] X) => (float[1,L,1] Z)
        <int64[3] t = {1, -1, 1}>
        {
          a = Transpose<perm = [0, 2, 3, 1]>(X)
          Z = Reshape(a, t)
        }
        """
    )
    _, ops = _simplify(model, (1, 1, 5, 20))
    assert ops == {"Reshape": 1}


@pytest.mark.parametrize("channels", ["1", "2", "C"])
def test_reshape_zero_after_transpose(channels):
    # The 0 copies a dimension of the Transpose's output, not of X.
    model = _model(
        f"""
        g (float[2,{channels},3,4] X) => (float[2,3,L] Z)
        <int64[3] t = {{0, 0, -1}}>
        {{
          a = Transpose<perm = [0, 2, 3, 1]>(X)
          Z = Reshape(a, t)
        }}
        """
    )
    _, ops = _simplify(model, (2, 2 if channels == "2" else 1, 3, 4))
    assert ops["Transpose"] == (0 if channels == "1" else 1)


# expand()


def test_where_on_minus_one_shape():
    model = _model(
        """
        g (float[N,3] X) => (float[N,3] Z)
        <int64 zero = {0}, int64[1] axes = {0}, int64[1] three = {3},
         int64[2] minus = {-1, -1}, int64[2] ones = {1, 1}, float[1,1] c = {2.0}>
        {
          s = Shape(X)
          d = Gather<axis = 0>(s, zero)
          n = Unsqueeze(d, axes)
          t = Concat<axis = 0>(n, three)
          e = Equal(t, minus)
          w = Where(e, ones, t)
          Z = Expand(c, w)
        }
        """
    )
    _, ops = _simplify(model, (4, 3))
    assert not {"Where", "Equal"} & set(ops)


@pytest.mark.parametrize("compared", ["-1, 4", "0, 0"])
def test_where_on_possible_size_is_kept(compared):
    model = _model(
        f"""
        g (float[N,M] X) => (int64[2] Z)
        <int64[2] other = {{{compared}}}, int64[2] ones = {{1, 1}}>
        {{
          s = Shape(X)
          e = Equal(s, other)
          Z = Where(e, ones, s)
        }}
        """
    )
    _, ops = _simplify(model, (4, 4), (0, 2))
    assert ops["Where"] == 1
