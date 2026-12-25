"""Fusions of Reshape, Transpose and Concat chains that exporters leave behind."""

import itertools
from collections import Counter

import numpy as np
import onnxruntime as ort
import pytest
from onnx import parser

import onnxsim


def _model(body, opset=17):
    return parser.parse_model(f'<ir_version: 8, opset_import: ["": {opset}]> {body}')


def _ops(model):
    return Counter(n.op_type for n in model.graph.node if n.op_type != "Constant")


def _run(model, feeds):
    return ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    ).run(None, feeds)


def _simplify(model, *feeds):
    """Simplify, and check that every one of the feeds gives the same outputs."""
    simplified, _ = onnxsim.simplify(model)
    for feed in feeds:
        for a, b in zip(_run(model, feed), _run(simplified, feed)):
            np.testing.assert_array_equal(a, b)
    return simplified


def _arange(*shape):
    return np.arange(np.prod(shape), dtype=np.float32).reshape(shape)


def _dims(shape):
    return ", ".join(map(str, shape))


def _transpose_reshape_transpose(shape, perm1, target, perm2):
    out = [target[i] for i in perm2]
    return _model(
        f"""
        g (float[{_dims(shape)}] x) => (float[{_dims(out)}] y)
        <int64[{len(target)}] target = {{{_dims(target)}}}>
        {{
            a = Transpose<perm = [{_dims(perm1)}]>(x)
            b = Reshape(a, target)
            y = Transpose<perm = [{_dims(perm2)}]>(b)
        }}
        """
    )


# --- Transpose, Reshape, Transpose -------------------------------------------


def test_window_partition_needs_one_transpose():
    model = _transpose_reshape_transpose(
        [1, 6, 8, 12], [0, 2, 3, 1], [1, 2, 4, 3, 4, 6], [0, 1, 3, 2, 4, 5]
    )
    assert _ops(_simplify(model, {"x": _arange(1, 6, 8, 12)})) == {
        "Reshape": 1,
        "Transpose": 1,
    }


def test_window_reverse_needs_one_transpose():
    model = _transpose_reshape_transpose(
        [2, 2, 3, 4, 4, 6], [0, 1, 3, 2, 4, 5], [2, 8, 12, 6], [0, 3, 1, 2]
    )
    assert _ops(_simplify(model, {"x": _arange(2, 2, 3, 4, 4, 6)})) == {
        "Reshape": 1,
        "Transpose": 1,
    }


def test_reshape_that_mixes_dims_is_kept():
    # [4, 6] -> [3, 8] neither splits nor merges whole dimensions.
    model = _transpose_reshape_transpose([6, 4], [1, 0], [3, 8], [1, 0])
    assert _ops(_simplify(model, {"x": _arange(6, 4)}))["Transpose"] == 2


def test_transposes_with_other_readers_are_kept():
    model = _model(
        """
        g (float[2, 6, 8] x) => (float[4, 2, 2, 6] y, float[2, 8, 6] z)
        <int64[4] target = {2, 2, 4, 6}>
        {
            a = Transpose<perm = [0, 2, 1]>(x)
            b = Reshape(a, target)
            y = Transpose<perm = [2, 0, 1, 3]>(b)
            z = Relu(a)
        }
        """
    )
    assert _ops(_simplify(model, {"x": _arange(2, 6, 8)}))["Transpose"] == 2


def _factorizations(rng, size):
    """Random dims, some of them 1, with the given product."""
    dims = []
    while size > 1:
        factor = rng.choice([f for f in range(2, size + 1) if size % f == 0])
        dims.append(int(factor))
        size //= factor
    for _ in range(rng.integers(0, 3)):
        dims.insert(rng.integers(0, len(dims) + 1), 1)
    return dims or [1]


@pytest.mark.parametrize("seed", range(4))
def test_random_transpose_reshape_transpose(seed):
    rng = np.random.default_rng(seed)
    fused = 0
    for _ in range(60):
        shape = [int(d) for d in rng.choice([1, 2, 3, 4, 6], rng.integers(2, 5))]
        perm1 = rng.permutation(len(shape)).tolist()
        moved = [shape[i] for i in perm1]
        if rng.integers(2):
            target = list(itertools.chain(*(_factorizations(rng, d) for d in moved)))
        else:
            target = _factorizations(rng, int(np.prod(shape)))
        perm2 = rng.permutation(len(target)).tolist()
        model = _transpose_reshape_transpose(shape, perm1, target, perm2)
        simplified = _simplify(model, {"x": _arange(*shape)})
        fused += _ops(simplified)["Transpose"] <= 1
    assert fused > 20


# --- Concat ------------------------------------------------------------------


def test_concat_shared_by_concats_is_inlined():
    model = _model(
        """
        g (float[1, 2, 4] a, float[1, 3, 4] b, float[1, 1, 4] h)
            => (float[1, 6, 4] y, float[1, 7, 4] z)
        {
            c = Concat<axis = 1>(a, b)
            t = Relu(h)
            y = Concat<axis = 1>(t, c)
            z = Concat<axis = 1>(h, c, h)
        }
        """
    )
    feeds = {"a": _arange(1, 2, 4), "b": _arange(1, 3, 4), "h": _arange(1, 1, 4)}
    assert _ops(_simplify(model, feeds)) == {"Concat": 2, "Relu": 1}


@pytest.mark.parametrize("other_use", ["Relu(c)", "Concat<axis = 2>(c, c)"])
def test_concat_with_another_kind_of_reader_is_kept(other_use):
    model = _model(
        f"""
        g (float[1, 2, 4] a, float[1, 3, 4] b)
            => (float[1, 7, 4] y, float[1, 5, N] z)
        {{
            c = Concat<axis = 1>(a, b)
            y = Concat<axis = 1>(a, c)
            z = {other_use}
        }}
        """
    )
    simplified = _simplify(model, {"a": _arange(1, 2, 4), "b": _arange(1, 3, 4)})
    assert _ops(simplified) == _ops(model)


def test_concat_that_is_an_output_is_kept():
    model = _model(
        """
        g (float[1, 2, 4] a, float[1, 3, 4] b)
            => (float[1, 7, 4] y, float[1, 5, 4] c)
        {
            c = Concat<axis = 1>(a, b)
            y = Concat<axis = 1>(a, c)
        }
        """
    )
    simplified = _simplify(model, {"a": _arange(1, 2, 4), "b": _arange(1, 3, 4)})
    assert [o.name for o in simplified.graph.output] == ["y", "c"]
    assert _ops(simplified) == {"Concat": 2}


def test_concat_doubling_does_not_explode():
    doublings = "".join(f"x{i + 1} = Concat<axis = 0>(x{i}, x{i})\n" for i in range(16))
    model = _model(f"g (float[1] x0) => (float[65536] x16) {{ {doublings} }}")
    simplified = _simplify(model, {"x0": _arange(1)})
    assert max(len(n.input) for n in simplified.graph.node) <= 32


# --- Reshape, Reshape with a dynamic target ----------------------------------


def _reshape_twice(first, second):
    # x is [N, C, H * W]; h and w are read from image, as [1]-vectors.
    return _model(
        f"""
        g (float[N, 4, L] x, float[1, 1, H, W] image) => (float[A, B, C, D] y)
        <int64[1] two = {{2}}, int64[1] three = {{3}}, int64[1] one = {{1}},
         int64[1] four = {{4}}, int64[1] zero = {{0}}, int64[1] minus = {{-1}}>
        {{
            s = Shape(image)
            h = Gather<axis = 0>(s, two)
            w = Gather<axis = 0>(s, three)
            t1 = Concat<axis = 0>({first})
            t2 = Concat<axis = 0>({second})
            a = Reshape(x, t1)
            y = Reshape(a, t2)
        }}
        """
    )


_X = {"x": _arange(1, 4, 6), "image": np.zeros((1, 1, 2, 3), np.float32)}


def test_reshapes_to_the_same_dynamic_sizes_are_fused():
    model = _reshape_twice("one, one, four, h, w", "one, four, h, w")
    assert _ops(_simplify(model, _X))["Reshape"] == 1


def test_reshape_copying_a_dim_of_the_first_is_kept():
    # The 0 is `h` of the first Reshape, but would be 4 of x.
    model = _reshape_twice("one, h, w, four", "one, zero, four, minus")
    assert _ops(_simplify(model, _X))["Reshape"] == 2


def test_reshape_to_a_size_that_may_be_zero_is_kept():
    # `h` could be 0, a copy of the first Reshape's dimension: nothing but the
    # first Reshape's own target, past the rank of x, rules that out.
    model = _reshape_twice("one, four, minus, one", "one, four, h, w")
    assert _ops(_simplify(model, _X))["Reshape"] == 2


# --- Reshape, then a Transpose that only moves dimensions of size 1 ----------


def _reshape_transpose(node, perm, x="24, 256", y="24, 1, 256"):
    return _model(
        f"""
        g (float[{x}] x) => (float[{y}] y)
        <int64[3] target = {{1, -1, 256}}, int64[1] zero = {{0}}>
        {{ a = {node} y = Transpose<perm = [{_dims(perm)}]>(a) }}
        """
    )


@pytest.mark.parametrize(
    "node, x",
    [
        ("Reshape(x, target)", "24, 256"),
        ("Unsqueeze(x, zero)", "24, 256"),
        ("Squeeze(x, zero)", "1, 1, 24, 256"),
        ("Reshape(x, target)", "N, 256"),
        ("Unsqueeze(x, zero)", "N, 256"),
    ],
)
def test_transpose_of_a_unit_dim_joins_the_reshape(node, x):
    model = _reshape_transpose(node, [1, 0, 2], x, f"{x.split(', ')[-2]}, 1, 256")
    feed = _arange(1, 1, 24, 256) if "Squeeze(" in node[:8] else _arange(24, 256)
    simplified = _simplify(model, {"x": feed})
    assert sum(_ops(simplified).values()) == 1
    assert _ops(simplified)["Transpose"] == 0


def test_transpose_that_moves_data_after_a_reshape_is_kept():
    model = _reshape_transpose("Reshape(x, target)", [0, 2, 1], y="1, 256, 24")
    assert _ops(_simplify(model, {"x": _arange(24, 256)}))["Transpose"] == 1


def test_unit_transpose_with_two_unknown_sizes_is_kept():
    model = _reshape_transpose("Unsqueeze(x, zero)", [1, 0, 2], "N, M", "N, 1, M")
    simplified = _simplify(model, {"x": _arange(3, 4)}, {"x": _arange(0, 4)})
    assert _ops(simplified) == {"Unsqueeze": 1, "Transpose": 1}
