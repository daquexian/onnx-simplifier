"""Constant folding must not store constants that bloat the model.

Exporters spell ``x[:, i:, :] = y`` as a ScatterND whose indices are built with
Expand and Concat from a few bytes. Storing every index table made some stereo
models many times larger, or too large for protobuf.
"""

from collections import Counter

import numpy as np
import onnx
import onnxruntime as ort
from onnx import parser

import onnxsim


def _model(body, opset=16):
    return parser.parse_model(f'<ir_version: 8, opset_import: ["": {opset}]> {body}')


def _ops(model):
    return Counter(n.op_type for n in model.graph.node if n.op_type != "Constant")


def _same_outputs(a, b, feeds):
    run = [
        ort.InferenceSession(
            m.SerializeToString(), providers=["CPUExecutionProvider"]
        ).run(None, feeds)
        for m in (a, b)
    ]
    for x, y in zip(*run):
        np.testing.assert_array_equal(x, y)


def _slice_assign(shape_of_expand):
    """x[i] = y for i in (0, 1), with 4.8 MB of indices each."""
    body = ""
    for i in range(2):
        body += f"""
            at{i} = Constant<value = int64[1, 1, 1] {{{i}}}>()
            {shape_of_expand.format(i=i)}
            ats{i} = Expand(at{i}, shape{i})
            rows{i} = Expand(row, shape{i})
            cols{i} = Expand(col, shape{i})
            ats_u{i} = Unsqueeze(ats{i}, last)
            rows_u{i} = Unsqueeze(rows{i}, last)
            cols_u{i} = Unsqueeze(cols{i}, last)
            index{i} = Concat<axis = -1>(ats_u{i}, rows_u{i}, cols_u{i})
            x{i + 1} = ScatterND(x{i}, index{i}, y)
        """
    return _model(
        f"""
        g (float[2, 400, 500] x0, float[1, 400, 500] y) => (float[2, 400, 500] x2)
        <int64[1] last = {{-1}}, int64[3] target = {{1, 400, 500}},
         int64[3] ones = {{1, 1, 1}}, int64[3] minus = {{-1, -1, -1}},
         int64[3] row_shape = {{1, 400, 1}}>
        {{
            start = Constant<value = int64 {{0}}>()
            rows_end = Constant<value = int64 {{400}}>()
            cols_end = Constant<value = int64 {{500}}>()
            step = Constant<value = int64 {{1}}>()
            row_range = Range(start, rows_end, step)
            row = Reshape(row_range, row_shape)
            col = Range(start, cols_end, step)
            {body}
        }}
        """
    )


def _check_slice_assign(model):
    small, _ = onnxsim.simplify(model, tensor_size_threshold="1MB")
    assert small.ByteSize() < 20_000
    assert _ops(small)["Concat"] == 2
    # What the tables are computed from is still folded.
    assert not {"Range", "Reshape", "Equal", "Where"} & set(_ops(small))

    stored, _ = onnxsim.simplify(model)
    assert _ops(stored) == {"ScatterND": 2}
    assert stored.ByteSize() > 9_000_000

    rng = np.random.default_rng(0)
    feeds = {
        "x0": rng.random((2, 400, 500), np.float32),
        "y": rng.random((1, 400, 500), np.float32),
    }
    _same_outputs(model, small, feeds)
    _same_outputs(model, stored, feeds)
    again, _ = onnxsim.simplify(small, tensor_size_threshold="1MB")
    assert _ops(again) == _ops(small)


def test_index_tables_over_the_threshold_are_not_stored():
    _check_slice_assign(_slice_assign("shape{i} = Identity(target)"))


def test_index_tables_whose_size_is_only_known_after_a_round_are_not_stored():
    # As torch.Tensor.expand is exported. No shape inference sees through it
    # until the Where is folded.
    _check_slice_assign(
        _slice_assign(
            """
            is_minus{i} = Equal(target, minus)
            shape{i} = Where(is_minus{i}, ones, target)
            """
        )
    )


def _expands(count):
    decl = ", ".join(f"int8[1] c{i} = {{{i + 1}}}" for i in range(count))
    body = "\n".join(
        f"big{i} = Expand(c{i}, shape)\n neg{i} = Neg(big{i})\n y{i} = Add(x, neg{i})"
        for i in range(count)
    )
    outputs = ", ".join(f"int8[40, 1000000] y{i}" for i in range(count))
    return _model(
        f"""
        g (int8[40, 1000000] x) => ({outputs})
        <int64[2] shape = {{40, 1000000}}, {decl}> {{ {body} }}
        """
    )


def test_constants_that_grow_the_model_too_much_together_are_not_stored():
    model, _ = onnxsim.simplify(_expands(3))
    assert model.ByteSize() < 10_000
    assert _ops(model) == {"Expand": 3, "Neg": 3, "Add": 3}


def test_a_few_large_constants_are_still_stored():
    model, _ = onnxsim.simplify(_expands(2))
    assert _ops(model) == {"Add": 2}


def test_a_small_result_of_a_large_constant_is_folded():
    model = _model(
        """
        g (float[2, 1] x) => (float[2, 1] y, float[2, 1000000] z)
        <float[2, 1] c = {1, 2}, int64[2] shape = {2, 1000000}>
        {
            big = Expand(c, shape)
            doubled = Add(big, big)
            top = ReduceMax<axes = [1], keepdims = 1>(doubled)
            y = Mul(x, top)
            z = Mul(x, doubled)
        }
        """
    )
    small, _ = onnxsim.simplify(model, tensor_size_threshold="1MB")
    assert small.ByteSize() < 10_000
    assert _ops(small) == {"Expand": 1, "Add": 1, "Mul": 2}
    _same_outputs(model, small, {"x": np.array([[3], [4]], np.float32)})


def test_index_tables_are_not_stored_with_a_custom_rewriter():
    model = _slice_assign("shape{i} = Identity(target)")
    calls = []

    def rewriter(m):
        calls.append(m.ByteSize())
        return m

    simplified, _ = onnxsim.simplify(
        model, custom_rewriter=rewriter, tensor_size_threshold="1MB"
    )
    plain, _ = onnxsim.simplify(model, tensor_size_threshold="1MB")
    assert calls and max(calls) < 20_000
    assert _ops(simplified) == _ops(plain)


def test_gathered_position_bias_is_not_stored():
    # Attention with relative positions reads a small learned table with a large
    # index. The result is 8 times the index, per block (ZoeDepth: 24 blocks,
    # 1.4 GB to 2.3 GB).
    n = 256
    rng = np.random.default_rng(0)
    model = _model(
        f"""
        g (float[1, 16, {n}, {n}] x) => (float[1, 16, {n}, {n}] y)
        <int64[3] square = {{{n}, {n}, 16}}, int64[1] front = {{0}}>
        {{
            rows = Gather<axis = 0>(table, index)
            bias = Reshape(rows, square)
            heads = Transpose<perm = [2, 0, 1]>(bias)
            batched = Unsqueeze(heads, front)
            y = Add(x, batched)
        }}
        """
    )
    model.graph.initializer.extend(
        [
            onnx.numpy_helper.from_array(
                rng.random((961, 16)).astype(np.float32), "table"
            ),
            onnx.numpy_helper.from_array(rng.integers(0, 961, n * n), "index"),
        ]
    )
    small, _ = onnxsim.simplify(model, tensor_size_threshold="1MB")
    assert small.ByteSize() < model.ByteSize() * 1.1
    _same_outputs(model, small, {"x": np.zeros((1, 16, n, n), np.float32)})
