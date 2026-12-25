"""Constant folding of ``If``/``Loop``/``Scan`` nodes and of sequences.

A control flow node is folded when its inputs, and everything its bodies read
from outside, are constant. A constant sequence cannot be stored in the model,
so the nodes that make it are run again for whatever reads it.
"""

import numpy as np
import onnx
import pytest
from onnx import numpy_helper, parser

import onnxsim

# The judge is ONNX Runtime: onnx's reference evaluator gets loops that carry a
# sequence wrong.
ort = pytest.importorskip("onnxruntime")


def _model(body, initializer=(), opset=18):
    model = parser.parse_model(
        f'<ir_version: 8, opset_import: ["" : {opset}]> agraph {body}'
    )
    model.graph.initializer.extend(
        numpy_helper.from_array(np.asarray(v), k) for k, v in initializer
    )
    onnx.checker.check_model(model, full_check=True)
    return model


def _ops(model):
    return [n.op_type for n in model.graph.node if n.op_type != "Constant"]


def _run(model, feeds):
    session = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    return session.run(None, feeds)


def _simplify(model, feeds, **kwargs):
    sim, ok = onnxsim.simplify(model, **kwargs)
    assert ok
    onnx.checker.check_model(sim, full_check=True)
    expected = _run(model, feeds)
    actual = _run(sim, feeds)
    for e, a in zip(expected, actual):
        np.testing.assert_allclose(a, e)
    return sim


X = {"x": np.arange(6, dtype=np.float32)}

# What torch.onnx exports for as_strided: the indices are added up one dimension
# at a time, and the list of ones is a sequence. The If keeps the loop from
# being unrolled.
AS_STRIDED = """
(float[6] x) => (float[3, 2] y) {
  ones = SequenceEmpty<dtype = 7>()
  ones_out, index = Loop(rank, , ones, zero) <body = strides
    (int64 i, bool c, seq(int64[1]) s, int64[] acc)
    => (bool c_out, seq(int64[1]) s_out, int64[] acc_out) {
      last = Sub(rank, one)
      j = Sub(last, i)
      jt = Reshape(j, minus_one)
      size = Gather<axis = 0>(sizes, jt)
      stride = Gather<axis = 0>(strides, jt)
      n = Squeeze(size)
      range = Range(zero, n, one)
      steps = Mul(range, stride)
      first = Equal(i, zero)
      shape = If(first) <
        then_branch = a () => (int64[d] sa) { sa = Identity(size) },
        else_branch = b () => (int64[e] sb) {
          tail = ConcatFromSequence<axis = 0>(s)
          sb = Concat<axis = 0>(size, tail)
        }
      >
      shaped = Reshape(steps, shape)
      acc_out = Add(acc, shaped)
      s_out = SequenceInsert(s, one_1d)
      c_out = Identity(c)
    }>
  y = Gather<axis = 0>(x, index)
}
"""
AS_STRIDED_CONSTANTS = [
    ("rank", np.int64(2)),
    ("zero", np.int64(0)),
    ("one", np.int64(1)),
    ("minus_one", np.int64([-1])),
    ("one_1d", np.int64([1])),
    ("sizes", np.int64([3, 2])),
    ("strides", np.int64([2, 1])),
]


@pytest.mark.parametrize("include_subgraph", [False, True])
def test_loop_over_constants_with_a_sequence(include_subgraph, capfd):
    model = _model(AS_STRIDED, AS_STRIDED_CONSTANTS)
    sim = _simplify(model, X, include_subgraph=include_subgraph)
    assert _ops(sim) in (["Gather"], ["Reshape"])
    assert "failed to run" not in capfd.readouterr().err


def test_loop_over_constants_model_proto_folder():
    # A rewriter makes simplify() use the other of its two folders.
    model = _model(AS_STRIDED, AS_STRIDED_CONSTANTS)
    sim = _simplify(model, X, custom_rewriter=lambda m: False)
    assert _ops(sim) in (["Gather"], ["Reshape"])


def test_constant_sequence_ops():
    model = _model(
        """
        (float[6] x) => (float[6] y) {
          empty = SequenceEmpty<dtype = 1>()
          s1 = SequenceInsert(empty, a)
          s2 = SequenceInsert(s1, b)
          ab = ConcatFromSequence<axis = 0>(s2)
          y = Add(x, ab)
        }
        """,
        [("a", np.ones(2, "f")), ("b", np.full(4, 2, "f"))],
    )
    assert _ops(_simplify(model, X)) == ["Add"]


LOOP_READS = """
(float[6] x) => (float[6] y) {
  out = Loop(trips, , start) <body = b
    (int64 i, bool c, float[6] v) => (bool c_out, float[6] v_out) {
      first = Equal(i, zero)
      v_out = If(first) <
        then_branch = t () => (float[6] p) { p = Add(v, NAME) },
        else_branch = e () => (float[6] q) { q = Mul(v, k) }
      >
      c_out = Identity(c)
    }>
  y = Add(out, x)
}
"""
LOOP_CONSTANTS = [
    ("trips", np.int64(3)),
    ("zero", np.int64(0)),
    ("k", np.float32(2)),
    ("start", np.arange(6, dtype="f")),
]


def test_loop_reading_constants_from_nested_bodies():
    sim = _simplify(_model(LOOP_READS.replace("NAME", "k"), LOOP_CONSTANTS), X)
    assert _ops(sim) == ["Add"]


def test_loop_reading_an_input_from_a_nested_body_is_kept():
    # Its own inputs are constant, but what a branch reads is not.
    sim = _simplify(_model(LOOP_READS.replace("NAME", "x"), LOOP_CONSTANTS), X)
    assert "Loop" in _ops(sim)


def test_random_loop_is_kept():
    model = _model(
        LOOP_READS.replace("Mul(v, k)", "RandomNormalLike(v)").replace("NAME", "k"),
        LOOP_CONSTANTS,
    )
    sim, _ = onnxsim.simplify(model)
    assert "Loop" in _ops(sim)


def test_loop_with_a_large_output_is_kept():
    model = _model(LOOP_READS.replace("NAME", "k"), LOOP_CONSTANTS)
    sim = _simplify(model, X, tensor_size_threshold="16B")
    assert "Loop" in _ops(sim)


def test_loop_with_a_sequence_output_is_kept():
    model = _model(
        """
        (float[6] x) => (float[6] y) {
          empty = SequenceEmpty<dtype = 1>()
          s = Loop(trips, , empty) <body = b
            (int64 i, bool c, seq(float[2]) v) => (bool c_out, seq(float[2]) v_out) {
              v_out = SequenceInsert(v, a, i)
              c_out = Identity(c)
            }>
          extra = SequenceLength(s)
          n = Cast<to = 1>(extra)
          y = Add(x, n)
        }
        """,
        [("a", np.ones(2, "f")), ("trips", np.int64(3))],
    )
    _simplify(model, X)
    _simplify(model, X, skipped_optimizers=["eliminate_loop_with_const_trip_count"])
