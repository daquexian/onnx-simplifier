"""Tests for ``onnxsim.proved_grad`` -- gradients emitted by the
machine-checked ``backward`` of nfcxx's ``lean/Autograd``.

The proof covers the reverse sweep and every rule; it does not cover the text
going into the library or the nodes built from what comes out, which is what
``onnxsim/proved_grad.py`` itself adds. So the experiment here is the one
``tests/test_graph_grad.py`` runs -- the emitted backward through onnxruntime
against a float64 central finite difference -- which exercises exactly that
uncovered layer end to end, plus a comparison with
:func:`onnxsim.graph_grad.build_backward` on the same slice.

The library is built outside this repository, so everything that needs it is
skipped unless ``ONNXSIM_PROVED_AUTOGRAD`` names it; the refusals that do not
need it always run.
"""

import os
import sys

import numpy as np
import onnx
import pytest
from onnx.reference import ReferenceEvaluator
from test_graph_grad import (
    LayerNormalization,
    _as_double,
    _feeds,
    _finite_difference,
    _model,
    _static_shapes,
)

from onnxsim import graph_grad, proved_grad, qat_graph

ort = pytest.importorskip("onnxruntime")

needs_library = pytest.mark.skipif(
    not proved_grad.available(),
    reason=f"set {proved_grad.ENV_VAR} to the library built from nfcxx's lean/Autograd",
)


def _backward_model(model, targets, build):
    """``model``'s forward followed by the backward ``build`` emits, with the
    requested gradients as outputs ``grad_<target>``."""
    shapes = _static_shapes(model)
    output = model.graph.output[0].name
    b = qat_graph.GraphBuilder("bw_")
    b.initializer = list(model.graph.initializer)
    grads = build(b, list(model.graph.node), shapes, {output: "dY"}, targets)
    nodes = list(model.graph.node) + list(b.nodes)
    outputs = []
    for target in targets:
        nodes.append(
            onnx.helper.make_node("Identity", [grads[target]], [f"grad_{target}"])
        )
        outputs.append(
            onnx.helper.make_tensor_value_info(
                f"grad_{target}", onnx.TensorProto.FLOAT, shapes[target]
            )
        )
    inputs = list(model.graph.input) + [
        onnx.helper.make_tensor_value_info("dY", onnx.TensorProto.FLOAT, shapes[output])
    ]
    graph = onnx.helper.make_graph(
        nodes, "backward", inputs, outputs, initializer=list(b.initializer)
    )
    opset_imports = [onnx.helper.make_opsetid("", 17)]
    opset_imports += [onnx.helper.make_opsetid(fn.domain, 1) for fn in b.functions]
    built = onnx.helper.make_model(
        graph, functions=list(b.functions), opset_imports=opset_imports
    )
    built.ir_version = 8
    onnx.checker.check_model(built)
    if b.functions:
        built = onnx.inliner.inline_local_functions(built)
    return built


def _run(model, feeds, seed):
    session = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    return session.run(None, dict(feeds, dY=seed))


_CASES = {
    "matmul": """
        g (float[3,4] A, float[4,5] B) => (float[3,5] Y) {
          Y = MatMul(A, B)
        }
        """,
    "elementwise": """
        g (float[2,3] X, float[2,3] W) => (float[2,3] Y) {
          P = Mul(X, W)
          D = Sub(P, X)
          N = Neg(D)
          I = Identity(N)
          Y = Add(I, W)
        }
        """,
    "activations": """
        g (float[4] X) => (float[4] Y) {
          E = Exp(X)
          T = Tanh(E)
          S = Sigmoid(X)
          R = Relu(X)
          U = Add(T, S)
          Y = Add(U, R)
        }
        """,
    # X is read three times, by two different ops: its adjoint is a sum.
    "fan_out": """
        g (float[3,3] X) => (float[3,3] Y) {
          S = Mul(X, X)
          T = Transpose(X)
          M = MatMul(S, T)
          Y = Tanh(M)
        }
        """,
    "mlp": """
        g (float[2,3] X, float[3,4] W1, float[4,2] W2, float[2,2] S) => (float[2,2] Y) {
          H = MatMul(X, W1)
          A = Tanh(H)
          O = MatMul(A, W2)
          Y = Mul(O, S)
        }
        """,
    "transpose_perm": """
        g (float[2,5] X, float[2,5] W) => (float[2,2] Y) {
          T = Transpose <perm = [1, 0]> (W)
          Y = MatMul(X, T)
        }
        """,
    # A bias of shape [3] and a scale of shape [2,1] against a [2,3] matrix:
    # their gradients are sums over the axes they were repeated along.
    "broadcast": """
        g (float[2,3] X, float[3] B, float[2,1] S) => (float[2,3] Y) {
          P = Add(X, B)
          Q = Mul(P, S)
          Y = Sub(B, Q)
        }
        """,
    "broadcast_rank": """
        g (float[2,3,4] X, float[3,1] B, float[1] C) => (float[2,3,4] Y) {
          P = Mul(X, B)
          Y = Div(P, C)
        }
        """,
    # A linear layer the way exporters write it.
    "gemm": """
        g (float[4,3] X, float[5,3] W, float[5] B) => (float[4,5] Y) {
          H = Gemm <transB = 1> (X, W, B)
          Y = Relu(H)
        }
        """,
    "gemm_plain": """
        g (float[3,4] A, float[2,4] W, float[3,3] C) => (float[2,3] Y) {
          T = Gemm <transA = 1, transB = 1> (A, C)
          Y = Gemm(W, T)
        }
        """,
    # X / |X| along the last axis, with the pieces a normalization is made of.
    "normalize": """
        g (float[2,3] X) => (float[2,3] Y)
        <int64[1] axes = {1}>
        {
          Q = Mul(X, X)
          N = ReduceSum <keepdims = 1> (Q, axes)
          R = Sqrt(N)
          U = Div(X, R)
          L = Log(R)
          C = Reciprocal(L)
          Y = Mul(U, C)
        }
        """,
    "reduce_leading": """
        g (float[4,3] X, float[3] V) => (float[4,3] Y)
        <int64[1] axes = {0}, int64[2] shape = {4, 3}>
        {
          T = ReduceSum <keepdims = 0> (X, axes)
          D = Sub(X, T)
          E = Expand(V, shape)
          Y = Mul(D, E)
        }
        """,
    "reduce_all": """
        g (float[2,3] X, float[2,3] W) => (float[1,1] Y) {
          P = Mul(X, W)
          Y = ReduceSum(P)
        }
        """,
    # keepdims=0 over axes in the middle, a mean, and the axes put back.
    "reduce_middle": """
        g (float[2,3,4] X, float[2,4] W) => (float[2,3,4] Y)
        <int64[1] mid = {1}, int64[2] outer = {0, 2}>
        {
          S = ReduceSum <keepdims = 0> (X, mid)
          P = Mul(S, W)
          M = ReduceMean <axes = [0, 2], keepdims = 0> (X)
          U = Unsqueeze(M, outer)
          Q = Unsqueeze(P, mid)
          V = Add(Q, U)
          Z = Squeeze(U, outer)
          T = Unsqueeze(Z, outer)
          W2 = Mul(V, T)
          Y = Mul(X, W2)
        }
        """,
    "softmax": """
        g (float[2,3,4] X, float[2,3,4] W) => (float[2,3,4] Y) {
          S = Softmax(X)
          T = Softmax <axis = 1> (W)
          Y = Mul(S, T)
        }
        """,
    "logsoftmax": """
        g (float[3,5] X, float[3,5] W) => (float[3,5] Y) {
          L = LogSoftmax <axis = 1> (X)
          M = LogSoftmax <axis = 0> (W)
          Y = Mul(L, M)
        }
        """,
    # Batch axes [2] and [1] broadcast; the last two axes are swapped.
    "batched_matmul": """
        g (float[2,3,4] A, float[1,5,4] B, float[5,2] C) => (float[2,3,2] Y) {
          T = Transpose <perm = [0, 2, 1]> (B)
          P = MatMul(A, T)
          Y = MatMul(P, C)
        }
        """,
    "layernorm": """
        g (float[2,3,4] X, float[4] S, float[4] B) => (float[2,3,4] Y) {
          N = LayerNormalization <axis = -1, epsilon = 1e-3> (X, S, B)
          Y = Softmax(N)
        }
        """,
    "layernorm_two_axes": """
        g (float[2,3,4] X, float[3,4] S) => (float[2,3,4] Y) {
          Y = LayerNormalization <axis = 1> (X, S)
        }
        """,
    "batchnorm": """
        g (float[2,3,4,4] X, float[3] S, float[3] B, float[3] M, float[3] V) => (float[2,3,1,1] Y) {
          N = BatchNormalization <epsilon = 1e-3> (X, S, B, M, V)
          I = InstanceNormalization <epsilon = 1e-2> (N, S, B)
          Y = GlobalAveragePool(I)
        }
        """,
    "conv": """
        g (float[2,2,5,5] X, float[3,2,3,3] W, float[3] B) => (float[2,3,3,3] Y) {
          Y = Conv <strides = [2, 2], pads = [1, 1, 1, 1]> (X, W, B)
        }
        """,
    "conv_dilated": """
        g (float[1,2,7,6] X, float[2,2,2,3] W) => (float[1,2,5,3] Y) {
          Y = Conv <dilations = [2, 1], pads = [0, 1, 0, 0], strides = [1, 2]> (X, W)
        }
        """,
    "conv_same": """
        g (float[1,1,5,4] X, float[2,1,3,2] W) => (float[1,2,3,2] Y) {
          Y = Conv <auto_pad = "SAME_UPPER", strides = [2, 2]> (X, W)
        }
        """,
    # A small CNN: convolution, both pools, flatten, a linear layer. Tanh, not
    # Relu, ahead of the pools: Relu's exact zeros tie inside a MaxPool window,
    # and at a tie a maximum has no derivative to compare against.
    "cnn": """
        g (float[2,1,6,6] X, float[2,1,3,3] W, float[2] B, float[4,2] V) => (float[2,4] Y) {
          C = Conv(X, W, B)
          R = Tanh(C)
          A = AveragePool <kernel_shape = [2, 2], strides = [1, 1], pads = [1, 0, 0, 1], count_include_pad = 1> (R)
          M = MaxPool <kernel_shape = [2, 2], strides = [2, 2]> (A)
          G = GlobalAveragePool(M)
          F = Flatten(G)
          Y = Gemm <transB = 1> (F, V)
        }
        """,
    "reshape": """
        g (float[2,3,4] X, float[6,4] W) => (float[4,6] Y)
        <int64[2] shape = {-1, 4}, int64[2] back = {4, 6}>
        {
          R = Reshape(X, shape)
          P = Mul(R, W)
          Y = Reshape(P, back)
        }
        """,
    "piecewise": """
        g (float[3,4] X, float[4] S) => (float[3,4] Y) {
          A = Abs(X)
          L = LeakyRelu <alpha = 0.2> (X)
          E = Elu <alpha = 1.5> (X)
          P = PRelu(X, S)
          T = Softplus(X)
          F = Erf(X)
          U = Add(A, L)
          V = Add(E, P)
          W = Mul(T, F)
          Q = Add(U, V)
          Y = Add(Q, W)
        }
        """,
    "extremes": """
        g (float[3,4] X, float[4] B, float[3,1] C) => (float[3,4] Y)
        <float lo = {-0.4}, float hi = {0.6}>
        {
          M0 = Max(X, B)
          M = Max(M0, C)
          N = Min(X, B)
          K = Clip(X, lo, hi)
          J = Clip(X, lo)
          S = Add(M, N)
          T = Add(K, J)
          Y = Mul(S, T)
        }
        """,
    "reduce_extremes": """
        g (float[2,3,4] X, float[2,4] W) => (float[2,1,4] Y)
        <int64[1] mid = {1}>
        {
          A = ReduceMax <axes = [1], keepdims = 0> (X)
          B = ReduceMin <axes = [1], keepdims = 0> (X)
          C = ReduceMax <axes = [1], keepdims = 1> (X)
          D = ReduceMin <axes = [-2], keepdims = 1> (X)
          E = Mul(A, W)
          F = Sub(E, B)
          G = Unsqueeze(F, mid)
          H = Mul(C, D)
          Y = Add(G, H)
        }
        """,
    "where": """
        g (float[3,4] X, float[4] Z) => (float[3,4] Y) {
          C = Greater(X, Z)
          N = IsNaN(X)
          A = Where(C, X, Z)
          Y = Where(N, Z, A)
        }
        """,
    # Every operator that only moves entries around: each is one index table.
    "moves": """
        g (float[2,3,4] X, float[2,2,3] W) => (float[2,2,8] Y)
        <int64[2] starts = {1, -3}, int64[2] ends = {3, 100}, int64[2] axes = {1, 2}, int64[2] steps = {1, 2},
         int64[6] pads = {0, 1, 0, 0, 0, 1}, int64[2] picks = {2, 0}>
        {
          S = Slice(X, starts, ends, axes, steps)
          C = Concat <axis = 2> (S, W, S)
          P = Pad <mode = "reflect"> (C, pads)
          T = Transpose <perm = [0, 2, 1]> (P)
          Q = Transpose <perm = [2, 0, 1]> (T)
          G = Gather <axis = 0> (Q, picks)
          Y = Transpose <perm = [1, 0, 2]> (G)
        }
        """,
    "split": """
        g (float[2,6] X) => (float[2,3] Y)
        <int64[2] sizes = {2, 4}, int64[4] pads = {0, 1, 0, 0}>
        {
          A, B = Split <axis = 1> (X, sizes)
          D, M = Dropout(B)
          L, R = Split <axis = 1> (D)
          U = Mul(L, A)
          V = Sub(U, R)
          Y = Pad(V, pads)
        }
        """,
    "depth_to_space": """
        g (float[1,8,2,3] X, float[1,2,4,6] W) => (float[1,2,4,6] Y) {
          A = DepthToSpace <blocksize = 2> (X)
          B = DepthToSpace <blocksize = 2, mode = "CRD"> (X)
          C = Mul(A, W)
          Y = Add(C, B)
        }
        """,
    "conv_groups": """
        g (float[2,4,5,5] X, float[6,2,3,3] W, float[6] B, float[4,1,2,2] D) => (float[2,6,2,2] Y)
        <int64[1] s0 = {0}, int64[1] s1 = {6}, int64[1] s2 = {1}>
        {
          C = Conv <group = 2, pads = [1, 1, 1, 1]> (X, W, B)
          E = Conv <group = 4> (X, D)
          P = MaxPool <kernel_shape = [3, 3], strides = [2, 2], pads = [1, 0, 0, 1]> (C)
          Q = MaxPool <kernel_shape = [2, 2], strides = [2, 2]> (E)
          F = Concat <axis = 1> (Q, Q)
          G = Slice(F, s0, s1, s2)
          Y = Mul(P, G)
        }
        """,
    "one_spatial_axis": """
        g (float[2,3,9] X, float[4,3,3] W, float[4] B) => (float[2,4,2] Y) {
          C = Conv <strides = [2], pads = [1, 0]> (X, W, B)
          A = AveragePool <kernel_shape = [2], pads = [1, 1]> (C)
          Y = MaxPool <kernel_shape = [2], strides = [2], dilations = [2]> (A)
        }
        """,
    "pool_variants": """
        g (float[1,2,5,6] X) => (float[1,2,3,3] Y) {
          A = AveragePool <kernel_shape = [3, 2], strides = [2, 2], pads = [1, 0, 1, 0], count_include_pad = 0> (X)
          B = MaxPool <kernel_shape = [2, 2], strides = [1, 2], dilations = [2, 1]> (X)
          Y = Mul(A, B)
        }
        """,
    "gemm_scaled": """
        g (float[3,4] A, float[4,2] W, float[2] C) => (float[3,2] Y) {
          G = Gemm <alpha = 0.5, beta = 2.0> (A, W, C)
          H = Gemm <alpha = 3.0, transB = 1> (G, G)
          Y = MatMul(H, G)
        }
        """,
    "batchnorm_2d": """
        g (float[4,3] X, float[3] S, float[3] B, float[3] M, float[3] V) => (float[4,3] Y) {
          Y = BatchNormalization(X, S, B, M, V)
        }
        """,
}

# Inputs kept where the forward is smooth and well conditioned.
_OVERRIDES = {
    # Relu is not differentiable at 0.
    "activations": {"X": "away_from_zero"},
    "gemm": {"X": "positive", "W": "positive", "B": "positive"},
    "broadcast_rank": {"C": "positive"},
    # |X| stays above 1.5 per row, so its log stays away from 0.
    "normalize": {"X": "large"},
    # A variance is positive.
    "batchnorm": {"V": "positive"},
    "batchnorm_2d": {"V": "positive"},
}

# Looser where a normalization divides by a small spread: the finite
# difference of the float64 forward is still the reference.
_TOLERANCE = {
    "batchnorm": (5e-3, 5e-4),
    "layernorm": (5e-3, 5e-4),
    "layernorm_two_axes": (5e-3, 5e-4),
}


def _override(kind):
    def away_from_zero(rng, shape):
        x = rng.standard_normal(shape)
        return np.where(x >= 0, 1.0, -1.0) * (np.abs(x) + 0.5)

    def positive(rng, shape):
        return np.abs(rng.standard_normal(shape)) + 0.5

    def large(rng, shape):
        return positive(rng, shape) + 1.0

    return {"away_from_zero": away_from_zero, "positive": positive, "large": large}[
        kind
    ]


@needs_library
@pytest.mark.parametrize("name", sorted(_CASES))
def test_proved_gradient_matches_finite_differences(name):
    model = _model(_CASES[name])
    rng = np.random.default_rng(0)
    targets = [value.name for value in model.graph.input]
    overrides = {k: _override(v) for k, v in _OVERRIDES.get(name, {}).items()}
    feeds = _feeds(model, rng, overrides)
    output_shape = _static_shapes(model)[model.graph.output[0].name]
    seed = rng.standard_normal(output_shape).astype(np.float32)

    built = _backward_model(model, targets, proved_grad.build_backward_proved)
    # Whatever the slice, the emitted nodes stay inside the allowlist the
    # execution providers implement (the copy-out Identity nodes aside).
    emitted = {
        node.op_type
        for node in built.graph.node[len(model.graph.node) :]
        if not node.output[0].startswith("grad_")
    }
    assert emitted <= graph_grad.BACKWARD_OPS, sorted(emitted - graph_grad.BACKWARD_OPS)
    proved = _run(built, feeds, seed)
    evaluator = ReferenceEvaluator(_as_double(model), new_ops=[LayerNormalization])
    feeds64 = {k: v.astype(np.float64) for k, v in feeds.items()}
    for target, got in zip(targets, proved):
        expected = _finite_difference(
            evaluator, feeds64, target, seed.astype(np.float64)
        )
        rtol, atol = _TOLERANCE.get(name, (2e-3, 2e-4))
        np.testing.assert_allclose(got, expected, rtol=rtol, atol=atol)


@needs_library
def test_proved_emits_only_proved_ops():
    model = _model(_CASES["mlp"])
    built = _backward_model(model, ["W1", "W2"], proved_grad.build_backward_proved)
    emitted = {n.op_type for n in built.graph.node[len(model.graph.node) :]}
    # ... and inside the allowlist the execution providers implement.
    assert emitted <= graph_grad.BACKWARD_OPS


@needs_library
def test_gradient_reads_a_rewritten_forward_value():
    """``Gemm <transB>`` is rewritten to ``Transpose`` + ``MatMul`` + ``Add``
    before it is differentiated, and the gradient of ``X`` reads that
    transposed weight: it has to be emitted, since the caller's graph has no
    such tensor."""
    model = _model(_CASES["gemm"])
    built = _backward_model(model, ["X"], proved_grad.build_backward_proved)
    emitted = built.graph.node[len(model.graph.node) :]
    assert any(n.op_type == "Transpose" and list(n.input) == ["W"] for n in emitted)


@needs_library
def test_shapes_that_do_not_fit_are_refused():
    # onnx's own shape inference would reject these models, so the slice is
    # handed over directly, the way a caller with stale shapes would.
    b = qat_graph.GraphBuilder("bw_")
    node = onnx.helper.make_node("MatMul", ["A", "B"], ["Y"])
    with pytest.raises(graph_grad.UnsupportedOpError, match="shape does not fit"):
        proved_grad.build_backward_proved(
            b, [node], {"A": [2, 3], "B": [4, 5]}, {"Y": "dY"}, ["A"]
        )
    node = onnx.helper.make_node("Add", ["A", "B"], ["Y"])
    with pytest.raises(graph_grad.UnsupportedOpError, match="do not broadcast"):
        proved_grad.build_backward_proved(
            b, [node], {"A": [2, 3], "B": [2]}, {"Y": "dY"}, ["A"]
        )
    assert b.nodes == []


@needs_library
def test_a_shape_that_does_not_follow_from_the_slice_is_refused():
    """The library works the shapes out itself; a caller whose own shape for
    a node disagrees is describing some other graph."""
    b, nodes, shapes = _slice(
        """
        g (float[1,2,5,5] A, float[2,2,3,3] W) => (float[1,2,3,3] Y) {
          Y = Conv(A, W)
        }
        """
    )
    shapes["Y"] = [1, 2, 4, 4]
    with pytest.raises(graph_grad.UnsupportedOpError, match="does not follow from"):
        proved_grad.build_backward_proved(b, nodes, shapes, {"Y": "dY"}, ["A"])
    assert b.nodes == []


@needs_library
def test_unreachable_target_raises():
    model = _model(
        """
        g (float[2] X, float[2] Z) => (float[2] Y) {
          Y = Neg(X)
          Q = Exp(Z)
        }
        """
    )
    with pytest.raises(ValueError, match="not reachable"):
        _backward_model(model, ["Z"], proved_grad.build_backward_proved)


def _slice(body):
    model = _model(body)
    b = qat_graph.GraphBuilder("bw_")
    b.initializer = list(model.graph.initializer)
    return b, list(model.graph.node), _static_shapes(model)


def test_op_without_a_proved_rule_is_refused():
    b, nodes, shapes = _slice(
        """
        g (float[2,3] X) => (float[2,3] Y) {
          Y = Cos(X)
        }
        """
    )
    with pytest.raises(graph_grad.UnsupportedOpError, match="Cos"):
        proved_grad.build_backward_proved(b, nodes, shapes, {"Y": "dY"}, ["X"])


def test_forms_outside_the_proved_ones_are_refused():
    # Training-mode batch normalization re-estimates its statistics (and has
    # three outputs): onnx's own checker wants the full form, so the node is
    # built directly.
    node = onnx.helper.make_node(
        "BatchNormalization", ["X", "S", "B", "M", "V"], ["Y"], training_mode=1
    )
    shapes = {"X": [4, 3], "S": [3], "B": [3], "M": [3], "V": [3]}
    with pytest.raises(graph_grad.UnsupportedOpError, match="training mode"):
        proved_grad.build_backward_proved(
            qat_graph.GraphBuilder("bw_"), [node], shapes, {"Y": "dY"}, ["X"]
        )


@needs_library
def test_quantize_pair_is_straight_through_like_the_hand_written_rule():
    """``DequantizeLinear(QuantizeLinear(X))`` is differentiated as the
    identity: a training convention both implementations share, not a
    derivative, so there is no finite difference to compare with."""
    model = _model(
        """
        g (float[3,4] X, float[3,4] W) => (float[3,4] Y)
        <float scale = {0.25}, int8 zp = {0}>
        {
          Q = QuantizeLinear(X, scale, zp)
          D = DequantizeLinear(Q, scale, zp)
          Y = Mul(D, W)
        }
        """
    )
    rng = np.random.default_rng(0)
    feeds = _feeds(model, rng)
    seed = rng.standard_normal([3, 4]).astype(np.float32)
    proved = _run(
        _backward_model(model, ["X", "W"], proved_grad.build_backward_proved),
        feeds,
        seed,
    )
    np.testing.assert_allclose(proved[0], seed * feeds["W"], rtol=1e-6)
    np.testing.assert_allclose(
        proved[1], seed * np.round(feeds["X"] / 0.25) * 0.25, rtol=1e-5
    )


@needs_library
def test_several_seeds_and_a_target_inside_the_slice():
    """Two seeded tensors add up, and the gradient against a tensor the slice
    itself computes is the one a slice starting there would give -- the two
    things graph_grad.build_backward allows beyond one seed and input
    targets."""
    model = _model(
        """
        g (float[2,3] X, float[3,4] W) => (float[2,4] Y) {
          H = MatMul(X, W)
          T = Tanh(H)
          Y = Mul(T, T)
        }
        """
    )
    shapes = _static_shapes(model)
    shapes["T"] = [2, 4]
    shapes["H"] = [2, 4]
    rng = np.random.default_rng(1)
    feeds = _feeds(model, rng)
    seeds = {
        "dY": rng.standard_normal([2, 4]).astype(np.float32),
        "dT": rng.standard_normal([2, 4]).astype(np.float32),
    }
    outputs = []
    for build in (proved_grad.build_backward_proved, graph_grad.build_backward):
        b = qat_graph.GraphBuilder("bw_")
        grads = build(
            b, list(model.graph.node), shapes, {"Y": "dY", "T": "dT"}, ["W", "H"]
        )
        nodes = list(model.graph.node) + list(b.nodes)
        nodes += [
            onnx.helper.make_node("Identity", [grads[t]], [f"grad_{t}"])
            for t in ("W", "H")
        ]
        graph = onnx.helper.make_graph(
            nodes,
            "g",
            list(model.graph.input)
            + [
                onnx.helper.make_tensor_value_info(n, onnx.TensorProto.FLOAT, [2, 4])
                for n in seeds
            ],
            [
                onnx.helper.make_tensor_value_info(
                    "grad_W", onnx.TensorProto.FLOAT, [3, 4]
                ),
                onnx.helper.make_tensor_value_info(
                    "grad_H", onnx.TensorProto.FLOAT, [2, 4]
                ),
            ],
            initializer=list(b.initializer),
        )
        built = onnx.helper.make_model(
            graph, opset_imports=[onnx.helper.make_opsetid("", 17)]
        )
        built.ir_version = 8
        session = ort.InferenceSession(
            built.SerializeToString(), providers=["CPUExecutionProvider"]
        )
        outputs.append(session.run(None, dict(feeds, **seeds)))
    for got, want in zip(*outputs):
        np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-6)


@needs_library
def test_only_what_the_targets_need_is_emitted():
    """The library emits the adjoint of every input; asking for one of them
    must not leave the others' nodes in the graph."""
    model = _model(_CASES["mlp"])
    one = _backward_model(model, ["W2"], proved_grad.build_backward_proved)
    both = _backward_model(model, ["W1", "W2"], proved_grad.build_backward_proved)
    assert len(one.graph.node) < len(both.graph.node)
    produced = {name for node in one.graph.node for name in node.output}
    read = {name for node in one.graph.node for name in node.input}
    read |= {value.name for value in one.graph.output}
    emitted = {name for name in produced if name.startswith("bw_")}
    assert emitted <= read


def test_missing_library_is_an_error_not_a_fallback():
    b, nodes, shapes = _slice(
        """
        g (float[2] X) => (float[2] Y) {
          Y = Neg(X)
        }
        """
    )
    with pytest.raises(proved_grad.ProvedAutogradUnavailable):
        proved_grad.build_backward_proved(
            b,
            nodes,
            shapes,
            {"Y": "dY"},
            ["X"],
            library="/nonexistent/libonnx_autograd.so",
        )
    assert b.nodes == []


def test_packaged_library_name_per_platform():
    """Each platform's loader gets the file name it expects; Pyodide
    (Emscripten) loads a side module under the Linux name."""
    name = proved_grad._packaged_name
    assert name("linux") == "libonnx_autograd.so"
    assert name("emscripten") == "libonnx_autograd.so"
    assert name("darwin") == "libonnx_autograd.dylib"
    assert name("win32") == "onnx_autograd.dll"
    assert os.path.basename(proved_grad.PACKAGED_LIBRARY) == name(sys.platform)


# --- Symbolic dimensions --------------------------------------------------
#
# A size only known when the graph runs (a batch, a sequence length). The
# library proves the gradient program right for every assignment of sizes
# (backward_correct_sym in nfcxx's lean/Autograd/Symbolic.lean); what is
# checked here is this module's part: the gradient graph built once for the
# symbolic slice has to give, at each size it is run at, what the graph built
# for exactly that size gives -- and that one is checked against finite
# differences above.


def _symbolic_shapes(model):
    inferred = onnx.shape_inference.infer_shapes(model)
    shapes = {}
    for value in (
        list(inferred.graph.input)
        + list(inferred.graph.output)
        + list(inferred.graph.value_info)
    ):
        shapes[value.name] = [
            d.dim_param
            if d.dim_param
            else (d.dim_value if d.HasField("dim_value") else None)
            for d in value.type.tensor_type.shape.dim
        ]
    for initializer in inferred.graph.initializer:
        shapes[initializer.name] = list(initializer.dims)
    return shapes


def _gradient_session(model, shapes, targets):
    """The forward nodes of ``model`` and the proved gradient of its output
    against ``targets``, as one runnable model with inputs ``dY`` and the
    forward inputs."""
    b = qat_graph.GraphBuilder("bw_")
    b.initializer = list(model.graph.initializer)
    output = model.graph.output[0].name
    grads = proved_grad.build_backward_proved(
        b, list(model.graph.node), shapes, {output: "dY"}, targets
    )
    for node in b.nodes:
        assert node.op_type in graph_grad.BACKWARD_OPS, node.op_type
    nodes = list(model.graph.node) + list(b.nodes)
    outputs = []
    for target in targets:
        nodes.append(
            onnx.helper.make_node("Identity", [grads[target]], [f"grad_{target}"])
        )
        outputs.append(
            onnx.helper.make_tensor_value_info(
                f"grad_{target}", onnx.TensorProto.FLOAT, None
            )
        )
    graph = onnx.helper.make_graph(
        nodes,
        "backward",
        list(model.graph.input)
        + [onnx.helper.make_tensor_value_info("dY", onnx.TensorProto.FLOAT, None)],
        outputs,
        initializer=list(b.initializer),
    )
    built = onnx.helper.make_model(
        graph, opset_imports=[onnx.helper.make_opsetid("", 17)]
    )
    built.ir_version = 8
    return ort.InferenceSession(
        built.SerializeToString(), providers=["CPUExecutionProvider"]
    )


# name: (model text with the symbols N and L, the output's shape, targets)
_SYMBOLIC_CASES = {
    "mlp": (
        """
        g (float[N,6] X, float[6,4] W, float[4] B, float[N,4] T) => (float[] Y) {
          H = Gemm(X, W, B)
          A = Tanh(H)
          P = Softmax <axis = 1> (A)
          D = Sub(P, T)
          S = Mul(D, D)
          Y = ReduceMean <keepdims = 0> (S)
        }
        """,
        ["X", "W", "B"],
    ),
    "broadcast": (
        """
        g (float[N,3] X, float[3] B, float[1] C) => (float[N,3] Y) {
          U = Add(X, B)
          V = Mul(U, C)
          M = ReduceMean <axes = [0], keepdims = 1> (V)
          W = Sub(V, M)
          Y = Sigmoid(W)
        }
        """,
        ["X", "B", "C"],
    ),
    "attention": (
        """
        g (float[N,L,4] X, float[4,4] W) => (float[N,4] Y) {
          Q = MatMul(X, W)
          K = Transpose <perm = [0, 2, 1]> (Q)
          A = MatMul(Q, K)
          P = Softmax <axis = 2> (A)
          O = MatMul(P, X)
          Y = ReduceMean <axes = [1], keepdims = 0> (O)
        }
        """,
        ["X", "W"],
    ),
    "layernorm": (
        """
        g (float[N,L,4] X, float[4] S, float[4] B) => (float[N,L,4] Y) {
          Y = LayerNormalization <axis = -1> (X, S, B)
        }
        """,
        ["X", "S", "B"],
    ),
    "conv_batch": (
        """
        g (float[N,2,6,6] X, float[3,2,3,3] K, float[3] B, float[3,2] W) => (float[N,2] Y) {
          C = Conv <kernel_shape = [3, 3], pads = [1, 1, 1, 1]> (X, K, B)
          R = Relu(C)
          P = MaxPool <kernel_shape = [2, 2], strides = [2, 2]> (R)
          A = AveragePool <kernel_shape = [3, 3]> (P)
          F = Flatten(A)
          Y = MatMul(F, W)
        }
        """,
        ["X", "K", "B", "W"],
    ),
    "heads": (
        """
        g (float[N,3,2,4] X, float[N,2,3,4] Z) => (float[N,2,12] Y) {
          T = Transpose <perm = [0, 2, 1, 3]> (X)
          U = Mul(T, Z)
          shape = Constant <value = int64[3] {0, 2, -1}> ()
          Y = Reshape(U, shape)
        }
        """,
        ["X", "Z"],
    ),
    "moves": (
        """
        g (float[N,5,4] X) => (float[N,6,2] Y) {
          starts = Constant <value = int64[1] {1}> ()
          ends = Constant <value = int64[1] {4}> ()
          axes = Constant <value = int64[1] {1}> ()
          S = Slice(X, starts, ends, axes)
          idx = Constant <value = int64[2] {3, 0}> ()
          G = Gather <axis = 2> (S, idx)
          C = Concat <axis = 1> (G, G)
          ax = Constant <value = int64[1] {1}> ()
          U = Unsqueeze(C, ax)
          Q = Squeeze(U, ax)
          Y = Exp(Q)
        }
        """,
        ["X"],
    ),
}


@needs_library
@pytest.mark.parametrize("case", sorted(_SYMBOLIC_CASES))
def test_symbolic_gradient_is_the_static_one_at_every_size(case):
    text, targets = _SYMBOLIC_CASES[case]
    symbolic = _model(text)
    session = _gradient_session(symbolic, _symbolic_shapes(symbolic), targets)
    rng = np.random.default_rng(3)
    for n, length in ((1, 2), (2, 3), (5, 1)):
        static = _model(text.replace("N,", f"{n},").replace("L,", f"{length},"))
        reference = _gradient_session(static, _static_shapes(static), targets)
        feeds = {}
        for value in static.graph.input:
            dims = [d.dim_value for d in value.type.tensor_type.shape.dim]
            feeds[value.name] = rng.standard_normal(dims).astype(np.float32)
        out_dims = [
            d.dim_value for d in static.graph.output[0].type.tensor_type.shape.dim
        ]
        feeds["dY"] = rng.standard_normal(out_dims).astype(np.float32)
        got = session.run(None, feeds)
        want = reference.run(None, feeds)
        for target, g, w in zip(targets, got, want):
            assert g.shape == w.shape, (case, target, n, length)
            np.testing.assert_allclose(
                g, w, rtol=2e-4, atol=2e-5, err_msg=f"{case} {target} N={n}"
            )


@needs_library
def test_two_different_symbols_do_not_broadcast():
    model = _model(
        """
        g (float[N,3] X, float[M,3] Z) => (float[N,3] Y) {
          Y = Add(X, Z)
        }
        """
    )
    b = qat_graph.GraphBuilder("bw_")
    with pytest.raises(graph_grad.UnsupportedOpError, match="broadcast"):
        proved_grad.build_backward_proved(
            b,
            list(model.graph.node),
            {"X": ["N", 3], "Z": ["M", 3]},
            {"Y": "dY"},
            ["X"],
        )
    assert b.nodes == []


@needs_library
def test_a_reshape_that_needs_an_unknown_size_is_refused():
    # [N*L, 4] back to [N, L, 4]: neither size can be copied or worked out.
    model = _model(
        """
        g (float[N,L,4] X) => (float[N,L,4] Y) {
          merged = Constant <value = int64[2] {-1, 4}> ()
          F = Reshape(X, merged)
          E = Exp(F)
          Y = Identity(E)
        }
        """
    )
    b = qat_graph.GraphBuilder("bw_")
    with pytest.raises(
        graph_grad.UnsupportedOpError, match="only known when the graph runs"
    ):
        proved_grad.build_backward_proved(
            b, list(model.graph.node)[:3], {"X": ["N", "L", 4]}, {"E": "dY"}, ["X"]
        )
    assert b.nodes == []


@needs_library
def test_a_symbolic_spatial_size_under_a_convolution_is_refused():
    model = _model(
        """
        g (float[2,2,H,6] X, float[3,2,3,3] K) => (float[2,3,H2,4] Y) {
          Y = Conv <kernel_shape = [3, 3]> (X, K)
        }
        """
    )
    b = qat_graph.GraphBuilder("bw_")
    with pytest.raises(graph_grad.UnsupportedOpError, match="symbolic"):
        proved_grad.build_backward_proved(
            b,
            list(model.graph.node),
            {"X": [2, 2, "H", 6], "K": [3, 2, 3, 3]},
            {"Y": "dY"},
            ["X"],
        )


def test_without_a_library_build_backward_says_so(tmp_path, monkeypatch):
    """There is no other implementation: a build without the library cannot
    differentiate, and says which library it looked for."""
    missing = tmp_path / "libonnx_autograd.so"
    monkeypatch.setenv(proved_grad.ENV_VAR, str(missing))
    monkeypatch.setattr(proved_grad, "_libraries", {})
    b, nodes, shapes = _slice(
        """
        g (float[2] X) => (float[2] Y) {
          Y = Neg(X)
        }
        """
    )
    with pytest.raises(proved_grad.ProvedAutogradUnavailable, match="libonnx_autograd"):
        graph_grad.build_backward(b, nodes, shapes, {"Y": "dY"}, ["X"])
    assert b.nodes == []


def _cpp_build_backward(b, nodes, shapes, grad_outputs, targets, assumptions=None):
    """``build_backward`` by the C++ client (``graph_grad.cpp``), through the
    ``graph_grad_build_backward`` pass: the slice with its shapes and the
    builder's initializers goes in, the new nodes and initializers come back.
    A ``str`` in a shape is a dim_param, ``None`` a dimension without a name."""
    from onnxsim.passes import run_pass

    touched = set(targets) | set(grad_outputs)
    for node in nodes:
        touched.update(name for name in list(node.input) + list(node.output) if name)
    piece = onnx.ModelProto()
    piece.graph.node.extend(nodes)
    for name in sorted(touched):
        if name not in shapes:
            continue
        info = piece.graph.value_info.add()
        info.name = name
        shape = info.type.tensor_type.shape
        shape.SetInParent()
        for d in shapes[name]:
            dim = shape.dim.add()
            if isinstance(d, str):
                dim.dim_param = d
            elif d is not None:
                dim.dim_value = int(d)
    piece.graph.initializer.extend(t for t in b.initializer if t.name in touched)
    result = run_pass(
        "graph_grad_build_backward",
        piece,
        grad_outputs=[[k, v] for k, v in grad_outputs.items()],
        targets=list(targets),
        prefix=b._prefix,
        counter=b._counter,
        unify=assumptions is not None,
    )
    qat_graph._absorb_fragment(b, result.model, result.info)
    if assumptions is not None:
        assumptions.extend(tuple(pair) for pair in result.info["assumptions"])
    return dict(result.info["gradients"])


def _emitted(model, forward):
    """What a backward added to ``forward``: nodes and initializers, as bytes.
    (A node the pass registry returns has its domain field present and empty;
    one ``onnx.helper.make_node`` builds has none. The same node.)"""
    nodes = []
    for node in model.graph.node[len(forward.graph.node) :]:
        node = onnx.NodeProto.FromString(node.SerializeToString())
        node.ClearField("domain")
        nodes.append(node.SerializeToString(deterministic=True))
    known = {t.name for t in forward.graph.initializer}
    initializers = [
        t.SerializeToString(deterministic=True)
        for t in model.graph.initializer
        if t.name not in known
    ]
    return nodes, initializers


@needs_library
@pytest.mark.parametrize("name", sorted(_CASES))
def test_the_cpp_client_builds_the_same_backward(name):
    """``graph_grad.cpp`` and ``proved_grad.py`` are two clients of one
    library: for the same slice they leave the same nodes and the same
    initializers, bit for bit."""
    model = _model(_CASES[name])
    targets = [value.name for value in model.graph.input]
    python = _backward_model(model, targets, proved_grad.build_backward_proved)
    cpp = _backward_model(model, targets, _cpp_build_backward)
    assert _emitted(cpp, model) == _emitted(python, model)


@needs_library
def test_the_cpp_client_refuses_what_the_library_refuses():
    model = _model(
        """
        g (float[2,3] X) => (float[2,3] Y) {
          Y = Cos(X)
        }
        """
    )
    with pytest.raises(ValueError, match="no proved gradient rule"):
        _backward_model(model, ["X"], _cpp_build_backward)


def _builder_bytes(b):
    """What a builder holds, as bytes (see ``_emitted`` for the domain)."""
    nodes = []
    for node in b.nodes:
        node = onnx.NodeProto.FromString(node.SerializeToString())
        node.ClearField("domain")
        nodes.append(node.SerializeToString(deterministic=True))
    return nodes, [t.SerializeToString(deterministic=True) for t in b.initializer]


@needs_library
@pytest.mark.parametrize("case", sorted(_SYMBOLIC_CASES))
def test_the_cpp_client_builds_the_same_symbolic_backward(case):
    text, targets = _SYMBOLIC_CASES[case]
    model = _model(text)
    shapes = _symbolic_shapes(model)
    output = model.graph.output[0].name
    builders = []
    for build in (proved_grad.build_backward_proved, _cpp_build_backward):
        b = qat_graph.GraphBuilder("bw_")
        grads = build(b, list(model.graph.node), shapes, {output: "dY"}, targets)
        builders.append((_builder_bytes(b), grads))
    assert builders[0] == builders[1]


_UNIFY = """
    g (float[N,3] X, float[M,3] B, float[K,2] W) => (float[N,2] Y) {
      S = Add(X, B)
      Y = MatMul(S, W)
    }
    """


@needs_library
@pytest.mark.parametrize(
    "build", [proved_grad.build_backward_proved, _cpp_build_backward]
)
def test_sizes_taken_as_equal_are_reported(build):
    """Sizes that must agree and are not known to: refused, unless the caller
    passes a list for what is then assumed -- by the names it gave, or by
    the place of a dimension that has none."""
    model = _model(_UNIFY)
    nodes = list(model.graph.node)
    # B's first size has no name at all.
    shapes = {"X": ["N", 3], "B": [None, 3], "W": ["K", 2]}
    b = qat_graph.GraphBuilder("bw_")
    with pytest.raises((graph_grad.UnsupportedOpError, ValueError), match="broadcast"):
        build(b, nodes, shapes, {"Y": "dY"}, ["X", "B", "W"])
    assert b.nodes == [] and b._counter == 0

    assumed = []
    grads = build(b, nodes, shapes, {"Y": "dY"}, ["X", "B", "W"], assumptions=assumed)
    assert assumed == [("N", "B[0]"), ("3", "K")]
    assert set(grads) == {"X", "B", "W"}

    # With the names already agreeing nothing is assumed, and the backward is
    # the same one.
    named = qat_graph.GraphBuilder("bw_")
    nothing = []
    build(
        named,
        nodes,
        {"X": ["N", 3], "B": ["N", 3], "W": [3, 2]},
        {"Y": "dY"},
        ["X", "B", "W"],
        assumptions=nothing,
    )
    assert nothing == []
    assert _builder_bytes(named) == _builder_bytes(b)


@needs_library
def test_sizes_with_no_common_reading_stay_refused():
    """``N`` against ``2*N`` cannot be made equal by renaming one of them."""
    model = _model(
        """
        g (float[N,3] X, float[M,3] Z) => (float[N,3] Y) {
          Y = Add(X, Z)
        }
        """
    )
    b = qat_graph.GraphBuilder("bw_")
    assumed = []
    with pytest.raises(graph_grad.UnsupportedOpError, match="broadcast"):
        proved_grad.build_backward_proved(
            b,
            list(model.graph.node),
            {"X": ["N", 3], "Z": ["2*N", 3]},
            {"Y": "dY"},
            ["X"],
            assumptions=assumed,
        )
    assert b.nodes == [] and assumed == []


@needs_library
def test_build_backward_passes_assumptions_on():
    model = _model(_UNIFY)
    b = qat_graph.GraphBuilder("bw_")
    assumed = []
    graph_grad.build_backward(
        b,
        list(model.graph.node),
        {"X": ["N", 3], "B": ["M", 3], "W": [3, 2]},
        {"Y": "dY"},
        ["X"],
        assumptions=assumed,
    )
    assert assumed == [("N", "M")]


# Slices, pads and single places along an axis whose size is only known when
# the graph runs. No index table can be written there; the gradient is a
# ``Pad`` or a ``Slice`` with constant bounds.
_OPEN_AXIS_CASES = {
    "next_token": (
        """
        g (float[N,L,4] X, float[4,6] W) => (float[N,M,6] Y) {
          H = MatMul(X, W)
          starts = Constant <value = int64[1] {0}> ()
          ends = Constant <value = int64[1] {-1}> ()
          axes = Constant <value = int64[1] {1}> ()
          S = Slice(H, starts, ends, axes)
          Y = LogSoftmax <axis = 2> (S)
        }
        """,
        ["X", "W"],
    ),
    "first_and_last": (
        """
        g (float[N,L,4] X) => (float[N,4] Y) {
          first = Constant <value = int64 {0}> ()
          last = Constant <value = int64 {-1}> ()
          A = Gather <axis = 1> (X, first)
          B = Gather <axis = 1> (X, last)
          Y = Mul(A, B)
        }
        """,
        ["X"],
    ),
    "one_place": (
        """
        g (float[N,L,4] X) => (float[N,1,4] Y) {
          s1 = Constant <value = int64[1] {1}> ()
          e1 = Constant <value = int64[1] {2}> ()
          s2 = Constant <value = int64[1] {-2}> ()
          e2 = Constant <value = int64[1] {-1}> ()
          ax = Constant <value = int64[1] {1}> ()
          A = Slice(X, s1, e1, ax)
          B = Slice(X, s2, e2, ax)
          C = Mul(A, B)
          Y = Tanh(C)
        }
        """,
        ["X"],
    ),
    "difference": (
        """
        g (float[N,L] X, float[1] W) => (float[N,M] Y) {
          s0 = Constant <value = int64[1] {0}> ()
          s1 = Constant <value = int64[1] {1}> ()
          e1 = Constant <value = int64[1] {-1}> ()
          big = Constant <value = int64[1] {9223372036854775807}> ()
          ax = Constant <value = int64[1] {-1}> ()
          A = Slice(X, s1, big, ax)
          B = Slice(X, s0, e1, ax)
          D = Sub(A, B)
          E = Mul(D, W)
          Y = Mul(E, D)
        }
        """,
        ["X", "W"],
    ),
    "last_places": (
        """
        g (float[N,L,4] X) => (float[N,2,4] Y) {
          s1 = Constant <value = int64[1] {-2}> ()
          e1 = Constant <value = int64[1] {9223372036854775807}> ()
          s2 = Constant <value = int64[1] {0}> ()
          e2 = Constant <value = int64[1] {2}> ()
          ax = Constant <value = int64[1] {1}> ()
          A = Slice(X, s1, e1, ax)
          B = Slice(X, s2, e2, ax)
          Y = Mul(A, B)
        }
        """,
        ["X"],
    ),
    "prefix_and_suffix": (
        """
        g (float[N,2,4] P, float[N,L,4] X, float[N,1,4] Q) => (float[N,K,4] Y) {
          C = Concat <axis = 1> (P, X, Q)
          Y = Mul(C, C)
        }
        """,
        ["P", "X", "Q"],
    ),
    "some_places": (
        """
        g (float[N,L,4] X) => (float[N,2,2,4] Y) {
          i = Constant <value = int64[2,2] {-1, -2, -1, -1}> ()
          G = Gather <axis = 1> (X, i)
          Y = Mul(G, G)
        }
        """,
        ["X"],
    ),
    "split_before": (
        """
        g (float[4,L] X) => (float[2,L] Y) {
          sizes = Constant <value = int64[2] {2, 2}> ()
          A, B = Split <axis = 0> (X, sizes)
          Y = Mul(A, B)
        }
        """,
        ["X"],
    ),
    "pad_and_trim": (
        """
        g (float[N,L,4] X) => (float[N,K,5] Y) {
          pads = Constant <value = int64[6] {0, 1, 0, 0, 2, 1}> ()
          P = Pad(X, pads)
          T = Tanh(P)
          starts = Constant <value = int64[1] {1}> ()
          ends = Constant <value = int64[1] {-1}> ()
          axes = Constant <value = int64[1] {1}> ()
          S = Slice(T, starts, ends, axes)
          Y = Mul(S, S)
        }
        """,
        ["X"],
    ),
}


@needs_library
@pytest.mark.parametrize("case", sorted(_OPEN_AXIS_CASES))
def test_slices_and_pads_along_a_symbolic_axis(case):
    """One graph, run at several sizes, against the graph built for each size
    -- which goes another way, through an index table."""
    text, targets = _OPEN_AXIS_CASES[case]
    symbolic = _model(text)
    session = _gradient_session(symbolic, _open_shapes(symbolic), targets)
    rng = np.random.default_rng(5)
    for n, length in ((1, 2), (2, 3), (3, 7)):
        static = _model(
            text.replace("N,", f"{n},")
            .replace("L]", f"{length}]")
            .replace("L,", f"{length},")
            .replace("M]", f"{length - 1}]")
            .replace("M,", f"{length - 1},")
            .replace("K,", f"{length + (3 if case == 'prefix_and_suffix' else 1)},")
        )
        reference = _gradient_session(static, _static_shapes(static), targets)
        feeds = {
            value.name: rng.standard_normal(
                [d.dim_value for d in value.type.tensor_type.shape.dim]
            ).astype(np.float32)
            for value in static.graph.input
        }
        feeds["dY"] = rng.standard_normal(
            [d.dim_value for d in static.graph.output[0].type.tensor_type.shape.dim]
        ).astype(np.float32)
        for target, g, w in zip(
            targets, session.run(None, feeds), reference.run(None, feeds)
        ):
            assert g.shape == w.shape, (case, target, n, length)
            np.testing.assert_allclose(
                g, w, rtol=2e-4, atol=2e-5, err_msg=f"{case} {target} L={length}"
            )


def _open_shapes(model):
    """What shape inference knows, without the sizes the text gives the output
    (``M`` is ``L-1``, which ONNX has no way to say)."""
    shapes = _symbolic_shapes(model)
    output = model.graph.output[0].name
    shapes[output] = [None if d in ("M", "K") else d for d in shapes[output]]
    return shapes


@needs_library
@pytest.mark.parametrize("case", sorted(_OPEN_AXIS_CASES))
def test_the_cpp_client_agrees_along_a_symbolic_axis(case):
    text, targets = _OPEN_AXIS_CASES[case]
    model = _model(text)
    output = model.graph.output[0].name
    results = []
    for build in (proved_grad.build_backward_proved, _cpp_build_backward):
        b = qat_graph.GraphBuilder("bw_")
        shapes = _open_shapes(model)
        grads = build(b, list(model.graph.node), shapes, {output: "dY"}, targets)
        results.append((_builder_bytes(b), grads))
    assert results[0] == results[1]
    assert {n.op_type for n in b.nodes} <= graph_grad.BACKWARD_OPS


@needs_library
@pytest.mark.parametrize(
    "build", [proved_grad.build_backward_proved, _cpp_build_backward]
)
def test_a_size_less_one_has_a_name(build):
    """``L-1`` in a shape is one less than ``L``: the size a slice leaves
    needs no assumption when the caller says it, spaces or not, and one that
    contradicts it is refused."""
    text, _ = _OPEN_AXIS_CASES["next_token"]
    model = _model(
        text.replace("Y = LogSoftmax <axis = 2> (S)", "Y = Mul(S, T)").replace(
            "float[4,6] W)", "float[4,6] W, float[N,M,6] T)"
        )
    )
    nodes = list(model.graph.node)
    shapes = _open_shapes(model)

    def run(size, assumptions=None):
        b = qat_graph.GraphBuilder("bw_")
        shapes["T"] = ["N", size, 6]
        build(b, nodes, shapes, {"Y": "dY"}, ["X", "T"], assumptions=assumptions)
        return _builder_bytes(b)

    exact = run("L-1")
    assert run("L - 1") == exact
    with pytest.raises((graph_grad.UnsupportedOpError, ValueError), match="broadcast"):
        run("L")
    with pytest.raises((graph_grad.UnsupportedOpError, ValueError), match="broadcast"):
        run("M")
    assumed = []
    assert run("M", assumed) == exact
    assert assumed == [("L-1", "M")]


@needs_library
def test_a_static_slice_still_goes_through_a_table():
    """``Slice`` and ``Pad`` are emitted along a symbolic axis only."""
    text, targets = _OPEN_AXIS_CASES["pad_and_trim"]
    model = _model(text.replace("N,", "2,").replace("L,", "3,").replace("K,", "4,"))
    b = qat_graph.GraphBuilder("bw_")
    proved_grad.build_backward_proved(
        b, list(model.graph.node), _static_shapes(model), {"Y": "dY"}, targets
    )
    assert not {"Slice", "Pad"} & {n.op_type for n in b.nodes}


def test_this_build_has_the_proved_autograd():
    """Everything marked ``needs_library`` skips without it, so this does not:
    a wheel that lost the library must fail its tests, not pass by skipping.
    (An extension built with MSVC has none, and cannot differentiate.)"""
    from onnxsim import onnxsim_cpp2py_export as extension

    assert extension._has_proved_autograd()
    assert proved_grad.available()
