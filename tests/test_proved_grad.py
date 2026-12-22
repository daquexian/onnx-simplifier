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

import numpy as np
import onnx
import pytest
from onnx.reference import ReferenceEvaluator
from test_graph_grad import (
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
}


@needs_library
@pytest.mark.parametrize("name", sorted(_CASES))
def test_proved_gradient_matches_finite_differences(name):
    model = _model(_CASES[name])
    rng = np.random.default_rng(0)
    targets = [value.name for value in model.graph.input]
    # Relu is not differentiable at 0; keep its input away from the kink.
    overrides = {}
    if name == "activations":
        overrides["X"] = lambda rng, shape: (
            np.where(rng.standard_normal(shape) >= 0, 1.0, -1.0)
            * (np.abs(rng.standard_normal(shape)) + 0.5)
        )
    feeds = _feeds(model, rng, overrides)
    output_shape = _static_shapes(model)[model.graph.output[0].name]
    seed = rng.standard_normal(output_shape).astype(np.float32)

    proved = _run(
        _backward_model(model, targets, proved_grad.build_backward_proved), feeds, seed
    )
    evaluator = ReferenceEvaluator(_as_double(model))
    feeds64 = {k: v.astype(np.float64) for k, v in feeds.items()}
    for target, got in zip(targets, proved):
        expected = _finite_difference(
            evaluator, feeds64, target, seed.astype(np.float64)
        )
        np.testing.assert_allclose(got, expected, rtol=2e-3, atol=2e-4)

    # And against the hand-written rules, on the same inputs in the same runtime.
    handwritten = _run(
        _backward_model(model, targets, graph_grad.build_backward), feeds, seed
    )
    for target, got, other in zip(targets, proved, handwritten):
        np.testing.assert_allclose(got, other, rtol=1e-5, atol=1e-6, err_msg=target)


@needs_library
def test_proved_emits_only_proved_ops():
    model = _model(_CASES["mlp"])
    built = _backward_model(model, ["W1", "W2"], proved_grad.build_backward_proved)
    emitted = {n.op_type for n in built.graph.node[len(model.graph.node) :]}
    assert emitted <= proved_grad.SUPPORTED_OPS | {"Sign", "ConstantOfShape"}


@needs_library
def test_broadcasting_is_refused_not_approximated():
    model = _model(
        """
        g (float[2,3] X, float[3] B) => (float[2,3] Y) {
          Y = Add(X, B)
        }
        """
    )
    with pytest.raises(graph_grad.UnsupportedOpError, match="shape does not fit"):
        _backward_model(model, ["X", "B"], proved_grad.build_backward_proved)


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
    return qat_graph.GraphBuilder("bw_"), list(model.graph.node), _static_shapes(model)


def test_op_without_a_proved_rule_is_refused():
    b, nodes, shapes = _slice(
        """
        g (float[2,3] X) => (float[2,3] Y) {
          Y = Softmax(X)
        }
        """
    )
    with pytest.raises(graph_grad.UnsupportedOpError, match="Softmax"):
        proved_grad.build_backward_proved(b, nodes, shapes, {"Y": "dY"}, ["X"])


def test_attribute_without_a_proved_rule_is_refused():
    b, nodes, shapes = _slice(
        """
        g (float[2,3,4] X) => (float[4,2,3] Y) {
          Y = Transpose <perm = [2, 0, 1]> (X)
        }
        """
    )
    with pytest.raises(graph_grad.UnsupportedOpError, match="perm"):
        proved_grad.build_backward_proved(b, nodes, shapes, {"Y": "dY"}, ["X"])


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
