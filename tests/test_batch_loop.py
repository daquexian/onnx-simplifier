"""Tests for ``onnxsim.batch_loop`` -- wrapping a batch-1 graph in an ONNX
``Loop`` so it accepts any batch size and runs one sample at a time."""

import numpy as np
import onnx
import pytest
from onnx import parser

from onnxsim.batch_loop import wrap_in_batch_loop

ort = pytest.importorskip("onnxruntime")


def _run(model, feeds):
    sess = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    return sess.run(None, feeds)


def _model(text):
    return parser.parse_model(f'<ir_version: 8, opset_import: ["" : 17]> {text}')


def test_any_batch_matches_per_sample_runs():
    model = _model(
        """
        g (float[1,3] X) => (float[1,3] Y) {
          W = Constant<value = float[3] {1.0, 2.0, 3.0}>()
          Y = Mul(X, W)
        }
        """
    )
    wrapped = wrap_in_batch_loop(model)
    onnx.checker.check_model(wrapped)
    assert wrapped.graph.input[0].type.tensor_type.shape.dim[0].dim_param == "batch"
    rng = np.random.default_rng(0)
    for batch in (1, 2, 5):
        x = rng.standard_normal((batch, 3)).astype("f")
        (got,) = _run(wrapped, {"X": x})
        np.testing.assert_allclose(got, x * np.array([1, 2, 3], "f"), rtol=1e-6)
        assert got.shape == (batch, 3)


def test_original_is_not_mutated():
    model = _model("g (float[1,2] X) => (float[1,2] Y) { Y = Neg(X) }")
    before = model.SerializeToString()
    wrap_in_batch_loop(model)
    assert model.SerializeToString() == before


def test_multiple_inputs_outputs_and_initializers():
    model = _model(
        """
        g (float[1,2] A, float[1,2] B) => (float[1,2] S, float[1,2] P) {
          S = Add(A, B)
          P = Mul(A, K)
        }
        """
    )
    model.graph.initializer.append(
        onnx.numpy_helper.from_array(np.array([2.0, 3.0], "f"), "K")
    )
    wrapped = wrap_in_batch_loop(model)
    a = np.arange(8, dtype="f").reshape(4, 2)
    b = np.ones((4, 2), "f")
    s, p = _run(wrapped, {"A": a, "B": b})
    np.testing.assert_allclose(s, a + b)
    np.testing.assert_allclose(p, a * np.array([2, 3], "f"))
    assert [o.name for o in wrapped.graph.output] == ["S", "P"]


def test_renaming_recurses_into_subgraphs():
    # The If branches read the graph input X from outer scope; the loop body
    # renames X to the per-sample slice, so those references must follow.
    model = _model(
        """
        g (float[1,3] X) => (float[1,3] Y) {
          s = ReduceSum<keepdims=0>(X)
          zero = Constant<value = float {0.0}>()
          c = Greater(s, zero)
          Y = If (c) <
            then_branch = tg () => (float[1,3] t) { t = Neg(X) },
            else_branch = eg () => (float[1,3] e) { e = Identity(X) }
          >
        }
        """
    )
    wrapped = wrap_in_batch_loop(model)
    x = np.array([[1, 1, 1], [-1, -1, -1], [2, 0, 0]], "f")  # signs differ per sample
    (got,) = _run(wrapped, {"X": x})
    np.testing.assert_allclose(got, np.where(x.sum(1, keepdims=True) > 0, -x, x))


def test_name_collisions_are_rejected():
    model = _model("g (float[1,2] X) => (float[1,2] Y) { Y = Neg(X) }")
    model.graph.node[0].output[0] = "Y__batch_body"
    model.graph.output[0].name = "Y__batch_body"
    with pytest.raises(ValueError, match="already uses names"):
        wrap_in_batch_loop(model)


def test_export_torch_model_batch_loop_end_to_end(tmp_path):
    torch = pytest.importorskip("torch")
    from onnxsim.export_torch import export_torch_model

    torch.manual_seed(0)
    net = torch.nn.Sequential(
        torch.nn.Linear(6, 16), torch.nn.GELU(), torch.nn.Linear(16, 4)
    ).eval()
    path = str(tmp_path / "m.onnx")
    # example batch of 3: batch_loop cuts it to 1 and makes the batch dynamic
    export_torch_model(
        net,
        (torch.randn(3, 6),),
        path,
        input_names=["x"],
        output_names=["y"],
        lower_stft=False,
        simplify=False,
        batch_loop=True,
    )
    proto = onnx.load(path)
    assert [n.op_type for n in proto.graph.node].count("Loop") == 1
    for batch in (1, 4, 7):
        x = torch.randn(batch, 6)
        with torch.no_grad():
            want = net(x).numpy()
        (got,) = _run(proto, {"x": x.numpy()})
        np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-5)
