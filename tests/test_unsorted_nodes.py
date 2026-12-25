"""Models whose nodes are not in topological order.

The ONNX spec forbids it, but ONNX Runtime runs them, and PINTO_model_zoo has
some (YOLO-6D-Pose).
"""

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from onnx import parser

import onnxsim
from onnxsim import certify


def _reversed_nodes(body):
    model = parser.parse_model(f'<ir_version: 8, opset_import: ["": 17]> {body}')
    nodes = list(model.graph.node)
    del model.graph.node[:]
    model.graph.node.extend(reversed(nodes))
    with pytest.raises(onnx.checker.ValidationError):
        onnx.checker.check_model(model)
    return model


def _check(model, feeds):
    before = model.SerializeToString()
    simplified, _ = onnxsim.simplify(model)
    assert model.SerializeToString() == before
    onnx.checker.check_model(simplified)
    a, b = (
        ort.InferenceSession(
            m.SerializeToString(), providers=["CPUExecutionProvider"]
        ).run(None, feeds)
        for m in (model, simplified)
    )
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x, y)
    return simplified


def test_nodes_are_sorted():
    model = _reversed_nodes(
        """
        g (float[2, 3] x) => (float[3, 2] y)
        {
          a = Relu(x)
          b = Identity(a)
          c = Transpose(b)
          y = Neg(c)
        }
        """
    )
    simplified = _check(model, {"x": np.array([[1, -2, 3], [4, 5, -6]], np.float32)})
    assert [n.op_type for n in simplified.graph.node] == ["Relu", "Transpose", "Neg"]


def test_values_read_by_a_subgraph_come_first():
    model = _reversed_nodes(
        """
        g (float[2] x, bool c) => (float[2] y)
        {
          a = Relu(x)
          y = If (c) <
            then_branch = t () => (float[2] p) { p = Neg(a) },
            else_branch = e () => (float[2] q) { q = Exp(a) }
          >
        }
        """
    )
    for c in (True, False):
        _check(model, {"x": np.array([1, -2], np.float32), "c": np.array(c)})


def test_certify_sorts_the_nodes():
    pytest.importorskip("z3")
    model = _reversed_nodes(
        "g (float[2] x) => (float[2] y) { a = Relu(x) b = Identity(a) y = Neg(b) }"
    )
    simplified, _ = onnxsim.simplify(model)
    assert certify.certify(model, simplified).ok


def test_a_cycle_is_still_an_error():
    model = parser.parse_model(
        """
        <ir_version: 8, opset_import: ["": 17]>
        g (float[2] x) => (float[2] y) { a = Add(x, b) b = Relu(a) y = Neg(b) }
        """
    )
    with pytest.raises(RuntimeError, match="topologically sorted"):
        onnxsim.simplify(model)
