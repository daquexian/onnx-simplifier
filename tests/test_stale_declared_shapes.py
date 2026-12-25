"""Declared shapes that contradict the graph must not be believed.

Real exports carry them: PINTO_model_zoo's 231_DRBL declares its 320x480 model's
outputs with the sizes of the 180x320 export. ``overwrite_input_shapes`` makes
them out of a valid model too, by outdating every shape recorded downstream.
Shape inference keeps the declaration when the two disagree, so it used to
spread to consumers (a model ONNX Runtime rejects) or be folded out of a
``Shape`` node (silently wrong results).
"""

import numpy as np
import onnx
import pytest
from onnx import parser
from onnx.reference import ReferenceEvaluator

import onnxsim


def _model(body, value_info=()):
    model = parser.parse_model(f'<ir_version: 8, opset_import: ["": 13]> {body}')
    for name, dims in value_info:
        model.graph.value_info.append(
            onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, dims)
        )
    return model


def _dims(model, name):
    graph = model.graph
    for vi in [*graph.output, *graph.value_info]:
        if vi.name == name:
            return [d.dim_value or d.dim_param for d in vi.type.tensor_type.shape.dim]
    return None


def _run(model, shape):
    x = np.random.default_rng(0).random(shape, dtype=np.float32)
    return ReferenceEvaluator(model).run(None, {"x": x})


def _identity_rewrite(model):
    return model


# y feeds both a graph output and the Resize, as in DRBL.
_PYRAMID = """
g (float[1,3,16,24] x) => ({outputs})
<float[4] scales = {{1.0, 1.0, 2.0, 2.0}}, float[1] one = {{1.0}}>
{{
  y = MaxPool<kernel_shape=[2,2], strides=[2,2]>(x)
  r = Resize<mode="nearest">(y, , scales)
  s = Add(x, one)
  z = Add(r, s)
}}
"""


@pytest.mark.parametrize("rewriter", [None, _identity_rewrite])
@pytest.mark.parametrize("stale", ["float[1,3,5,7]", "float[3,5,7]"])
def test_stale_shape_on_consumed_output(stale, rewriter):
    model = _model(_PYRAMID.format(outputs=f"{stale} y, float[1,3,10,14] z"))
    kwargs = {"custom_rewriter": rewriter} if rewriter else {}
    simplified, _ = onnxsim.simplify(model, **kwargs)
    assert _dims(simplified, "y") == [1, 3, 8, 12]
    assert _dims(simplified, "z") == [1, 3, 16, 24]
    onnx.checker.check_model(simplified, full_check=True)


def test_stale_value_info():
    model = _model(
        _PYRAMID.format(outputs="float[1,3,16,24] z"), [("y", [1, 3, 5, 7])]
    )
    simplified, _ = onnxsim.simplify(model)
    onnx.checker.check_model(simplified, full_check=True)


_SHAPE_OF_POOL = """
g (float[1,3,16,24] x) => (float[{y}] y, int64[4] n)
{{
  y = MaxPool<kernel_shape=[2,2], strides=[2,2]>(x)
  n = Shape(y)
}}
"""


def test_stale_shape_is_not_folded_into_a_constant():
    simplified, _ = onnxsim.simplify(_model(_SHAPE_OF_POOL.format(y="1,3,5,7")))
    y, n = _run(simplified, (1, 3, 16, 24))
    assert y.shape == (1, 3, 8, 12)
    assert n.tolist() == [1, 3, 8, 12]


def test_overwrite_input_shapes_outdates_recorded_shapes():
    # Every shape declared here is right for the original 16x24 input.
    simplified, _ = onnxsim.simplify(
        _model(_SHAPE_OF_POOL.format(y="1,3,8,12")),
        overwrite_input_shapes={"x": [1, 3, 32, 48]},
    )
    y, n = _run(simplified, (1, 3, 32, 48))
    assert y.shape == (1, 3, 16, 24)
    assert n.tolist() == [1, 3, 16, 24]
    assert _dims(simplified, "y") == [1, 3, 16, 24]


def test_uncontradicted_declarations_are_kept():
    # Symbolic names, and shapes only the exporter knows, are information.
    model = _model(
        """
        g (float[N,3] x) => (float[batch,3] y, float[2,5] z)
        { y = Relu(x)
          z = some.domain.Opaque(x) }
        """
    )
    model.opset_import.append(onnx.helper.make_opsetid("some.domain", 1))
    simplified, _ = onnxsim.simplify(model)
    assert _dims(simplified, "y") == ["batch", 3]
    assert _dims(simplified, "z") == [2, 5]
