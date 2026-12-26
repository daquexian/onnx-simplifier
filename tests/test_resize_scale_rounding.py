"""Resize/Upsample scales whose output size float32 and float64 disagree on.

float32(35 / 18) * 18 is 35 in float32, which is how onnxruntime computes the
size at runtime, and 34.99... in float64, which is how ONNX's shape inference
does. A model that computes the scale at runtime works, and must still do so
once the scale is a constant.
"""

import numpy as np
import onnx
import pytest
from onnx import parser

import onnxsim

ort = pytest.importorskip("onnxruntime")

SCALE = float(np.float32(35 / 18))


def _model(resize, opset, consumer, z_type, extra=""):
    """`up` is also a graph input, so onnxruntime takes no size from its value."""
    return parser.parse_model(f"""
        <ir_version: 8, opset_import: ["": {opset}]>
        g (float[1,2,18,18] x, float[2] up = {{{SCALE}, {SCALE}}}) => ({z_type} z)
        <float[2] one = {{1.0, 1.0}},
         float[0] roi = {{}}, float[1] grid = {{1.0}}{extra}>
        {{
            scales = Concat<axis = 0>(one, up)
            y = {resize}
            {consumer}
        }}""")


def _run(model, x):
    options = ort.SessionOptions()
    options.log_severity_level = 4
    session = ort.InferenceSession(
        model.SerializeToString(), options, providers=["CPUExecutionProvider"]
    )
    return session.run(None, {"x": x})[0]


def _check(model, tolerance):
    x = np.random.default_rng(0).random((1, 2, 18, 18), np.float32)
    simplified, ok = onnxsim.simplify(model)
    assert ok
    onnx.checker.check_model(simplified, full_check=True)
    expected, actual = _run(model, x), _run(simplified, x)
    assert actual.shape == expected.shape
    np.testing.assert_allclose(actual, expected, rtol=0, atol=tolerance)
    return simplified


RESIZES = [
    (9, 'Upsample<mode = "linear">(x, scales)', 1e-5),
    (10, 'Resize<mode = "linear">(x, scales)', 1e-5),
    (11, 'Resize<mode = "linear">(x, roi, scales)', 1e-5),
    (13, 'Resize<mode = "linear">(x, roi, scales)', 0),
    (13, 'Resize<mode = "nearest">(x, roi, scales)', 0),
    (
        18,
        "Resize<mode = 'cubic', coordinate_transformation_mode = 'align_corners'>"
        "(x, roi, scales)".replace("'", '"'),
        0,
    ),
]


@pytest.mark.parametrize("opset, resize, tolerance", RESIZES)
def test_constant_scale_keeps_runtime_size(opset, resize, tolerance):
    # The Add fails to load if the size of y is inferred as 34.
    model = _model(resize, opset, "z = Add(y, grid)", "float[1,2,35,35]")
    model.graph.initializer[-1].CopyFrom(
        onnx.numpy_helper.from_array(np.ones((1, 1, 35, 35), np.float32), "grid")
    )
    simplified = _check(model, tolerance)
    assert "Concat" not in [n.op_type for n in simplified.graph.node]


@pytest.mark.parametrize("opset, resize, tolerance", RESIZES)
def test_folded_shape_is_runtime_size(opset, resize, tolerance):
    model = _model(resize, opset, "z = Shape(y)", "int64[4]")
    del model.graph.initializer[-1]
    simplified = _check(model, 0)
    assert not simplified.graph.node


def test_two_in_a_row():
    # The size of the second one is only right after the first is corrected.
    up2 = float(np.float32(69 / 35))
    model = _model(
        'Upsample<mode = "linear">(x, scales)',
        9,
        """scales2 = Concat<axis = 0>(one, up2)
           z = Upsample<mode = "linear">(y, scales2)""",
        "float[a,b,c,d]",
        f", float[2] up2 = {{{up2}, {up2}}}",
    )
    model.graph.initializer.remove(
        next(i for i in model.graph.initializer if i.name == "grid")
    )
    simplified = _check(model, 1e-5)
    dims = simplified.graph.output[0].type.tensor_type.shape.dim
    assert [d.dim_value for d in dims] == [1, 2, 69, 69]


def test_unambiguous_scale_is_kept():
    model = _model(
        'Upsample<mode = "linear">(x, scales)', 9, "z = Relu(y)", "float[a,b,c,d]"
    )
    names = [i.name for i in model.graph.initializer]
    del model.graph.initializer[names.index("grid")]
    model.graph.initializer[names.index("up")].CopyFrom(
        onnx.numpy_helper.from_array(np.array([1.5, 1.5], np.float32), "up")
    )
    simplified = _check(model, 0)
    values = [
        onnx.numpy_helper.to_array(i).tolist() for i in simplified.graph.initializer
    ]
    assert [1.0, 1.0, 1.5, 1.5] in values
