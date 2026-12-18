"""Tests for the ``ai.onnxsim::ISTFT`` extension op (see ``contrib_schemas.cpp``).

ONNX has no inverse STFT, so onnxsim registers one in its own ``ai.onnxsim``
domain together with a function body built from standard opset-18 ops. The
body text lives in C++ raw strings; these tests extract *those exact strings*
from the source, parse them as an ONNX function, and execute it with
onnxruntime against ``torch.istft`` -- so what is validated is what ships.
"""

import pathlib
import re
import sys

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, parser

torch = pytest.importorskip("torch")
ort = pytest.importorskip("onnxruntime")

_ROOT = pathlib.Path(__file__).resolve().parent.parent
_SRC = _ROOT / "onnxsim" / "contrib_schemas.cpp"
_GEN_H = _ROOT / "onnxsim" / "contrib_schemas_istft_template.gen.h"
_DOMAIN = "ai.onnxsim"


def _raw_string(name):
    m = re.search(
        r"constexpr const char\* " + name + r' = R"ISTFT_TPL\((.*?)\)ISTFT_TPL";',
        _GEN_H.read_text(),
        re.S,
    )
    assert m, f"{name} not found in {_GEN_H.name}"
    return m.group(1).lstrip("\n")  # the raw string opens on its own line


def _function(has_window):
    """The function exactly as the C++ builder assembles it: the generated body
    text, formal inputs always (spec, window)."""
    body = _raw_string("kISTFTBodyWindowed" if has_window else "kISTFTBodyRect")
    return parser.parse_function(
        f"""<domain: "{_DOMAIN}", opset_import: ["" : 18]>
        ISTFT <n_fft, hop_length, normalized, center> (spec, window) => (output) {{
        {body}
        }}"""
    )


def _model(has_window, n_fft, hop, normalized, center):
    ins = ["spec", "window"] if has_window else ["spec"]
    node = helper.make_node(
        "ISTFT",
        ins,
        ["output"],
        domain=_DOMAIN,
        n_fft=n_fft,
        hop_length=hop,
        normalized=int(normalized),
        center=int(center),
    )
    graph_inputs = [
        helper.make_tensor_value_info(
            "spec", TensorProto.FLOAT, ["N", n_fft // 2 + 1, "T", 2]
        )
    ]
    if has_window:
        graph_inputs.append(
            helper.make_tensor_value_info("window", TensorProto.FLOAT, [n_fft])
        )
    graph = helper.make_graph(
        [node],
        "g",
        graph_inputs,
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, ["N", "L"])],
    )
    model = helper.make_model(
        graph,
        opset_imports=[
            helper.make_opsetid("", 18),
            helper.make_opsetid(_DOMAIN, 1),
        ],
        functions=[_function(has_window)],
    )
    model.ir_version = 9
    return model


@pytest.mark.parametrize("center", [True, False])
@pytest.mark.parametrize("normalized", [False, True])
@pytest.mark.parametrize("window_kind", [None, "hann"])
@pytest.mark.parametrize("n_fft,hop", [(64, 16), (64, 32), (32, 8), (33, 11)])
def test_istft_function_matches_torch(n_fft, hop, window_kind, normalized, center):
    torch.manual_seed(0)
    spec = torch.randn(2, n_fft // 2 + 1, 9, 2)
    window = None if window_kind is None else torch.hann_window(n_fft)
    if window is not None and not center:
        # With center=False torch needs a strictly positive window envelope.
        window = window + 0.1
    want = torch.istft(
        torch.view_as_complex(spec.contiguous()),
        n_fft,
        hop,
        window=window if window is not None else torch.ones(n_fft),
        center=center,
        normalized=normalized,
    )
    model = _model(window is not None, n_fft, hop, normalized, center)
    onnx.checker.check_model(model)
    feeds = {"spec": spec.numpy()}
    if window is not None:
        feeds["window"] = window.numpy()
    sess = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    (got,) = sess.run(None, feeds)
    assert got.shape == tuple(want.shape)
    np.testing.assert_allclose(got, want.numpy(), atol=2e-4, rtol=2e-4)


def test_istft_schema_is_registered_in_cpp_source():
    text = _SRC.read_text()
    assert 'kOnnxsimDomain = "ai.onnxsim"' in text
    assert "RegisterOnnxsimExtensionOps();" in text
    # Never squat on ONNX Runtime's namespace with an op ORT does not define.
    assert not re.search(r'SetName\("ISTFT"\)\s*\.SetDomain\(kMSDomain\)', text)


def test_python_function_copy_matches_cpp_header():
    """``onnxsim/istft_function.py`` carries the same text as the generated C++
    header; a wheel embeds the Python copy, so the two must not drift."""
    from onnxsim import istft_function as py

    assert py.BODY_WINDOWED == _raw_string("kISTFTBodyWindowed")
    assert py.BODY_RECT == _raw_string("kISTFTBodyRect")
    for has_window in (False, True):
        fn = py.istft_function(has_window)
        assert fn.domain == _DOMAIN
        assert [i for i in fn.input] == ["spec", "window"]


def _canonical(body):
    """The parsed function body with attributes sorted, as bytes -- compares what
    the text *means*, so printer differences between onnx / onnxscript builds
    (attribute order, float formatting) cannot fail the test while any real
    change to the graph still does."""
    fn = parser.parse_function(
        f"""<domain: "{_DOMAIN}", opset_import: ["" : 18]>
        ISTFT <n_fft, hop_length, normalized, center> (spec, window) => (output) {{
        {body}
        }}"""
    )
    for node in fn.node:
        attrs = sorted((a.SerializeToString() for a in node.attribute))
        del node.attribute[:]
        node.attribute.extend(onnx.AttributeProto.FromString(a) for a in attrs)
    return fn.SerializeToString()


def test_generated_files_are_up_to_date():
    """Regenerating from the onnxscript source gives the same function as the
    checked-in files (skipped where onnxscript isn't installed -- it is not a
    build dependency)."""
    pytest.importorskip("onnxscript")
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "gen_istft",
        _ROOT / "scripts" / "codegen" / "generate_istft_function_template.py",
    )
    gen = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = gen  # onnxscript resolves the function's module by name
    spec.loader.exec_module(gen)
    cpp, py = gen.generate()

    def bodies(text):
        return {
            name: re.search(
                r"constexpr const char\* "
                + name
                + r' = R"ISTFT_TPL\((.*?)\)ISTFT_TPL";',
                text,
                re.S,
            )
            .group(1)
            .lstrip("\n")
            for name in ("kISTFTBodyWindowed", "kISTFTBodyRect")
        }

    fresh, checked_in = bodies(cpp), bodies(_GEN_H.read_text())
    for name in fresh:
        assert _canonical(fresh[name]) == _canonical(checked_in[name]), (
            f"{name} is stale: run scripts/codegen/generate_istft_function_template.py"
        )
    # The Python twin is regenerated alongside; the exact-text sync check above
    # (test_python_function_copy_matches_cpp_header) pins it to the header.
    assert 'BODY_WINDOWED = """' in py and 'BODY_RECT = """' in py
