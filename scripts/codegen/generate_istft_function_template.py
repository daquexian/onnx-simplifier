#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Generates the ``ai.onnxsim::ISTFT`` function bodies from onnxscript.

ONNX has no inverse STFT; ``contrib_schemas.cpp`` registers ``ISTFT`` in
onnxsim's own ``ai.onnxsim`` domain and attaches a function body made only of
standard opset-18 ops so every runtime can execute it. That body used to be
hand-written ONNX text; it is authored here as an ordinary onnxscript function
instead (:func:`istft_body`) and compiled to the text ``FunctionBuilder::Add``
expects. Two files are written from it:

* ``onnxsim/contrib_schemas_istft_template.gen.h`` -- the C++ constants
  ``kISTFTBodyWindowed`` / ``kISTFTBodyRect`` ``contrib_schemas.cpp`` includes;
* ``onnxsim/istft_function.py`` -- the same text for Python-side exporters
  (``onnxsim.attach_istft_function``), since a wheel has no C++ source to read.

Semantics (identical to ``torch.istft(view_as_complex(spec), n_fft,
hop_length, window, center=center, normalized=normalized)`` with
``length=None``): ``spec`` is ``[N, F, T, 2]`` (``F = n_fft // 2 + 1``, last dim
= re, im); each frame is inverse-DFT'd with a basis computed from ``n_fft``
*inside* the body (so the model carries no ``n_fft x n_fft`` constant),
window-weighted, overlap-added with ``ScatterElements(reduction="add")``,
divided by the window envelope, and (``center``) trimmed by ``n_fft // 2`` at
both ends. The DC / Nyquist imaginary parts drop out because ``sin`` vanishes
there, matching ``torch.irfft``.

Attributes (``n_fft``, ``hop_length``, ``normalized``, ``center``) are forwarded
from the calling node via ``ref_attr_name``. onnxscript has no syntax for that,
so each is authored as a ``Constant`` holding a *sentinel* int and rebound
afterwards (:func:`_bind_attribute`), exactly as
``generate_moe_function_templates.py`` does for the MoE attributes.

The optional ``window`` input is the one structural axis: a function's
call-site input count must match its formal parameter list, so the rectangular
(no window) variant is a different body -- the windowed one with
``Identity(window)`` swapped for a ``ConstantOfShape`` of ones -- selected by
``BuildISTFTFunctionBody``.

Run whenever the body changes (output is checked in so ordinary builds, incl.
every cross-compile matrix, never need onnxscript):

    python3 scripts/codegen/generate_istft_function_template.py \\
        onnxsim/contrib_schemas_istft_template.gen.h onnxsim/istft_function.py

With no arguments it prints both files to stdout. ``cmake --build . --target
regenerate_istft_template`` runs it in place.
"""

import re
import sys

import onnx
from onnx import helper
from onnxscript import FLOAT, script
from onnxscript import opset18 as op

# Sentinels standing in for values that only exist once a real node does; far
# outside every literal used below. See _bind_attribute.
_N_FFT = 823101
_HOP = 823102
_NORMALIZED = 823103
_CENTER = 823104

_NODE_INDEX_RE = re.compile(r"^\s*\[n\d+\]\s*")
_WHOLE_NUMBER_FLOAT_RE = re.compile(r"(value_float: float = -?\d+)(?!\.)\b")

OPSET = 18


@script()
def istft_body(spec: FLOAT[...], window: FLOAT[...]) -> FLOAT[...]:
    nfft = op.Constant(value_int=_N_FFT)
    hop = op.Constant(value_int=_HOP)
    norm_i = op.Constant(value_int=_NORMALIZED)
    center_i = op.Constant(value_int=_CENTER)
    zero = op.Constant(value_int=0)
    one = op.Constant(value_int=1)
    two = op.Constant(value_int=2)
    ax0 = op.Constant(value_ints=[0])
    ax1 = op.Constant(value_ints=[1])
    neg_one_1d = op.Constant(value_ints=[-1])
    nfft_1d = op.Unsqueeze(nfft, ax0)

    # The synthesis window. The generator swaps this one node for a
    # ConstantOfShape of ones to build the rectangular (no `window`) variant.
    w = op.Identity(window)

    # Inverse real-DFT basis [2F, n_fft]: rows 0..F-1 give Re, F..2F-1 give Im.
    half = op.Div(nfft, two)
    n_freq = op.Add(half, one)
    k = op.Range(zero, n_freq, one)
    n = op.Range(zero, nfft, one)
    k_col = op.Unsqueeze(k, ax1)
    n_row = op.Unsqueeze(n, ax0)
    kn = op.Mul(k_col, n_row)
    kn_mod = op.Mod(kn, nfft)  # exact integer phase before the 2*pi/n_fft scale
    kn_f = op.Cast(kn_mod, to=1)
    nfft_f = op.Cast(nfft, to=1)
    two_pi = op.Constant(value_float=6.283185307179586)
    kn_w = op.Mul(kn_f, two_pi)
    theta = op.Div(kn_w, nfft_f)
    cos_t = op.Cos(theta)
    sin_t = op.Sin(theta)
    w_row = op.Unsqueeze(w, ax0)

    # Hermitian weights: 1 for DC and (even n_fft) Nyquist, else 2.
    two_k = op.Mul(k, two)
    is_dc = op.Equal(k, zero)
    is_nyq = op.Equal(two_k, nfft)
    edge = op.Or(is_dc, is_nyq)
    c_one = op.Constant(value_float=1.0)
    c_two = op.Constant(value_float=2.0)
    c_vec = op.Where(edge, c_one, c_two)
    c_col = op.Unsqueeze(c_vec, ax1)

    # normalized=1 scales the inverse by sqrt(n_fft); always divide by n_fft.
    norm_f = op.Cast(norm_i, to=1)
    sqrt_n = op.Sqrt(nfft_f)
    sqrt_n_m1 = op.Sub(sqrt_n, c_one)
    extra = op.Mul(norm_f, sqrt_n_m1)
    fac = op.Add(c_one, extra)
    inv_scale = op.Div(fac, nfft_f)
    cw = op.Mul(c_col, w_row)
    cw_s = op.Mul(cw, inv_scale)
    re_basis = op.Mul(cw_s, cos_t)
    im_pos = op.Mul(cw_s, sin_t)
    im_basis = op.Neg(im_pos)
    synth = op.Concat(re_basis, im_basis, axis=0)

    # Per-frame inverse DFT: [N, F, T, 2] -> [N, T, 2F] @ [2F, n_fft].
    z4 = op.Transpose(spec, perm=[0, 2, 3, 1])
    z_shape = op.Constant(value_ints=[0, 0, -1])
    z = op.Reshape(z4, z_shape)
    frames = op.MatMul(z, synth)

    # Overlap-add at sample t*hop + n via ScatterElements(add).
    spec_shape = op.Shape(spec)
    t_idx = op.Constant(value_ints=[2])
    t_1d = op.Gather(spec_shape, t_idx, axis=0)
    nb_1d = op.Gather(spec_shape, ax0, axis=0)
    t_s = op.Squeeze(t_1d)
    t_range = op.Range(zero, t_s, one)
    t_starts = op.Mul(t_range, hop)
    starts_col = op.Unsqueeze(t_starts, ax1)
    idx = op.Add(starts_col, n_row)
    t_m1 = op.Sub(t_s, one)
    hop_span = op.Mul(hop, t_m1)
    l_full = op.Add(nfft, hop_span)
    l_full_1d = op.Unsqueeze(l_full, ax0)
    out_shape = op.Concat(nb_1d, l_full_1d, axis=0)
    zero_f = op.Constant(value_float=0.0)
    zeros2 = op.Expand(zero_f, out_shape)
    flat2 = op.Constant(value_ints=[0, -1])
    frames_flat = op.Reshape(frames, flat2)
    idx_row_shape = op.Constant(value_ints=[1, -1])
    idx_row = op.Reshape(idx, idx_row_shape)
    frames_shape = op.Shape(frames_flat)
    idx_exp = op.Expand(idx_row, frames_shape)
    y_full = op.ScatterElements(zeros2, idx_exp, frames_flat, axis=1, reduction="add")

    # Window envelope sum_t w^2[. - t*hop], divided out like torch.istft does.
    w2 = op.Mul(w, w)
    w2_row = op.Unsqueeze(w2, ax0)
    tn_shape = op.Concat(t_1d, nfft_1d, axis=0)
    w2_tile = op.Expand(w2_row, tn_shape)
    w2_flat = op.Reshape(w2_tile, neg_one_1d)
    idx_flat = op.Reshape(idx, neg_one_1d)
    zeros1 = op.Expand(zero_f, l_full_1d)
    env = op.ScatterElements(zeros1, idx_flat, w2_flat, axis=0, reduction="add")
    y_norm = op.Div(y_full, env)

    # center=1 trims n_fft // 2 from both ends.
    start_s = op.Mul(center_i, half)
    end_s = op.Sub(l_full, start_s)
    start_1d = op.Unsqueeze(start_s, ax0)
    end_1d = op.Unsqueeze(end_s, ax0)
    output = op.Slice(y_norm, start_1d, end_1d, ax1)
    return output


def _bind_attribute(proto, sentinel: int, attr_name: str) -> None:
    """Rewrites the one ``Constant(value_int=sentinel)`` into a ``ref_attr_name``
    forward of the function's own ``attr_name`` attribute and declares it."""
    found = 0
    for node in proto.node:
        if node.op_type != "Constant":
            continue
        for attr in node.attribute:
            if attr.name == "value_int" and attr.i == sentinel:
                attr.ClearField("i")
                attr.ref_attr_name = attr_name
                found += 1
    if found != 1:
        raise AssertionError(
            f"expected exactly one Constant(value_int={sentinel}) for '{attr_name}', "
            f"found {found}"
        )
    proto.attribute.append(attr_name)


def _extract_body(func_text: str) -> str:
    """Strips ``onnx.printer.to_text``'s function header/footer and ``[nN]``
    tags, leaving the statement lines ``FunctionBuilder::Add`` expects."""
    start = func_text.index("{")
    end = func_text.rindex("}")
    lines = []
    for line in func_text[start + 1 : end].splitlines():
        line = _NODE_INDEX_RE.sub("", line)
        line = _WHOLE_NUMBER_FLOAT_RE.sub(r"\1.0", line)
        if line.strip():
            lines.append(line)
    return "\n".join(lines) + "\n"


def _compile(rect: bool) -> str:
    proto = istft_body.to_function_proto()
    _bind_attribute(proto, _N_FFT, "n_fft")
    _bind_attribute(proto, _HOP, "hop_length")
    _bind_attribute(proto, _NORMALIZED, "normalized")
    _bind_attribute(proto, _CENTER, "center")
    if rect:
        (idx,) = [i for i, n in enumerate(proto.node) if list(n.output) == ["w"]]
        ones = helper.make_node(
            "ConstantOfShape",
            ["nfft_1d"],
            ["w"],
            value=helper.make_tensor("value", onnx.TensorProto.FLOAT, [1], [1.0]),
        )
        proto.node[idx].CopyFrom(ones)
    # Attribute order within a node is a printer/version detail (observed:
    # `<axis, reduction>` vs `<reduction, axis>` across onnx builds); sort it so
    # the checked-in text is stable wherever it is regenerated.
    for node in proto.node:
        attrs = []
        for attr in node.attribute:
            copy = onnx.AttributeProto()
            copy.CopyFrom(attr)
            attrs.append(copy)
        del node.attribute[:]
        node.attribute.extend(sorted(attrs, key=lambda a: a.name))
    return _extract_body(onnx.printer.to_text(proto))


_CPP_HEADER = """// SPDX-License-Identifier: Apache-2.0
//
// GENERATED FILE -- do not edit by hand. Produced by
//   python3 scripts/codegen/generate_istft_function_template.py \\
//       onnxsim/contrib_schemas_istft_template.gen.h onnxsim/istft_function.py
// from the onnxscript function `istft_body` in that script; see its module
// docstring for the semantics and why there are two bodies.
#ifndef ONNXSIM_CONTRIB_SCHEMAS_ISTFT_TEMPLATE_GEN_H_
#define ONNXSIM_CONTRIB_SCHEMAS_ISTFT_TEMPLATE_GEN_H_

namespace onnxsim {

"""

_CPP_FOOTER = """}  // namespace onnxsim

#endif  // ONNXSIM_CONTRIB_SCHEMAS_ISTFT_TEMPLATE_GEN_H_
"""

_PY_TEMPLATE = '''"""Python copy of the ``ai.onnxsim::ISTFT`` function bodies.

GENERATED FILE -- do not edit by hand. Produced by
``python3 scripts/codegen/generate_istft_function_template.py`` from the
onnxscript function ``istft_body`` in that script (see its docstring for the
semantics). The C++ twin is ``contrib_schemas_istft_template.gen.h``; this copy
lets a *Python-side* export embed the function in the model it writes, since a
wheel has no C++ source to read at runtime.
"""

DOMAIN = "ai.onnxsim"
OPSET = {opset}  # standard-domain opset the body is written against

BODY_WINDOWED = """{windowed}"""

BODY_RECT = """{rect}"""


def istft_function(has_window=False, opset=OPSET):
    """The ``ai.onnxsim::ISTFT`` ``FunctionProto``.

    Like the C++ builder, the formal inputs are always ``(spec, window)``;
    ``has_window=False`` synthesises a rectangular window and leaves ``window``
    unreferenced, so a call site may omit it. ``opset`` is the default-domain
    version the function imports; ONNX requires it to equal the enclosing
    model's, so :func:`onnxsim.attach_istft_function` passes that.
    """
    from onnx import parser

    body = BODY_WINDOWED if has_window else BODY_RECT
    return parser.parse_function(
        f"""<domain: "{{DOMAIN}}", opset_import: ["" : {{opset}}]>
        ISTFT <n_fft, hop_length, normalized, center> (spec, window) => (output) {{{{
        {{body}}
        }}}}"""
    )
'''


def generate():
    windowed, rect = _compile(False), _compile(True)
    for text in (windowed, rect):
        assert '"""' not in text and "\\" not in text and ")ISTFT_TPL" not in text
    cpp = (
        _CPP_HEADER
        + 'constexpr const char* kISTFTBodyWindowed = R"ISTFT_TPL(\n'
        + windowed.rstrip("\n")
        + '\n)ISTFT_TPL";\n\nconstexpr const char* kISTFTBodyRect = R"ISTFT_TPL(\n'
        + rect.rstrip("\n")
        + '\n)ISTFT_TPL";\n\n'
        + _CPP_FOOTER
    )
    py = _PY_TEMPLATE.format(opset=OPSET, windowed=windowed, rect=rect)
    return cpp, py


def main() -> None:
    cpp, py = generate()
    argv = sys.argv[1:]
    if len(argv) == 2:
        with open(argv[0], "w") as f:
            f.write(cpp)
        with open(argv[1], "w") as f:
            f.write(py)
    elif not argv:
        sys.stdout.write(cpp + "\n" + "#" * 70 + "\n" + py)
    else:
        sys.exit("usage: generate_istft_function_template.py [<out.gen.h> <out.py>]")


if __name__ == "__main__":
    main()
