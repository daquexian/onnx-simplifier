"""Real-valued STFT / iSTFT lowering, so a model that uses ``torch.stft`` /
``torch.istft`` (and therefore complex tensors) can be exported to plain ONNX.

ONNX has a ``COMPLEX64`` dtype but almost no operator that accepts it, and
``torch.onnx.export`` cannot emit ``view_as_complex`` / ``torch.istft`` at all.
The robust way to carry a spectrogram through a graph is therefore the
*real-pair* representation: a complex tensor ``z`` of shape ``[..]`` becomes a
real tensor of shape ``[.., 2]`` (or a channel pair ``[.., 2, ..]``) holding
``(Re z, Im z)``. This module provides the two operations that are the
boundary between waveforms and that representation:

* :func:`real_stft` -- ``torch.stft(..., return_complex=True)`` followed by
  ``view_as_real``, as one ``Conv1d`` against a constant windowed-DFT basis.
* :func:`real_istft` -- ``torch.istft`` as one ``ConvTranspose1d`` against the
  constant inverse-DFT basis (overlap-add comes for free from the transposed
  convolution's stride), divided by the window envelope exactly like torch.

Both lower to ordinary ONNX ops (``Pad``, ``Conv``, ``ConvTranspose``,
``Div``), so onnxsim's normal pipeline folds the window-envelope arithmetic
and every runtime can execute the result. The cost is a dense DFT basis
constant of ``2 * (n_fft // 2 + 1) * n_fft`` floats per distinct
``(n_fft, window)``; for ``n_fft=4096`` that is ~67 MB in fp32, which is the
price of not needing a native FFT op.

:func:`patch_packed_stft` applies the lowering to a model that follows the
``DeFormer`` convention (``_stft`` / ``_istft`` methods working on a packed
``[B, 2C, F, T]`` real spectrogram); :func:`export_deformer_onnx` is the
end-to-end export-then-simplify recipe for it.

Needs the optional ``torch`` package; it is imported lazily so importing
``onnxsim`` never requires it.
"""

import math
from typing import Optional


def _torch():
    try:
        import torch
    except ImportError as e:  # pragma: no cover - exercised only without torch
        raise ImportError(
            "onnxsim.complex_lowering needs PyTorch (`pip install torch`)"
        ) from e
    return torch


def _window_or_ones(window, n_fft, torch):
    if window is None:
        return torch.ones(n_fft, dtype=torch.float64)
    window = window.detach().to(torch.float64)
    if window.shape != (n_fft,):
        raise ValueError(
            f"window must have shape ({n_fft},), got {tuple(window.shape)}"
        )
    return window


def dft_bases(n_fft: int, window=None, normalized: bool = False):
    """Return ``(analysis, synthesis)`` conv weights, both float32.

    ``analysis``  has shape ``[2F, 1, n_fft]`` (``F = n_fft // 2 + 1``): the
    first ``F`` rows give ``Re X_k``, the next ``F`` rows ``Im X_k`` of the
    windowed DFT (``X_k = sum_n w[n] x[n] e^{-2 pi i k n / n_fft}``).

    ``synthesis`` has shape ``[2F, 1, n_fft]`` for ``conv_transpose1d``: with
    input channels ``(Re X, Im X)`` it computes ``w[n] * irfft(X)[n]`` (the
    DC / Nyquist imaginary parts drop out because ``sin`` vanishes there,
    matching ``torch.irfft``).

    ``normalized=True`` mirrors torch's ``normalized`` flag: the forward
    transform is scaled by ``n_fft ** -0.5`` and the inverse by ``n_fft ** 0.5``.
    """
    torch = _torch()
    w = _window_or_ones(window, n_fft, torch)
    n_freq = n_fft // 2 + 1
    k = torch.arange(n_freq, dtype=torch.float64)[:, None]
    n = torch.arange(n_fft, dtype=torch.float64)[None, :]
    # Reduce k*n mod n_fft before multiplying by 2*pi: keeps the phase exact
    # enough in float64 that the float32 cast is the only rounding.
    theta = 2.0 * math.pi * ((k * n) % n_fft) / n_fft
    cos, sin = torch.cos(theta), torch.sin(theta)

    fwd_scale = n_fft**-0.5 if normalized else 1.0
    analysis = torch.cat([cos * w, -sin * w], dim=0) * fwd_scale

    c = torch.full((n_freq, 1), 2.0, dtype=torch.float64)
    c[0] = 1.0
    if n_fft % 2 == 0:
        c[-1] = 1.0
    inv_scale = (n_fft**0.5 if normalized else 1.0) / n_fft
    synthesis = torch.cat([cos * w * c, -sin * w * c], dim=0) * inv_scale
    return (
        analysis.to(torch.float32)[:, None, :],
        synthesis.to(torch.float32)[:, None, :],
    )


def real_stft(
    x,
    n_fft: int,
    hop_length: int,
    window=None,
    normalized: bool = False,
    center: bool = True,
    pad_mode: str = "reflect",
):
    """``view_as_real(torch.stft(x, ..., return_complex=True))`` without any
    complex tensor. ``x`` is ``[N, L]``; the result is ``[N, F, T, 2]``."""
    torch = _torch()
    F = torch.nn.functional
    if x.dim() != 2:
        raise ValueError(f"x must be [N, L], got shape {tuple(x.shape)}")
    analysis, _ = dft_bases(n_fft, window, normalized)
    analysis = analysis.to(device=x.device, dtype=x.dtype)
    x = x.unsqueeze(1)
    if center:
        x = F.pad(x, (n_fft // 2, n_fft // 2), mode=pad_mode)
    y = F.conv1d(x, analysis, stride=hop_length)  # [N, 2F, T]
    n_freq = n_fft // 2 + 1
    y = y.reshape(y.shape[0], 2, n_freq, y.shape[-1])  # [N, 2, F, T]
    return y.permute(0, 2, 3, 1)  # [N, F, T, 2]


def real_istft(
    spec,
    n_fft: int,
    hop_length: int,
    window=None,
    normalized: bool = False,
    center: bool = True,
    length: Optional[int] = None,
):
    """``torch.istft(view_as_complex(spec), ...)`` without any complex tensor.
    ``spec`` is ``[N, F, T, 2]``; the result is ``[N, L]``."""
    torch = _torch()
    F = torch.nn.functional
    if spec.dim() != 4 or spec.shape[-1] != 2:
        raise ValueError(f"spec must be [N, F, T, 2], got {tuple(spec.shape)}")
    _, synthesis = dft_bases(n_fft, window, normalized)
    synthesis = synthesis.to(device=spec.device, dtype=spec.dtype)
    n, n_freq, t, _ = spec.shape
    # [N, F, T, 2] -> [N, 2, F, T] -> [N, 2F, T]  (Re rows, then Im rows)
    z = spec.permute(0, 3, 1, 2).reshape(n, 2 * n_freq, t)
    y = F.conv_transpose1d(z, synthesis, stride=hop_length)  # [N, 1, n_fft+hop*(T-1)]

    # Window envelope sum_t w^2[. - t*hop], built from constants only so it
    # folds away when T is static. Same quantity torch.istft divides by.
    w = _window_or_ones(window, n_fft, torch).to(device=spec.device, dtype=spec.dtype)
    env = F.conv_transpose1d(
        torch.ones(1, 1, t, dtype=spec.dtype, device=spec.device),
        (w * w).reshape(1, 1, n_fft),
        stride=hop_length,
    )
    y = y / env

    start = n_fft // 2 if center else 0
    if length is not None:
        end = start + length
    elif center:
        end = y.shape[-1] - n_fft // 2
    else:
        end = y.shape[-1]
    y = y[..., start:end]
    if length is not None and y.shape[-1] < length:
        y = F.pad(y, (0, length - y.shape[-1]))
    return y.squeeze(1)


# --------------------------------------------------------------------------
# DeFormer-style packed spectrograms: [B, 2C, F, T] with (re, im) adjacent
# per channel, the layout DeFormer._stft produces and DeFormer._istft takes.
# --------------------------------------------------------------------------


def packed_stft(wav, n_fft, hop_length, window=None, normalized=True):
    """``wav [B, C, L]`` -> packed spectrogram ``[B, 2C, F, T]``."""
    b, c, length = wav.shape
    spec = real_stft(
        wav.reshape(b * c, length), n_fft, hop_length, window, normalized
    )  # [B*C, F, T, 2]
    spec = spec.permute(0, 3, 1, 2)  # [B*C, 2, F, T]
    return spec.reshape(b, 2 * c, *spec.shape[-2:])


def packed_istft(
    spec,
    n_rows,
    channels,
    n_fft,
    hop_length,
    window=None,
    normalized=True,
    use_op=False,
):
    """Packed spectrogram ``[N, 2C, F, T]`` -> ``[n_rows, N // n_rows, C, L]``
    (the same output layout as ``DeFormer._istft``). ``use_op=True`` exports
    the inverse as a single ``ai.onnxsim::ISTFT`` node (rectangular window
    only) instead of the decomposed ops."""
    f, t = spec.shape[-2:]
    spec = spec.reshape(-1, 2, f, t).permute(0, 2, 3, 1)  # [N*C, F, T, 2]
    if use_op:
        if window is not None:
            raise ValueError("use_op=True supports the rectangular window only")
        wav = _istft_op().apply(spec.contiguous(), n_fft, hop_length, normalized, True)
    else:
        wav = real_istft(spec, n_fft, hop_length, window, normalized)
    return wav.reshape(n_rows, -1, channels, wav.shape[-1])


_ISTFT_OP = None


def _istft_op():
    """A ``torch.autograd.Function`` that computes :func:`real_istft` in
    eager mode but exports as one ``ai.onnxsim::ISTFT`` node (legacy
    TorchScript exporter, ``dynamo=False``)."""
    global _ISTFT_OP
    if _ISTFT_OP is None:
        torch = _torch()

        class ISTFTOp(torch.autograd.Function):
            @staticmethod
            def forward(ctx, spec, n_fft, hop_length, normalized, center):
                return real_istft(
                    spec, n_fft, hop_length, None, bool(normalized), bool(center)
                )

            @staticmethod
            def symbolic(g, spec, n_fft, hop_length, normalized, center):
                return g.op(
                    "ai.onnxsim::ISTFT",
                    spec,
                    n_fft_i=int(n_fft),
                    hop_length_i=int(hop_length),
                    normalized_i=int(normalized),
                    center_i=int(center),
                )

        _ISTFT_OP = ISTFTOp
    return _ISTFT_OP


def attach_istft_function(model):
    """Embed the ``ai.onnxsim::ISTFT`` function body in ``model`` (a
    ``ModelProto``) when any node uses the op, so every runtime can execute
    it without a native kernel. Idempotent; returns ``model``."""
    from onnx import helper

    from onnxsim import istft_function as _f

    if not any(n.op_type == "ISTFT" and n.domain == _f.DOMAIN for n in model.graph.node):
        return model
    if not any(o.domain == _f.DOMAIN for o in model.opset_import):
        model.opset_import.append(helper.make_opsetid(_f.DOMAIN, 1))
    if not any(fn.name == "ISTFT" and fn.domain == _f.DOMAIN for fn in model.functions):
        model.functions.append(_f.istft_function(has_window=False))
    return model


def patch_packed_stft(model, istft_op=False):
    """Replace ``model._stft`` / ``model._istft`` (instance attributes) with
    the real-valued lowerings above and return ``model``.

    ``model`` must follow the DeFormer convention: ``model.cfg`` exposes
    ``nfft``, ``hop_size`` and ``audio_channels``, and the original methods
    use a rectangular window with ``normalized=True``. The patch is local to
    the instance, so the original class (and training code) is untouched.

    ``istft_op=True`` makes the exported graph carry one ``ai.onnxsim::ISTFT``
    node per inverse transform (see :func:`attach_istft_function`) instead of
    the Conv/ScatterElements decomposition.
    """
    cfg = model.cfg
    n_fft, hop, channels = cfg.nfft, cfg.hop_size, cfg.audio_channels

    def _stft(wav):
        return packed_stft(wav.float(), n_fft, hop)

    def _istft(spec, n_rows):
        return packed_istft(
            spec.float(), n_rows, channels, n_fft, hop, use_op=istft_op
        )

    model._stft = _stft
    model._istft = _istft
    return model


def export_deformer_onnx(
    model,
    output_path: str,
    opset_version: int = 17,
    simplify: bool = True,
    istft_op: bool = False,
    attention_op: bool = False,
    attention_max_score_elements: Optional[int] = 1 << 27,
    simplify_kwargs: Optional[dict] = None,
):
    """Export a loaded ``deformer.DeFormer`` to a complex-free ONNX file.

    ``model`` comes from ``deformer.load_model(ckpt, device="cpu")``. The
    STFT/iSTFT are lowered with :func:`patch_packed_stft`, so the whole
    separation network -- waveform in, stems out -- is one ONNX graph with
    fixed input ``mix [1, C, segment_samples]`` and output
    ``stems [1, K, C, segment_samples]``. Chunking / overlap-add stays in the
    caller (``deformer.Separator``), as it does in PyTorch.

    With ``simplify=True`` the exported file is rewritten in place by
    :func:`onnxsim.simplify`. ``istft_op=True`` emits the inverse STFT as
    ``ai.onnxsim::ISTFT`` nodes and embeds the function body that lets any
    runtime execute them. ``attention_op=True`` exports every 4-D
    ``scaled_dot_product_attention`` as one opset-23 ``Attention`` node (see
    :mod:`onnxsim.sdpa_export`) instead of materialising the full score
    matrix (calls bigger than ``attention_max_score_elements`` are split
    along the query axis, bounding peak memory on any runtime; ``None``
    disables the split); the model is exported at opset 20 (the TorchScript exporter's
    ceiling) and then converted to opset 23. Returns the path.
    """
    import contextlib

    torch = _torch()
    patch_packed_stft(model, istft_op=istft_op)
    model = model.eval().float().cpu()
    cfg = model.cfg
    dummy = torch.zeros(1, cfg.audio_channels, cfg.segment_samples)

    class _Wrapper(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, mix):
            return self.inner(mix)  # additivity_mask=None -> stems only

    if attention_op:
        from onnxsim import sdpa_export

        attn_ctx = sdpa_export.sdpa_as_onnx_attention(
            attention_max_score_elements
        )
        opset_version = min(opset_version, 20)
    else:
        attn_ctx = contextlib.nullcontext()
    with torch.no_grad(), attn_ctx:
        torch.onnx.export(
            _Wrapper(model),
            (dummy,),
            output_path,
            input_names=["mix"],
            output_names=["stems"],
            opset_version=opset_version,
            dynamo=False,
        )
    if istft_op or attention_op:
        import onnx

        proto = onnx.load(output_path)
        if istft_op:
            proto = attach_istft_function(proto)
        if attention_op:
            proto = sdpa_export.upgrade_to_attention_opset(proto)
        onnx.save(proto, output_path)
    if simplify:
        import onnx

        from onnxsim.onnx_simplifier import simplify as _simplify

        simplified, ok = _simplify(onnx.load(output_path), **(simplify_kwargs or {}))
        if not ok:
            raise RuntimeError("onnxsim could not validate the simplified model")
        onnx.save(simplified, output_path)
    return output_path
