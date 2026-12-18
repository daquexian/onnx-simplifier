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


def prep_window(window, n_fft, win_length=None):
    """``torch.stft``'s window convention as a float64 NumPy array: a
    ``win_length`` window (ones if ``window`` is None) zero-padded on both
    sides, centred, to ``n_fft``.

    NumPy on purpose: the window is inference-time data, and everything derived
    from it (the DFT basis, the overlap-add envelope) must reach the exporter as
    a plain constant. Torch ops on it would be recorded in the trace and give
    the Conv kernel a computed value of "unknown shape".
    """
    import numpy as np

    if win_length is None:
        win_length = n_fft if window is None else window.shape[-1]
    if win_length > n_fft:
        raise ValueError(f"win_length ({win_length}) must be <= n_fft ({n_fft})")
    if window is None:
        w = np.ones(win_length, dtype=np.float64)
    elif hasattr(window, "detach"):
        w = window.detach().cpu().double().numpy().copy()
    else:
        w = np.asarray(window, dtype=np.float64)
    if w.shape != (win_length,):
        raise ValueError(f"window must have shape ({win_length},), got {tuple(w.shape)}")
    left = (n_fft - win_length) // 2
    return np.pad(w, (left, n_fft - win_length - left))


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
    import numpy as np

    torch = _torch()
    w = prep_window(window, n_fft)
    n_freq = n_fft // 2 + 1
    k = np.arange(n_freq, dtype=np.float64)[:, None]
    n = np.arange(n_fft, dtype=np.float64)[None, :]
    # Reduce k*n mod n_fft before multiplying by 2*pi: keeps the phase exact
    # enough in float64 that the float32 cast is the only rounding.
    theta = 2.0 * np.pi * ((k * n) % n_fft) / n_fft
    cos, sin = np.cos(theta), np.sin(theta)

    fwd_scale = n_fft**-0.5 if normalized else 1.0
    analysis = np.concatenate([cos * w, -sin * w], axis=0) * fwd_scale

    c = np.full((n_freq, 1), 2.0)
    c[0] = 1.0
    if n_fft % 2 == 0:
        c[-1] = 1.0
    inv_scale = (n_fft**0.5 if normalized else 1.0) / n_fft
    synthesis = np.concatenate([cos * w * c, -sin * w * c], axis=0) * inv_scale
    return (
        torch.from_numpy(analysis.astype(np.float32)[:, None, :]),
        torch.from_numpy(synthesis.astype(np.float32)[:, None, :]),
    )


def real_stft(
    x,
    n_fft: int,
    hop_length: int,
    window=None,
    normalized: bool = False,
    center: bool = True,
    pad_mode: str = "reflect",
    win_length: Optional[int] = None,
):
    """``view_as_real(torch.stft(x, ..., return_complex=True))`` without any
    complex tensor. ``x`` is ``[N, L]`` (or ``[L]``); the result is
    ``[N, F, T, 2]`` (``[F, T, 2]`` for a 1-D input)."""
    torch = _torch()
    F = torch.nn.functional
    if x.dim() == 1:
        return real_stft(
            x.unsqueeze(0), n_fft, hop_length, window, normalized, center,
            pad_mode, win_length,
        ).squeeze(0)
    if x.dim() != 2:
        raise ValueError(f"x must be [N, L] or [L], got shape {tuple(x.shape)}")
    window = prep_window(window, n_fft, win_length)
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
    win_length: Optional[int] = None,
    use_op: bool = False,
):
    """``torch.istft(view_as_complex(spec), ...)`` without any complex tensor.
    ``spec`` is ``[N, F, T, 2]`` (or ``[F, T, 2]``); the result is ``[N, L]``
    (``[L]``). ``use_op=True`` emits a single ``ai.onnxsim::ISTFT`` node when
    exported (see :func:`attach_istft_function`) instead of the decomposed
    ops."""
    torch = _torch()
    F = torch.nn.functional
    if spec.dim() == 3:
        return real_istft(
            spec.unsqueeze(0), n_fft, hop_length, window, normalized, center,
            length, win_length, use_op,
        ).squeeze(0)
    if spec.dim() != 4 or spec.shape[-1] != 2:
        raise ValueError(f"spec must be [N, F, T, 2], got {tuple(spec.shape)}")
    window = prep_window(window, n_fft, win_length)
    if use_op:
        t = spec.shape[2]
        op_len = n_fft + hop_length * (t - 1) - (2 * (n_fft // 2) if center else 0)
        if length is None or length <= op_len:
            y = _istft_op().apply(
                spec.contiguous(),
                torch.from_numpy(window.astype("float32")).to(
                    device=spec.device, dtype=spec.dtype
                ),
                n_fft,
                hop_length,
                normalized,
                center,
            )
            return y if length is None else y[..., :length]
    _, synthesis = dft_bases(n_fft, window, normalized)
    synthesis = synthesis.to(device=spec.device, dtype=spec.dtype)
    n, n_freq, t, _ = spec.shape
    # [N, F, T, 2] -> [N, 2, F, T] -> [N, 2F, T]  (Re rows, then Im rows)
    z = spec.permute(0, 3, 1, 2).reshape(n, 2 * n_freq, t)
    y = F.conv_transpose1d(z, synthesis, stride=hop_length)  # [N, 1, n_fft+hop*(T-1)]

    # Window envelope sum_t w^2[. - t*hop], built from constants only so it
    # folds away when T is static. Same quantity torch.istft divides by.
    w2 = torch.from_numpy((window * window).astype("float32").reshape(1, 1, n_fft))
    env = F.conv_transpose1d(
        torch.ones(1, 1, t, dtype=spec.dtype, device=spec.device),
        w2.to(device=spec.device, dtype=spec.dtype),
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
    the inverse as a single ``ai.onnxsim::ISTFT`` node instead of the
    decomposed ops."""
    f, t = spec.shape[-2:]
    spec = spec.reshape(-1, 2, f, t).permute(0, 2, 3, 1)  # [N*C, F, T, 2]
    wav = real_istft(spec, n_fft, hop_length, window, normalized, use_op=use_op)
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
            def forward(ctx, spec, window, n_fft, hop_length, normalized, center):
                return real_istft(
                    spec, n_fft, hop_length, window, bool(normalized), bool(center)
                )

            @staticmethod
            def symbolic(g, spec, window, n_fft, hop_length, normalized, center):
                return g.op(
                    "ai.onnxsim::ISTFT",
                    spec,
                    window,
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
        model_opset = next(
            (o.version for o in model.opset_import if o.domain in ("", "ai.onnx")),
            _f.OPSET,
        )
        model.functions.append(
            _f.istft_function(has_window=True, opset=max(_f.OPSET, model_opset))
        )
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
    attention_max_score_elements: Optional[int] = 1 << 25,
    chunk_memory: bool = True,
    max_activation_elements: Optional[int] = 1 << 25,
    simplifier=None,
    simplify_kwargs: Optional[dict] = None,
):
    """Export a loaded ``deformer.DeFormer`` to a complex-free ONNX file.

    A thin wrapper over :func:`onnxsim.export_torch_model` -- see it (and
    ``docs/complex-lowering.md``) for what each option does. ``model`` comes
    from ``deformer.load_model(ckpt, device="cpu")`` and is exported unmodified:
    the STFT/iSTFT are lowered by patching ``torch`` for the duration of the
    export, so the whole separation network -- waveform in, stems out -- is one
    ONNX graph with fixed input ``mix [1, C, segment_samples]`` and output
    ``stems [1, K, C, segment_samples]``. Chunking / overlap-add stays in the
    caller (``deformer.Separator``), as in PyTorch.

    ``chunk_memory=True`` evaluates DeFormer's ``ResidualAttention`` blocks in
    slices along their batch axis (sequences are independent) and its
    position-wise ``ResidualMLP`` blocks along their largest token axis,
    bounding each block's widest activation to ``max_activation_elements``
    floats. Both are exact.
    """
    torch = _torch()
    from onnxsim.export_torch import export_torch_model

    model = model.eval().float().cpu()
    cfg = model.cfg
    dummy = torch.zeros(1, cfg.audio_channels, cfg.segment_samples)

    class _Wrapper(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, mix):
            return self.inner(mix)  # additivity_mask=None -> stems only

    return export_torch_model(
        _Wrapper(model),
        (dummy,),
        output_path,
        input_names=["mix"],
        output_names=["stems"],
        opset_version=opset_version,
        lower_stft=True,
        istft_op=istft_op,
        attention_op=attention_op,
        attention_max_score_elements=attention_max_score_elements,
        chunk_modules=(("ResidualAttention", 0), ("ResidualMLP", "auto"))
        if chunk_memory
        else None,
        max_activation_elements=max_activation_elements,
        simplify=simplify,
        simplifier=simplifier,
        simplify_kwargs=simplify_kwargs,
    )
