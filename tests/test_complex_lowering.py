"""Tests for ``onnxsim.complex_lowering`` -- real-valued STFT / iSTFT that
replace ``torch.stft`` / ``torch.istft`` (and the complex tensors they imply)
so a spectrogram model exports to plain ONNX.

Everything is checked against PyTorch's own complex implementation, and the
exported graph against onnxruntime, with tiny random configs (no checkpoint).
"""

import types

import numpy as np
import pytest

torch = pytest.importorskip("torch")
ort = pytest.importorskip("onnxruntime")
onnx = pytest.importorskip("onnx")

from onnxsim import complex_lowering as cl  # noqa: E402


def _ref_stft(x, n_fft, hop, window, normalized, center=True):
    spec = torch.stft(
        x,
        n_fft,
        hop,
        window=window,
        normalized=normalized,
        center=center,
        return_complex=True,
    )
    return torch.view_as_real(spec)


@pytest.mark.parametrize("normalized", [False, True])
@pytest.mark.parametrize("window_kind", ["ones", "hann"])
@pytest.mark.parametrize("n_fft,hop", [(64, 16), (64, 32), (32, 8)])
def test_real_stft_matches_torch(n_fft, hop, window_kind, normalized):
    torch.manual_seed(0)
    x = torch.randn(3, 400)
    window = torch.ones(n_fft) if window_kind == "ones" else torch.hann_window(n_fft)
    got = cl.real_stft(x, n_fft, hop, window, normalized)
    want = _ref_stft(x, n_fft, hop, window, normalized)
    assert got.shape == want.shape
    torch.testing.assert_close(got, want, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("normalized", [False, True])
@pytest.mark.parametrize("window_kind", ["ones", "hann"])
@pytest.mark.parametrize("n_fft,hop", [(64, 16), (64, 32), (32, 8)])
def test_real_istft_matches_torch(n_fft, hop, window_kind, normalized):
    torch.manual_seed(1)
    window = torch.ones(n_fft) if window_kind == "ones" else torch.hann_window(n_fft)
    # An arbitrary (not necessarily consistent) spectrogram: istft must agree
    # with torch for any input, not just ones that came from an stft.
    spec = torch.randn(2, n_fft // 2 + 1, 9, 2)
    want = torch.istft(
        torch.view_as_complex(spec.contiguous()),
        n_fft,
        hop,
        window=window,
        normalized=normalized,
    )
    got = cl.real_istft(spec, n_fft, hop, window, normalized)
    assert got.shape == want.shape
    torch.testing.assert_close(got, want, atol=1e-4, rtol=1e-4)


def test_stft_istft_roundtrip():
    torch.manual_seed(2)
    x = torch.randn(2, 1024)
    spec = cl.real_stft(x, 128, 32, None, True)
    y = cl.real_istft(spec, 128, 32, None, True)
    torch.testing.assert_close(y, x[:, : y.shape[-1]], atol=1e-4, rtol=1e-4)


class _TinyDeFormerLike(torch.nn.Module):
    """Same STFT boundary as ``deformer.DeFormer`` (copied semantics of its
    ``_stft`` / ``_istft``: rectangular window, ``normalized=True``, packed
    ``[B, 2C, F, T]`` layout) around a trivial real-valued body."""

    def __init__(self, n_fft=64, hop=16, channels=2, sources=3, segment=240):
        super().__init__()
        self.cfg = types.SimpleNamespace(
            nfft=n_fft,
            hop_size=hop,
            audio_channels=channels,
            segment_samples=segment,
        )
        self.k = sources
        self.mix = torch.nn.Conv2d(2 * channels, sources * 2 * channels, 1)

    def _window(self, ref):
        return torch.ones(self.cfg.nfft, device=ref.device)

    def _stft(self, wav):
        B, C, L = wav.shape
        spec = torch.stft(
            wav.reshape(B * C, L).float(),
            self.cfg.nfft,
            self.cfg.hop_size,
            window=self._window(wav),
            normalized=True,
            return_complex=True,
        )
        spec = torch.view_as_real(spec).permute(0, 3, 1, 2)
        return spec.reshape(B, 2 * C, *spec.shape[-2:])

    def _istft(self, spec, n_rows):
        F_, T = spec.shape[-2:]
        spec = spec.float().reshape(-1, 2, F_, T).permute(0, 2, 3, 1).contiguous()
        wav = torch.istft(
            torch.view_as_complex(spec),
            self.cfg.nfft,
            self.cfg.hop_size,
            window=self._window(spec),
            normalized=True,
        )
        return wav.view(n_rows, -1, self.cfg.audio_channels, wav.shape[-1])

    def forward(self, mix):
        B, _, L = mix.shape
        pad = self.cfg.hop_size - L % self.cfg.hop_size
        spec = self._stft(torch.nn.functional.pad(mix, (0, pad)))
        out = self.mix(spec)  # [B, K*2C, F, T]
        out = out.reshape(B * self.k, 2 * self.cfg.audio_channels, *out.shape[-2:])
        return self._istft(out, B)[..., :L]


def test_patch_packed_stft_matches_original():
    torch.manual_seed(3)
    model = _TinyDeFormerLike().eval()
    x = torch.randn(1, 2, 240)
    with torch.no_grad():
        want = model(x)
        cl.patch_packed_stft(model)
        got = model(x)
    assert got.shape == want.shape == (1, 3, 2, 240)
    torch.testing.assert_close(got, want, atol=1e-4, rtol=1e-4)


def test_patched_model_exports_without_complex_and_matches_ort(tmp_path):
    torch.manual_seed(4)
    model = _TinyDeFormerLike().eval()
    x = torch.randn(1, 2, 240)
    with torch.no_grad():
        want = model(x)
    cl.patch_packed_stft(model)

    path = str(tmp_path / "m.onnx")
    with torch.no_grad():
        torch.onnx.export(
            model,
            (x,),
            path,
            input_names=["mix"],
            output_names=["stems"],
            opset_version=17,
            dynamo=False,
        )
    proto = onnx.load(path)
    complex_types = {onnx.TensorProto.COMPLEX64, onnx.TensorProto.COMPLEX128}
    for vi in list(proto.graph.value_info) + list(proto.graph.output):
        assert vi.type.tensor_type.elem_type not in complex_types
    assert {n.op_type for n in proto.graph.node}.isdisjoint(
        {"STFT", "DFT", "ComplexAbs"}
    )

    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    (got,) = sess.run(None, {"mix": x.numpy()})
    np.testing.assert_allclose(got, want.numpy(), atol=1e-4, rtol=1e-4)


def test_istft_op_export_embeds_function_and_matches_ort(tmp_path):
    """``istft_op=True`` exports the inverse as one ``ai.onnxsim::ISTFT`` node
    plus the embedded function body, and still matches PyTorch in ORT."""
    torch.manual_seed(5)
    model = _TinyDeFormerLike().eval()
    x = torch.randn(1, 2, 240)
    with torch.no_grad():
        want = model(x)
    cl.patch_packed_stft(model, istft_op=True)
    with torch.no_grad():
        eager = model(x)  # eager path of the custom Function
    torch.testing.assert_close(eager, want, atol=1e-4, rtol=1e-4)

    path = str(tmp_path / "m.onnx")
    with torch.no_grad():
        torch.onnx.export(
            model,
            (x,),
            path,
            input_names=["mix"],
            output_names=["stems"],
            opset_version=17,
            dynamo=False,
        )
    proto = cl.attach_istft_function(onnx.load(path))
    cl.attach_istft_function(proto)  # idempotent
    assert [n.op_type for n in proto.graph.node].count("ISTFT") == 1
    assert [f.name for f in proto.functions] == ["ISTFT"]
    assert sum(o.domain == "ai.onnxsim" for o in proto.opset_import) == 1

    sess = ort.InferenceSession(
        proto.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    (got,) = sess.run(None, {"mix": x.numpy()})
    np.testing.assert_allclose(got, want.numpy(), atol=1e-4, rtol=1e-4)
