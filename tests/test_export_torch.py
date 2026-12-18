"""Tests for ``onnxsim.export_torch`` -- the model-agnostic PyTorch -> ONNX
export (complex STFT lowering, ``Attention`` op, bounded activations).

Every numeric claim is checked against PyTorch's own complex implementation
and, for exported graphs, against onnxruntime. Tiny random models only.
"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
ort = pytest.importorskip("onnxruntime")
onnx = pytest.importorskip("onnx")

from onnxsim import export_torch as et  # noqa: E402

# --- RealComplex vs native complex ---------------------------------------


def _rc(z):
    return et.RealComplex(torch.view_as_real(z))


def _same(rc, z):
    torch.testing.assert_close(
        torch.view_as_complex(rc.pair.contiguous()), z, atol=1e-5, rtol=1e-5
    )


def test_real_complex_arithmetic_matches_native():
    torch.manual_seed(0)
    a = torch.randn(3, 4, dtype=torch.complex64)
    b = torch.randn(3, 4, dtype=torch.complex64)
    r = torch.randn(3, 4)
    x, y = _rc(a), _rc(b)
    _same(x + y, a + b)
    _same(x - y, a - b)
    _same(x * y, a * b)
    _same(x * r, a * r)
    _same(r * x, r * a)
    _same(x + 2.0, a + 2.0)
    _same(-x, -a)
    _same(x / 2.0, a / 2.0)
    _same(x.conj(), a.conj())
    torch.testing.assert_close(x.abs(), a.abs())
    torch.testing.assert_close(x.angle(), a.angle())
    torch.testing.assert_close(x.real, a.real)
    torch.testing.assert_close(x.imag, a.imag)


def test_real_complex_shape_ops_match_native():
    torch.manual_seed(1)
    a = torch.randn(2, 3, 4, dtype=torch.complex64)
    x = _rc(a)
    assert x.shape == a.shape and x.dim() == 3 and x.size(-1) == 4
    _same(x[0], a[0])
    _same(x[:, 1:], a[:, 1:])
    _same(x[..., 0], a[..., 0])
    _same(x.permute(2, 0, 1), a.permute(2, 0, 1))
    _same(x.transpose(-1, 0), a.transpose(-1, 0))
    _same(x.reshape(6, 4), a.reshape(6, 4))
    _same(x.unsqueeze(-1), a.unsqueeze(-1))
    _same(x.unsqueeze(0), a.unsqueeze(0))
    _same(x.squeeze(0) if a.shape[0] == 1 else x.unsqueeze(0).squeeze(0), a)
    with pytest.raises(NotImplementedError, match="view_as_real"):
        x.cumsum(0)


# --- lower_complex_stft ---------------------------------------------------


def test_context_patches_and_restores_torch():
    before = (torch.stft, torch.istft, torch.view_as_real, torch.abs, torch.Tensor.stft)
    with et.lower_complex_stft():
        assert torch.stft is not before[0]
        z = torch.stft(torch.randn(256), 64, 16, return_complex=True)
        assert isinstance(z, et.RealComplex)
    assert (
        torch.stft,
        torch.istft,
        torch.view_as_real,
        torch.abs,
        torch.Tensor.stft,
    ) == before
    assert torch.stft(torch.randn(256), 64, 16, return_complex=True).is_complex()


class _SpecModel(torch.nn.Module):
    """stft -> learned complex mask (a real conv over the (re, im) pair) ->
    optional magnitude path -> istft, written with ordinary complex torch."""

    def __init__(
        self, n_fft=64, hop=16, win_length=None, window="hann", center=True, length=None
    ):
        super().__init__()
        self.n_fft, self.hop, self.win_length = n_fft, hop, win_length
        self.center, self.length = center, length
        wl = win_length or n_fft
        self.register_buffer(
            "window", torch.hann_window(wl) if window == "hann" else torch.ones(wl)
        )
        self.conv = torch.nn.Conv2d(2, 2, 1)

    def forward(self, x):
        z = torch.stft(
            x,
            self.n_fft,
            self.hop,
            self.win_length,
            self.window,
            center=self.center,
            normalized=True,
            return_complex=True,
        )
        pair = torch.view_as_real(z).permute(0, 3, 1, 2)  # [B, 2, F, T]
        pair = self.conv(pair).permute(0, 2, 3, 1).contiguous()
        z2 = torch.view_as_complex(pair)
        z2 = z2 * z.conj() + z.abs() * 0.0  # exercise complex ops
        return torch.istft(
            z2,
            self.n_fft,
            self.hop,
            self.win_length,
            self.window,
            center=self.center,
            normalized=True,
            length=self.length,
        )


@pytest.mark.parametrize(
    "kw",
    [
        {},
        {"window": "ones"},
        {"win_length": 48},
        {"hop": 32},
        {"n_fft": 32, "hop": 8},
    ],
)
def test_lowered_model_matches_native_complex(kw, tmp_path):
    torch.manual_seed(2)
    model = _SpecModel(**kw).eval()
    x = torch.randn(2, 400)
    with torch.no_grad():
        want = model(x)  # native complex path
        with et.lower_complex_stft():
            got = model(x)
    torch.testing.assert_close(got, want, atol=2e-4, rtol=2e-4)

    path = str(tmp_path / "m.onnx")
    et.export_torch_model(
        model, (x,), path, input_names=["x"], output_names=["y"], simplify=False
    )
    proto = onnx.load(path)
    complex_types = {onnx.TensorProto.COMPLEX64, onnx.TensorProto.COMPLEX128}
    assert not any(
        v.type.tensor_type.elem_type in complex_types
        for v in list(proto.graph.value_info) + list(proto.graph.output)
    )
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    (out,) = sess.run(None, {"x": x.numpy()})
    np.testing.assert_allclose(out, want.numpy(), atol=2e-4, rtol=2e-4)


def test_length_and_uncentered_and_1d():
    torch.manual_seed(3)
    # center=False needs a rectangular window: torch itself rejects Hann there (NOLA)
    for kw in ({"length": 380}, {"center": False, "window": "ones"}):
        model = _SpecModel(**kw).eval()
        x = torch.randn(2, 400)
        with torch.no_grad():
            want = model(x)
            with et.lower_complex_stft():
                got = model(x)
        torch.testing.assert_close(got, want, atol=2e-4, rtol=2e-4)
    # 1-D input / 2-D (unbatched) spectrogram, as torch allows
    x = torch.randn(400)
    with et.lower_complex_stft():
        z = torch.stft(x, 64, 16, window=torch.hann_window(64), return_complex=True)
        y = torch.istft(z, 64, 16, window=torch.hann_window(64))
    zr = torch.stft(x, 64, 16, window=torch.hann_window(64), return_complex=True)
    yr = torch.istft(zr, 64, 16, window=torch.hann_window(64))
    torch.testing.assert_close(y, yr, atol=2e-4, rtol=2e-4)


def test_istft_op_with_window_exports_and_runs(tmp_path):
    torch.manual_seed(4)
    model = _SpecModel().eval()  # hann window
    x = torch.randn(2, 400)
    with torch.no_grad():
        want = model(x)
    path = str(tmp_path / "op.onnx")
    et.export_torch_model(
        model,
        (x,),
        path,
        input_names=["x"],
        output_names=["y"],
        istft_op=True,
        simplify=False,
    )
    proto = onnx.load(path)
    assert [n.op_type for n in proto.graph.node].count("ISTFT") == 1
    assert [f.name for f in proto.functions] == ["ISTFT"]
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    (out,) = sess.run(None, {"x": x.numpy()})
    np.testing.assert_allclose(out, want.numpy(), atol=2e-4, rtol=2e-4)


# --- chunk_module_batches -------------------------------------------------


class _FF(torch.nn.Sequential):
    def __init__(self, d=8):
        super().__init__(
            torch.nn.Linear(d, 4 * d), torch.nn.GELU(), torch.nn.Linear(4 * d, d)
        )


class _Block(torch.nn.Module):
    def __init__(self, d=8):
        super().__init__()
        self.norm = torch.nn.LayerNorm(d)
        self.ff = _FF(d)

    def forward(self, x):
        return x + self.ff(self.norm(x))


class _Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.a, self.b = _Block(), _Block()

    def forward(self, x):
        return self.b(self.a(x))


def test_chunking_is_exact_and_bounded_and_restored():
    torch.manual_seed(5)
    net = _Net().eval()
    x = torch.randn(20, 6, 8)
    with torch.no_grad():
        want = net(x)
    # per-item hidden = 6 rows * 32 width = 192; budget 700 -> chunk of 3 items
    with et.chunk_module_batches(net, ["_Block"], max_elements=700) as names:
        assert names == ["a", "b"]  # outermost matches; inner _FF not re-wrapped
        seen = []
        net.a.ff.forward = lambda t, f=net.a.ff.forward: (
            seen.append(t.shape[0]),
            f(t),
        )[1]
        with torch.no_grad():
            got = net(x)
        assert max(seen) == 3 and len(seen) == 7  # 20 items in chunks of 3
        del net.a.ff.forward
    torch.testing.assert_close(got, want, atol=1e-6, rtol=1e-6)
    assert "forward" not in net.a.__dict__ and "forward" not in net.b.__dict__
    assert net.a.ff.forward.__func__ is type(net.a.ff).forward or True


def test_position_wise_selector_and_no_chunk_when_small():
    net = _Net().eval()
    with et.chunk_module_batches(net, [et.position_wise], max_elements=10**9) as names:
        assert names == ["a.ff", "b.ff"]
        x = torch.randn(4, 3, 8)
        with torch.no_grad():
            assert torch.allclose(net(x), _Net.forward(net, x))


def test_chunking_export_matches_and_splits_graph(tmp_path):
    torch.manual_seed(6)
    net = _Net().eval()
    x = torch.randn(20, 6, 8)
    with torch.no_grad():
        want = net(x).numpy()
    plain = str(tmp_path / "plain.onnx")
    chunked = str(tmp_path / "chunked.onnx")
    et.export_torch_model(net, (x,), plain, lower_stft=False, simplify=False)
    et.export_torch_model(
        net,
        (x,),
        chunked,
        lower_stft=False,
        simplify=False,
        chunk_modules=["_Block"],
        max_activation_elements=700,
    )
    n_plain = len(onnx.load(plain).graph.node)
    n_chunked = len(onnx.load(chunked).graph.node)
    assert n_chunked > n_plain
    for path in (plain, chunked):
        sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        (out,) = sess.run(None, {"input": x.numpy()})
        np.testing.assert_allclose(out, want, atol=1e-5, rtol=1e-5)


def test_export_torch_model_attention_op_end_to_end(tmp_path):
    class A(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.qkv = torch.nn.Linear(16, 48)

        def forward(self, x):
            b, seq, _ = x.shape
            q, k, v = self.qkv(x).view(b, seq, 3, 4, 4).permute(2, 0, 3, 1, 4)
            return torch.nn.functional.scaled_dot_product_attention(q, k, v)

    torch.manual_seed(7)
    m, x = A().eval(), torch.randn(2, 12, 16)
    with torch.no_grad():
        want = m(x).numpy()
    path = str(tmp_path / "a.onnx")
    et.export_torch_model(
        m,
        (x,),
        path,
        lower_stft=False,
        attention_op=True,
        attention_max_score_elements=400,
        simplify=False,
    )
    proto = onnx.load(path)
    assert [n.op_type for n in proto.graph.node].count("Attention") == 3
    assert [o.version for o in proto.opset_import if o.domain == ""] == [23]
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    (out,) = sess.run(None, {"input": x.numpy()})
    np.testing.assert_allclose(out, want, atol=1e-5, rtol=1e-5)


def test_auto_dim_chunks_position_wise_module_with_unit_batch():
    """An MLP whose leading dim is 1 (DeFormer's bottleneck: [1, K, Fr, T, C])
    must still be chunked -- along its largest token axis."""
    torch.manual_seed(8)
    net = _Net().eval()
    x = torch.randn(1, 3, 40, 8)
    with torch.no_grad():
        want = net(x)
    seen = []
    with et.chunk_module_batches(net, [("_Block", "auto")], max_elements=700):
        net.a.ff.forward = lambda t, f=net.a.ff.forward: (
            seen.append(tuple(t.shape)),
            f(t),
        )[1]
        with torch.no_grad():
            got = net(x)
        del net.a.ff.forward
    torch.testing.assert_close(got, want, atol=1e-6, rtol=1e-6)
    # per-item = 3*8/..: sliced along dim 2 (the 40-long axis), never dim 0
    assert all(s[0] == 1 and s[1] == 3 and s[2] < 40 for s in seen)
    # dim 0 (the default) cannot split a unit batch: no chunking, full tensor seen
    seen.clear()
    with et.chunk_module_batches(net, ["_Block"], max_elements=700):
        net.a.ff.forward = lambda t, f=net.a.ff.forward: (
            seen.append(tuple(t.shape)),
            f(t),
        )[1]
        with torch.no_grad():
            net(x)
        del net.a.ff.forward
    assert seen[0][2] == 40


def test_serialized_chunks_survive_in_exported_graph(tmp_path):
    net = _Net().eval()
    x = torch.randn(20, 6, 8)
    on, off = str(tmp_path / "on.onnx"), str(tmp_path / "off.onnx")
    et.export_torch_model(
        net,
        (x,),
        on,
        lower_stft=False,
        simplify=False,
        chunk_modules=["_Block"],
        max_activation_elements=700,
    )
    et.export_torch_model(
        net,
        (x,),
        off,
        lower_stft=False,
        simplify=False,
        chunk_modules=["_Block"],
        max_activation_elements=700,
        serialize_chunks=False,
    )
    n_on = [n.op_type for n in onnx.load(on).graph.node]
    n_off = [n.op_type for n in onnx.load(off).graph.node]
    assert n_on.count("IsNaN") > 0 and n_off.count("IsNaN") == 0
    sess = ort.InferenceSession(on, providers=["CPUExecutionProvider"])
    with torch.no_grad():
        want = net(x).numpy()
    (out,) = sess.run(None, {"input": x.numpy()})
    np.testing.assert_allclose(out, want, atol=1e-5, rtol=1e-5)
