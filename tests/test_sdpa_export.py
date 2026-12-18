"""Tests for ``onnxsim.sdpa_export`` -- exporting
``F.scaled_dot_product_attention`` as the opset-23 ``Attention`` op, with
query chunking that bounds attention-score memory on any runtime."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
ort = pytest.importorskip("onnxruntime")
onnx = pytest.importorskip("onnx")

from onnxsim import sdpa_export as se  # noqa: E402


class _Attn(torch.nn.Module):
    def __init__(self, causal=False, masked=False):
        super().__init__()
        self.proj = torch.nn.Linear(16, 16)
        self.causal, self.masked = causal, masked

    def forward(self, x):
        b, seq, _ = x.shape
        q = self.proj(x).view(b, seq, 4, 4).transpose(1, 2)  # [B, H, L, D]
        mask = torch.zeros(seq, seq) if self.masked else None
        return torch.nn.functional.scaled_dot_product_attention(
            q, q, q, attn_mask=mask, is_causal=self.causal
        )


def _export(model, x, path, **ctx_kwargs):
    with se.sdpa_as_onnx_attention(**ctx_kwargs), torch.no_grad():
        torch.onnx.export(
            model,
            (x,),
            path,
            input_names=["x"],
            output_names=["y"],
            opset_version=20,
            dynamo=False,
        )
    return se.upgrade_to_attention_opset(onnx.load(path))


def _run(proto, x):
    sess = ort.InferenceSession(
        proto.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    return sess.run(None, {"x": x.numpy()})[0]


def _ops(proto):
    return [n.op_type for n in proto.graph.node]


def test_sdpa_exports_as_single_attention_node(tmp_path):
    torch.manual_seed(0)
    model, x = _Attn().eval(), torch.randn(2, 12, 16)
    with torch.no_grad():
        want = model(x).numpy()
    proto = _export(model, x, str(tmp_path / "a.onnx"))
    assert _ops(proto).count("Attention") == 1
    assert "Softmax" not in _ops(proto)
    assert [o.version for o in proto.opset_import if o.domain == ""] == [23]
    onnx.checker.check_model(proto)
    np.testing.assert_allclose(_run(proto, x), want, atol=1e-5, rtol=1e-5)


def test_large_scores_are_chunked_and_identical(tmp_path):
    torch.manual_seed(1)
    model, x = _Attn().eval(), torch.randn(2, 12, 16)
    with torch.no_grad():
        want = model(x).numpy()
    # scores = 2*4*12*12 = 1152; budget 400 -> chunk = 400 // (2*4*12) = 4 rows
    proto = _export(model, x, str(tmp_path / "c.onnx"), max_score_elements=400)
    assert _ops(proto).count("Attention") == 3
    np.testing.assert_allclose(_run(proto, x), want, atol=1e-5, rtol=1e-5)
    # None disables the split.
    proto = _export(model, x, str(tmp_path / "n.onnx"), max_score_elements=None)
    assert _ops(proto).count("Attention") == 1


def test_causal_is_never_chunked_and_matches(tmp_path):
    torch.manual_seed(2)
    model, x = _Attn(causal=True).eval(), torch.randn(2, 12, 16)
    with torch.no_grad():
        want = model(x).numpy()
    proto = _export(model, x, str(tmp_path / "k.onnx"), max_score_elements=400)
    assert _ops(proto).count("Attention") == 1
    np.testing.assert_allclose(_run(proto, x), want, atol=1e-5, rtol=1e-5)


def test_masked_call_keeps_pytorch_decomposition(tmp_path):
    model, x = _Attn(masked=True).eval(), torch.randn(2, 12, 16)
    proto = _export(model, x, str(tmp_path / "m.onnx"))
    assert "Attention" not in _ops(proto)


def test_patch_is_removed_after_context():
    original = torch.nn.functional.scaled_dot_product_attention
    with se.sdpa_as_onnx_attention():
        assert torch.nn.functional.scaled_dot_product_attention is not original
    assert torch.nn.functional.scaled_dot_product_attention is original


def test_upgrade_preserves_model_functions(tmp_path):
    from onnxsim import complex_lowering as cl

    model, x = _Attn().eval(), torch.randn(2, 12, 16)
    proto = _export(model, x, str(tmp_path / "f.onnx"))
    proto.opset_import[0].version  # noqa: B018 - sanity: has an opset import
    # Pretend an ISTFT node exists so attach embeds the function, then upgrade
    # an opset-20 copy and make sure the function survives the conversion.
    old = onnx.load(str(tmp_path / "f.onnx"))
    node = old.graph.node.add()
    node.op_type, node.domain = "ISTFT", "ai.onnxsim"
    cl.attach_istft_function(old)
    assert [f.name for f in old.functions] == ["ISTFT"]
    old.graph.node.pop()  # keep the model valid; only the function matters
    up = se.upgrade_to_attention_opset(old)
    assert [f.name for f in up.functions] == ["ISTFT"]
