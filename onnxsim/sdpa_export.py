"""Export ``torch.nn.functional.scaled_dot_product_attention`` as the ONNX
opset-23 ``Attention`` operator instead of its decomposed
``MatMul``/``Softmax``/``MatMul`` form.

The decomposed form materialises the full ``[B, H, Lq, Lk]`` score tensor, so a
model with long joint attention (e.g. DeFormer's slots x frames axis) needs
gigabytes for scores alone in a runtime without pattern fusion. ``Attention``
is a single op a runtime can implement with a fused / tiled kernel.

* :func:`sdpa_as_onnx_attention` -- context manager; inside it every SDPA call
  on 4-D ``[B, H, L, D]`` tensors without a mask or dropout exports as one
  ``Attention`` node (anything else keeps PyTorch's normal behaviour).
* :func:`upgrade_to_attention_opset` -- raises a model exported at an older
  opset (the TorchScript exporter stops at opset 20) to opset 23 with ONNX's
  own version converter, which is what makes ``Attention`` a legal node.

Needs the optional ``torch`` package; imported lazily.
"""

import contextlib

ATTENTION_OPSET = 23
_PARK_DOMAIN = "ai.onnxsim.parked_attention"

_OP = None


def _sdpa_op():
    global _OP
    if _OP is None:
        import torch

        original = torch.nn.functional.scaled_dot_product_attention

        class SDPAOp(torch.autograd.Function):
            @staticmethod
            def forward(ctx, q, k, v, scale, is_causal):
                return original(q, k, v, is_causal=bool(is_causal), scale=scale)

            @staticmethod
            def symbolic(g, q, k, v, scale, is_causal):
                kwargs = {"is_causal_i": int(is_causal)}
                if scale is not None:
                    kwargs["scale_f"] = float(scale)
                return g.op("Attention", q, k, v, **kwargs)

        _OP = (SDPAOp, original)
    return _OP


DEFAULT_MAX_SCORE_ELEMENTS = 1 << 25  # 32M floats = 128 MB of attention scores


@contextlib.contextmanager
def sdpa_as_onnx_attention(
    max_score_elements=DEFAULT_MAX_SCORE_ELEMENTS, serialize=True
):
    """Patch ``F.scaled_dot_product_attention`` so supported calls export as
    ONNX ``Attention`` nodes. Export-time only (no backward is defined).

    A runtime without a fused kernel still materialises ``B * H * Lq * Lk``
    scores for one ``Attention`` node (onnxruntime's CPU kernel does), so a
    non-causal call whose scores would exceed ``max_score_elements`` is split
    along the query axis into several ``Attention`` nodes whose results are
    concatenated -- softmax is per query row, so the result is identical and
    peak memory is bounded by the budget on *any* runtime. ``None`` disables
    the split (one node per call; use with a fused-attention runtime).
    ``serialize=True`` chains the query chunks with a data dependency
    (:func:`onnxsim.export_torch.sequence_after`) so a breadth-first scheduler
    cannot keep every chunk's scores alive at once.
    """
    import torch

    op, original = _sdpa_op()
    F = torch.nn.functional

    def patched(
        query,
        key,
        value,
        attn_mask=None,
        dropout_p=0.0,
        is_causal=False,
        scale=None,
        enable_gqa=False,
    ):
        supported = (
            attn_mask is None
            and not dropout_p
            and not enable_gqa
            and query.dim() == 4
            and key.dim() == 4
            and value.dim() == 4
        )
        if not supported:
            kwargs = {"enable_gqa": True} if enable_gqa else {}
            return original(
                query,
                key,
                value,
                attn_mask=attn_mask,
                dropout_p=dropout_p,
                is_causal=is_causal,
                scale=scale,
                **kwargs,
            )
        b, h, lq, _ = query.shape
        lk = key.shape[-2]
        if (
            max_score_elements is None
            or is_causal  # causal masks are relative to the full query axis
            or b * h * lq * lk <= max_score_elements
            or lq < 2
        ):
            return op.apply(query, key, value, scale, is_causal)
        chunk = max(1, int(max_score_elements // max(1, b * h * lk)))
        from onnxsim.export_torch import sequence_after

        outs = []
        for i in range(0, lq, chunk):
            piece = query[..., i : i + chunk, :]
            if serialize and outs:
                piece = sequence_after(piece, outs[-1])
            outs.append(op.apply(piece, key, value, scale, False))
        return torch.cat(outs, dim=-2)

    F.scaled_dot_product_attention = patched
    try:
        yield
    finally:
        F.scaled_dot_product_attention = original


def _align_function_opsets(model, version):
    """ONNX requires a model-local function's default-domain opset to equal
    the model's. Re-point onnxsim's own ``ISTFT`` function (whose body is valid
    from opset 18 on) at ``version``."""
    for fn in model.functions:
        if fn.domain == "ai.onnxsim" and fn.name == "ISTFT":
            for imp in fn.opset_import:
                if imp.domain in ("", "ai.onnx"):
                    imp.version = max(imp.version, version)
    return model


def upgrade_to_attention_opset(model, target: int = ATTENTION_OPSET):
    """Return ``model`` (a ``ModelProto``) converted to default-domain opset
    ``target`` (>= 23) via :func:`onnx.version_converter.convert_version`.

    ONNX's converter has no adapter for ``Attention`` (it first exists at
    opset 23), so those nodes are parked in a placeholder domain while the
    rest of the graph is converted, then put back.
    """
    from onnx import helper, version_converter

    current = next(
        (o.version for o in model.opset_import if o.domain in ("", "ai.onnx")), None
    )
    if current is not None and current >= target:
        return model

    functions = list(model.functions)  # the converter drops model-local functions
    parked = []
    for node in model.graph.node:
        if node.op_type == "Attention" and node.domain in ("", "ai.onnx"):
            node.domain = _PARK_DOMAIN
            parked.append(node.name)
    if not parked:
        converted = version_converter.convert_version(model, target)
        converted.functions.extend(
            f for f in functions if f.name not in {g.name for g in converted.functions}
        )
        return _align_function_opsets(converted, target)
    model.opset_import.append(helper.make_opsetid(_PARK_DOMAIN, 1))
    converted = version_converter.convert_version(model, target)
    for node in converted.graph.node:
        if node.op_type == "Attention" and node.domain == _PARK_DOMAIN:
            node.domain = ""
    converted.functions.extend(
        f for f in functions if f.name not in {g.name for g in converted.functions}
    )
    keep = [o for o in converted.opset_import if o.domain != _PARK_DOMAIN]
    del converted.opset_import[:]
    converted.opset_import.extend(keep)
    return _align_function_opsets(converted, target)
