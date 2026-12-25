"""Tests for reading FITQ 2.0 checkpoints (onnxsim/ported_fitq.cpp, through
onnxsim/fitq.py and the fitq_* passes).

The decoder is checked bit for bit against the format's own published
conformance vectors (tests/data/fitq), which cover every code and storage kind.
A checkpoint written by FITQ's own converter (tests/data/fitq_converter) checks
the decoder and the activation scheme against that implementation.
The ai.onnxsim.fitq operators are checked against that
decoder and a numpy version of the format's INT8 activation scheme. Graph reconstruction is then checked on a FITQ checkpoint made here: any random
stream is a valid trellis stream, so no encoder is needed.
"""

import hashlib
import json
import os
import shutil
import struct

import numpy as np
import onnx
import onnx.parser
import pytest
from onnx.reference import ReferenceEvaluator

import onnxsim
from onnxsim import fitq, fitq_ops

_VECTORS = os.path.join(os.path.dirname(__file__), "data", "fitq")
with open(os.path.join(_VECTORS, "expected.json")) as _f:
    _EXPECTED = json.load(_f)

# Every code and the uint32 words a 16x16 tile of it takes.
_CODES = {
    **{"fq0p5": 4, "fq0p75": 6, "fq1": 8, "fq1p25": 10, "fq1p5": 12},
    **{"fq1p75": 14, "fq2": 16, "fq2p5": 20, "fq3": 24, "fq3p5": 28},
    **{"fq4": 32, "fq4p5": 36, "fq5": 40, "fq5p5": 44, "fq6": 48},
}

_CONVERTER = os.path.join(os.path.dirname(__file__), "data", "fitq_converter")

_ST_DTYPES = {"uint32": "U32", "float32": "F32", "uint8": "U8", "float16": "F16"}


def _write_safetensors(path, tensors):
    header, blobs, offset = {}, [], 0
    for name, array in tensors.items():
        blob = array.astype(array.dtype.newbyteorder("<")).tobytes()
        header[name] = {
            "dtype": _ST_DTYPES[array.dtype.name],
            "shape": list(array.shape),
            "data_offsets": [offset, offset + len(blob)],
        }
        offset += len(blob)
        blobs.append(blob)
    text = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(text)) + text + b"".join(blobs))


def _canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("ascii")


def _sign_manifest(manifest):
    """Fill in weights_sha256 and signature, and return the file's bytes."""
    meta = manifest["meta"]
    logical = {}
    for name, record in manifest["tensors"].items():
        record = {k: v for k, v in record.items() if k not in ("parts", "shard")}
        if "unit" in record:
            record["unit"] = struct.pack(">f", record["unit"]).hex()
        logical[name] = record
    meta["weights_sha256"] = hashlib.sha256(
        _canonical_json({"tensor_sha256": meta["tensor_sha256"], "tensors": logical})
    ).hexdigest()
    meta["signature"] = "0" * 64
    meta["signature"] = hashlib.sha256(_canonical_json(manifest)).hexdigest()
    return _canonical_json(manifest)


class _FitqWriter:
    """Writes a two-shard FITQ checkpoint from already encoded parts."""

    def __init__(self):
        self.shards = [{}, {}]
        self.tensors = {}
        self.digests = {}

    def add(self, name, parts, **record):
        shard = len(self.tensors) % 2
        stored = {part: f"{name}|{part}" for part in parts}
        for part, array in parts.items():
            self.shards[shard][stored[part]] = array
        self.tensors[name] = dict(
            record, layer=0, role="attn", parts=stored, shard=shard
        )
        self.digests[name] = hashlib.sha256(
            b"".join(
                parts[p].astype(parts[p].dtype.newbyteorder("<")).tobytes()
                for p in sorted(parts)
            )
        ).hexdigest()

    def write(self, path, config):
        path.mkdir()
        files = [f"model-0000{i}-of-00002.safetensors" for i in (1, 2)]
        for file, tensors in zip(files, self.shards):
            _write_safetensors(path / file, tensors)
        manifest = {
            "format": "FITQ",
            "version": 2,
            "tile_order": "input_major",
            "tensors": self.tensors,
            "meta": {
                "partial": None,
                "shards": [{"file": f} for f in files],
                "tensor_sha256": self.digests,
            },
        }
        (path / "fitq_manifest.json").write_bytes(_sign_manifest(manifest))
        (path / "config.json").write_text(json.dumps(config))


def _edit_manifest(path, edit):
    file = path / "fitq_manifest.json"
    manifest = json.loads(file.read_bytes())
    edit(manifest)
    file.write_bytes(_sign_manifest(manifest))


@pytest.fixture
def vectors(tmp_path):
    return shutil.copytree(_VECTORS, tmp_path / "vectors")


@pytest.mark.parametrize("name", sorted(_EXPECTED))
def test_matches_conformance_vector(name):
    expected = _EXPECTED[name]
    value = onnxsim.load_fitq_weights(_VECTORS, [name])[name]
    if name.endswith("input_layernorm.weight"):
        # The one BF16 tensor. Its vector hashes the stored bytes, which are
        # the high halves of the float32 values.
        assert value.dtype == np.float32
        value = (value.view(np.uint32) >> 16).astype(np.uint16)
    assert list(value.shape) == expected["shape"]
    data = value.astype(value.dtype.newbyteorder("<")).tobytes()
    assert hashlib.sha256(data).hexdigest() == expected["sha256"]


def test_loads_every_weight_and_no_sign_vectors():
    assert set(onnxsim.load_fitq_weights(_VECTORS)) == set(_EXPECTED)
    with pytest.raises(KeyError, match="nope"):
        onnxsim.load_fitq_weights(_VECTORS, ["nope"])


def test_corrupt_weights_are_refused(vectors):
    name = "model.language_model.layers.0.proj_fq4.weight"
    manifest = json.loads((vectors / "fitq_manifest.json").read_bytes())
    streams = manifest["tensors"][name]["parts"]["streams"]
    file = vectors / "model.safetensors"
    data = bytearray(file.read_bytes())
    (header_size,) = struct.unpack("<Q", data[:8])
    header = json.loads(data[8 : 8 + header_size])
    data[8 + header_size + header[streams]["data_offsets"][0]] ^= 1
    file.write_bytes(data)
    with pytest.raises(onnxsim.FitqFormatError, match="SHA-256"):
        onnxsim.load_fitq_weights(str(vectors), [name])


def test_tampered_manifest_is_refused(vectors):
    file = vectors / "fitq_manifest.json"
    text = file.read_bytes()
    assert b'"rot_in":16' in text
    file.write_bytes(text.replace(b'"rot_in":16', b'"rot_in":32', 1))
    with pytest.raises(onnxsim.FitqFormatError, match="signature"):
        onnxsim.load_fitq_weights(str(vectors))


@pytest.mark.parametrize(
    "edit, message",
    [
        (lambda m: m.update(version=1), "version 2"),
        (lambda m: m["meta"].update(partial={"layers": [0]}), "partial"),
        (lambda m: m["meta"].update(trim={"layers": 1}), "trimmed"),
        (lambda m: m["meta"].update(required_features=["x"]), "features"),
        (lambda m: m["meta"].pop("shards"), "malformed"),
        (lambda m: m["meta"]["shards"][0].update(file="../a.safetensors"), "shard"),
        (
            lambda m: m["tensors"][
                "model.language_model.layers.0.proj_fq4.weight"
            ].update(code="t4"),
            "1.0 code",
        ),
        (
            lambda m: m["tensors"][
                "model.language_model.layers.0.proj_fq4.weight"
            ].update(kind="nvfp4"),
            "unknown storage kind",
        ),
    ],
)
def test_unsupported_checkpoints_are_refused(vectors, edit, message):
    _edit_manifest(vectors, edit)
    with pytest.raises(onnxsim.FitqFormatError, match=message):
        onnxsim.load_fitq_weights(str(vectors))


def _hadamard_matrix(n):
    h = np.ones((1, 1))
    while len(h) < n:
        h = np.block([[h, h], [h, -h]])
    return h / np.sqrt(n)


def _pack_signs(signs):
    bits = np.zeros(-(-len(signs) // 32) * 32, dtype=np.uint8)
    bits[: len(signs)] = signs < 0
    return np.packbits(bits, bitorder="little").view("<u4").astype(np.uint32)


def test_two_sided_rotation(tmp_path):
    """plain8 makes the rotated matrix known directly, so the unrotation can be
    compared with the spec's own matrix formula."""
    rng = np.random.default_rng(0)
    rows, cols, rot_out, rot_in = 96, 64, 32, 64
    u8 = rng.integers(0, 256, (rows, cols), dtype=np.uint8)
    s_row = rng.uniform(0.01, 0.02, rows).astype(np.float32)
    s_in, s_out = rng.choice([-1.0, 1.0], cols), rng.choice([-1.0, 1.0], rows)
    writer = _FitqWriter()
    writer.add("s", {"bits": _pack_signs(s_in)}, kind="signs", n=cols, shape=[cols])
    writer.add(
        "w",
        {"u8": u8, "s_row": s_row, "out_signs": _pack_signs(s_out)},
        kind="plain8",
        shape=[rows, cols],
        rot_in=rot_in,
        rot_out=rot_out,
        sign_in="s",
    )
    writer.write(tmp_path / "ckpt", {})
    rotated = (u8 - 128.0) * s_row[:, None]
    h_out = np.kron(np.eye(rows // rot_out), _hadamard_matrix(rot_out))
    want = np.diag(s_out) @ h_out @ rotated @ _hadamard_matrix(cols) @ np.diag(s_in)
    got = onnxsim.load_fitq_weights(str(tmp_path / "ckpt"))["w"]
    np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-6)


def _tiny_llama(path, tied):
    """A FITQ checkpoint of a one-layer Llama, storing each kind of tensor the
    way the fitq converter does."""
    rng = np.random.default_rng(1)
    dim, ff, vocab, heads, kv_heads = 32, 64, 48, 2, 1
    writer = _FitqWriter()

    def packed(name, rows, cols, code, words):
        sign_in = f"{name}.in"
        signs = rng.choice([-1.0, 1.0], cols)
        writer.add(
            sign_in, {"bits": _pack_signs(signs)}, kind="signs", n=cols, shape=[cols]
        )
        streams = rng.integers(
            0, 2**32, (cols // 16, rows // 16, words), dtype=np.uint32
        )
        s_row = rng.uniform(0.05, 0.1, rows).astype(np.float32)
        writer.add(
            name,
            {"streams": streams, "s_row": s_row},
            kind="packed",
            code=code,
            effort="1x",
            unit=0.125,
            rot_in=16,
            rot_out=1,
            sign_in=sign_in,
            tile_order="input_major",
            shape=[rows, cols],
        )

    def norm(name):
        writer.add(
            name,
            {"data": rng.uniform(0.9, 1.1, dim).astype(np.float32)},
            kind="exact",
            dtype="F32",
            shape=[dim],
        )

    layer = "model.layers.0"
    head_dim = dim // heads
    packed(f"{layer}.self_attn.q_proj.weight", dim, dim, "fq4", 32)
    packed(f"{layer}.self_attn.k_proj.weight", kv_heads * head_dim, dim, "fq6", 48)
    packed(f"{layer}.self_attn.v_proj.weight", kv_heads * head_dim, dim, "fq3p5", 28)
    packed(f"{layer}.self_attn.o_proj.weight", dim, dim, "fq2", 16)
    packed(f"{layer}.mlp.gate_proj.weight", ff, dim, "fq1p5", 12)
    packed(f"{layer}.mlp.up_proj.weight", ff, dim, "fq5", 40)
    packed(f"{layer}.mlp.down_proj.weight", dim, ff, "fq0p5", 4)
    for name in ("input_layernorm", "post_attention_layernorm"):
        norm(f"{layer}.{name}.weight")
    norm("model.norm.weight")
    writer.add(
        "model.embed_tokens.weight",
        {
            "u8": rng.integers(0, 256, (vocab, dim), dtype=np.uint8),
            "scale": rng.uniform(0.001, 0.002, vocab).astype(np.float16),
        },
        kind="int8row",
        shape=[vocab, dim],
    )
    writer.add(
        "lm_head.weight",
        {
            "u8": rng.integers(0, 256, (vocab, dim), dtype=np.uint8),
            "s_row": rng.uniform(0.001, 0.002, vocab).astype(np.float32),
        },
        kind="plain8",
        shape=[vocab, dim],
        rot_in=1,
        rot_out=1,
        sign_in=None,
    )
    config = {
        "model_type": "llama",
        "hidden_size": dim,
        "num_hidden_layers": 1,
        "intermediate_size": ff,
        "num_attention_heads": heads,
        "num_key_value_heads": kv_heads,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "vocab_size": vocab,
        "tie_word_embeddings": tied,
        "quantization_config": {"quant_method": "fitq", "version": "2.0"},
    }
    writer.write(path, config)
    return config


@pytest.mark.parametrize("tied", [False, True])
def test_reconstruct_hf_graph(tmp_path, tied):
    """A FITQ directory gives the same model as an ordinary checkpoint holding
    its decoded weights. FITQ stores a separate head even for a tied model, so
    that checkpoint is untied in both cases."""
    config = _tiny_llama(tmp_path / "fitq", tied)
    weights = onnxsim.load_fitq_weights(str(tmp_path / "fitq"))
    plain = tmp_path / "plain"
    plain.mkdir()
    _write_safetensors(plain / "model.safetensors", weights)
    (plain / "config.json").write_text(
        json.dumps({**config, "tie_word_embeddings": False})
    )

    model = onnxsim.reconstruct_hf_graph(str(tmp_path / "fitq"), seq_len=4)
    onnx.checker.check_model(model)
    reference = onnxsim.reconstruct_hf_graph(str(plain), seq_len=4)
    feeds = {
        "input_ids": np.array([[3, 1, 40, 7]], dtype=np.int64),
        "position_ids": np.arange(4, dtype=np.int64)[None],
    }
    (got,) = ReferenceEvaluator(model).run(None, feeds)
    (want,) = ReferenceEvaluator(reference).run(None, feeds)
    assert np.isfinite(got).all() and got.std() > 0
    np.testing.assert_array_equal(got, want)


def _one_matmul(checkpoint, name, a8):
    """``y = x @ W.T`` on one weight of a checkpoint, in packed form."""
    rows, cols = checkpoint.shape(name)
    model = onnx.parser.parse_model(
        f"""
        <ir_version: 8, opset_import: ["" : 17]>
        g (float[2, 3, {cols}] x) => (float[2, 3, {rows}] y)
        <float[{rows}, {cols}] w>
        {{
            wt = Transpose <perm = [1, 0]> (w)
            y = MatMul (x, wt)
        }}
        """
    )
    # The parser cannot give an initializer a name like "model.layers.0.w".
    for names in (model.graph.node[0].input, model.graph.node[1].input):
        for i, value in enumerate(names):
            names[i] = name if value == "w" else value
    del model.graph.initializer[:]
    model.graph.initializer.add(
        name=name, data_type=onnx.TensorProto.FLOAT, dims=[rows, cols]
    )
    assert fitq_ops.use_fitq_ops(model, checkpoint, [name], a8) == []
    onnx.checker.check_model(model)
    return model


def _run_everywhere(model, feeds):
    yield ReferenceEvaluator(model).run(None, feeds)
    ort = pytest.importorskip("onnxruntime")
    session = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    yield session.run(None, feeds)


@pytest.mark.parametrize("code", sorted(_CODES))
def test_trellis_decode_op(code):
    checkpoint = fitq._FitqCheckpoint(_VECTORS)
    name = f"model.language_model.layers.0.proj_{code}.weight"
    model = _one_matmul(checkpoint, name, a8=False)
    model.graph.output.append(
        onnx.helper.make_tensor_value_info(
            f"{name}.q", onnx.TensorProto.UINT8, checkpoint.shape(name)
        )
    )
    x = np.random.default_rng(0).standard_normal((2, 3, checkpoint.shape(name)[1]))
    x = x.astype(np.float32)
    want = x @ onnxsim.load_fitq_weights(_VECTORS, [name])[name].T
    for y, q in _run_everywhere(model, {"x": x}):
        np.testing.assert_array_equal(q, checkpoint.read(name, fitq.PART_CODES))
        np.testing.assert_allclose(y, want, rtol=1e-5, atol=1e-5)


def _a8(x, block):
    """Section 4 of FORMAT.md, returning the dequantized activations."""
    blocks = x.astype(np.float32).reshape(-1, block)
    amax = np.maximum(np.abs(blocks).max(axis=1, keepdims=True), np.float32(1e-8))
    quantized = np.clip(np.rint(blocks * (np.float32(127) / amax)), -127, 127)
    return (quantized * (amax / np.float32(127))).reshape(x.shape)


@pytest.mark.parametrize("meta_block", [16, 128, None, "absent"])
@pytest.mark.parametrize("cols, largest", [(256, 256), (192, 64)])
def test_a8_activations(tmp_path, meta_block, cols, largest):
    rng = np.random.default_rng(0)
    rows, rot_in, rot_out = 32, 64, 32
    signs_in, signs_out = rng.choice([-1.0, 1.0], cols), rng.choice([-1.0, 1.0], rows)
    writer = _FitqWriter()
    writer.add("s", {"bits": _pack_signs(signs_in)}, kind="signs", n=cols, shape=[cols])
    writer.add(
        "w",
        {
            "u8": rng.integers(0, 256, (rows, cols), dtype=np.uint8),
            "s_row": rng.uniform(0.01, 0.02, rows).astype(np.float32),
            "out_signs": _pack_signs(signs_out),
        },
        kind="plain8",
        shape=[rows, cols],
        rot_in=rot_in,
        rot_out=rot_out,
        sign_in="s",
    )
    path = tmp_path / "ckpt"
    writer.write(path, {})
    if meta_block != "absent":
        _edit_manifest(path, lambda m: m["meta"].update(a8_block_size=meta_block))
    checkpoint = fitq._FitqCheckpoint(str(path))

    x = rng.standard_normal((2, 3, cols)).astype(np.float32)
    x[..., :64] *= 20  # makes the block size matter
    x[0, 0] = 0  # exercises the scale's floor
    h_in = np.kron(np.eye(cols // rot_in), _hadamard_matrix(rot_in)) * signs_in
    weight = checkpoint.read("w").astype(np.float64)
    if meta_block is None:
        block = cols
    else:
        block = min(128 if meta_block == "absent" else meta_block, largest)
    # W x = (W U^T) (U x), and only the rotated activations U x are quantized.
    want = _a8(x @ h_in.T, block) @ (weight @ h_in.T).T
    assert abs(want - x @ weight.T).max() > 1e-3
    for (y,) in _run_everywhere(_one_matmul(checkpoint, "w", a8=True), {"x": x}):
        np.testing.assert_allclose(y, want, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("mode", ["a16", "a8"])
def test_reconstruct_hf_graph_packed(tmp_path, mode):
    path = str(tmp_path / "fitq")
    _tiny_llama(tmp_path / "fitq", tied=True)
    model = onnxsim.reconstruct_hf_graph(path, seq_len=4, fitq_mode=mode)
    onnx.checker.check_model(model)

    ops = {n.op_type for n in model.graph.node if n.domain == fitq_ops.DOMAIN}
    assert ops == {f.name for f in model.functions}
    assert {"GatherRows", "TrellisDecode_fq4", "TrellisDecode_fq0p5"} <= ops
    assert ("MatMulA8" in ops) == (mode == "a8")
    assert "MatMulA16" in ops  # the unrotated head
    # Only the norms are left as float weights.
    left = {t.name for t in model.graph.initializer} & set(
        onnxsim.load_fitq_weights(path)
    )
    assert left and all("norm" in name for name in left)

    feeds = {
        "input_ids": np.array([[3, 1, 40, 7]], dtype=np.int64),
        "position_ids": np.arange(4, dtype=np.int64)[None],
    }
    (want,) = ReferenceEvaluator(onnxsim.reconstruct_hf_graph(path, seq_len=4)).run(
        None, feeds
    )
    for (got,) in _run_everywhere(model, feeds):
        error = abs(got - want).max() / abs(want).max()
        assert error < 1e-5 if mode == "a16" else 1e-5 < error < 0.05


def test_packed_mode_needs_a_fitq_checkpoint(tmp_path):
    (tmp_path / "config.json").write_text('{"model_type": "llama"}')
    with pytest.raises(ValueError, match="FITQ"):
        onnxsim.reconstruct_hf_graph(str(tmp_path), fitq_mode="a8")
    with pytest.raises(ValueError, match="fitq_mode"):
        onnxsim.reconstruct_hf_graph(str(tmp_path), fitq_mode="int8")


def _native_session(model):
    ort = pytest.importorskip("onnxruntime", minversion="1.16")
    options = ort.SessionOptions()
    onnxsim.register_fitq_kernels(options)
    return ort.InferenceSession(
        model.SerializeToString(), options, providers=["CPUExecutionProvider"]
    )


def _decode_model(code, shape):
    dims = ",".join(map(str, shape))
    return onnx.parser.parse_model(
        f"""
        <ir_version: 8, opset_import: ["" : 17, "ai.onnxsim.fitq" : 1]>
        g (uint32[{dims}] s) => (uint8[N, K] q)
        {{ q = ai.onnxsim.fitq.TrellisDecode_{code} (s) }}
        """
    )


@pytest.mark.parametrize("code", sorted(_CODES))
def test_native_trellis_decode(code):
    shape = (5, 3, _CODES[code])
    streams = np.random.default_rng(0).integers(0, 2**32, shape, dtype=np.uint32)
    # No function body in this model, so only the native kernel can run it.
    model = _decode_model(code, shape)
    (q,) = _native_session(model).run(None, {"s": streams})
    name = f"model.language_model.layers.0.proj_{code}.weight"
    checkpoint = fitq._FitqCheckpoint(_VECTORS)
    (body,) = [
        f
        for f in _one_matmul(checkpoint, name, a8=False).functions
        if f.name == f"TrellisDecode_{code}"
    ]
    model.functions.append(body)
    (want,) = ReferenceEvaluator(model).run(None, {"s": streams})
    np.testing.assert_array_equal(q, want)


def test_native_trellis_decode_rejects_other_shapes():
    session = _native_session(_decode_model("fq4", (1, 1, 31)))
    with pytest.raises(Exception, match="words per tile"):
        session.run(None, {"s": np.zeros((1, 1, 31), dtype=np.uint32)})


def test_native_kernels_do_not_change_a_model(tmp_path):
    ort = pytest.importorskip("onnxruntime", minversion="1.16")
    _tiny_llama(tmp_path / "fitq", tied=False)
    model = onnxsim.reconstruct_hf_graph(
        str(tmp_path / "fitq"), seq_len=4, fitq_mode="a8"
    )
    feeds = {
        "input_ids": np.array([[3, 1, 40, 7]], dtype=np.int64),
        "position_ids": np.arange(4, dtype=np.int64)[None],
    }
    plain = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    (want,) = plain.run(None, feeds)
    # Twice, because the library's operators are shared by all sessions.
    for _ in range(2):
        (got,) = _native_session(model).run(None, feeds)
        np.testing.assert_array_equal(got, want)


def test_converter_weights():
    with open(os.path.join(_CONVERTER, "expected.json")) as f:
        expected = json.load(f)
    weights = onnxsim.load_fitq_weights(_CONVERTER)
    got = {
        name: hashlib.sha256(w.astype("<f4").tobytes()).hexdigest()
        for name, w in weights.items()
    }
    assert got == expected
    with open(os.path.join(_CONVERTER, "fitq_manifest.json")) as f:
        records = json.load(f)["tensors"].values()
    for kind in ("packed", "packedrow"):
        codes = {r["code"] for r in records if r["kind"] == kind}
        assert codes == set(_CODES)


@pytest.mark.parametrize("code, error", [("fq4", 0.1), ("fq5", 0.06), ("fq6", 0.05)])
def test_converter_encoded_weights(code, error):
    name = f"model.layers.0.encoded_{code}.weight"
    weight = onnxsim.load_fitq_weights(_CONVERTER, [name])[name]
    with np.load(os.path.join(_CONVERTER, "expected.npz")) as arrays:
        original = arrays["original"]
    assert np.linalg.norm(weight - original) < error * np.linalg.norm(original)


def test_converter_a8_activations():
    checkpoint = fitq._FitqCheckpoint(_CONVERTER)
    with np.load(os.path.join(_CONVERTER, "expected.npz")) as arrays:
        names = [k[: -len(".x")] for k in arrays if k.endswith(".x")]
        assert len(names) == 3 + len(_CODES) + 1
        for name in names:
            x, want = arrays[f"{name}.x"][None], arrays[f"{name}.y"][None]
            x, want = np.repeat(x, 2, axis=0), np.repeat(want, 2, axis=0)
            tolerance = 1e-5 * abs(want).max()
            exact = x @ checkpoint.read(name).T
            assert abs(want - exact).max() > 10 * tolerance
            model = _one_matmul(checkpoint, name, a8=True)
            for (y,) in _run_everywhere(model, {"x": x}):
                np.testing.assert_allclose(y, want, rtol=0, atol=tolerance)
            (y,) = _native_session(model).run(None, {"x": x})
            np.testing.assert_allclose(y, want, rtol=0, atol=tolerance)


def _files_model(path):
    """A checkpoint's files as the input model of the fitq_* passes."""
    model = onnx.ModelProto()
    for file in sorted(os.listdir(path)):
        with open(os.path.join(path, file), "rb") as f:
            data = np.frombuffer(f.read(), dtype=np.uint8)
        model.graph.initializer.append(onnx.numpy_helper.from_array(data, file))
    return model


@pytest.mark.parametrize("mode", ["float", "a16", "a8"])
def test_reconstruct_pass(tmp_path, mode):
    """Other languages get the model Python does, from a directory or from the
    files' bytes, and with its weights in a separate file."""
    path = tmp_path / "fitq"
    _tiny_llama(path, tied=True)
    want = onnxsim.reconstruct_hf_graph(str(path), seq_len=4, fitq_mode=mode)

    def run(files=onnx.ModelProto(), **options):
        return onnxsim.run_pass(
            "fitq_reconstruct", files, seq_len=4, mode=mode, **options
        )

    result = run(checkpoint_dir=str(path))
    assert result.model == want
    assert "lm_head.weight" in result.info["weights"]
    assert run(_files_model(path)).model == want

    external = run(
        checkpoint_dir=str(path), external_data_path=str(tmp_path / "model.data")
    ).model
    assert any(t.external_data for t in external.graph.initializer)
    onnx.save(external, tmp_path / "model.onnx")
    loaded = onnx.load(tmp_path / "model.onnx")
    for tensor in loaded.graph.initializer:
        tensor.ClearField("data_location")  # onnx.load sets it to the default
    assert loaded == want


def test_load_weights_pass():
    result = onnxsim.run_pass(
        "fitq_load_weights", onnx.ModelProto(), checkpoint_dir=_VECTORS
    )
    want = onnxsim.load_fitq_weights(_VECTORS)
    assert [t.name for t in result.model.graph.initializer] == sorted(want)
    for tensor in result.model.graph.initializer:
        value = onnx.numpy_helper.to_array(tensor)
        assert value.dtype == want[tensor.name].dtype
        np.testing.assert_array_equal(value, want[tensor.name])


def test_result_over_2_gib_needs_external_data(tmp_path):
    """fq0p5 is small enough on disk to test this with real sizes."""
    rows, cols = 1 << 15, 1 << 15
    streams = np.zeros((cols // 16, rows // 16, _CODES["fq0p5"]), dtype=np.uint32)
    writer = _FitqWriter()
    writer.add(
        "w",
        {"streams": streams, "s_row": np.ones(rows, dtype=np.float32)},
        kind="packed",
        code="fq0p5",
        unit=1.0,
        shape=[rows, cols],
        rot_in=1,
        rot_out=1,
        sign_in=None,
    )
    writer.write(tmp_path / "ckpt", {})
    with pytest.raises(ValueError, match="external_data_path"):
        onnxsim.run_pass(
            "fitq_load_weights",
            onnx.ModelProto(),
            checkpoint_dir=str(tmp_path / "ckpt"),
        )
