"""Tests for reading FITQ 2.0 checkpoints (onnxsim/fitq.py).

The decoder is checked bit for bit against the format's own published
conformance vectors (tests/data/fitq), which cover every code and storage kind.
Graph reconstruction is then checked on a FITQ checkpoint made here: any random
stream is a valid trellis stream, so no encoder is needed.
"""

import hashlib
import json
import os
import shutil
import struct

import numpy as np
import onnx
import pytest
from onnx.reference import ReferenceEvaluator

import onnxsim
from onnxsim import fitq

_VECTORS = os.path.join(os.path.dirname(__file__), "data", "fitq")
with open(os.path.join(_VECTORS, "expected.json")) as _f:
    _EXPECTED = json.load(_f)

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


def _sign_manifest(manifest):
    """Fill in weights_sha256 and signature, and return the file's bytes."""
    meta = manifest["meta"]
    meta["weights_sha256"] = fitq._weights_sha256(
        meta["tensor_sha256"], manifest["tensors"]
    )
    meta["signature"] = "0" * 64
    meta["signature"] = hashlib.sha256(fitq._canonical_json(manifest)).hexdigest()
    return fitq._canonical_json(manifest)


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


def test_chunked_decoding_is_the_same(monkeypatch):
    whole = onnxsim.load_fitq_weights(_VECTORS)
    monkeypatch.setattr(fitq, "_CHUNK_WEIGHTS", 1)
    for name, value in onnxsim.load_fitq_weights(_VECTORS).items():
        np.testing.assert_array_equal(value, whole[name])


def test_corrupt_weights_are_refused(vectors):
    name = "model.language_model.layers.0.proj_fq4.weight"
    entry = fitq._FitqCheckpoint(str(vectors))._entry(name, "streams")
    file = vectors / "model.safetensors"
    data = bytearray(file.read_bytes())
    data[entry.start] ^= 1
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
