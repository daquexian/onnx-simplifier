"""Reads `FITQ 2.0 <https://github.com/Morrowmake/fitq>`_ checkpoints
(Fewest-Instruction Trellis Quantization, 0.5-6 bits per weight).

A FITQ checkpoint is a HuggingFace-shaped directory: ``config.json``,
ordinary ``*.safetensors`` shards, and a ``fitq_manifest.json`` that says how
each logical weight is encoded across the shards' tensors. This module turns
that back into plain float weights:

- :func:`load_fitq_weights` returns them as numpy arrays, for any
  architecture.
- :func:`onnxsim.reconstruct_hf_graph` (and the other builders on top of
  ``hf_reconstruct._index_safetensors_checkpoint``) recognizes the manifest and
  reads a FITQ directory exactly like the unquantized one it came from,
  because FITQ keeps the source checkpoint's tensor names.

Decoded weights are float32, with FITQ's quantization error baked in but not its
small size. To keep them packed in the model, and to model the format's dynamic
INT8 activations, see :mod:`onnxsim.fitq_ops`.

Written from the format specification, FORMAT.md (CC BY 4.0, Copyright 2026
Morrowmake), whose section numbers the comments below refer to.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import struct
from functools import partial
from typing import Any, Dict, Iterable, Iterator, List, NamedTuple, Optional, Tuple

import numpy as np
import onnx.numpy_helper

from onnxsim.gguf_reconstruct import UnsupportedArchitectureError
from onnxsim.hf_reconstruct import (
    _read_safetensors_header,
    _read_tensor,
    _SafetensorsEntry,
)

MANIFEST_NAME = "fitq_manifest.json"


class FitqFormatError(ValueError):
    """The checkpoint is corrupt, incomplete, or uses something this reader
    does not implement."""


class _Code(NamedTuple):
    """One row of the section 2 code table."""

    family: str
    v: int  # weights per trellis step
    window: int  # L: bits of coarse state each step reads
    coarse_bits: int  # kS_c: new coarse bits per step
    fine_bits: int  # f_bits: extra bits per weight
    scale: int  # sc
    delta: int
    centre: float


_CODES = {
    "fq0p5": _Code("V16_LIN", 16, 32, 8, 0, 1, 0, 1.5),
    "fq0p75": _Code("V16_TERN", 16, 32, 12, 0, 1, 0, 1.0),
    "fq1": _Code("U4_V8", 8, 32, 8, 0, 1, 0, 7.5),
    "fq1p25": _Code("Q2", 8, 32, 10, 0, 1, 0, 15.0),
    "fq1p5": _Code("Q2", 8, 32, 12, 0, 1, 0, 15.0),
    "fq1p75": _Code("Q2", 4, 32, 7, 0, 1, 0, 15.0),
    "fq2": _Code("Q3", 4, 32, 8, 0, 1, 0, 22.5),
    "fq2p5": _Code("Q3", 4, 32, 10, 0, 1, 0, 22.5),
    "fq3": _Code("Q2", 4, 32, 8, 1, 1, 8, 19.0),
    "fq3p5": _Code("Q2", 4, 24, 6, 2, 1, 4, 21.0),
    "fq4": _Code("Q3", 4, 32, 8, 2, 1, 4, 28.5),
    "fq4p5": _Code("Q3", 4, 32, 10, 2, 1, 4, 28.5),
    "fq5": _Code("Q3", 4, 32, 8, 3, 4, 7, 114.5),
    "fq5p5": _Code("Q3", 4, 24, 6, 4, 3, 4, 97.5),
    "fq6": _Code("Q4", 4, 32, 8, 4, 3, 4, 120.0),
}


class PackedMatrix(NamedTuple):
    """A quantized matrix (``packed`` or ``plain8``) or table (``packedrow`` or
    ``int8row``) as stored. Exactly one of `streams` (trellis words) and `q`
    (8-bit codes) is set."""

    shape: Tuple[int, int]
    table: bool
    code_name: Optional[str]
    unit: float
    centre: float
    row_scale: np.ndarray
    streams: Optional[np.ndarray]
    q: Optional[np.ndarray]
    rot_in: int = 1
    rot_out: int = 1
    sign_in_name: Optional[str] = None
    sign_in: Optional[np.ndarray] = None
    sign_out: Optional[np.ndarray] = None


# FITQ 1.0 names. Their formulas differ from the fq codes of the same rate, and
# the spec requires a version-2 reader to refuse them outright.
_LEGACY_CODES = frozenset({"t2", "t2p5", "t3", "t3p5", "t4", "t5", "t6"})

_K0 = np.array([0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423], dtype=np.uint32)
_K1 = np.array([0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37], dtype=np.uint32)

# Weights decoded at a time, to bound the float64 scratch space.
_CHUNK_WEIGHTS = 1 << 22

_PART_DTYPES = {
    "streams": "U32",
    "s_row": "F32",
    "out_signs": "U32",
    "u8": "U8",
    "scale": "F16",
    "bits": "U32",
}
_NUMPY_DTYPES = {"U32": "<u4", "F32": "<f4", "U8": "u1", "F16": "<f2"}


# --- Trellis decoding (sections 2 and 3) -----------------------------------


def _ring_words(steps: int, code: _Code) -> Tuple[int, int]:
    """How many (coarse, fine) uint32 words a ring of `steps` steps takes."""
    coarse = -(-steps * code.coarse_bits // 32)
    fine = -(-steps * code.v * code.fine_bits // 32)
    return coarse, fine


def _windows(coarse: np.ndarray, steps: int, code: _Code) -> np.ndarray:
    """The state of every step: the `window` bits that end with the step's own
    `coarse_bits`, read MSB-first from a ring that wraps around."""
    ring_bits = steps * code.coarse_bits
    start = (np.arange(1, steps + 1) * code.coarse_bits - code.window) % ring_bits
    if ring_bits == 32 * coarse.shape[1]:
        ring = np.concatenate([coarse, coarse[:, :1]], axis=1).astype(np.uint64)
        word, offset = start // 32, start % 32
        pair = (ring[:, word] << np.uint64(32)) | ring[:, word + 1]
        pair >>= (64 - code.window - offset).astype(np.uint64)
        return (pair & np.uint64((1 << code.window) - 1)).astype(np.uint32)
    # A short table ring can end inside a word, so it does not wrap at a word
    # boundary.
    bits = np.unpackbits(coarse.astype(">u4").view(np.uint8), axis=1)
    where = (start[:, None] + np.arange(code.window)) % ring_bits
    place = np.uint64(1) << np.arange(code.window - 1, -1, -1, dtype=np.uint64)
    return (bits[:, where] * place).sum(axis=-1).astype(np.uint32)


def _fine_lanes(fine: np.ndarray, steps: int, bits: int) -> np.ndarray:
    """Every step's four fine values, one per byte of a uint32."""
    if bits != 3:
        per_word = 8 // bits
        t = np.arange(steps)
        shift = (bits * (t % per_word)).astype(np.uint32)
        mask = np.uint32(((1 << bits) - 1) * 0x01010101)
        return (fine[:, t // per_word] >> shift) & mask
    # Three bits do not divide a byte: steps 0-5 of each group of 8 take the
    # low six bits of three words, and steps 6-7 are spread over the top two.
    # A final half group of 4 steps has only two words and no steps 6-7.
    groups = -(-steps // 8)
    padded = np.zeros((fine.shape[0], 3 * groups), dtype=np.uint32)
    padded[:, : fine.shape[1]] = fine
    u0, u1, u2 = padded[:, 0::3], padded[:, 1::3], padded[:, 2::3]
    low = np.uint32(0x07070707)
    lanes = [
        part for u in (u0, u1, u2) for part in (u & low, (u >> np.uint32(3)) & low)
    ]
    lanes.append(
        ((u0 >> np.uint32(6)) & np.uint32(0x03030303))
        | ((u1 >> np.uint32(4)) & np.uint32(0x04040404))
    )
    lanes.append(
        ((u1 >> np.uint32(7)) & np.uint32(0x01010101))
        | ((u2 >> np.uint32(5)) & np.uint32(0x06060606))
    )
    return np.stack(lanes, axis=2).reshape(fine.shape[0], -1)[:, :steps]


def _nibble_sum(x: np.ndarray) -> np.ndarray:
    """Low plus high nibble of each byte."""
    return x - np.uint32(15) * ((x >> np.uint32(4)) & np.uint32(0x0F0F0F0F))


def _decode_rings(words: np.ndarray, values: int, code: _Code) -> np.ndarray:
    """Decode ``[n, words]`` uint32 rings to ``[n, values]`` uint8 codes.

    Each quad of weights is computed as the four bytes of one uint32. No code
    value exceeds 240, so the bytes never carry into each other."""
    steps = values // code.v
    n_coarse, _ = _ring_words(steps, code)
    state = _windows(words[:, :n_coarse], steps, code)
    phase = np.arange(steps) % 4
    a, b = state * _K0[phase], state * _K1[phase]
    nibbles, crumbs = np.uint32(0x0F0F0F0F), np.uint32(0x03030303)
    if code.family == "V16_LIN":
        quads = [(a >> np.uint32(2 * q)) & crumbs for q in range(4)]
    elif code.family == "V16_TERN":
        s = a - ((a >> np.uint32(1)) & np.uint32(0x55555555))
        quads = [(s >> np.uint32(2 * q)) & crumbs for q in range(4)]
    elif code.family == "U4_V8":
        quads = [a & nibbles, (a >> np.uint32(4)) & nibbles]
    elif code.family == "Q2":
        quads = [_nibble_sum(x) for x in (a, b)[: code.v // 4]]
    elif code.family == "Q3":
        quads = [_nibble_sum(a) + (b & nibbles)]
    else:  # Q4
        quads = [_nibble_sum(a) + _nibble_sum(b)]
    if code.fine_bits:
        lanes = _fine_lanes(words[:, n_coarse:], steps, code.fine_bits)
        quads = [np.uint32(code.scale) * quads[0] + np.uint32(code.delta) * lanes]
    packed = np.stack(quads, axis=2).astype("<u4", copy=False)
    return np.ascontiguousarray(packed).view(np.uint8).reshape(len(words), values)


def _table_row_words(width: int, code: _Code) -> Tuple[int, int]:
    """(words in the full 256-value pieces, words in the tail) of a
    ``packedrow`` row."""
    full, tail = divmod(width, 256)
    steps = tail // code.v
    if (
        width % 32
        or tail % code.v
        or steps % 4
        or (tail and steps * code.coarse_bits < code.window)
    ):
        raise FitqFormatError(f"invalid packedrow width {width}")
    return full * sum(_ring_words(256 // code.v, code)), sum(_ring_words(steps, code))


# --- Hadamard rotation (section 1.3) ----------------------------------------


def _hadamard(x: np.ndarray, block: int) -> np.ndarray:
    """Multiply each length-`block` slice of the last axis by the normalized
    Sylvester Hadamard matrix (which is its own inverse)."""
    shape = x.shape
    half = 1
    while half < block:
        x = x.reshape(-1, 2, half)
        x = np.stack([x[:, 0] + x[:, 1], x[:, 0] - x[:, 1]], axis=1)
        half *= 2
    return x.reshape(shape) / math.sqrt(block)


def _signs(words: np.ndarray, n: int) -> np.ndarray:
    bits = np.unpackbits(words.astype("<u4").view(np.uint8), bitorder="little")
    return 1.0 - 2.0 * bits[:n]


# --- Checkpoint --------------------------------------------------------------


def _canonical_json(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("ascii")


def _weights_sha256(tensor_sha256: Dict[str, str], tensors: Dict[str, dict]) -> str:
    """The layout-invariant digest of section 1.2, rule 11."""
    logical = {}
    for name, record in tensors.items():
        record = {k: v for k, v in record.items() if k not in ("parts", "shard")}
        if "unit" in record:
            record["unit"] = struct.pack(">f", record["unit"]).hex()
        logical[name] = record
    return hashlib.sha256(
        _canonical_json({"tensor_sha256": tensor_sha256, "tensors": logical})
    ).hexdigest()


def is_fitq_checkpoint(checkpoint_dir: str) -> bool:
    """Whether `checkpoint_dir` holds a FITQ 2.0 manifest."""
    return os.path.isfile(os.path.join(checkpoint_dir, MANIFEST_NAME))


class _FitqCheckpoint:
    """An opened manifest. Opening checks the manifest against its own digests;
    each tensor's bytes are checked when that tensor is read."""

    def __init__(self, checkpoint_dir: str):
        self._dir = checkpoint_dir
        with open(os.path.join(checkpoint_dir, MANIFEST_NAME), "rb") as f:
            text = f.read()
        try:
            manifest = json.loads(text)
            if manifest["format"] != "FITQ" or manifest["version"] != 2:
                raise FitqFormatError(
                    f"{MANIFEST_NAME} is {manifest['format']!r} version "
                    f"{manifest['version']!r}; only FITQ container version 2 "
                    "is supported"
                )
            self._meta: Dict[str, Any] = manifest["meta"]
            self._tensors: Dict[str, dict] = manifest["tensors"]
            self._check_manifest(text, manifest)
            self._parts = self._index_parts()
        except (KeyError, TypeError, AttributeError, struct.error) as e:
            raise FitqFormatError(f"malformed {MANIFEST_NAME}: {e!r}") from e

    def _check_manifest(self, text: bytes, manifest: dict) -> None:
        meta = self._meta
        if meta.get("required_features"):
            raise FitqFormatError(
                "checkpoint needs FITQ features this reader does not implement: "
                f"{meta['required_features']}"
            )
        if manifest["tile_order"] != "input_major":
            raise FitqFormatError(f"unknown tile order {manifest['tile_order']!r}")
        if meta["partial"] is not None or meta.get("trim") is not None:
            raise FitqFormatError(
                "checkpoint is marked partial or trimmed: it does not hold a "
                "complete model"
            )
        for name, record in self._tensors.items():
            if record.get("code") in _LEGACY_CODES:
                raise FitqFormatError(
                    f"{name!r} uses the FITQ 1.0 code {record['code']!r}, which "
                    "is illegal in container version 2"
                )
        signature = meta["signature"].encode("ascii")
        blanked = text.replace(
            b'"signature":"%s"' % signature, b'"signature":"%s"' % (b"0" * 64)
        )
        if hashlib.sha256(blanked).hexdigest().encode("ascii") != signature:
            raise FitqFormatError(f"{MANIFEST_NAME} does not match its signature")
        if meta["weights_sha256"] != _weights_sha256(
            meta["tensor_sha256"], self._tensors
        ):
            raise FitqFormatError("weights_sha256 does not match the tensor records")

    def _index_parts(self) -> List[Dict[str, _SafetensorsEntry]]:
        """Per shard, its safetensors tensors."""
        shards = []
        for shard in self._meta["shards"]:
            # The name comes from the manifest, so do not let it leave the
            # checkpoint directory.
            if not re.fullmatch(r"[A-Za-z0-9_.-]+\.safetensors", shard["file"]):
                raise FitqFormatError(f"invalid shard file name {shard['file']!r}")
            path = os.path.join(self._dir, shard["file"])
            with open(path, "rb") as f:
                (header_len,) = struct.unpack("<Q", f.read(8))
            base = 8 + header_len
            shards.append(
                {
                    name: _SafetensorsEntry(
                        path,
                        info["dtype"],
                        info["shape"],
                        base + info["data_offsets"][0],
                        base + info["data_offsets"][1],
                    )
                    for name, info in _read_safetensors_header(path).items()
                }
            )
        return shards

    def names(self) -> List[str]:
        """The model's weights. Rotation sign vectors are part of the encoding,
        not weights, so they are left out."""
        return [n for n, r in self._tensors.items() if r["kind"] != "signs"]

    def entries(self) -> Dict[str, _SafetensorsEntry]:
        """The weights as `hf_reconstruct` checkpoint entries."""
        out = {}
        for name in self.names():
            record = self._tensors[name]
            decode = partial(self.read, name)
            if record["kind"] == "exact":
                stored = self._entry(name, "data")
                out[name] = _SafetensorsEntry(
                    stored.file_path,
                    stored.dtype,
                    stored.shape,
                    stored.start,
                    stored.end,
                    decode,
                )
            else:
                out[name] = _SafetensorsEntry("", "F32", record["shape"], 0, 0, decode)
        return out

    def _entry(self, name: str, part: str) -> _SafetensorsEntry:
        record = self._tensors[name]
        try:
            return self._parts[record["shard"]][record["parts"][part]]
        except (KeyError, IndexError):
            raise FitqFormatError(
                f"{name!r}: part {part!r} is missing from the shards"
            ) from None

    def _part(self, name: str, part: str, shape: List[int]) -> np.ndarray:
        entry = self._entry(name, part)
        want = _PART_DTYPES[part]
        dtype = np.dtype(_NUMPY_DTYPES[want])
        if (
            entry.dtype != want
            or list(entry.shape) != shape
            or entry.end - entry.start != math.prod(shape) * dtype.itemsize
        ):
            raise FitqFormatError(
                f"{name!r}: part {part!r} is {entry.dtype} {entry.shape}, "
                f"expected {want} {shape}"
            )
        return np.memmap(entry.file_path, dtype, "r", entry.start, tuple(shape))

    def _verify(self, name: str) -> None:
        digest = hashlib.sha256()
        for part in sorted(self._tensors[name]["parts"]):
            entry = self._entry(name, part)
            with open(entry.file_path, "rb") as f:
                f.seek(entry.start)
                left = entry.end - entry.start
                while left:
                    block = f.read(min(left, 1 << 24))
                    if not block:
                        raise FitqFormatError(f"{entry.file_path} is truncated")
                    digest.update(block)
                    left -= len(block)
        if digest.hexdigest() != self._meta["tensor_sha256"].get(name):
            raise FitqFormatError(f"{name!r} does not match its SHA-256 digest")

    def _sign_vector(self, name: str) -> np.ndarray:
        self._verify(name)
        n = self._tensors[name]["n"]
        return _signs(self._part(name, "bits", [-(-n // 32)]), n)

    def read(self, name: str) -> np.ndarray:
        """Decode one weight: float32, except that an ``exact`` tensor keeps
        its own dtype (BF16 becoming float32)."""
        matrix = self.matrix(name)
        if matrix is not None:
            return _decode_matrix(matrix)
        self._verify(name)
        try:
            return onnx.numpy_helper.to_array(
                _read_tensor(self._entry(name, "data"), name)
            )
        except UnsupportedArchitectureError as e:
            # An 8-bit float `exact` tensor.
            raise FitqFormatError(str(e)) from e

    def matrix(self, name: str) -> Optional[PackedMatrix]:
        """A weight in its stored form, or None if it is stored unquantized."""
        record = self._tensors[name]
        if record["kind"] == "exact":
            return None
        try:
            self._verify(name)
            return self._matrix(name, record)
        except (KeyError, TypeError) as e:
            raise FitqFormatError(f"malformed record for {name!r}: {e!r}") from e

    def a8_block(self, cols: int) -> int:
        """How many consecutive activations share a scale, for a matrix with
        `cols` inputs (section 4)."""
        block = self._meta.get("a8_block_size", 128)
        if block is None:
            return cols
        if type(block) is not int or block < 16 or block & (block - 1):
            raise FitqFormatError(f"invalid a8_block_size {block!r}")
        return min(block, cols & -cols)

    def _matrix(self, name: str, record: dict) -> PackedMatrix:
        kind = record["kind"]
        if kind not in ("packed", "plain8", "int8row", "packedrow"):
            raise FitqFormatError(f"{name!r} has unknown storage kind {kind!r}")
        rows, cols = record["shape"]
        code_name, unit, centre = None, 1.0, 128.0
        code = None
        if kind in ("packed", "packedrow"):
            code_name, unit = record["code"], record["unit"]
            code = _CODES.get(code_name)
            if code is None:
                raise FitqFormatError(f"{name!r} has unknown code {code_name!r}")
            centre = code.centre

        if kind in ("int8row", "packedrow"):
            streams = q = None
            if code is not None:
                words = sum(_table_row_words(cols, code))
                streams = self._part(name, "streams", [rows, words])
            else:
                q = self._part(name, "u8", [rows, cols])
            scale = self._part(name, "scale", [rows]).astype(np.float32)
            return PackedMatrix(
                (rows, cols), True, code_name, unit, centre, scale, streams, q
            )

        rot_in, rot_out = record["rot_in"], record["rot_out"]
        for block, dim in ((rot_in, cols), (rot_out, rows)):
            if block < 1 or block & (block - 1) or dim % block:
                raise FitqFormatError(f"{name!r}: invalid rotation block {block}")
        if rows % 16 or cols % 16:
            raise FitqFormatError(f"{name!r}: {rows}x{cols} is not made of 16x16 tiles")
        streams = q = sign_in = sign_out = None
        if code is not None:
            words = sum(_ring_words(256 // code.v, code))
            streams = self._part(name, "streams", [cols // 16, rows // 16, words])
        else:
            q = self._part(name, "u8", [rows, cols])
        if rot_in > 1:
            sign_in = self._sign_vector(record["sign_in"])
            if len(sign_in) != cols:
                raise FitqFormatError(f"{name!r}: input signs have the wrong length")
        if rot_out > 1:
            sign_out = _signs(self._part(name, "out_signs", [-(-rows // 32)]), rows)
        return PackedMatrix(
            (rows, cols),
            False,
            code_name,
            unit,
            centre,
            self._part(name, "s_row", [rows]),
            streams,
            q,
            rot_in,
            rot_out,
            record["sign_in"],
            sign_in,
            sign_out,
        )


def _code_rows(m: PackedMatrix, lo: int, hi: int) -> np.ndarray:
    """Rows `lo` to `hi` of the uint8 codes. A matrix needs whole tiles."""
    if m.q is not None:
        return m.q[lo:hi]
    assert m.streams is not None and m.code_name is not None
    code, cols = _CODES[m.code_name], m.shape[1]
    if not m.table:
        tiles = m.streams[:, lo // 16 : hi // 16].transpose(1, 0, 2)
        q = _decode_rings(tiles.reshape(-1, tiles.shape[2]), 256, code)
        q = q.reshape((hi - lo) // 16, cols // 16, 16, 16)
        return q.transpose(0, 2, 1, 3).reshape(hi - lo, cols)
    words = m.streams[lo:hi]
    full_words, tail_words = _table_row_words(cols, code)
    pieces = []
    if full_words:
        full = words[:, :full_words].reshape(-1, full_words // (cols // 256))
        pieces.append(_decode_rings(full, 256, code).reshape(hi - lo, -1))
    if tail_words:
        pieces.append(_decode_rings(words[:, full_words:], cols % 256, code))
    return np.concatenate(pieces, axis=1)


def _row_chunks(m: PackedMatrix) -> Iterator[Tuple[int, int]]:
    """Row ranges of whole tiles and whole output-rotation blocks."""
    rows, cols = m.shape
    unit_rows = 1 if m.table else max(16, m.rot_out)
    step = max(1, _CHUNK_WEIGHTS // cols // unit_rows) * unit_rows
    for lo in range(0, rows, step):
        yield lo, min(rows, lo + step)


def _decode_codes(m: PackedMatrix) -> np.ndarray:
    return np.concatenate([_code_rows(m, lo, hi) for lo, hi in _row_chunks(m)])


def _decode_matrix(m: PackedMatrix) -> np.ndarray:
    """The float32 matrix in its original, unrotated basis."""
    out = np.empty(m.shape, dtype=np.float32)
    for lo, hi in _row_chunks(m):
        # Section 2 fixes this order of float32 operations.
        w = _code_rows(m, lo, hi).astype(np.float32) - np.float32(m.centre)
        w *= np.float32(m.unit)
        w *= m.row_scale[lo:hi, None]
        if m.sign_in is not None or m.sign_out is not None:
            x = w.astype(np.float64)
            if m.sign_in is not None:
                x = _hadamard(x, m.rot_in) * m.sign_in
            if m.sign_out is not None:
                x = _hadamard(np.ascontiguousarray(x.T), m.rot_out).T
                x = x * m.sign_out[lo:hi, None]
            w = x.astype(np.float32)
        out[lo:hi] = w
    return out


def load_fitq_weights(
    checkpoint_dir: str, names: Optional[Iterable[str]] = None
) -> Dict[str, np.ndarray]:
    """Decode the weights of a FITQ 2.0 checkpoint directory.

    Every tensor read is checked against the SHA-256 digest in the manifest.

    :param checkpoint_dir: directory with ``fitq_manifest.json`` and its
            ``*.safetensors`` shards
    :param names: the weights to decode (default: all of them). Decoded weights
            are float32, i.e. up to 64 times the checkpoint's own size, so pass
            the names you need from a large model.
    :returns: weight name to array, in the original (unrotated) basis. Tensors
            the checkpoint stores unquantized keep their dtype, except BF16,
            which numpy lacks and which becomes float32.
    :raises FitqFormatError: if the checkpoint is corrupt, partial, or not
            FITQ container version 2
    :raises KeyError: if a requested name is not in the checkpoint
    """
    checkpoint = _FitqCheckpoint(checkpoint_dir)
    available = checkpoint.names()
    wanted = available if names is None else list(names)
    missing = sorted(set(wanted) - set(available))
    if missing:
        raise KeyError(f"not in the FITQ checkpoint: {missing}")
    return {name: checkpoint.read(name) for name in wanted}
