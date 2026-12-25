# SPDX-License-Identifier: Apache-2.0
"""Writes GGUF files for the tests. Does not import onnxsim, so that the C
library's tests run without the Python extension."""

import struct

import numpy as np
import pytest

GGML_F32 = 0


def _s(text):
    b = text.encode()
    return struct.pack("<Q", len(b)) + b


def _kv(key, value):
    if isinstance(value, str):
        return _s(key) + struct.pack("<I", 8) + _s(value)
    if isinstance(value, float):
        return _s(key) + struct.pack("<If", 6, value)
    return _s(key) + struct.pack("<II", 4, value)


def _gguf_bytes(kvs, tensors):
    """A GGUF v3 file. ``tensors``: name -> float32 array (written as F32) or
    (shape, ggml_type, raw block bytes)."""
    infos, blobs, offset = b"", [], 0
    for name, t in tensors.items():
        if isinstance(t, np.ndarray):
            shape, gtype, raw = list(t.shape), GGML_F32, t.astype("<f4").tobytes()
        else:
            shape, gtype, raw = t
        infos += _s(name) + struct.pack("<I", len(shape))
        infos += b"".join(struct.pack("<Q", d) for d in reversed(shape))
        infos += struct.pack("<IQ", gtype, offset)
        blobs.append((offset, raw))
        offset = (offset + len(raw) + 31) // 32 * 32
    head = struct.pack("<IIQQ", 0x46554747, 3, len(tensors), len(kvs))
    head += b"".join(_kv(k, v) for k, v in kvs.items()) + infos
    start = (len(head) + 31) // 32 * 32
    data = bytearray(start + offset)
    data[: len(head)] = head
    for off, raw in blobs:
        data[start + off : start + off + len(raw)] = raw
    return bytes(data)


def _available_gib():
    try:
        with open("/proc/meminfo") as f:
            fields = dict(line.split(":", 1) for line in f)
        return int(fields["MemAvailable"].split()[0]) / 2**20
    except (OSError, KeyError):
        return 0.0  # not Linux: unknown


# The peak is 6 to 7 GiB. The file itself is sparse and takes a few KiB on disk.
needs_oversized_memory = pytest.mark.skipif(
    _available_gib() < 10, reason="needs 10 GiB of available memory (Linux only)"
)


def write_oversized_gguf(path):
    """A GGUF file of zeros whose model is just above protobuf's 2 GiB limit."""
    width = 4096
    rows = 2**31 // 4 // width + 1
    kvs = {
        "general.architecture": "llama",
        "llama.block_count": 0,
        "llama.embedding_length": width,
        "llama.feed_forward_length": 8,
        "llama.attention.head_count": 32,
    }
    head = _gguf_bytes(
        kvs,
        {
            "output_norm.weight": np.zeros(width, np.float32),
            # Last, so that its bytes can be a hole that extends the file.
            "token_embd.weight": ([rows, width], GGML_F32, b""),
        },
    )
    with open(path, "wb") as f:
        f.write(head)
        f.truncate(len(head) + rows * width * 4)
