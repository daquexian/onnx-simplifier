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

The format itself is implemented in C++ (``onnxsim/ported_fitq.cpp``), which the
``fitq_reconstruct`` and ``fitq_load_weights`` passes (:func:`onnxsim.run_pass`)
make available to every other language binding too. This module reads through the
same code one tensor at a time, so that a checkpoint may be larger than
protobuf's 2 GiB limit.
"""

from __future__ import annotations

import errno
import os
from functools import partial
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple, TypeVar

import numpy as np
import onnx.helper

import onnxsim.onnxsim_cpp2py_export as C
from onnxsim.hf_reconstruct import _SafetensorsEntry

MANIFEST_NAME = "fitq_manifest.json"

# The C++ enum FitqPart: which form of a weight to read.
PART_VALUE = 0
PART_CODES = 2

_T = TypeVar("_T")


class FitqFormatError(ValueError):
    """The checkpoint is corrupt, incomplete, or uses something this reader
    does not implement."""


def is_fitq_checkpoint(checkpoint_dir: str) -> bool:
    """Whether `checkpoint_dir` holds a FITQ 2.0 manifest."""
    return os.path.isfile(os.path.join(checkpoint_dir, MANIFEST_NAME))


def _call(function: Callable[..., _T], *args: Any) -> _T:
    try:
        return function(*args)
    except ValueError as e:
        raise FitqFormatError(str(e)) from None


class _FitqCheckpoint:
    """An opened checkpoint. Opening checks the manifest against its own digests;
    each tensor's bytes are checked when that tensor is first read."""

    def __init__(self, checkpoint_dir: str):
        checkpoint_dir = os.fspath(checkpoint_dir)
        if not is_fitq_checkpoint(checkpoint_dir):
            path = os.path.join(checkpoint_dir, MANIFEST_NAME)
            raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), path)
        self._native = _call(C._FitqCheckpoint.open, checkpoint_dir)

    def names(self) -> List[str]:
        """The model's weights. Rotation sign vectors are part of the encoding,
        not weights, so they are left out."""
        return self._native.names()

    def shape(self, name: str) -> List[int]:
        return _call(self._native.shape, name, PART_VALUE)

    def entries(self) -> Dict[str, _SafetensorsEntry]:
        """The weights as `hf_reconstruct` checkpoint entries."""
        return {
            name: _SafetensorsEntry(
                "",
                _call(self._native.value_dtype, name),
                self.shape(name),
                0,
                0,
                partial(self.read, name),
            )
            for name in self.names()
        }

    def read(self, name: str, part: int = PART_VALUE) -> np.ndarray:
        """Decode one weight: float32, except that an ``exact`` tensor keeps
        its own dtype (BF16 becoming float32). `part` selects one of its stored
        forms instead."""
        data_type, shape, data = _call(self._native.read, name, part)
        dtype = onnx.helper.tensor_dtype_to_np_dtype(data_type)
        array = data.view(dtype.newbyteorder("<")).reshape(shape)
        return array.astype(dtype, copy=False)

    def use_ops(
        self, model: bytes, weights: List[str], a8: bool
    ) -> Tuple[bytes, List[Tuple[str, str, int]], List[str]]:
        """See :func:`onnxsim.fitq_ops.use_fitq_ops`. Returns the new model, the
        (initializer, weight, part) triples to fill in, and the weights still
        used as floats."""
        return _call(self._native.use_ops, model, weights, a8)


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
