"""The ``ai.onnxsim.fitq`` operator domain: FITQ 2.0 matrices kept packed in an
ONNX model, and the format's dynamic INT8 activations ("A8").

The operators are model-local functions over standard ONNX operators, so any
runtime can execute them. ``onnxsim/ported_fitq.h`` documents each one, and
``ported_fitq.cpp`` builds them.

The model file holds the packed weights. ONNX Runtime decodes them when it folds
constants at load time, so there they take 8 bits per weight in memory (32 under
``MatMulA16``). Running the function body to do that is slow and takes many times
the matrix's size in temporary memory; :func:`register_fitq_kernels` gives ONNX
Runtime native ``TrellisDecode_<code>`` kernels to use instead.

Checked against FITQ's published 256x512 forward references for all 15 codes
(``vectors_v2/e2e_256x512`` in its repository), which are too big to keep here.
"""

from __future__ import annotations

import os
import sys
from typing import Any, List

import onnx
import onnx.numpy_helper

from onnxsim.fitq import _FitqCheckpoint

DOMAIN = "ai.onnxsim.fitq"


def use_fitq_ops(
    model: onnx.ModelProto, checkpoint: _FitqCheckpoint, weights: List[str], a8: bool
) -> List[str]:
    """Replace, in place, ``MatMul(x, Transpose(w))`` and ``Gather(w, indices)``
    on the named float initializers by this domain's operators on the
    checkpoint's stored form. Returns the weights still used as floats."""
    data, sources, left = checkpoint.use_ops(model.SerializeToString(), weights, a8)
    model.ParseFromString(data)
    initializers = {t.name: t for t in model.graph.initializer}
    for initializer, weight, part in sources:
        initializers[initializer].CopyFrom(
            onnx.numpy_helper.from_array(checkpoint.read(weight, part), initializer)
        )
    return left


def register_fitq_kernels(session_options: Any) -> None:
    """Let ONNX Runtime sessions decode packed FITQ weights with onnxsim's
    native CPU kernels, which makes loading such a model much faster and
    lighter. The results are the same with or without them.

    :param session_options: the ``onnxruntime.SessionOptions`` to create the
            session with. Needs onnxruntime 1.16 or later
    :raises RuntimeError: if this build of onnxsim does not include the kernels
    """
    suffix = {"win32": ".dll", "darwin": ".dylib"}.get(sys.platform, ".so")
    library = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), f"libonnxsim_fitq_ort{suffix}"
    )
    if not os.path.exists(library):
        raise RuntimeError(f"this onnxsim build has no FITQ kernels ({library})")
    session_options.register_custom_ops_library(library)
