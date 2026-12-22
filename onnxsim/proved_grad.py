"""Reverse-mode gradients from a machine-checked implementation.

:mod:`onnxsim.graph_grad` differentiates an ONNX slice with rules written in
Python, checked by finite differences and, for seven of them, by Z3 proofs of
a transcription of the rule at a fixed small shape
(``tests/test_formal_verify_grad_*.py``). This module is the other end of
that trade: far fewer ops, but the code that emits the gradient is itself the
object of a proof, for every shape.

The implementation is ``backward`` in nfcxx's ``lean/Autograd`` (Lean 4).
Its theorem, ``backward_correct``, says that for any shape-checked program,
any input values, any seed and any input tangents, the emitted gradients pair
with the input tangents exactly as the seed pairs with the tangent of the
output -- the gradients are the transpose of the derivative. nfcxx's Lean
frontend compiles that same definition to a shared library; this module calls
it. Nothing is copied out of the proof into Python: what is written here is
the text going in (names, shapes, op types) and the nodes coming out.

**What is and is not covered by the proof.** Covered: the reverse sweep
itself (order, fan-out accumulation) and each rule, over an arbitrary
commutative ring. Not covered: this file's serialization; that the Lean
semantics of an op is what a runtime computes for the ONNX op of the same
name; floating-point rounding; and the derivative table the theorem is stated
against (``Relu``'s derivative is 0 at 0, as in :mod:`onnxsim.graph_grad`).

**Scope.** ``Add``, ``Sub``, ``Mul``, ``Neg``, ``Identity``, ``Exp``,
``Tanh``, ``Sigmoid``, ``Relu``, and ``MatMul``/``Transpose`` of matrices.
Elementwise operands must have the *same* shape: there is no broadcasting,
and a slice that needs it is refused (:class:`~onnxsim.graph_grad.UnsupportedOpError`),
never approximated. Tensors are float32.

**Getting the library.** In an nfcxx checkout, with Lean 4 (elan) and QBE::

    scripts/lean-pathb-run.sh -l libonnx_autograd.so lean/AutogradMain.lean \\
        Nfcxx.Autograd.differentiateText

and point ``ONNXSIM_PROVED_AUTOGRAD`` at the result (or pass ``library=``).
Without it :func:`build_backward_proved` raises
:class:`ProvedAutogradUnavailable`; nothing falls back to
:mod:`onnxsim.graph_grad` silently.
"""

import ctypes
import os
import threading
from typing import Dict, List, Optional, Sequence, Union

import numpy as np
import onnx

from onnxsim import qat_graph
from onnxsim.graph_grad import UnsupportedOpError

#: Environment variable naming the shared library built from nfcxx's
#: ``lean/Autograd``.
ENV_VAR = "ONNXSIM_PROVED_AUTOGRAD"

#: The op types the proved implementation has a rule for.
SUPPORTED_OPS = frozenset(
    {
        "Add",
        "Sub",
        "Mul",
        "Neg",
        "Identity",
        "Exp",
        "Tanh",
        "Sigmoid",
        "Relu",
        "MatMul",
        "Transpose",
    }
)


class ProvedAutogradUnavailable(RuntimeError):
    """The proved autograd's shared library is not configured or cannot be
    loaded."""


_libraries: Dict[str, ctypes.CDLL] = {}
_lock = threading.Lock()


def _load(library: Optional[str]) -> ctypes.CDLL:
    path = library or os.environ.get(ENV_VAR)
    if not path:
        raise ProvedAutogradUnavailable(
            f"no proved autograd library: set {ENV_VAR} or pass library= "
            "(see onnxsim.proved_grad's docstring for how to build it)"
        )
    with _lock:
        lib = _libraries.get(path)
        if lib is None:
            try:
                lib = ctypes.CDLL(path)
                call = lib.leanrt_call_string
                lib.leanrt_free_string
                lib.leanrt_last_panic
            except (OSError, AttributeError) as error:
                raise ProvedAutogradUnavailable(
                    f"cannot load the proved autograd library {path!r}: {error}"
                ) from error
            call.restype = ctypes.c_void_p
            call.argtypes = [
                ctypes.c_char_p,
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_size_t),
            ]
            lib.leanrt_free_string.restype = None
            lib.leanrt_free_string.argtypes = [ctypes.c_void_p]
            lib.leanrt_last_panic.restype = ctypes.c_char_p
            lib.leanrt_last_panic.argtypes = []
            _libraries[path] = lib
    return lib


def available(library: Optional[str] = None) -> bool:
    """Whether the proved autograd's library can be loaded."""
    try:
        _load(library)
    except ProvedAutogradUnavailable:
        return False
    return True


def differentiate_text(text: str, library: Optional[str] = None) -> List[str]:
    """Runs the proved ``backward`` on a program in its text format and
    returns its output lines (the format is documented in nfcxx's
    ``lean/Autograd/Text.lean``).

    :raises UnsupportedOpError: when the program is refused -- an op without
            a rule, or operands whose shapes do not fit.
    """
    lib = _load(library)
    data = text.encode("utf-8")
    length = ctypes.c_size_t()
    pointer = lib.leanrt_call_string(data, len(data), ctypes.byref(length))
    if not pointer:
        raise RuntimeError(
            "the proved autograd failed: "
            + (lib.leanrt_last_panic() or b"").decode("utf-8", "replace")
        )
    try:
        result = ctypes.string_at(pointer, length.value).decode("utf-8")
    finally:
        lib.leanrt_free_string(pointer)
    lines = result.split("\n")
    if lines[0] == "ok":
        return lines[1:]
    if lines[0].startswith("error: "):
        raise UnsupportedOpError(lines[0][len("error: ") :])
    raise RuntimeError(f"unexpected answer from the proved autograd: {lines[0]!r}")


def _token(name: str) -> str:
    # The text format separates names by spaces and lines by newlines.
    if not name or any(ch.isspace() for ch in name):
        raise UnsupportedOpError(
            f"tensor name {name!r} cannot be passed to the proved autograd"
        )
    return name


def _check_node(node: onnx.NodeProto) -> None:
    if node.domain not in ("", "ai.onnx") or node.op_type not in SUPPORTED_OPS:
        raise UnsupportedOpError(
            f"no proved gradient rule for {node.domain or 'ai.onnx'}::{node.op_type}"
        )
    if len(node.output) != 1:
        raise UnsupportedOpError(f"{node.op_type} with {len(node.output)} outputs")
    for attribute in node.attribute:
        # The proved Transpose swaps the two axes of a matrix, which is what
        # ONNX's default perm does for rank 2; an explicit [1, 0] says the same.
        if (
            node.op_type == "Transpose"
            and attribute.name == "perm"
            and list(attribute.ints) == [1, 0]
        ):
            continue
        raise UnsupportedOpError(
            f"{node.op_type} with attribute {attribute.name!r} has no proved rule"
        )


def build_backward_proved(
    b: qat_graph.GraphBuilder,
    nodes: Sequence[onnx.NodeProto],
    shapes: Dict[str, Sequence[Union[int, str]]],
    grad_outputs: Dict[str, str],
    targets: Sequence[str],
    library: Optional[str] = None,
) -> Dict[str, str]:
    """:func:`onnxsim.graph_grad.build_backward`, with the gradient emitted
    by the proved implementation.

    Same contract, on a smaller domain: ``nodes`` is the forward slice in
    topological order, ``shapes`` gives the static shape of the slice's
    inputs, ``grad_outputs`` is ``{forward tensor: tensor holding its
    gradient}`` and must have exactly one entry, and ``targets`` are inputs of
    the slice. The gradient nodes are appended to ``b``; the result maps each
    target to the tensor holding its gradient.

    :raises ProvedAutogradUnavailable: when the library is not configured.
    :raises UnsupportedOpError: when the slice is outside what is proved (an
            op without a rule, an attribute, broadcasting, a target that is
            not an input of the slice, more than one seed).
    :raises ValueError: when a target is not reachable from the seed, or a
            shape is missing.
    """
    if len(grad_outputs) != 1:
        raise UnsupportedOpError(
            f"the proved autograd takes exactly one seed, got {len(grad_outputs)}"
        )
    ((output, seed),) = grad_outputs.items()

    produced = set()
    inputs: List[str] = []
    for node in nodes:
        _check_node(node)
        for name in node.input:
            if name not in produced and name not in inputs:
                inputs.append(name)
        produced.add(node.output[0])
    if output not in produced and output not in inputs:
        inputs.append(output)
    for target in targets:
        if target not in inputs:
            raise UnsupportedOpError(f"target {target!r} is not an input of the slice")

    # Emitted tensors are named PREFIX0, PREFIX1, ...; the Lean side refuses a
    # prefix that some forward name starts with, so the builder's own counter
    # (unique in the graph being built) picks it.
    prefix = b.name("proved") + "_"
    lines = [f"prefix {_token(prefix)}"]
    for name in inputs:
        if name not in shapes:
            raise ValueError(f"no static shape for {name!r}")
        dims = list(shapes[name])
        if not all(isinstance(d, (int, np.integer)) and d >= 0 for d in dims):
            raise UnsupportedOpError(f"{name!r} has a symbolic shape {dims}")
        lines.append(" ".join(["input", _token(name)] + [str(int(d)) for d in dims]))
    for node in nodes:
        lines.append(
            " ".join(
                ["node", _token(node.output[0]), node.op_type]
                + [_token(name) for name in node.input]
            )
        )
    lines.append(f"output {_token(output)}")

    grads: Dict[str, Optional[str]] = {}
    rename: Dict[str, str] = {}
    for line in differentiate_text("\n".join(lines) + "\n", library):
        words = line.split(" ")
        kind = words[0]
        if kind == "seed":
            rename[words[1]] = seed
        elif kind == "node":
            attrs = {"perm": [1, 0]} if words[2] == "Transpose" else {}
            b.nodes.append(
                onnx.helper.make_node(
                    words[2],
                    [rename.get(name, name) for name in words[3:]],
                    [words[1]],
                    **attrs,
                )
            )
        elif kind == "ones":
            shape = b.name("proved_shape")
            b.initializer.append(
                onnx.numpy_helper.from_array(
                    np.asarray([int(d) for d in words[2:]], dtype=np.int64), shape
                )
            )
            b.nodes.append(
                onnx.helper.make_node(
                    "ConstantOfShape",
                    [shape],
                    [words[1]],
                    value=onnx.helper.make_tensor(
                        "value", onnx.TensorProto.FLOAT, [1], [1.0]
                    ),
                )
            )
        elif kind == "grad":
            grads[words[1]] = (
                None if words[2] == "-" else rename.get(words[2], words[2])
            )
        elif line:
            raise RuntimeError(f"unexpected line from the proved autograd: {line!r}")

    result: Dict[str, str] = {}
    for target in targets:
        grad = grads.get(target)
        if grad is None:
            raise ValueError(
                f"target {target!r} is not reachable from {output!r} through the slice"
            )
        result[target] = grad
    return result
