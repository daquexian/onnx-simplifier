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

**Scope.** The table in ``docs/proved-grad.md``: the elementwise ops with
ONNX broadcasting, the activations, ``Softmax``/``LogSoftmax``, ``MatMul``
with batch axes, ``Gemm``, the shape ops (``Expand``, ``Squeeze``,
``Unsqueeze``, ``Reshape``, ``Flatten``, ``Transpose`` of the last two axes),
``ReduceSum``/``ReduceMean``, the normalizations in their inference form,
``Conv`` over two spatial axes without groups, ``AveragePool``, ``MaxPool``
and ``GlobalAveragePool``. A slice outside that is refused
(:class:`~onnxsim.graph_grad.UnsupportedOpError`), never approximated.
Tensors are float32, and ``Softmax`` is read as from opset 13 on.

Most of those are rewritten before they reach the proof, and the rewriting is
part of the model, not of what is proved: a broadcasting operand becomes an
``Expand`` of that operand, a normalization the means and division it is
defined by, a convolution a read through the table of its windows and a
matrix product. The gradient may read such an intermediate value; it is then
emitted as a node of its own.

**Who calls this.** :func:`onnxsim.graph_grad.build_backward`, through
:func:`try_build_backward`, whenever ``ONNXSIM_PROVED_AUTOGRAD`` is set: a
slice the proof covers gets its gradient from here, any other one from the
hand-written rules.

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
        "Div",
        "Reciprocal",
        "Sqrt",
        "Log",
        "Expand",
        "ReduceSum",
        "ReduceMean",
        "GlobalAveragePool",
        "Squeeze",
        "Unsqueeze",
        "Softmax",
        "LogSoftmax",
        "LayerNormalization",
        "InstanceNormalization",
        "BatchNormalization",
        "Reshape",
        "Flatten",
        "Conv",
        "AveragePool",
        "MaxPool",
        "MatMul",
        "Transpose",
        "Gemm",
    }
)


#: Set to a non-empty value other than ``0`` to make
#: :func:`onnxsim.graph_grad.build_backward` fail on a slice the proved
#: implementation refuses, instead of using the hand-written rules for it.
ENV_STRICT = "ONNXSIM_PROVED_AUTOGRAD_STRICT"

#: How many calls of :func:`onnxsim.graph_grad.build_backward` each
#: implementation answered in this process, and why the proved one last
#: declined. For a caller that wants to know what it actually got.
engine_counts = {"proved": 0, "handwritten": 0}
last_refusal: Optional[str] = None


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


def _attrs(node: onnx.NodeProto, allowed: Sequence[str]) -> Dict[str, object]:
    values = {}
    for attribute in node.attribute:
        if attribute.name not in allowed:
            raise UnsupportedOpError(
                f"{node.op_type} with attribute {attribute.name!r} has no proved rule"
            )
        values[attribute.name] = onnx.helper.get_attribute_value(attribute)
    return values


def _constant_ints(b: qat_graph.GraphBuilder, name: str, what: str) -> List[int]:
    for initializer in b.initializer:
        if initializer.name == name:
            return [int(v) for v in onnx.numpy_helper.to_array(initializer).reshape(-1)]
    raise UnsupportedOpError(f"{what} {name!r} is not a constant of the builder")


def _static(shapes: Dict[str, Sequence[Union[int, str]]], name: str) -> List[int]:
    if name not in shapes:
        raise UnsupportedOpError(f"no static shape for {name!r}")
    dims = list(shapes[name])
    if not all(isinstance(d, (int, np.integer)) and d >= 0 for d in dims):
        raise UnsupportedOpError(f"{name!r} has a symbolic shape {dims}")
    return [int(d) for d in dims]


def _axes(axes: Sequence[int], rank: int, what: str) -> List[int]:
    """``axes`` counted from 0, sorted, checked against ``rank``."""
    normalized = sorted({a + rank if a < 0 else a for a in axes})
    if len(normalized) != len(axes) or any(a < 0 or a >= rank for a in normalized):
        raise UnsupportedOpError(f"{what}: axes {list(axes)} do not fit rank {rank}")
    return normalized


def _window_text(
    node: onnx.NodeProto, shapes: Dict[str, Sequence[Union[int, str]]]
) -> str:
    """``Conv``, ``AveragePool`` or ``MaxPool`` over (N, C, H, W) with its
    kernel, strides, dilations and explicit padding resolved to numbers."""
    op = node.op_type
    allowed = ["kernel_shape", "strides", "pads", "auto_pad", "dilations"]
    allowed += {
        "Conv": ["group"],
        "AveragePool": ["ceil_mode", "count_include_pad"],
        "MaxPool": ["ceil_mode", "storage_order"],
    }[op]
    attrs = _attrs(node, allowed)
    source = _static(shapes, node.input[0])
    if len(source) != 4:
        raise UnsupportedOpError(
            f"{op} of a value that is not (N, C, H, W) has no proved rule"
        )
    if attrs.get("group", 1) != 1:
        raise UnsupportedOpError("Conv with groups has no proved rule")
    if attrs.get("ceil_mode", 0) or attrs.get("storage_order", 0):
        raise UnsupportedOpError(
            f"{op} with ceil_mode or storage_order has no proved rule"
        )
    if op == "Conv":
        kernel = list(attrs.get("kernel_shape", _static(shapes, node.input[1])[2:]))
    else:
        if "kernel_shape" not in attrs:
            raise UnsupportedOpError(f"{op} without kernel_shape")
        kernel = list(attrs["kernel_shape"])
    strides = list(attrs.get("strides", [1, 1]))
    dilations = list(attrs.get("dilations", [1, 1]))
    if len(kernel) != 2 or len(strides) != 2 or len(dilations) != 2:
        raise UnsupportedOpError(f"{op}: only two spatial axes have a proved rule")
    auto_pad = attrs.get("auto_pad", b"NOTSET")
    auto_pad = auto_pad.decode() if isinstance(auto_pad, bytes) else auto_pad
    if auto_pad == "NOTSET":
        # ONNX orders pads (top, left, bottom, right) for two axes.
        pads = list(attrs.get("pads", [0, 0, 0, 0]))
    elif auto_pad == "VALID":
        pads = [0, 0, 0, 0]
    elif auto_pad in ("SAME_UPPER", "SAME_LOWER"):
        begin, end = [], []
        for size, k, stride, d in zip(source[2:], kernel, strides, dilations):
            out = -(-size // stride)
            total = max((out - 1) * stride + d * (k - 1) + 1 - size, 0)
            small, large = total // 2, total - total // 2
            begin.append(small if auto_pad == "SAME_UPPER" else large)
            end.append(large if auto_pad == "SAME_UPPER" else small)
        pads = begin + end
    else:
        raise UnsupportedOpError(f"{op} with auto_pad {auto_pad!r}")
    if op == "Conv":
        numbers = kernel + strides + dilations + pads
    elif dilations != [1, 1]:
        raise UnsupportedOpError(f"{op} with dilations has no proved rule")
    elif op == "AveragePool":
        if any(pads) and not attrs.get("count_include_pad", 0):
            raise UnsupportedOpError(
                "AveragePool that leaves the padding out of the count has no proved rule"
            )
        numbers = kernel + strides + pads
    else:
        if any(pads):
            raise UnsupportedOpError("MaxPool with padding has no proved rule")
        numbers = kernel + strides
    return f"{op}:" + ",".join(str(int(v)) for v in numbers)


def _node_text(
    b: qat_graph.GraphBuilder,
    node: onnx.NodeProto,
    shapes: Dict[str, Sequence[Union[int, str]]],
) -> List[str]:
    """The operator word and the tensor operands of ``node`` in the library's
    text format. Attributes and constant operands are folded into the word."""
    if node.domain not in ("", "ai.onnx") or node.op_type not in SUPPORTED_OPS:
        raise UnsupportedOpError(
            f"no proved gradient rule for {node.domain or 'ai.onnx'}::{node.op_type}"
        )
    if len(node.output) != 1:
        raise UnsupportedOpError(f"{node.op_type} with {len(node.output)} outputs")
    op = node.op_type
    operands = list(node.input)
    if op == "Transpose":
        # The proved Transpose swaps the last two axes. Without a perm ONNX
        # reverses all of them, which is the same thing for a matrix only.
        perm = _attrs(node, ["perm"]).get("perm")
        if perm is None:
            if len(_static(shapes, operands[0])) != 2:
                raise UnsupportedOpError(
                    "Transpose without perm of a value that is not a matrix"
                )
        elif list(perm) != [1, 0]:
            op = "Transpose:" + ",".join(str(int(a)) for a in perm)
    elif op == "Gemm":
        attrs = _attrs(node, ["alpha", "beta", "transA", "transB"])
        if attrs.get("alpha", 1.0) != 1.0 or attrs.get("beta", 1.0) != 1.0:
            raise UnsupportedOpError(
                "Gemm with alpha or beta other than 1 has no proved rule"
            )
        flags = ("tA" if attrs.get("transA", 0) else "") + (
            "tB" if attrs.get("transB", 0) else ""
        )
        op = f"Gemm:{flags}" if flags else "Gemm"
    elif op == "Expand":
        _attrs(node, [])
        source = _static(shapes, operands[0])
        requested = _constant_ints(b, operands[1], "Expand's shape")
        try:
            target = np.broadcast_shapes(tuple(source), tuple(requested))
        except ValueError as error:
            raise UnsupportedOpError(f"Expand: {error}") from error
        op = "Expand:" + ",".join(str(d) for d in target)
        operands = operands[:1]
    elif op in ("ReduceSum", "ReduceMean"):
        attrs = _attrs(node, ["keepdims", "noop_with_empty_axes", "axes"])
        rank = len(_static(shapes, operands[0]))
        if len(operands) > 1 and operands[1]:
            axes = _constant_ints(b, operands[1], f"{op}'s axes")
        else:
            axes = [int(a) for a in attrs.get("axes", [])]
        if not axes:
            if attrs.get("noop_with_empty_axes", 0):
                raise UnsupportedOpError(f"{op} as a no-op has no proved rule")
            axes = list(range(rank))
        axes = _axes(axes, rank, op)
        op = f"{op}:{int(bool(attrs.get('keepdims', 1)))}," + ",".join(map(str, axes))
        operands = operands[:1]
    elif op == "GlobalAveragePool":
        _attrs(node, [])
        rank = len(_static(shapes, operands[0]))
        if rank < 3:
            raise UnsupportedOpError("GlobalAveragePool of a value of rank below 3")
        # Its definition: the mean over the spatial axes, which are kept.
        op = "ReduceMean:1," + ",".join(map(str, range(2, rank)))
    elif op in ("Squeeze", "Unsqueeze"):
        attrs = _attrs(node, ["axes"])
        rank = len(_static(shapes, operands[0]))
        if len(operands) > 1 and operands[1]:
            axes = _constant_ints(b, operands[1], f"{op}'s axes")
        elif "axes" in attrs:
            axes = [int(a) for a in attrs["axes"]]
        else:
            raise UnsupportedOpError(f"{op} without axes has no proved rule")
        axes = _axes(axes, rank + len(axes) if op == "Unsqueeze" else rank, op)
        op = f"{op}:" + ",".join(map(str, axes))
        operands = operands[:1]
    elif op in ("Softmax", "LogSoftmax"):
        # Along one axis, as from opset 13 on (before that the op flattened).
        attrs = _attrs(node, ["axis"])
        rank = len(_static(shapes, operands[0]))
        (axis,) = _axes([int(attrs.get("axis", -1))], rank, op)
        op = f"{op}:{axis}"
    elif op == "LayerNormalization":
        attrs = _attrs(node, ["axis", "epsilon", "stash_type"])
        rank = len(_static(shapes, operands[0]))
        (axis,) = _axes([int(attrs.get("axis", -1))], rank, op)
        op = f"{op}:{axis},{float(attrs.get('epsilon', 1e-5))!r}"
    elif op == "InstanceNormalization":
        attrs = _attrs(node, ["epsilon"])
        op = f"{op}:{float(attrs.get('epsilon', 1e-5))!r}"
    elif op == "Reshape":
        attrs = _attrs(node, ["allowzero"])
        source = _static(shapes, operands[0])
        requested = _constant_ints(b, operands[1], "Reshape's shape")
        if attrs.get("allowzero", 0):
            raise UnsupportedOpError("Reshape with allowzero has no proved rule")
        target = [
            source[i] if d == 0 and i < len(source) else d
            for i, d in enumerate(requested)
        ]
        if target.count(-1) == 1:
            rest = int(np.prod([d for d in target if d != -1], dtype=np.int64))
            total = int(np.prod(source, dtype=np.int64))
            if rest == 0 or total % rest:
                raise UnsupportedOpError(f"Reshape of {source} to {requested}")
            target[target.index(-1)] = total // rest
        if any(d < 0 for d in target):
            raise UnsupportedOpError(f"Reshape of {source} to {requested}")
        op = "Reshape:" + ",".join(map(str, target))
        operands = operands[:1]
    elif op == "Flatten":
        attrs = _attrs(node, ["axis"])
        source = _static(shapes, operands[0])
        axis = int(attrs.get("axis", 1))
        axis = axis + len(source) if axis < 0 else axis
        head = int(np.prod(source[:axis], dtype=np.int64))
        tail = int(np.prod(source[axis:], dtype=np.int64))
        op = f"Reshape:{head},{tail}"
    elif op in ("Conv", "AveragePool", "MaxPool"):
        op = _window_text(node, shapes)
    elif op == "BatchNormalization":
        attrs = _attrs(node, ["epsilon", "momentum", "training_mode"])
        if attrs.get("training_mode", 0):
            raise UnsupportedOpError(
                "BatchNormalization in training mode has no proved rule"
            )
        op = f"{op}:{float(attrs.get('epsilon', 1e-5))!r}"
    else:
        _attrs(node, [])
    return [op] + operands


def _int64(b: qat_graph.GraphBuilder, values: Sequence[Union[int, str]]) -> str:
    """An int64 initializer of ``b`` holding ``values`` (a shape, or axes)."""
    name = b.name("proved_ints")
    b.initializer.append(
        onnx.numpy_helper.from_array(
            np.asarray([int(v) for v in values], dtype=np.int64), name
        )
    )
    return name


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
    inputs (and of the operand of an ``Expand`` or ``ReduceSum``; their shape
    and axes operands must be initializers of ``b``), ``grad_outputs`` is ``{forward tensor: tensor holding its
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
    texts = []
    for node in nodes:
        words = _node_text(b, node, shapes)
        texts.append(words)
        for name in words[1:]:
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
    # The counter is only advanced once the library has answered, so a refused
    # slice leaves ``b`` exactly as it was.
    prefix = f"{b._prefix}proved_{b._counter + 1}_"
    lines = [f"prefix {_token(prefix)}"]
    for name in inputs:
        dims = _static(shapes, name)
        lines.append(" ".join(["input", _token(name)] + [str(d) for d in dims]))
    for node, words in zip(nodes, texts):
        lines.append(
            " ".join(
                ["node", _token(node.output[0]), words[0]]
                + [_token(name) for name in words[1:]]
            )
        )
    lines.append(f"output {_token(output)}")

    answer = differentiate_text("\n".join(lines) + "\n", library)

    # Each line defines one tensor from others. They are collected first, so
    # that only what the requested gradients depend on is added to ``b``: the
    # library also emits the adjoints of inputs nobody asked about (and of the
    # constants a rewriting introduced).
    grads: Dict[str, Optional[str]] = {}
    rename: Dict[str, str] = {}
    pending: Dict[str, tuple] = {}

    def src(name: str) -> str:
        return rename.get(name, name)

    for line in answer:
        words = line.split(" ")
        kind = words[0]
        if kind == "seed":
            rename[words[1]] = seed
        elif kind == "shape":
            # What the proof was run for. A caller whose own shape for this
            # tensor differs is describing another graph.
            declared = shapes.get(words[1])
            if declared is not None and [str(d) for d in declared] != words[2:]:
                raise UnsupportedOpError(
                    f"the shape {list(declared)} given for {words[1]!r} does not follow from "
                    f"the slice, which gives [{', '.join(words[2:])}]"
                )
        elif kind == "grad":
            grads[words[1]] = None if words[2] == "-" else src(words[2])
        elif kind == "node":
            reads = [src(name) for name in words[3:]]
            pending[words[1]] = (
                reads,
                lambda w=words, r=reads: _emit_node(b, w[2], r, w[1]),
            )
        elif kind in ("ones", "const"):
            pending[words[1]] = ([], lambda w=words: _emit_constant(b, w))
        elif kind == "maxsel":
            reads = [src(words[2]), src(words[3])]
            pending[words[1]] = (
                reads,
                lambda w=words, r=reads: _emit_maxsel(b, r, w[1]),
            )
        elif kind in ("take", "put"):
            pending[words[1]] = (
                [src(words[2])],
                lambda w=words, r=src(words[2]): _emit_table(b, w, r),
            )
        elif kind in (
            "expand",
            "sumto",
            "rmax",
            "reshape",
            "swaplast",
            "softmax",
            "logsoftmax",
        ):
            pending[words[1]] = (
                [src(words[2])],
                lambda w=words, r=src(words[2]): _emit_shaped(b, w, r),
            )
        elif line:
            raise RuntimeError(f"unexpected line from the proved autograd: {line!r}")

    for target in targets:
        if grads.get(target) is None:
            raise ValueError(
                f"target {target!r} is not reachable from {output!r} through the slice"
            )
    # Nothing can be refused from here on: the names under the prefix are taken.
    b._counter += 1
    needed = set()
    stack = [grads[target] for target in targets]
    while stack:
        name = stack.pop()
        if name in pending and name not in needed:
            needed.add(name)
            stack.extend(pending[name][0])
    for name, (_, emit) in pending.items():  # in the order the library gave
        if name in needed:
            emit()
    return {target: grads[target] for target in targets}


def _emit_node(b: qat_graph.GraphBuilder, op: str, reads: List[str], name: str) -> None:
    if op == "Sign":
        # Not in graph_grad.BACKWARD_OPS; the same value from ops that are:
        # (x > 0) - (x < 0), each comparison cast to a float 0/1.
        zero = b.shared_const(0.0, "proved_zero")
        above = b.op(
            "Cast", [b.op("Greater", [reads[0], zero])], to=onnx.TensorProto.FLOAT
        )
        below = b.op(
            "Cast", [b.op("Less", [reads[0], zero])], to=onnx.TensorProto.FLOAT
        )
        b.nodes.append(onnx.helper.make_node("Sub", [above, below], [name]))
        return
    attrs = {"perm": [1, 0]} if op == "Transpose" else {}
    b.nodes.append(onnx.helper.make_node(op, reads, [name], **attrs))


def _emit_maxsel(b: qat_graph.GraphBuilder, reads: List[str], name: str) -> None:
    """1 where the first tensor equals the maximum held (broadcastably) by the
    second, 0 elsewhere: nothing exceeds a maximum, so "not below it" is
    "equal to it". From the comparison and cast BACKWARD_OPS has."""
    below = b.op("Cast", [b.op("Less", reads)], to=onnx.TensorProto.FLOAT)
    b.nodes.append(
        onnx.helper.make_node("Sub", [b.shared_const(1.0, "proved_one"), below], [name])
    )


def _emit_table(b: qat_graph.GraphBuilder, words: List[str], source: str) -> None:
    """``take NAME SRC N J...`` and ``put NAME SRC N J...`` along the last
    axis, both as a Gather and a 0/1 mask.

    take: entry j of NAME is entry J[j] of SRC, or 0 where J[j] is ``-``.
    put: NAME has N entries, and entry j of SRC is added into entry J[j] --
    which is, for each entry i of NAME, the sum of the entries j of SRC with
    J[j] = i: a Gather of those (padded to the longest such list), a mask over
    the padding, and a ReduceSum.
    """
    kind, name, size = words[0], words[1], int(words[3])
    table = [None if w == "-" else int(w) for w in words[4:] if w]
    if kind == "take":
        indices = np.asarray([0 if i is None else i for i in table], dtype=np.int64)
        mask = np.asarray([0.0 if i is None else 1.0 for i in table], dtype=np.float32)
        if mask.all():
            b.nodes.append(
                onnx.helper.make_node(
                    "Gather", [source, _int64_array(b, indices)], [name], axis=-1
                )
            )
        else:
            taken = b.op(
                "Gather", [source, _int64_array(b, indices)], "proved_take", axis=-1
            )
            b.nodes.append(
                onnx.helper.make_node(
                    "Mul", [taken, b.const(mask, "proved_mask")], [name]
                )
            )
        return
    readers: List[List[int]] = [[] for _ in range(size)]
    for j, i in enumerate(table):
        if i is not None:
            readers[i].append(j)
    width = max([1] + [len(r) for r in readers])
    indices = np.zeros((size, width), dtype=np.int64)
    mask = np.zeros((size, width), dtype=np.float32)
    for i, js in enumerate(readers):
        indices[i, : len(js)] = js
        mask[i, : len(js)] = 1.0
    gathered = b.op("Gather", [source, _int64_array(b, indices)], "proved_put", axis=-1)
    if not mask.all():
        gathered = b.op("Mul", [gathered, b.const(mask, "proved_mask")])
    b.nodes.append(
        onnx.helper.make_node(
            "ReduceSum", [gathered, _int64(b, [-1])], [name], keepdims=0
        )
    )


def _int64_array(b: qat_graph.GraphBuilder, values: np.ndarray) -> str:
    name = b.name("proved_ints")
    b.initializer.append(onnx.numpy_helper.from_array(values, name))
    return name


def _emit_constant(b: qat_graph.GraphBuilder, words: List[str]) -> None:
    if words[0] == "ones":
        b.initializer.append(
            onnx.numpy_helper.from_array(
                np.ones([int(d) for d in words[2:]], dtype=np.float32), words[1]
            )
        )
        return
    # const NAME recip:N | float:TEXT -- a scalar.
    what, _, text = words[2].partition(":")
    if what == "recip":
        value = 1.0 / int(text)
    elif what == "float":
        value = float(text)
    else:
        raise RuntimeError(
            f"unexpected constant from the proved autograd: {words[2]!r}"
        )
    b.initializer.append(
        onnx.numpy_helper.from_array(np.asarray(value, dtype=np.float32), words[1])
    )


def _emit_shaped(b: qat_graph.GraphBuilder, words: List[str], source: str) -> None:
    kind, name = words[0], words[1]
    if kind == "reshape":
        b.nodes.append(
            onnx.helper.make_node("Reshape", [source, _int64(b, words[3:])], [name])
        )
        return
    if kind == "swaplast":
        rank = int(words[3])
        perm = list(range(rank - 2)) + [rank - 1, rank - 2]
        b.nodes.append(onnx.helper.make_node("Transpose", [source], [name], perm=perm))
        return
    if kind in ("softmax", "logsoftmax"):
        op = "Softmax" if kind == "softmax" else "LogSoftmax"
        b.nodes.append(onnx.helper.make_node(op, [source], [name], axis=int(words[3])))
        return
    # expand / sumto NAME SRC P D... / F-or-E...
    leading = int(words[3])
    bar = words.index("/")
    small = [int(d) for d in words[4:bar]]
    rest = [int(d) for d in words[bar + 1 :]]
    if kind == "expand":
        # SRC has shape D; the result has shape F = (P new axes) ++ E, and
        # axis i of D is repeated where D[i] is 1 and E[i] is not. A broadcast
        # is a multiplication by ones, as in graph_grad (Expand is not in
        # BACKWARD_OPS): the constant has the repeated axes only.
        full = rest
        aligned = full[leading:]
        ones = full[:leading] + [
            e if d == 1 and e != 1 else 1 for d, e in zip(small, aligned)
        ]
        if leading:
            source = b.op(
                "Reshape", [source, _int64(b, [1] * leading + small)], "proved_lead"
            )
        if all(d == 1 for d in ones):
            b.nodes.append(onnx.helper.make_node("Identity", [source], [name]))
        else:
            constant = b.const(np.ones(ones, dtype=np.float32), "proved_ones")
            b.nodes.append(onnx.helper.make_node("Mul", [source, constant], [name]))
        return
    # sumto: SRC has shape (P leading axes) ++ E; sum over the leading axes
    # and over each axis where D is 1 and E is not, keeping those, then drop
    # the leading ones.
    axes = list(range(leading)) + [
        leading + i for i, (d, e) in enumerate(zip(small, rest)) if d == 1 and e != 1
    ]
    if kind == "rmax":
        # Only reached for a maximum the caller's graph does not already hold.
        b.nodes.append(
            onnx.helper.make_node("ReduceMax", [source], [name], axes=axes, keepdims=1)
            if axes
            else onnx.helper.make_node("Identity", [source], [name])
        )
        return
    if not axes:
        b.nodes.append(onnx.helper.make_node("Identity", [source], [name]))
    elif not leading:
        b.nodes.append(
            onnx.helper.make_node(
                "ReduceSum", [source, _int64(b, axes)], [name], keepdims=1
            )
        )
    else:
        summed = b.op("ReduceSum", [source, _int64(b, axes)], "proved_sum", keepdims=1)
        b.nodes.append(
            onnx.helper.make_node("Reshape", [summed, _int64(b, small)], [name])
        )


def try_build_backward(
    b: qat_graph.GraphBuilder,
    nodes: Sequence[onnx.NodeProto],
    shapes: Dict[str, Sequence[Union[int, str]]],
    grad_outputs: Dict[str, str],
    targets: Sequence[str],
) -> Optional[Dict[str, str]]:
    """What :func:`onnxsim.graph_grad.build_backward` asks first.

    With ``ONNXSIM_PROVED_AUTOGRAD`` unset this returns ``None`` and nothing
    changes. With it set, the slice goes to the proved implementation; a slice
    it refuses (an op without a proved rule, a symbolic shape, several seeds,
    a target that is not an input of the slice) returns ``None`` with ``b``
    untouched, and the caller falls back to the hand-written rules -- unless
    ``ONNXSIM_PROVED_AUTOGRAD_STRICT`` is set, in which case the refusal is
    raised. A library that is configured but cannot be loaded is an error
    either way.
    """
    global last_refusal
    if not os.environ.get(ENV_VAR):
        return None
    try:
        result = build_backward_proved(b, nodes, shapes, grad_outputs, targets)
    except ValueError as error:  # UnsupportedOpError is one
        if os.environ.get(ENV_STRICT, "0") not in ("", "0"):
            raise
        engine_counts["handwritten"] += 1
        last_refusal = str(error)
        return None
    engine_counts["proved"] += 1
    return result
