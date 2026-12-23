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

**Scope.** The table in ``docs/proved-grad.md``, which is nearly everything
:mod:`onnxsim.graph_grad` has a rule for. A slice outside it is refused
(:class:`~onnxsim.graph_grad.UnsupportedOpError`), never approximated.
Tensors are float32, and ``Softmax`` is read as from opset 13 on.

Most operators are rewritten before they reach the proof, and the rewriting
is part of the model, not of what is proved: a broadcasting operand becomes an
``Expand`` of that operand, a normalization the means and division it is
defined by, a convolution a read through the table of its windows and a
matrix product, a slice or a pad an index table. The gradient may read such
an intermediate value; it is then emitted as a node of its own.

**Who calls this.** :func:`onnxsim.graph_grad.build_backward`, through
:func:`try_build_backward`, whenever the proved implementation is in use
(:func:`enabled`): the Linux wheels ship the library and use it by default,
``ONNXSIM_PROVED_AUTOGRAD`` names another one or (``0``) switches it off.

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
import sys
import threading
import warnings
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
        "Cast",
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
        "Abs",
        "Erf",
        "Softplus",
        "LeakyRelu",
        "Elu",
        "PRelu",
        "Max",
        "Min",
        "Clip",
        "ReduceMax",
        "ReduceMin",
        "Where",
        "Dropout",
        "Slice",
        "Pad",
        "Gather",
        "Concat",
        "Split",
        "DepthToSpace",
        "QuantizeLinear",
        "DequantizeLinear",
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
#: Every reason the proved implementation declined a slice, with its count.
refusal_counts: Dict[str, int] = {}


#: Operators whose result is a boolean. They take part in a slice only as
#: the condition of a ``Where``.
_BOOLEAN_OPS = frozenset(
    {
        "Greater",
        "Less",
        "GreaterOrEqual",
        "LessOrEqual",
        "Equal",
        "Not",
        "And",
        "Or",
        "Xor",
        "IsNaN",
        "IsInf",
    }
)


class ProvedAutogradUnavailable(RuntimeError):
    """The proved autograd's shared library is not configured or cannot be
    loaded."""


_libraries: Dict[str, ctypes.CDLL] = {}
_lock = threading.Lock()


def _packaged_name(platform: str) -> str:
    """The file name of the library inside the package, as that platform's
    loader expects it."""
    if platform.startswith("win") or platform == "cygwin":
        return "onnx_autograd.dll"
    if platform == "darwin":
        return "libonnx_autograd.dylib"
    # Linux, and Emscripten (Pyodide), where it is a side module.
    return "libonnx_autograd.so"


#: Where a wheel that ships the library keeps it (see
#: scripts/build_proved_autograd.sh and docs/proved-grad.md, "Platforms").
PACKAGED_LIBRARY = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), _packaged_name(sys.platform)
)

_OFF = ("0", "off", "false", "no")

#: The packaged library, once it has turned out not to load here (see
#: :func:`try_build_backward`): it is then not in use for the rest of the
#: process.
_unloadable: set = set()


def library_path() -> Optional[str]:
    """The library the proved implementation would be loaded from, or
    ``None`` when it is not in use.

    ``ONNXSIM_PROVED_AUTOGRAD`` decides: a path names the library; ``0`` (or
    ``off``) turns the proved implementation off; unset, the library shipped
    inside the package is used when there is one.
    """
    configured = os.environ.get(ENV_VAR)
    if configured is not None and configured.strip().lower() in _OFF:
        return None
    if configured:
        return configured
    if PACKAGED_LIBRARY in _unloadable or not os.path.exists(PACKAGED_LIBRARY):
        return None
    return PACKAGED_LIBRARY


def enabled() -> bool:
    """Whether :func:`onnxsim.graph_grad.build_backward` asks the proved
    implementation first."""
    return library_path() is not None


def _load(library: Optional[str]) -> ctypes.CDLL:
    path = library or library_path()
    if not path:
        raise ProvedAutogradUnavailable(
            f"no proved autograd library: this build does not ship one, and {ENV_VAR} "
            "names none (see onnxsim.proved_grad's docstring for how to build it)"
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


def _shape(
    shapes: Dict[str, Sequence[Union[int, str]]], name: str
) -> List[Union[int, str]]:
    """The shape of ``name``, where a dimension is a number or -- a size only
    known when the graph runs -- a word: a symbol, or a product such as
    ``8*s0*s1``. For what only needs the rank, or passes shapes on; what
    computes with a size asks :func:`_static`."""
    if name not in shapes or shapes[name] is None:
        raise UnsupportedOpError(f"no static shape for {name!r}")
    return list(shapes[name])


def _mono(d: Union[int, str]):
    """A dimension as (coefficient, sorted symbols)."""
    if isinstance(d, (int, np.integer)):
        return (int(d), ())
    coefficient, symbols = 1, []
    for part in str(d).split("*"):
        if part.isdigit():
            coefficient *= int(part)
        else:
            symbols.append(part)
    return (coefficient, tuple(sorted(symbols)))


def _dim(m) -> Union[int, str]:
    """The dimension a monomial is: a number, or its text."""
    coefficient, symbols = m
    if not symbols:
        return coefficient
    return "*".join(([str(coefficient)] if coefficient != 1 else []) + list(symbols))


def _word(text: str) -> Union[int, str]:
    """A dimension as the library printed it."""
    return int(text) if text.isdigit() else _dim(_mono(text))


def _count(dims: Sequence[Union[int, str]]):
    """The number of entries of a shape, as a monomial."""
    coefficient, symbols = 1, []
    for d in dims:
        c, s = _mono(d)
        coefficient *= c
        symbols.extend(s)
    return (coefficient, tuple(sorted(symbols)))


def _divide(total, part):
    """``total / part`` for monomials, or ``None`` when it is not one."""
    symbols = list(total[1])
    for symbol in part[1]:
        if symbol not in symbols:
            return None
        symbols.remove(symbol)
    if part[0] == 0 or total[0] % part[0]:
        return None
    return (total[0] // part[0], tuple(symbols))


def _numbers(dims: Sequence[Union[int, str]]) -> bool:
    return all(isinstance(d, (int, np.integer)) for d in dims)


def _table(
    source: Sequence[Union[int, str]], touched: Sequence[int], what: str, make
) -> str:
    """The ``Index`` operator for an op that moves entries around.

    ``make(positions, shift)`` applies the op to the tensor of positions of a
    source of that shape, with its axes counted from ``shift``. When the
    leading axes are symbolic (a batch) and the op leaves them alone
    (``touched`` are the axes it works on), the table is that of one entry of
    the batch and the leading axes are kept (``Index:K|...``)."""
    keep = 0
    for i, d in enumerate(source):
        if not isinstance(d, (int, np.integer)):
            keep = i + 1
    if keep == 0:
        return _index_word(make(_positions(source), 0))
    if any(axis < keep for axis in touched):
        raise UnsupportedOpError(f"{what} along a symbolic axis of {list(source)}")
    return _index_word(make(_positions(source[keep:]), keep), keep)


def _axes(axes: Sequence[int], rank: int, what: str) -> List[int]:
    """``axes`` counted from 0, sorted, checked against ``rank``."""
    normalized = sorted({a + rank if a < 0 else a for a in axes})
    if len(normalized) != len(axes) or any(a < 0 or a >= rank for a in normalized):
        raise UnsupportedOpError(f"{what}: axes {list(axes)} do not fit rank {rank}")
    return normalized


def _positions(shape: Sequence[int]) -> np.ndarray:
    """The row-major position of every entry of a tensor of that shape, as a
    tensor of that shape. Applying numpy's own slice, pad, take or transpose
    to it gives, for each entry of the result, the entry of the source it
    reads -- which is the index table the proved ``take`` instruction needs."""
    return np.arange(int(np.prod(shape, dtype=np.int64)), dtype=np.int64).reshape(shape)


def _index_word(table: np.ndarray, keep: int = 0) -> str:
    """The ``Index`` operator: the shape of the result, and for each of its
    entries the position read (``-`` for none, where the table holds -1).
    With ``keep``, the table is over the axes after the first ``keep``."""
    dims = ",".join(str(d) for d in table.shape)
    entries = ",".join("-" if v < 0 else str(v) for v in table.reshape(-1).tolist())
    if keep:
        return f"Index:{keep}|{dims}|{entries}"
    return f"Index:{dims}|{entries}"


def _axes_any(axes: Sequence[int], rank: int, what: str) -> List[int]:
    """``axes`` counted from 0, in the order given."""
    normalized = [a + rank if a < 0 else a for a in axes]
    if len(set(normalized)) != len(normalized) or any(
        a < 0 or a >= rank for a in normalized
    ):
        raise UnsupportedOpError(f"{what}: axes {list(axes)} do not fit rank {rank}")
    return normalized


def _constant_array(b: qat_graph.GraphBuilder, name: str, what: str) -> np.ndarray:
    for initializer in b.initializer:
        if initializer.name == name:
            return onnx.numpy_helper.to_array(initializer)
    raise UnsupportedOpError(f"{what} {name!r} is not a constant of the builder")


def _translate(
    b: qat_graph.GraphBuilder,
    node: onnx.NodeProto,
    shapes: Dict[str, Sequence[Union[int, str]]],
    fresh,
    prelude: List,
) -> List[tuple]:
    """``node`` as lines of the library's text format: ``(name, operator word,
    operands)`` each. Most nodes are one line. ``fresh()`` names a tensor the
    caller's graph does not have; ``prelude`` collects the nodes that have to
    be added to ``b`` for the gradient to be usable, ``shapes`` their shapes.
    """
    op = node.op_type
    if node.domain in ("", "ai.onnx") and op in _BOOLEAN_OPS:
        # A boolean, read by a Where (or another of these) only: nothing to
        # differentiate, and no float operator can read it.
        return []
    if node.domain in ("", "ai.onnx") and op == "Constant":
        # A tensor like any other the slice reads from outside; only its
        # shape matters here.
        for attribute in node.attribute:
            if attribute.name == "value":
                shapes[node.output[0]] = list(attribute.t.dims)
            elif attribute.name in ("value_float", "value_int"):
                shapes[node.output[0]] = []
            elif attribute.name in ("value_floats", "value_ints"):
                shapes[node.output[0]] = [
                    len(onnx.helper.get_attribute_value(attribute))
                ]
        return []
    if node.domain not in ("", "ai.onnx") or op not in SUPPORTED_OPS:
        raise UnsupportedOpError(
            f"no proved gradient rule for {node.domain or 'ai.onnx'}::{op}"
        )
    if op == "Dropout":
        # In inference mode an identity; the optional mask is not a float.
        _attrs(node, ["seed"])
        if len(node.input) > 2 and node.input[2]:
            flag = _constant_array(b, node.input[2], "Dropout's training_mode")
            if flag.dtype.kind != "b" or flag.size != 1 or bool(flag.reshape(-1)[0]):
                raise UnsupportedOpError("Dropout in training mode has no proved rule")
        return [(node.output[0], "Identity", [node.input[0]])]
    if op == "Where":
        # The library takes the condition as a tensor of 0 and 1.
        _attrs(node, [])
        condition = fresh(real=True)
        shapes[condition] = shapes.get(node.input[0])
        if shapes[condition] is None:
            raise UnsupportedOpError(f"no static shape for {node.input[0]!r}")
        prelude.append(
            onnx.helper.make_node(
                "Cast", [node.input[0]], [condition], to=onnx.TensorProto.FLOAT
            )
        )
        return [(node.output[0], "Where", [condition, node.input[1], node.input[2]])]
    if op == "Concat":
        attrs = _attrs(node, ["axis"])
        sources = [_shape(shapes, name) for name in node.input]
        (axis,) = _axes([int(attrs["axis"])], len(sources[0]), op)
        # Leading symbolic axes (a batch) are kept; the operands must agree
        # on them, and the tables are those of one entry of the batch.
        keep = max(
            [0]
            + [
                i + 1
                for shape in sources
                for i, d in enumerate(shape)
                if not isinstance(d, int)
            ]
        )
        if keep and (
            axis < keep or any(shape[:keep] != sources[0][:keep] for shape in sources)
        ):
            raise UnsupportedOpError(
                f"Concat along or across a symbolic axis of {sources}"
            )
        sources = [shape[keep:] for shape in sources]
        # Each operand lands in its own stretch of the result and reads
        # nothing elsewhere; the result is the sum of those.
        lines = []
        for k, name in enumerate(node.input):
            parts = [
                _positions(shape) if j == k else np.full(shape, -1, dtype=np.int64)
                for j, shape in enumerate(sources)
            ]
            lines.append(
                (
                    fresh(),
                    _index_word(np.concatenate(parts, axis=axis - keep), keep),
                    [name],
                )
            )
        total = lines[0][0]
        pieces = list(lines)
        for piece in pieces[1:]:
            added = fresh()
            lines.append((added, "Add", [total, piece[0]]))
            total = added
        lines[-1] = (node.output[0],) + lines[-1][1:]
        return lines
    if op == "Split":
        attrs = _attrs(node, ["axis", "split", "num_outputs"])
        source = _shape(shapes, node.input[0])
        (axis,) = _axes([int(attrs.get("axis", 0))], len(source), op)
        keep = max(
            [0] + [i + 1 for i, d in enumerate(source) if not isinstance(d, int)]
        )
        if axis < keep:
            raise UnsupportedOpError(f"Split along a symbolic axis of {source}")
        source = source[keep:]
        axis -= keep
        if len(node.input) > 1 and node.input[1]:
            sizes = _constant_ints(b, node.input[1], "Split's sizes")
        elif "split" in attrs:
            sizes = [int(v) for v in attrs["split"]]
        else:
            count = int(attrs.get("num_outputs", len(node.output)))
            size = -(-source[axis] // count)
            sizes = [size] * (count - 1) + [source[axis] - size * (count - 1)]
        if (
            sum(sizes) != source[axis]
            or len(sizes) != len(node.output)
            or min(sizes) < 0
        ):
            raise UnsupportedOpError(f"Split of {source} into {sizes}")
        pieces = np.split(_positions(source), np.cumsum(sizes)[:-1], axis=axis)
        return [
            (name, _index_word(piece, keep), [node.input[0]])
            for name, piece in zip(node.output, pieces)
            if name
        ]
    if op in ("QuantizeLinear", "DequantizeLinear"):
        # The straight-through convention of graph_grad, kept as it is: the
        # pair is differentiated as the identity on its first operand. This is
        # a training convention, not the derivative (which is zero almost
        # everywhere for the rounding), and the proof says nothing about it.
        _attrs(node, ["axis", "saturate", "block_size", "output_dtype"])
        return [(node.output[0], "Identity", [node.input[0]])]
    if op == "Cast":
        # Between float types the value is the same number (the library has
        # it as a multiplication by the constant 1), and the gradient is cast
        # back. As in graph_grad: the operand is taken to be the builder's
        # float32, which cannot be checked for a Cast to float32 itself.
        to = _attrs(node, ["to", "saturate"]).get("to")
        if to not in _FLOAT_TYPES or to == onnx.TensorProto.FLOAT:
            raise UnsupportedOpError(
                f"Cast to {to} is not differentiated (node {node.output[0]!r}): only a Cast "
                "to a float type other than float32 is"
            )
        return [(node.output[0], f"Cast:{onnx.TensorProto.FLOAT}", [node.input[0]])]
    if op == "Gather" and not _is_constant(b, node.input[1]):
        return _gather_lines(node, shapes, fresh, prelude)
    if (
        op in ("Conv", "AveragePool", "MaxPool")
        and len(_shape(shapes, node.input[0])) > 4
    ):
        return _window_lines(b, node, shapes, fresh, prelude)
    words = _node_text(b, node, shapes)
    return [(node.output[0], words[0], words[1:])]


_FLOAT_TYPES = (
    onnx.TensorProto.FLOAT,
    onnx.TensorProto.DOUBLE,
    onnx.TensorProto.FLOAT16,
    onnx.TensorProto.BFLOAT16,
)


def _is_constant(b, name: str) -> bool:
    return any(initializer.name == name for initializer in b.initializer)


def _float(name: str, values: np.ndarray) -> onnx.TensorProto:
    return onnx.numpy_helper.from_array(np.asarray(values, dtype=np.float32), name)


def _gather_lines(node, shapes, fresh, prelude) -> List[tuple]:
    """``Gather`` with indices only known when the graph runs (an embedding
    lookup), as a matrix product: entry ``l`` of the result along the axis is
    row ``indices[l]`` of the data, which is ``onehot @ data`` with
    ``onehot[l, n] = 1`` where ``indices[l]`` is ``n``. The library
    differentiates the product; its adjoint is the scatter-add a repeated
    index needs. The one-hot matrix is built here from the indices, with
    comparisons (the same way graph_grad builds it), and is to the library an
    input like any other.

    Its size is the number of lookups times the whole size of the axis.
    """
    attrs = _attrs(node, ["axis"])
    data = _shape(shapes, node.input[0])
    looked = _shape(shapes, node.input[1])
    (axis,) = _axes([int(attrs.get("axis", 0))], len(data), "Gather")
    size = data[axis]
    if not isinstance(size, int):
        raise UnsupportedOpError(f"Gather along a symbolic axis of {data}")
    if len(looked) > 1:
        raise UnsupportedOpError(
            f"Gather with indices of rank {len(looked)} only known when the graph runs "
            "(rank 0 or 1 has a proved rule)"
        )
    onehot = fresh(real=True)

    def make(op_type, inputs, **attributes):
        name = fresh(real=True)
        prelude.append(onnx.helper.make_node(op_type, inputs, [name], **attributes))
        return name

    def constant(values, dtype=np.float32):
        name = fresh(real=True)
        prelude.append(
            onnx.numpy_helper.from_array(np.asarray(values, dtype=dtype), name)
        )
        return name

    one = constant(1.0)
    places = constant(np.arange(size).reshape(1, size))
    column = make(
        "Reshape",
        [
            make("Cast", [node.input[1]], to=onnx.TensorProto.FLOAT),
            constant([-1, 1], np.int64),
        ],
    )

    def equal(value):
        above = make(
            "Cast", [make("Greater", [value, places])], to=onnx.TensorProto.FLOAT
        )
        below = make("Cast", [make("Less", [value, places])], to=onnx.TensorProto.FLOAT)
        return make("Mul", [make("Sub", [one, above]), make("Sub", [one, below])])

    # A negative index counts from the end: it is ``n`` where index + size is.
    wrapped = make("Add", [column, constant(float(size))])
    prelude.append(
        onnx.helper.make_node("Add", [equal(column), equal(wrapped)], [onehot])
    )
    count = looked[0] if looked else 1
    shapes[onehot] = [count, size]
    before, after = data[:axis], data[axis + 1 :]
    flat, product = fresh(), fresh()
    result = before + ([count] if looked else []) + after
    return [
        (
            flat,
            f"Reshape:{_dim(_count(before))},{size},{_dim(_count(after))}",
            [node.input[0]],
        ),
        (product, "MatMul", [onehot, flat]),
        (node.output[0], "Reshape:" + ",".join(map(str, result)), [product]),
    ]


def _window_lines(b, node, shapes, fresh, prelude) -> List[tuple]:
    """``Conv``, ``AveragePool`` and ``MaxPool`` over three or more spatial
    axes, written out in instructions the library has: the windows are read
    with an index table (one row of the table per kernel position, one column
    per output position), and then a convolution is a matrix product with the
    reshaped weight, an average a mean and a maximum a maximum over the
    kernel positions. One and two spatial axes go to the library as they
    are; this is the same construction, with the tables made here.
    """
    op = node.op_type
    allowed = {
        "Conv": ["kernel_shape", "strides", "pads", "auto_pad", "dilations", "group"],
        "AveragePool": [
            "kernel_shape",
            "strides",
            "pads",
            "auto_pad",
            "dilations",
            "ceil_mode",
            "count_include_pad",
        ],
        "MaxPool": [
            "kernel_shape",
            "strides",
            "pads",
            "auto_pad",
            "dilations",
            "ceil_mode",
            "storage_order",
        ],
    }[op]
    attrs = _attrs(node, allowed)
    if len(node.output) != 1:
        raise UnsupportedOpError(f"{op} with {len(node.output)} outputs")
    source = _shape(shapes, node.input[0])
    if not _numbers(source[1:]):
        raise UnsupportedOpError(
            f"{op} over a symbolic channel or spatial size {source} has no proved rule"
        )
    if attrs.get("ceil_mode", 0) or attrs.get("storage_order", 0):
        raise UnsupportedOpError(
            f"{op} with ceil_mode or storage_order has no proved rule"
        )
    batch, channels, spatial = source[0], source[1], source[2:]
    rank = len(spatial)
    if op == "Conv":
        weight = _static(shapes, node.input[1])
        kernel = list(attrs.get("kernel_shape", weight[2:]))
        if len(weight) != rank + 2 or list(weight[2:]) != kernel:
            raise UnsupportedOpError(f"Conv: the weight {weight} does not fit {source}")
    else:
        if "kernel_shape" not in attrs:
            raise UnsupportedOpError(f"{op} without kernel_shape")
        kernel = list(attrs["kernel_shape"])
    strides = list(attrs.get("strides", [1] * rank))
    dilations = list(attrs.get("dilations", [1] * rank))
    if len(kernel) != rank or len(strides) != rank or len(dilations) != rank:
        raise UnsupportedOpError(f"{op}: attributes do not fit {rank} spatial axes")
    extent = [d * (k - 1) + 1 for k, d in zip(kernel, dilations)]
    auto_pad = attrs.get("auto_pad", b"NOTSET")
    auto_pad = auto_pad.decode() if isinstance(auto_pad, bytes) else auto_pad
    if auto_pad == "NOTSET":
        pads = list(attrs.get("pads", [0] * (2 * rank)))
        if len(pads) != 2 * rank or min(pads) < 0:
            raise UnsupportedOpError(f"{op} with pads {pads}")
        begin, end = pads[:rank], pads[rank:]
    elif auto_pad == "VALID":
        begin, end = [0] * rank, [0] * rank
    elif auto_pad in ("SAME_UPPER", "SAME_LOWER"):
        begin, end = [], []
        for size, e, stride in zip(spatial, extent, strides):
            total = max((-(-size // stride) - 1) * stride + e - size, 0)
            small, large = total // 2, total - total // 2
            begin.append(small if auto_pad == "SAME_UPPER" else large)
            end.append(large if auto_pad == "SAME_UPPER" else small)
    else:
        raise UnsupportedOpError(f"{op} with auto_pad {auto_pad!r}")
    padded = np.pad(_positions(spatial), list(zip(begin, end)), constant_values=-1)
    if any(p < e for p, e in zip(padded.shape, extent)):
        raise UnsupportedOpError(f"{op}: the kernel does not fit {source}")
    # windows[p..., k...] is the position output place p reads at kernel place k.
    windows = np.lib.stride_tricks.sliding_window_view(padded, extent)
    windows = windows[
        tuple(slice(None, None, s) for s in strides)
        + tuple(slice(None, None, d) for d in dilations)
    ]
    out = list(windows.shape[:rank])
    places, taps = int(np.prod(out)), int(np.prod(kernel))
    table = np.moveaxis(windows.reshape(places, taps), 0, 1)
    real = table >= 0
    if not real.any(axis=0).all():
        raise UnsupportedOpError("refused: a window lies entirely in the padding")
    read = fresh()
    lines = [(read, _index_word(table, keep=2), [node.input[0]])]
    shaped = "Reshape:" + ",".join(map(str, [batch, "{c}"] + out))

    def constant(values) -> str:
        name = fresh(real=True)
        prelude.append(_float(name, values))
        shapes[name] = list(np.shape(values))
        return name

    if op == "Conv":
        groups = int(attrs.get("group", 1))
        made, per = weight[0], weight[1]
        if groups < 1 or channels % groups or made % groups or per * groups != channels:
            raise UnsupportedOpError(
                "refused: the weight of Conv does not fit its input and group count"
            )
        columns, matrix, product = fresh(), fresh(), fresh()
        lines.append(
            (columns, f"Reshape:{batch},{groups},{per * taps},{places}", [read])
        )
        lines.append(
            (matrix, f"Reshape:{groups},{made // groups},{per * taps}", [node.input[1]])
        )
        lines.append((product, "MatMul", [matrix, columns]))
        if len(node.input) > 2 and node.input[2]:
            if _static(shapes, node.input[2]) != [made]:
                raise UnsupportedOpError("Conv: the bias does not fit the weight")
            plain, bias = fresh(), fresh()
            lines.append((plain, shaped.format(c=made), [product]))
            lines.append(
                (
                    bias,
                    "Reshape:" + ",".join(["1", str(made)] + ["1"] * rank),
                    [node.input[2]],
                )
            )
            lines.append((node.output[0], "Add", [plain, bias]))
        else:
            lines.append((node.output[0], shaped.format(c=made), [product]))
        return lines
    reduced = fresh()
    if op == "MaxPool":
        if real.all():
            lines.append((reduced, "ReduceMax:1,2", [read]))
        else:
            # Padding must never be the maximum: it reads as 0 from the table,
            # and gets the most negative float added instead.
            low = np.where(real, 0.0, np.finfo(np.float32).min).reshape(
                1, 1, taps, places
            )
            lifted = fresh()
            lines.append((lifted, "Add", [read, constant(low)]))
            lines.append((reduced, "ReduceMax:1,2", [lifted]))
    elif attrs.get("count_include_pad", 0) or real.all():
        lines.append((reduced, "ReduceMean:1,2", [read]))
    else:
        # The padded places read as 0, so the sum is right; each output place
        # divides by the number of real places in its window.
        total = fresh()
        lines.append((total, "ReduceSum:1,2", [read]))
        share = (1.0 / real.sum(axis=0)).reshape(1, 1, 1, places)
        lines.append((reduced, "Mul", [total, constant(share)]))
    lines.append((node.output[0], shaped.format(c=channels), [reduced]))
    return lines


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
    source = _shape(shapes, node.input[0])
    if not _numbers(source[1:]):
        # The batch may be symbolic: the tables are those of one sample.
        raise UnsupportedOpError(
            f"{op} over a symbolic channel or spatial size {source} has no proved rule"
        )
    if len(source) not in (3, 4):
        raise UnsupportedOpError(
            f"{op} over {len(source) - 2} spatial axes has no proved rule (one or two have)"
        )
    # One spatial axis is two with a first axis of size 1 (the caller of this
    # function inserts and removes that axis): lift the attributes the same way.
    lifted = len(source) == 3
    if lifted:
        source = source[:2] + [1] + source[2:]
    if attrs.get("ceil_mode", 0) or attrs.get("storage_order", 0):
        raise UnsupportedOpError(
            f"{op} with ceil_mode or storage_order has no proved rule"
        )
    if op == "Conv":
        kernel = list(attrs.get("kernel_shape", _static(shapes, node.input[1])[2:]))
        kernel = [1] + kernel if lifted else kernel
    else:
        if "kernel_shape" not in attrs:
            raise UnsupportedOpError(f"{op} without kernel_shape")
        kernel = ([1] if lifted else []) + list(attrs["kernel_shape"])
    spatial = 1 if lifted else 2
    strides = ([1] if lifted else []) + list(attrs.get("strides", [1] * spatial))
    dilations = ([1] if lifted else []) + list(attrs.get("dilations", [1] * spatial))
    if len(kernel) != 2 or len(strides) != 2 or len(dilations) != 2:
        raise UnsupportedOpError(f"{op}: only two spatial axes have a proved rule")
    auto_pad = attrs.get("auto_pad", b"NOTSET")
    auto_pad = auto_pad.decode() if isinstance(auto_pad, bytes) else auto_pad
    if auto_pad == "NOTSET":
        # ONNX orders pads (top, left, bottom, right) for two axes.
        pads = list(attrs.get("pads", [0] * (2 * spatial)))
        if lifted:
            pads = [0, pads[0], 0, pads[1]]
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
        numbers = kernel + strides + dilations + pads + [int(attrs.get("group", 1))]
    else:
        # ... then the dilations, and whether an average counts the padding.
        numbers = (
            kernel
            + strides
            + pads
            + dilations
            + [int(bool(attrs.get("count_include_pad", 0)))]
        )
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
        # A swap of the last two axes is an instruction of its own; any other
        # permutation is an index table. Without a perm ONNX reverses the axes.
        source = _shape(shapes, operands[0])
        rank = len(source)
        perm = _attrs(node, ["perm"]).get("perm")
        perm = list(range(rank))[::-1] if perm is None else [int(a) for a in perm]
        if sorted(perm) != list(range(rank)):
            raise UnsupportedOpError(
                f"Transpose with perm {perm} of a value of rank {rank}"
            )
        if rank >= 2 and perm == list(range(rank - 2)) + [rank - 1, rank - 2]:
            op = "Transpose" if rank == 2 else "Transpose:" + ",".join(map(str, perm))
        else:
            op = _table(
                source,
                [i for i, a in enumerate(perm) if a != i],
                "Transpose",
                lambda positions, shift: positions.transpose(
                    [a - shift for a in perm[shift:]]
                ),
            )
    elif op in ("Abs", "Erf", "Softplus", "PRelu", "Max", "Min"):
        _attrs(node, [])
        if op in ("Max", "Min") and len(operands) != 2:
            # As in graph_grad: how a tie among three or more is shared is not
            # something to guess.
            raise UnsupportedOpError(
                f"{op} of {len(operands)} operands has no proved rule"
            )
    elif op == "LeakyRelu":
        op = f"LeakyRelu:{float(_attrs(node, ['alpha']).get('alpha', 0.01))!r}"
    elif op == "Elu":
        op = f"Elu:{float(_attrs(node, ['alpha']).get('alpha', 1.0))!r}"
    elif op == "Clip":
        # The bounds are tensors (from opset 11 on); either may be left out.
        _attrs(node, [])
        low = operands[1] if len(operands) > 1 and operands[1] else None
        high = operands[2] if len(operands) > 2 and operands[2] else None
        which = ("lo" if low else "") + ("hi" if high else "")
        op = f"Clip:{which}" if which else "Identity"
        operands = [operands[0]] + [name for name in (low, high) if name]
    elif op == "Slice":
        _attrs(node, [])
        source = _shape(shapes, operands[0])
        starts = _constant_ints(b, operands[1], "Slice's starts")
        ends = _constant_ints(b, operands[2], "Slice's ends")
        axes = (
            _constant_ints(b, operands[3], "Slice's axes")
            if len(operands) > 3 and operands[3]
            else list(range(len(starts)))
        )
        steps = (
            _constant_ints(b, operands[4], "Slice's steps")
            if len(operands) > 4 and operands[4]
            else [1] * len(starts)
        )
        cut = [slice(None)] * len(source)
        sliced = _axes_any(axes, len(source), op)
        for start, end, axis, step in zip(starts, ends, sliced, steps):
            if step == 0:
                raise UnsupportedOpError("Slice with a step of 0")
            # numpy clamps a slice the way ONNX specifies it.
            cut[axis] = slice(start, end, step)
        op = _table(
            source,
            sliced,
            "Slice",
            lambda positions, shift: positions[tuple(cut[shift:])],
        )
        operands = operands[:1]
    elif op == "Pad":
        attrs = _attrs(node, ["mode"])
        source = _static(shapes, operands[0])
        mode = attrs.get("mode", b"constant")
        mode = mode.decode() if isinstance(mode, bytes) else mode
        if mode not in ("constant", "reflect", "edge", "wrap"):
            raise UnsupportedOpError(f"Pad with mode {mode!r}")
        pads = _constant_ints(b, operands[1], "Pad's pads")
        axes = (
            _axes_any(_constant_ints(b, operands[3], "Pad's axes"), len(source), op)
            if len(operands) > 3 and operands[3]
            else list(range(len(source)))
        )
        if len(pads) != 2 * len(axes) or any(v < 0 for v in pads):
            raise UnsupportedOpError(f"Pad with pads {pads}")
        widths = [(0, 0)] * len(source)
        for i, axis in enumerate(axes):
            widths[axis] = (pads[i], pads[i + len(axes)])
        # The padding of the constant mode reads nothing (whatever value it
        # holds, it does not depend on the input); the other modes read the
        # input again.
        if mode == "constant":
            table = np.pad(
                _positions(source), widths, mode="constant", constant_values=-1
            )
        else:
            table = np.pad(_positions(source), widths, mode=mode)
        op = _index_word(table)
        operands = operands[:1]
    elif op == "Gather":
        attrs = _attrs(node, ["axis"])
        source = _shape(shapes, operands[0])
        (axis,) = _axes([int(attrs.get("axis", 0))], len(source), op)
        indices = np.asarray(
            _constant_array(b, operands[1], "Gather's indices"), dtype=np.int64
        )
        size = source[axis]
        if not isinstance(size, int):
            raise UnsupportedOpError(f"Gather along a symbolic axis of {source}")
        if ((indices < -size) | (indices >= size)).any():
            raise UnsupportedOpError("Gather with an index out of range")
        op = _table(
            source,
            [axis],
            "Gather",
            lambda positions, shift: np.take(
                positions, indices % size, axis=axis - shift
            ),
        )
        operands = operands[:1]
    elif op == "DepthToSpace":
        attrs = _attrs(node, ["blocksize", "mode"])
        source = _static(shapes, operands[0])
        block = int(attrs["blocksize"])
        mode = attrs.get("mode", b"DCR")
        mode = mode.decode() if isinstance(mode, bytes) else mode
        if (
            len(source) != 4
            or source[1] % (block * block)
            or mode not in ("DCR", "CRD")
        ):
            raise UnsupportedOpError(
                f"DepthToSpace of {source} with blocksize {block}, mode {mode}"
            )
        n, c, h, w = source
        positions = _positions(source)
        # The two rearrangements, exactly as the ONNX specification writes them.
        if mode == "DCR":
            moved = positions.reshape(n, block, block, c // block**2, h, w).transpose(
                0, 3, 4, 1, 5, 2
            )
        else:
            moved = positions.reshape(n, c // block**2, block, block, h, w).transpose(
                0, 1, 4, 2, 5, 3
            )
        op = _index_word(moved.reshape(n, c // block**2, h * block, w * block))
    elif op == "Gemm":
        attrs = _attrs(node, ["alpha", "beta", "transA", "transB"])
        flags = ("tA" if attrs.get("transA", 0) else "") + (
            "tB" if attrs.get("transB", 0) else ""
        )
        alpha, beta = float(attrs.get("alpha", 1.0)), float(attrs.get("beta", 1.0))
        if alpha != 1.0 or beta != 1.0:
            op = f"Gemm:{flags};{alpha!r};{beta!r}"
        else:
            op = f"Gemm:{flags}" if flags else "Gemm"
    elif op == "Expand":
        _attrs(node, [])
        source = _shape(shapes, operands[0])
        requested = _constant_ints(b, operands[1], "Expand's shape")
        if _numbers(source):
            try:
                target = np.broadcast_shapes(tuple(source), tuple(requested))
            except ValueError as error:
                raise UnsupportedOpError(f"Expand: {error}") from error
        else:
            # The same rule by hand: a symbolic size is kept where 1 is
            # requested, and matches nothing else.
            rank = max(len(source), len(requested))
            padded = [1] * (rank - len(source)) + source
            wanted = [1] * (rank - len(requested)) + requested
            target = []
            for have, want in zip(padded, wanted):
                if want == 1 or have == want:
                    target.append(have)
                elif have == 1:
                    target.append(want)
                else:
                    raise UnsupportedOpError(f"Expand of {source} to {requested}")
        op = "Expand:" + ",".join(str(d) for d in target)
        operands = operands[:1]
    elif op in ("ReduceSum", "ReduceMean", "ReduceMax", "ReduceMin"):
        attrs = _attrs(node, ["keepdims", "noop_with_empty_axes", "axes"])
        rank = len(_shape(shapes, operands[0]))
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
        rank = len(_shape(shapes, operands[0]))
        if rank < 3:
            raise UnsupportedOpError("GlobalAveragePool of a value of rank below 3")
        # Its definition: the mean over the spatial axes, which are kept.
        op = "ReduceMean:1," + ",".join(map(str, range(2, rank)))
    elif op in ("Squeeze", "Unsqueeze"):
        attrs = _attrs(node, ["axes"])
        rank = len(_shape(shapes, operands[0]))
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
        rank = len(_shape(shapes, operands[0]))
        (axis,) = _axes([int(attrs.get("axis", -1))], rank, op)
        op = f"{op}:{axis}"
    elif op == "LayerNormalization":
        attrs = _attrs(node, ["axis", "epsilon", "stash_type"])
        rank = len(_shape(shapes, operands[0]))
        (axis,) = _axes([int(attrs.get("axis", -1))], rank, op)
        op = f"{op}:{axis},{float(attrs.get('epsilon', 1e-5))!r}"
    elif op == "InstanceNormalization":
        attrs = _attrs(node, ["epsilon"])
        op = f"{op}:{float(attrs.get('epsilon', 1e-5))!r}"
    elif op == "Reshape":
        attrs = _attrs(node, ["allowzero"])
        source = _shape(shapes, operands[0])
        requested = _constant_ints(b, operands[1], "Reshape's shape")
        if attrs.get("allowzero", 0):
            raise UnsupportedOpError("Reshape with allowzero has no proved rule")
        target = [
            source[i] if d == 0 and i < len(source) else d
            for i, d in enumerate(requested)
        ]
        if target.count(-1) == 1:
            # The size worked out from the others: a division of monomials.
            inferred = _divide(_count(source), _count([d for d in target if d != -1]))
            if inferred is None:
                raise UnsupportedOpError(f"Reshape of {source} to {requested}")
            target[target.index(-1)] = _dim(inferred)
        if any(isinstance(d, int) and d < 0 for d in target):
            raise UnsupportedOpError(f"Reshape of {source} to {requested}")
        op = "Reshape:" + ",".join(map(str, target))
        operands = operands[:1]
    elif op == "Flatten":
        attrs = _attrs(node, ["axis"])
        source = _shape(shapes, operands[0])
        axis = int(attrs.get("axis", 1))
        axis = axis + len(source) if axis < 0 else axis
        head = _dim(_count(source[:axis]))
        tail = _dim(_count(source[axis:]))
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
    produced = {name for node in nodes for name in node.output if name}
    # One run of the library per seed, and within it one for the targets that
    # are inputs of the slice plus one for each target the slice computes:
    # the gradient against such a tensor is that of the slice with the node
    # computing it taken out, where the tensor is an input.
    runs = []
    for output, seed in grad_outputs.items():
        direct = [t for t in targets if t not in produced]
        if direct:
            runs.append((output, seed, list(nodes), direct))
        for target in targets:
            if target in produced:
                rest = [node for node in nodes if target not in node.output]
                runs.append((output, seed, rest, [target]))
    counter = b._counter
    plans = []
    for output, seed, part, wanted in runs:
        counter += 1
        plans.append(_plan(b, part, shapes, output, seed, wanted, counter, library))
    found: Dict[str, List[str]] = {target: [] for target in targets}
    for grads, _ in plans:
        for target, name in grads.items():
            if name is not None:
                found[target].append(name)
    for target in targets:
        if not found[target]:
            raise ValueError(
                f"target {target!r} is not reachable from "
                f"{sorted(grad_outputs)} through the slice"
            )
    # Nothing can be refused from here on: the names under the prefixes are taken.
    b._counter = counter
    for _, commit in plans:
        commit()
    result = {}
    for target in targets:
        total = found[target][0]
        for name in found[target][1:]:
            total = b.op("Add", [total, name], "proved_sum")
        result[target] = total
    return result


def build_backward_with_rules(
    b: qat_graph.GraphBuilder,
    nodes: Sequence[onnx.NodeProto],
    shapes: Dict[str, Sequence[Union[int, str]]],
    grad_outputs: Dict[str, str],
    targets: Sequence[str],
    rules: Dict[str, object],
    ctx: object,
    library: Optional[str] = None,
) -> Dict[str, str]:
    """:func:`build_backward_proved` for a slice in which some ops have a
    rule of the caller's (``rules``: op type to a ``graph_grad.Rule``, called
    with ``ctx``).

    The slice is cut at those nodes. What is left is differentiated by the
    proved implementation, with each cut node's output as one more input; a
    cut node's own rule turns the gradient of its output into gradients of
    its operands, which are seeds like the caller's. Going through the cut
    nodes last to first, the gradient of each one's output is complete when
    its rule is called: everything after it has been accounted for, by the
    proved part directly or by the seeds later rules left on the way.

    The proof covers the parts between the caller's rules, not those rules.
    Each cut differentiates what is left of the slice again, so the cost grows
    with their number.
    """
    cut = [n for n in nodes if n.domain in ("", "ai.onnx") and n.op_type in rules]
    plain = [n for n in nodes if not any(n is c for c in cut)]
    seeds: Dict[str, List[str]] = {t: [seed] for t, seed in grad_outputs.items()}

    def pull(wanted: Sequence[str]) -> Dict[str, Optional[str]]:
        sums = {}
        for name, parts in seeds.items():
            total = parts[0]
            for part in parts[1:]:
                total = b.op("Add", [total, part], "proved_sum")
            seeds[name] = [total]
            sums[name] = total
        found: Dict[str, Optional[str]] = {}
        for name in wanted:
            try:
                found[name] = build_backward_proved(
                    b, plain, shapes, sums, [name], library
                )[name]
            except UnsupportedOpError:
                raise
            except ValueError:
                found[name] = None  # no seed reaches it
        return found

    for node in reversed(cut):
        if len(node.output) != 1:
            raise UnsupportedOpError(
                f"{node.op_type} has {len(node.output)} outputs; a rule of the caller's is for one"
            )
        gradient = pull([node.output[0]])[node.output[0]]
        if gradient is None:
            continue
        contributions = rules[node.op_type](ctx, node, gradient)
        if len(contributions) != len(node.input):
            raise AssertionError(
                f"the {node.op_type} rule returned {len(contributions)} gradients "
                f"for {len(node.input)} inputs"
            )
        for name, contribution in zip(node.input, contributions):
            if name and contribution is not None:
                seeds.setdefault(name, []).append(contribution)
    result = pull(targets)
    for target in targets:
        if result[target] is None:
            raise ValueError(
                f"target {target!r} is not reachable from "
                f"{sorted(grad_outputs)} through the slice"
            )
    return result


class _Constants:
    """What the translation reads of a builder: its prefix and its constants,
    here with the Constant nodes of the slice added."""

    def __init__(
        self, b: qat_graph.GraphBuilder, nodes: Sequence[onnx.NodeProto]
    ) -> None:
        self._prefix = b._prefix
        self.initializer = list(b.initializer)
        for node in nodes:
            if node.op_type != "Constant" or node.domain not in ("", "ai.onnx"):
                continue
            for attribute in node.attribute:
                value = onnx.helper.get_attribute_value(attribute)
                if attribute.name == "value":
                    tensor = onnx.TensorProto()
                    tensor.CopyFrom(value)
                    tensor.name = node.output[0]
                elif attribute.name in ("value_int", "value_ints"):
                    tensor = onnx.numpy_helper.from_array(
                        np.asarray(value, dtype=np.int64), node.output[0]
                    )
                elif attribute.name in ("value_float", "value_floats"):
                    tensor = onnx.numpy_helper.from_array(
                        np.asarray(value, dtype=np.float32), node.output[0]
                    )
                else:
                    continue
                self.initializer.append(tensor)


def _with_constants(
    b: qat_graph.GraphBuilder, nodes: Sequence[onnx.NodeProto]
) -> "_Constants":
    return _Constants(b, nodes)


def _plan(
    b: qat_graph.GraphBuilder,
    nodes: Sequence[onnx.NodeProto],
    shapes: Dict[str, Sequence[Union[int, str]]],
    output: str,
    seed: str,
    targets: Sequence[str],
    number: int,
    library: Optional[str],
):
    """One run of the library: the gradient of ``output`` (seeded by ``seed``)
    against ``targets``, all inputs of ``nodes``. Returns where each gradient
    lands (``None``: not reachable) and a function that adds the nodes they
    need to ``b``. Until that function is called ``b`` is untouched."""
    # A size only known when the graph runs (a ``str``, ONNX's dim_param)
    # becomes a symbol of the library's text: the same name is the same size.
    # A dimension without a name is a size of its own.
    symbols: Dict[str, str] = {}
    unnamed = [0]

    def normal(d):
        if isinstance(d, (int, np.integer)) and d >= 0:
            return int(d)
        if isinstance(d, str) and d:
            return symbols.setdefault(d, f"s{len(symbols)}")
        unnamed[0] += 1
        return f"u{unnamed[0]}"

    shapes = {
        name: None if dims is None else [normal(d) for d in dims]
        for name, dims in shapes.items()
    }
    # Constants: the builder's initializers and the Constant nodes of the
    # slice, with their shapes where the caller gave none.
    view = _with_constants(b, nodes)
    for initializer in view.initializer:
        shapes.setdefault(initializer.name, list(initializer.dims))
    prelude: List[onnx.NodeProto] = []
    fresh_count = [0]

    def fresh(real: bool = False) -> str:
        # ``?...`` tells the library the tensor is not in the caller's graph;
        # a real one (the cast of a Where's condition) gets a graph name.
        fresh_count[0] += 1
        if real:
            return f"{b._prefix}pvin_{number}_{fresh_count[0]}"
        return f"?{number}_{fresh_count[0]}"

    produced = set()
    inputs: List[str] = []
    texts = []
    for node in nodes:
        for name, word, operands in _translate(view, node, shapes, fresh, prelude):
            texts.append((name, word, operands))
            for operand in operands:
                if operand not in produced and operand not in inputs:
                    inputs.append(operand)
            produced.add(name)
    if output not in produced and output not in inputs:
        inputs.append(output)
    for target in targets:
        if target not in inputs:
            # Not read by what is left of the slice.
            return {t: None for t in targets}, lambda: None

    # Emitted tensors are named PREFIX0, PREFIX1, ...; the Lean side refuses a
    # prefix that some forward name starts with, so the builder's own counter
    # (unique in the graph being built) picks it.
    prefix = f"{b._prefix}proved_{number}_"
    lines = [f"prefix {_token(prefix)}"]
    sizes = _Sizes(b)
    for name in inputs:
        dims = _shape(shapes, name)
        sizes.learn(name, dims)
        lines.append(" ".join(["input", _token(name)] + [str(d) for d in dims]))
    for name, word, operands in texts:
        lines.append(
            " ".join(["node", _token(name), word] + [_token(o) for o in operands])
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
            derived = [_word(w) for w in words[2:]]
            sizes.learn(words[1], derived)
            declared = shapes.get(words[1])
            if (
                declared is not None
                and not any(str(d).startswith("u") for d in declared)
                and [_dim(_mono(d)) for d in declared] != derived
            ):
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
            sizes.need(words)
            pending[words[1]] = ([], lambda w=words: _emit_constant(b, w, sizes))
        elif kind == "maxsel":
            reads = [src(words[2]), src(words[3])]
            pending[words[1]] = (
                reads,
                lambda w=words, r=reads: _emit_maxsel(b, r, w),
            )
        elif kind in ("take", "put"):
            pending[words[1]] = (
                [src(words[2])],
                lambda w=words, r=src(words[2]): _emit_table(b, w, r),
            )
        elif kind in ("scale", "shift"):
            pending[words[1]] = (
                [src(words[2])],
                lambda w=words, r=src(words[2]): b.nodes.append(
                    # ``scale ... cast:T`` is the gradient of a Cast: the
                    # multiplication by 1 the library has, written as the
                    # cast back to the operand's type.
                    onnx.helper.make_node("Cast", [r], [w[1]], to=int(w[3][5:]))
                    if w[3].startswith("cast:")
                    else onnx.helper.make_node(
                        "Mul" if w[0] == "scale" else "Add",
                        [r, b.shared_const(_constant_value(w[3]), "proved_const")],
                        [w[1]],
                    )
                ),
            )
        elif kind == "reshapes":
            # Decided now, while the slice can still be refused.
            bar = words.index("/")
            steps = _reshape_steps(
                [_word(w) for w in words[bar + 1 :]], [_word(w) for w in words[3:bar]]
            )
            pending[words[1]] = (
                [src(words[2])],
                lambda w=words, r=src(words[2]), st=steps: _emit_reshapes(
                    b, st, r, w[1]
                ),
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
            sizes.need(words)
            pending[words[1]] = (
                [src(words[2])],
                lambda w=words, r=src(words[2]): _emit_shaped(b, w, r, sizes),
            )
        elif line:
            raise RuntimeError(f"unexpected line from the proved autograd: {line!r}")

    wanted = {target: grads.get(target) for target in targets}
    sizes.check()

    def commit() -> None:
        for item in prelude:
            if isinstance(item, onnx.TensorProto):
                b.initializer.append(item)
            else:
                b.nodes.append(item)
        # What the wanted gradients depend on, each tensor after the ones it
        # reads (the library lists a value that is read back from a later one
        # before it). An explicit stack: a chain can be as long as the slice.
        done = set()
        opened = set()
        for root in wanted.values():
            stack = [(root, False)]
            while stack:
                name, expanded = stack.pop()
                if name is None or name not in pending or name in done:
                    continue
                if expanded:
                    done.add(name)
                    pending[name][1]()
                elif name in opened:
                    raise RuntimeError(
                        f"the proved autograd defined {name!r} through itself"
                    )
                else:
                    opened.add(name)
                    stack.append((name, True))
                    stack.extend((read, False) for read in pending[name][0])

    return wanted, commit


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
    if op == "Reciprocal":
        b.nodes.append(
            onnx.helper.make_node(
                "Div", [b.shared_const(1.0, "proved_one"), reads[0]], [name]
            )
        )
        return
    if op == "Relu":
        # A Relu the library's rewriting added (the positive part in a Max, a
        # Clip, a LeakyRelu): the input times its own "is positive" mask,
        # which stays inside BACKWARD_OPS.
        zero = b.shared_const(0.0, "proved_zero")
        mask = b.op(
            "Cast", [b.op("Greater", [reads[0], zero])], to=onnx.TensorProto.FLOAT
        )
        b.nodes.append(onnx.helper.make_node("Mul", [reads[0], mask], [name]))
        return
    attrs = {"perm": [1, 0]} if op == "Transpose" else {}
    b.nodes.append(onnx.helper.make_node(op, reads, [name], **attrs))


def _emit_maxsel(b: qat_graph.GraphBuilder, reads: List[str], words: List[str]) -> None:
    """``maxsel NAME SRC MAX P D... / E...``: where SRC equals its maximum
    MAX along the reduced axes, 1 over the number of places it does (so a tie
    shares the adjoint evenly, as graph_grad's own rules have it); 0 elsewhere.

    Nothing exceeds a maximum, so "not below it" is "equal to it": from the
    comparison and cast BACKWARD_OPS has.
    """
    bar = words.index("/")
    small = [_word(d) for d in words[5:bar]]
    full = [_word(d) for d in words[bar + 1 :]]
    axes = [i for i, (d, e) in enumerate(zip(small, full)) if d == 1 and e != 1]
    below = b.op("Cast", [b.op("Less", reads)], to=onnx.TensorProto.FLOAT)
    if not axes:
        b.nodes.append(
            onnx.helper.make_node(
                "Sub", [b.shared_const(1.0, "proved_one"), below], [words[1]]
            )
        )
        return
    equal = b.op("Sub", [b.shared_const(1.0, "proved_one"), below])
    count = b.op("ReduceSum", [equal, _int64(b, axes)], keepdims=1)
    b.nodes.append(onnx.helper.make_node("Div", [equal, count], [words[1]]))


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


class _Sizes:
    """Sizes only known when the graph runs, as tensors.

    The library's answer for a symbolic slice has shapes with symbols in
    them, and three things in it need such a size as a value: a tensor of
    ones (the seed of a broadcast), the count a mean divides by, and nothing
    else. Neither can be an initializer. Both are built from a tensor the
    graph already has with that size along an axis: ``x < x`` is false
    everywhere, so its cast is zeros of the shape of ``x``; summed over the
    other axes and one added, that is a vector of ones as long as the axis.
    Everything here stays inside graph_grad.BACKWARD_OPS (no ``Shape``).
    """

    def __init__(self, b: qat_graph.GraphBuilder) -> None:
        self.b = b
        self.source: Dict[str, tuple] = {}
        self.needed: set = set()
        self.vectors: Dict[str, str] = {}

    def learn(self, name: str, dims: Sequence[Union[int, str]]) -> None:
        """``name`` is a tensor of the graph with shape ``dims``."""
        for axis, d in enumerate(dims):
            if isinstance(d, str) and "*" not in d:
                self.source.setdefault(d, (name, axis, len(dims)))

    def need(self, words: List[str]) -> None:
        """Note the symbols a line will want as values (see ``check``)."""
        kind = words[0]
        if kind == "ones":
            dims = [_word(w) for w in words[2:]]
        elif kind == "const":
            what, _, text = words[2].partition(":")
            dims = [_word(text)] if what == "recip" else []
        elif kind == "expand":
            bar = words.index("/")
            dims = [_word(w) for w in words[bar + 1 :]]
        else:
            return
        for d in dims:
            self.needed.update(_mono(d)[1])

    def check(self) -> None:
        missing = sorted(self.needed - set(self.source))
        if missing:
            raise UnsupportedOpError(
                f"no tensor of the slice has the symbolic size {missing[0]} along an axis of its own"
            )

    def vector(self, symbol: str) -> str:
        """Ones, one for each entry along the axis of that size."""
        if symbol not in self.vectors:
            b = self.b
            name, axis, rank = self.source[symbol]
            zeros = b.op(
                "Cast", [b.op("Less", [name, name])], to=onnx.TensorProto.FLOAT
            )
            others = [a for a in range(rank) if a != axis]
            if others:
                zeros = b.op("ReduceSum", [zeros, _int64(b, others)], keepdims=0)
            self.vectors[symbol] = b.op(
                "Add", [zeros, b.shared_const(1.0, "proved_one")], "proved_size"
            )
        return self.vectors[symbol]

    def line(self, d: str) -> str:
        """Ones along one axis whose size is the monomial ``d``."""
        b = self.b
        coefficient, symbols = _mono(d)
        result = self.vector(symbols[0])
        factors = [self.vector(symbol) for symbol in symbols[1:]]
        if coefficient != 1:
            factors.append(
                b.const(np.ones([coefficient], dtype=np.float32), "proved_ones")
            )
        for factor in factors:
            grid = b.op(
                "Mul",
                [
                    b.op("Reshape", [result, _int64(b, [-1, 1])]),
                    b.op("Reshape", [factor, _int64(b, [1, -1])]),
                ],
            )
            result = b.op("Reshape", [grid, _int64(b, [-1])])
        return result

    def ones(self, dims: Sequence[Union[int, str]], name: Optional[str] = None) -> str:
        """A tensor of ones of shape ``dims``."""
        b = self.b
        rank = len(dims)
        result = b.const(
            np.ones([d if isinstance(d, int) else 1 for d in dims], dtype=np.float32),
            "proved_ones",
        )
        for axis, d in enumerate(dims):
            if isinstance(d, int):
                continue
            along = b.op(
                "Reshape",
                [self.line(d), _int64(b, [1] * axis + [-1] + [1] * (rank - axis - 1))],
            )
            result = b.op("Mul", [result, along])
        if name is None:
            return result
        b.nodes.append(onnx.helper.make_node("Identity", [result], [name]))
        return name

    def reciprocal(self, d: str, name: str) -> None:
        """``1 / d`` as a scalar named ``name``."""
        b = self.b
        coefficient, symbols = _mono(d)
        total = b.shared_const(float(coefficient), "proved_const")
        for symbol in symbols:
            total = b.op(
                "Mul", [total, b.op("ReduceSum", [self.vector(symbol)], keepdims=0)]
            )
        b.nodes.append(
            onnx.helper.make_node(
                "Div", [b.shared_const(1.0, "proved_one"), total], [name]
            )
        )


def _reshape_steps(
    source: List[Union[int, str]], target: List[Union[int, str]]
) -> List[tuple]:
    """How to take a tensor of shape ``source`` to shape ``target`` when
    sizes in them are symbolic: ONNX ``Reshape`` steps (a shape of numbers,
    where 0 copies the size at the same place of the input and one -1 is
    worked out) and ``Transpose`` steps.

    :raises UnsupportedOpError: when it cannot be done without knowing a size.
    """

    def shape_for(src, tgt):
        shape = [d if isinstance(d, int) else None for d in tgt]
        for i, d in enumerate(tgt):
            if shape[i] is None and i < len(src) and src[i] == d:
                shape[i] = 0
        if shape.count(None) > 1:
            return None
        return [-1 if d is None else d for d in shape]

    direct = shape_for(source, target)
    if direct is not None:
        return [("reshape", direct)]
    # Only axes of size 1 come or go (a squeeze, an unsqueeze): move the 1s
    # to the end, where the other sizes can be copied, and back.
    core = [d for d in source if d != 1]
    if core == [d for d in target if d != 1]:
        steps = []
        order = [i for i, d in enumerate(source) if d != 1] + [
            i for i, d in enumerate(source) if d == 1
        ]
        if order != list(range(len(source))):
            steps.append(("transpose", order))
        ones = len(target) - len(core)
        if ones != len(source) - len(core):
            steps.append(("reshape", [0] * len(core) + [1] * ones))
        # Now core ++ [1] * ones; the target has those in another order.
        places = iter(range(len(core)))
        spare = iter(range(len(core), len(target)))
        back = [next(spare) if d == 1 else next(places) for d in target]
        if back != list(range(len(target))):
            steps.append(("transpose", back))
        return steps
    raise UnsupportedOpError(
        f"a reshape of {source} to {target} needs a size that is only known when the graph runs"
    )


def _emit_reshapes(
    b: qat_graph.GraphBuilder, steps: List[tuple], source: str, name: str
) -> None:
    if not steps:
        b.nodes.append(onnx.helper.make_node("Identity", [source], [name]))
        return
    for i, (kind, value) in enumerate(steps):
        out = name if i == len(steps) - 1 else b.name("proved_shape")
        if kind == "reshape":
            b.nodes.append(
                onnx.helper.make_node("Reshape", [source, _int64(b, value)], [out])
            )
        else:
            b.nodes.append(
                onnx.helper.make_node("Transpose", [source], [out], perm=value)
            )
        source = out


def _emit_constant(
    b: qat_graph.GraphBuilder, words: List[str], sizes: "_Sizes"
) -> None:
    if words[0] == "ones":
        dims = [_word(w) for w in words[2:]]
        if not _numbers(dims):
            sizes.ones(dims, words[1])
            return
        b.initializer.append(
            onnx.numpy_helper.from_array(
                np.ones([int(d) for d in words[2:]], dtype=np.float32), words[1]
            )
        )
        return
    what, _, text = words[2].partition(":")
    if what == "recip" and not text.isdigit():
        sizes.reciprocal(_word(text), words[1])
        return
    b.initializer.append(
        onnx.numpy_helper.from_array(
            np.asarray(_constant_value(words[2]), dtype=np.float32), words[1]
        )
    )


def _constant_value(text: str) -> float:
    """``recip:N`` is 1/N and ``float:TEXT`` the number TEXT."""
    what, _, number = text.partition(":")
    if what == "recip":
        return 1.0 / int(number)
    if what == "float":
        return float(number)
    raise RuntimeError(f"unexpected constant from the proved autograd: {text!r}")


def _emit_shaped(
    b: qat_graph.GraphBuilder, words: List[str], source: str, sizes: "_Sizes"
) -> None:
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
    small = [_word(d) for d in words[4:bar]]
    rest = [_word(d) for d in words[bar + 1 :]]
    symbolic = not (_numbers(small) and _numbers(rest))
    if kind == "expand" and symbolic:
        # As below, with the ones built from the sizes at run time. They have
        # the rank of the result, so the new leading axes come with the
        # multiplication and no Reshape has to be told a size.
        ones = rest[:leading] + [
            e if d == 1 and e != 1 else 1 for d, e in zip(small, rest[leading:])
        ]
        if not leading and all(d == 1 for d in ones):
            b.nodes.append(onnx.helper.make_node("Identity", [source], [name]))
        else:
            b.nodes.append(
                onnx.helper.make_node("Mul", [source, sizes.ones(ones)], [name])
            )
        return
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
    if leading and symbolic:
        # The leading axes are summed away rather than reshaped away.
        kept = [a for a in axes if a >= leading]
        if kept:
            source = b.op(
                "ReduceSum", [source, _int64(b, kept)], "proved_sum", keepdims=1
            )
        b.nodes.append(
            onnx.helper.make_node(
                "ReduceSum",
                [source, _int64(b, list(range(leading)))],
                [name],
                keepdims=0,
            )
        )
    elif not axes:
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
    rules: Optional[Dict[str, object]] = None,
    ctx: object = None,
) -> Optional[Dict[str, str]]:
    """What :func:`onnxsim.graph_grad.build_backward` asks first.

    ``rules`` are the caller's own rules for ops of the slice (those
    registered with ``graph_grad.register_gradient``): the slice is cut at
    them (:func:`build_backward_with_rules`). A refusal is then raised, not
    returned: the rules have written to ``b`` by the time it is known.

    Where the proved implementation is not in use (:func:`enabled`) this
    returns ``None`` and nothing changes. Otherwise the slice goes to it; a slice
    it refuses (an op without a proved rule, a symbolic shape, several seeds,
    a target that is not an input of the slice) returns ``None`` with ``b``
    untouched, and the caller falls back to the hand-written rules -- unless
    ``ONNXSIM_PROVED_AUTOGRAD_STRICT`` is set, in which case the refusal is
    raised. A library that ``ONNXSIM_PROVED_AUTOGRAD`` names but that cannot
    be loaded is an error either way. The one shipped in the package is
    different: nobody asked for it, so if this machine cannot load it (a
    platform the build was never run on) that is a warning, once, and the
    hand-written rules from then on -- again unless the strict variable is
    set.
    """
    global last_refusal
    if not enabled():
        return None
    try:
        if rules:
            _load(None)
            result = build_backward_with_rules(
                b, nodes, shapes, grad_outputs, targets, rules, ctx
            )
            engine_counts["proved"] += 1
            return result
        result = build_backward_proved(b, nodes, shapes, grad_outputs, targets)
    except ProvedAutogradUnavailable as error:
        strict = os.environ.get(ENV_STRICT, "0") not in ("", "0")
        if os.environ.get(ENV_VAR) or strict:
            raise
        _unloadable.add(PACKAGED_LIBRARY)
        warnings.warn(
            f"{error}; using the hand-written gradient rules instead "
            f"(set {ENV_VAR}=0 to silence this)",
            RuntimeWarning,
            stacklevel=2,
        )
        engine_counts["handwritten"] += 1
        last_refusal = str(error)
        refusal_counts[last_refusal] = refusal_counts.get(last_refusal, 0) + 1
        return None
    except ValueError as error:  # UnsupportedOpError is one
        if os.environ.get(ENV_STRICT, "0") not in ("", "0"):
            raise
        engine_counts["handwritten"] += 1
        last_refusal = str(error)
        refusal_counts[last_refusal] = refusal_counts.get(last_refusal, 0) + 1
        return None
    engine_counts["proved"] += 1
    return result
