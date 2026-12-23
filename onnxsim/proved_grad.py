"""The gradients :func:`onnxsim.graph_grad.build_backward` emits, from a
machine-checked implementation.

The implementation is ``backward`` in nfcxx's ``lean/Autograd`` (Lean 4).
Its theorem, ``backward_correct``, says that for any shape-checked program,
any input values, any seed and any input tangents, the emitted gradients pair
with the input tangents exactly as the seed pairs with the tangent of the
output -- the gradients are the transpose of the derivative.
``backward_correct_sym`` says the same for every assignment of the sizes a
symbolic shape leaves open. nfcxx's Lean frontend compiles that same
definition to the library this package ships; this module calls it. Nothing
is copied out of the proof into Python: what is written here is the text
going in (names, shapes, op types) and the nodes coming out.

**What is and is not covered by the proof.** Covered: the reverse sweep
itself (order, fan-out accumulation) and each rule, over an arbitrary
commutative ring. Not covered: this file's serialization; that the Lean
semantics of an op is what a runtime computes for the ONNX op of the same
name; floating-point rounding; and the derivative table the theorem is stated
against (``Relu``'s derivative is 0 at 0).

**Scope.** The table in ``docs/proved-grad.md``. A slice outside it is
refused (:class:`~onnxsim.graph_grad.UnsupportedOpError`), never
approximated: there is no other implementation to fall back on. Tensors are
float32, and ``Softmax`` is read as from opset 13 on.

Most operators are rewritten before they reach the proof, and the rewriting
is part of the model, not of what is proved: a broadcasting operand becomes an
``Expand`` of that operand, a normalization the means and division it is
defined by, a convolution a read through the table of its windows and a
matrix product, a slice or a pad an index table. The gradient may read such
an intermediate value; it is then emitted as a node of its own.

**The library.** Linked into onnxsim's extension from
``third_party/proved_autograd``, for the C++ API and this module both
(``docs/proved-grad.md``, "Platforms"). ``ONNXSIM_PROVED_AUTOGRAD`` names
another build of it, as a shared library. Without one,
:func:`build_backward_proved` raises :class:`ProvedAutogradUnavailable`.
"""

import ctypes
import os
import re
import sys
import threading
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import onnx

from onnxsim import qat_graph
from onnxsim.graph_grad import UnsupportedOpError

#: Environment variable naming the shared library built from nfcxx's
#: ``lean/Autograd``.
ENV_VAR = "ONNXSIM_PROVED_AUTOGRAD"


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


#: Where the library is as a file of its own, in builds whose extension does
#: not have it or that do not use that copy: Windows with MSVC, Pyodide (see
#: scripts/build_proved_autograd.sh and docs/proved-grad.md, "Platforms").
PACKAGED_LIBRARY = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), _packaged_name(sys.platform)
)


def library_path() -> Optional[str]:
    """The shared library the proved implementation would be loaded from: the
    one ``ONNXSIM_PROVED_AUTOGRAD`` names, else the one shipped inside the
    package; ``None`` when there is neither (the extension's own copy, which
    is no file, is used then)."""
    configured = os.environ.get(ENV_VAR)
    if configured:
        return configured
    return PACKAGED_LIBRARY if os.path.exists(PACKAGED_LIBRARY) else None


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


def _linked() -> Optional[Callable[[bytes], bytes]]:
    """The copy of the library linked into onnxsim's own extension, which the
    C++ API uses; ``None`` where there is none (an MSVC build), and under
    Pyodide, where the library shipped beside it is the one that is tested."""
    if sys.platform == "emscripten":
        return None
    try:
        from onnxsim import onnxsim_cpp2py_export as extension
    except ImportError:
        return None
    if not getattr(extension, "_has_proved_autograd", lambda: False)():
        return None
    return extension._proved_differentiate


def _call_library(library: Optional[str]) -> Callable[[bytes], bytes]:
    """What runs a program: the library named (by the caller, or by
    ``ONNXSIM_PROVED_AUTOGRAD``), else the one linked into the extension, else
    the one shipped in the package."""
    if not library and not os.environ.get(ENV_VAR):
        linked = _linked()
        if linked is not None:
            return linked
    lib = _load(library)

    def call(data: bytes) -> bytes:
        length = ctypes.c_size_t()
        pointer = lib.leanrt_call_string(data, len(data), ctypes.byref(length))
        if not pointer:
            raise RuntimeError(
                "the proved autograd failed: "
                + (lib.leanrt_last_panic() or b"").decode("utf-8", "replace")
            )
        try:
            return ctypes.string_at(pointer, length.value)
        finally:
            lib.leanrt_free_string(pointer)

    return call


def available(library: Optional[str] = None) -> bool:
    """Whether there is a proved autograd to call."""
    try:
        _call_library(library)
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
    result = _call_library(library)(text.encode("utf-8")).decode("utf-8")
    lines = result.split("\n")
    if lines[0] == "ok":
        return lines[1:]
    if lines[0].startswith("error: "):
        raise UnsupportedOpError(lines[0][len("error: ") :])
    raise RuntimeError(f"unexpected answer from the proved autograd: {lines[0]!r}")


def _token(name: str) -> str:
    # The text format separates names by spaces and lines by newlines; `~`
    # stands for an operand left out, and `?` starts a name of the library's.
    if (
        not name
        or name == "~"
        or name.startswith("?")
        or any(ch.isspace() for ch in name)
    ):
        raise UnsupportedOpError(
            f"tensor name {name!r} cannot be passed to the proved autograd"
        )
    return name


def build_backward_proved(
    b: qat_graph.GraphBuilder,
    nodes: Sequence[onnx.NodeProto],
    shapes: Dict[str, Sequence[Union[int, str]]],
    grad_outputs: Dict[str, str],
    targets: Sequence[str],
    library: Optional[str] = None,
    assumptions: Optional[List[Tuple[str, str]]] = None,
) -> Dict[str, str]:
    """:func:`onnxsim.graph_grad.build_backward`, with the gradient emitted
    by the proved implementation.

    Two sizes that must agree and are not known to (``N`` against ``M``, a
    symbol against a number, two dimensions without a name) refuse the slice,
    unless ``assumptions`` is a list: then they are taken to be equal, and
    each pair so assumed is appended to it -- ``("N", "M")``, ``("K", "5")``,
    a dimension without a name as ``"X[1]"``. The gradient graph is right for
    the runs in which they hold; it is the caller's to accept them. (Two
    sizes that broadcast at run time because one of them is 1 are not equal:
    an assumption that they are is then wrong.)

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
        plans.append(
            _plan(b, part, shapes, output, seed, wanted, counter, library, assumptions)
        )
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
    rules: Mapping[str, Callable[..., List[Optional[str]]]],
    ctx: object,
    library: Optional[str] = None,
    assumptions: Optional[List[Tuple[str, str]]] = None,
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
                    b, plain, shapes, sums, [name], library, assumptions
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
    result: Dict[str, str] = {}
    for target, gradient in pull(targets).items():
        if gradient is None:
            raise ValueError(
                f"target {target!r} is not reachable from "
                f"{sorted(grad_outputs)} through the slice"
            )
        result[target] = gradient
    return result


#: A size that is another one plus or less a number: ``L-1``, ``L + 2``.
_SHIFTED_SIZE = re.compile(r"(.*\S)\s*([+-])\s*(\d+)")

_INTEGER_TYPES = (
    onnx.TensorProto.INT64,
    onnx.TensorProto.INT32,
    onnx.TensorProto.INT16,
    onnx.TensorProto.INT8,
    onnx.TensorProto.UINT8,
    onnx.TensorProto.UINT16,
    onnx.TensorProto.UINT32,
    onnx.TensorProto.UINT64,
    onnx.TensorProto.BOOL,
)


def _constants(
    b: qat_graph.GraphBuilder, nodes: Sequence[onnx.NodeProto]
) -> Dict[str, onnx.TensorProto]:
    """The constants a slice can read: the builder's initializers and the
    Constant nodes of the slice (the first of a name wins, as in a graph)."""
    found: Dict[str, onnx.TensorProto] = {}
    for initializer in b.initializer:
        found.setdefault(initializer.name, initializer)
    for node in nodes:
        if node.op_type != "Constant" or node.domain not in ("", "ai.onnx"):
            continue
        for attribute in node.attribute:
            value = onnx.helper.get_attribute_value(attribute)
            if attribute.name == "value":
                tensor = value
            elif attribute.name in ("value_int", "value_ints"):
                tensor = onnx.numpy_helper.from_array(np.asarray(value, dtype=np.int64))
            elif attribute.name in ("value_float", "value_floats"):
                tensor = onnx.numpy_helper.from_array(
                    np.asarray(value, dtype=np.float32)
                )
            else:
                continue
            found.setdefault(node.output[0], tensor)
    return found


def _attribute(attribute: onnx.AttributeProto) -> str:
    """An attribute as the library reads it: ``name=i:INT``,
    ``name=is:INT,INT``, ``name=f:TEXT`` or ``name=s:TEXT``; anything else
    by its name alone, which is enough to refuse it."""
    name = attribute.name
    if attribute.type == onnx.AttributeProto.INT:
        return f"{name}=i:{attribute.i}"
    if attribute.type == onnx.AttributeProto.INTS:
        return f"{name}=is:" + ",".join(str(v) for v in attribute.ints)
    if attribute.type == onnx.AttributeProto.FLOAT:
        return f"{name}=f:{float(attribute.f)!r}"
    if attribute.type == onnx.AttributeProto.STRING:
        return f"{name}=s:{_token(attribute.s.decode('utf-8', 'replace'))}"
    return f"{name}=other:"


def _plan(
    b: qat_graph.GraphBuilder,
    nodes: Sequence[onnx.NodeProto],
    shapes: Dict[str, Sequence[Union[int, str]]],
    output: str,
    seed: str,
    targets: Sequence[str],
    number: int,
    library: Optional[str],
    assumptions: Optional[List[Tuple[str, str]]] = None,
):
    """One run of the library: the gradient of ``output`` (seeded by ``seed``)
    against ``targets``, all inputs of ``nodes``. Returns where each gradient
    lands (``None``: not reachable) and a function that adds the nodes they
    need to ``b``. Until that function is called ``b`` is untouched.

    The slice goes to the library as it is -- nodes, attributes, shapes, the
    values of its integer constants -- and comes back as nodes and
    initializers to add (the formats are in nfcxx's
    ``lean/Autograd/Onnx.lean`` and ``Emit.lean``). What each op means, and
    which nodes its gradient is made of, is decided there.
    """
    # A size only known when the graph runs (a ``str``, ONNX's dim_param)
    # becomes a symbol of the library's text: the same name is the same size.
    # A dimension without a name is a size of its own.
    symbols: Dict[str, str] = {}
    # What the caller calls each symbol of the text: the name it gave, or
    # the place of a dimension without one.
    called: Dict[str, str] = {}

    def normal(d, where):
        if isinstance(d, (int, np.integer)) and d >= 0:
            return int(d)
        if isinstance(d, str) and d:
            # A product (`2*N`, `N*L`) is one of its factors' symbols.
            factors = []
            for factor in d.split("*"):
                factor = factor.strip()
                if factor.isdigit():
                    factors.append(factor)
                    continue
                # One more or less than another size (`L-1`, `L + 2`) is that
                # size's symbol and the number.
                shifted = _SHIFTED_SIZE.fullmatch(factor)
                base, shift = factor, ""
                if shifted:
                    base = shifted[1]
                    shift = shifted[2] + shifted[3]
                symbol = symbols.setdefault(base, f"s{len(symbols)}")
                called[symbol] = base
                factors.append(symbol + shift)
            return "*".join(factors)
        symbol = f"u{len(called) - len(symbols) + 1}"
        called[symbol] = where
        return symbol

    def original(size: str) -> str:
        """A size of the library's text, by the caller's names."""
        parts = []
        for factor in size.split("*"):
            shifted = _SHIFTED_SIZE.fullmatch(factor)
            if shifted:
                base = called.get(shifted[1], shifted[1])
                parts.append(base + shifted[2] + shifted[3])
            else:
                parts.append(called.get(factor, factor))
        return "*".join(parts)

    touched = {output} | set(targets)
    for node in nodes:
        touched.update(name for name in node.input if name)
        touched.update(name for name in node.output if name)
    constants = _constants(b, nodes)
    # Emitted tensors are named PREFIX0, PREFIX1, ...; the library refuses a
    # prefix that some forward name starts with, so the builder's own counter
    # (unique in the graph being built) picks it. Tensors the translation adds
    # to the forward side (the 0/1 form of a Where's condition) get the other.
    lines = [
        f"prefix {_token(b._prefix + 'proved_' + str(number) + '_')}",
        f"fresh {_token(b._prefix + 'pvin_' + str(number) + '_')}",
    ]
    for name in sorted(touched):
        dims = shapes.get(name)
        if dims is None and name in constants:
            dims = list(constants[name].dims)
        if dims is not None:
            lines.append(
                " ".join(
                    ["tensor", _token(name)]
                    + [str(normal(d, f"{name}[{i}]")) for i, d in enumerate(dims)]
                )
            )
        tensor = constants.get(name)
        if tensor is not None and tensor.data_type in _INTEGER_TYPES:
            values = onnx.numpy_helper.to_array(tensor)
            where = ",".join(str(d) for d in values.shape) if values.ndim else "s"
            lines.append(
                " ".join(
                    ["ints", _token(name), where]
                    + [str(int(v)) for v in values.reshape(-1).tolist()]
                )
            )
    for node in nodes:
        if node.op_type == "Constant" and node.domain in ("", "ai.onnx"):
            continue
        op = (
            node.op_type
            if node.domain in ("", "ai.onnx")
            else f"{node.domain}::{node.op_type}"
        )
        lines.append(
            " ".join(
                ["onnx", _token(op), str(len(node.output)), str(len(node.input))]
                + [_token(name) if name else "~" for name in node.output]
                + [_token(name) if name else "~" for name in node.input]
                + [_attribute(attribute) for attribute in node.attribute]
            )
        )
    lines.append(f"output {_token(output)}")
    lines.append(f"emit {_token(seed)}")
    lines.append(" ".join(["want"] + [_token(t) for t in targets]))
    if assumptions is not None:
        lines.append("unify")

    answer = differentiate_text("\n".join(lines) + "\n", library)

    grads: Dict[str, Optional[str]] = {}
    items: List[object] = []
    for line in answer:
        kind = line.split(" ", 1)[0]
        if kind == "grad":
            _, name, where = line.split(" ")
            grads[name] = None if where == "-" else where
        elif kind == "assume":
            # A size is a product of symbols and numbers (`2*s0`).
            _, first, second = line.split(" ")
            pair = (original(first), original(second))
            if assumptions is not None and pair not in assumptions:
                assumptions.append(pair)
        elif kind == "init":
            items.append(_read_initializer(line))
        elif kind == "node":
            items.append(_read_node(line))
        elif line:
            raise RuntimeError(f"unexpected line from the proved autograd: {line!r}")
    wanted = {target: grads.get(target) for target in targets}

    def commit() -> None:
        for item in items:
            if isinstance(item, onnx.TensorProto):
                b.initializer.append(item)
            else:
                b.nodes.append(item)

    return wanted, commit


#: Attributes that are lists of integers even when they hold one.
_LIST_ATTRIBUTES = ("axes", "perm")


def _read_node(line: str) -> onnx.NodeProto:
    """``node OP OUT IN ...|K=V;K=V``, as the library writes it."""
    head, _, tail = line.partition("|")
    words = head.split()
    attributes = {}
    for part in tail.split(";"):
        if not part:
            continue
        key, _, value = part.partition("=")
        numbers = [int(v) for v in value.split(",")]
        attributes[key] = (
            numbers if key in _LIST_ATTRIBUTES or len(numbers) > 1 else numbers[0]
        )
    return onnx.helper.make_node(words[1], words[3:], [words[2]], **attributes)


def _read_initializer(line: str) -> onnx.TensorProto:
    """``init NAME i64|f32 DIMS|VALUES`` or ``init NAME ones DIMS``."""
    head, _, tail = line.partition("|")
    words = head.split()
    name, kind = words[1], words[2]
    dims = [int(d) for d in words[3].split(",")] if len(words) > 3 else []
    if kind == "ones":
        return onnx.numpy_helper.from_array(np.ones(dims, dtype=np.float32), name)
    if kind == "i64":
        values = np.asarray([int(v) for v in tail.split()], dtype=np.int64)
    else:
        values = np.asarray([_number(v) for v in tail.split()], dtype=np.float32)
    return onnx.numpy_helper.from_array(values.reshape(dims), name)


def _number(text: str) -> float:
    """A float as the library writes it: a number, ``recip:N`` (1/N),
    ``float:TEXT`` (the number TEXT) or ``min`` (the most negative float)."""
    what, colon, rest = text.partition(":")
    if what == "recip" and colon:
        return 1.0 / int(rest)
    if what == "float" and colon:
        return float(rest)
    if text == "min":
        return float(np.finfo(np.float32).min)
    return float(text)
