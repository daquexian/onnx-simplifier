"""Integer geometry of layout ops: fold chains of Transpose/Reshape/Slice/Expand/... exactly.

Transpose, Reshape, Squeeze, Unsqueeze, Flatten, Slice and Expand never compute a value; they
only re-address elements of their input. Index the input's elements by their flat row-major
position. Then the output of a chain of such ops is an integer-valued map from output
coordinates to input positions, and composing ops composes those maps. That is exact integer
arithmetic, so "does this chain do anything" is decidable without running the model:

* While every step stays a *strided view* (``offset + sum_i coord_i * stride_i``), the map is
  an integer affine form with ``rank`` coefficients. :class:`StridedView` composes Transpose,
  Slice, Expand, Squeeze and Unsqueeze by editing those coefficients, and Reshape by numpy's
  no-copy rule (the lattice condition: merged axes must have strides ``s_k = d_{k+1} s_{k+1}``).
  The cost is O(rank), independent of tensor size.
* A Reshape that cannot be a view (for example after a Transpose that it merges across) needs
  the element order spelled out. The chain is then evaluated on an ``arange`` of the input's
  positions (size-capped by ``max_elements``), which is the same map written as an array.

Either way the folded map is compared with a few candidates: the identity, a plain row-major
Reshape, and a single Transpose. A chain equal to one of them is rewritten to ``Identity``,
``Reshape`` or ``Transpose``. Anything else is left alone.

Existing passes fuse consecutive ops of one kind (Transpose+Transpose, Reshape+Reshape). This
folds across kinds, for example ``Transpose -> Reshape -> Reshape -> Transpose`` that cancels
(the NCHW <-> NHWC round trip left by converters), or ``Unsqueeze -> Transpose -> Squeeze``.

:func:`fold_view_chains` runs the C++ port (the ``fold_view_chains`` pass of
:func:`onnxsim.run_pass`, ``onnxsim/ported_view_lattice.cpp`` over the dependency-free
``onnxsim/view_lattice_core.cpp``), which also handles dynamic shapes: dims and strides are
``SymExpr`` polynomials in the ``dim_param`` symbols (assumed >= 1), and a chain is skipped
whenever folding it would need an ordering of symbolic values or a copying Reshape on a
dynamic tensor. This module's own pure-Python implementation, static shapes only, stays as
:func:`fold_view_chains_py`: the reference the C++ core is cross-checked against
(``tests/gen_view_lattice_fixture.py``). ``Simplify()`` does not call either.
"""

import dataclasses
import itertools
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import onnx
from onnx import helper, numpy_helper, shape_inference

__all__ = ["StridedView", "ChainReport", "fold_view_chains", "fold_view_chains_py"]

_MAX_PERM_RANK = 6
_VIEW_OPS = frozenset(
    {
        "Transpose",
        "Reshape",
        "Squeeze",
        "Unsqueeze",
        "Flatten",
        "Identity",
        "Slice",
        "Expand",
    }
)


def _prod(xs: Sequence[int]) -> int:
    n = 1
    for x in xs:
        n *= int(x)
    return n


def _contiguous_strides(shape: Sequence[int]) -> Tuple[int, ...]:
    strides, acc = [], 1
    for d in reversed(shape):
        strides.append(acc)
        acc *= int(d)
    return tuple(reversed(strides))


def _onnx_slice_range(dim: int, start: int, end: int, step: int) -> range:
    """The indices an ONNX Slice selects on an axis of length ``dim`` (spec clamping, not
    Python slicing: with a negative step ONNX clamps ``start`` to ``[0, dim-1]``)."""
    if start < 0:
        start += dim
    if end < 0:
        end += dim
    if step > 0:
        start = min(max(start, 0), dim)
        end = min(max(end, 0), dim)
    else:
        start = min(max(start, 0), dim - 1)
        end = min(max(end, -1), dim - 1)
    return range(start, end, step)


@dataclasses.dataclass(frozen=True)
class StridedView:
    """``out[c] = source_flat[offset + sum(c_i * strides_i)]`` for ``c`` in ``prod(range(shape_i))``."""

    shape: Tuple[int, ...]
    strides: Tuple[int, ...]
    offset: int = 0

    @staticmethod
    def contiguous(shape: Sequence[int]) -> "StridedView":
        shape = tuple(int(d) for d in shape)
        return StridedView(shape, _contiguous_strides(shape), 0)

    def canonical(self) -> Tuple[Tuple[int, ...], Tuple[int, ...], int]:
        """Form that is equal for equal maps: a size-1 axis never contributes, so its stride is
        zeroed."""
        return (
            self.shape,
            tuple(0 if d == 1 else s for d, s in zip(self.shape, self.strides)),
            self.offset,
        )

    def transpose(self, perm: Sequence[int]) -> "StridedView":
        return StridedView(
            tuple(self.shape[p] for p in perm),
            tuple(self.strides[p] for p in perm),
            self.offset,
        )

    def slice_axes(self, axes: Dict[int, range]) -> Optional["StridedView"]:
        """Select ``axes[a]`` (a ``range``) on each listed axis. ``None`` if any is empty."""
        shape, strides, offset = list(self.shape), list(self.strides), self.offset
        for a, r in axes.items():
            if len(r) == 0:
                return None
            offset += r.start * strides[a]
            strides[a] *= r.step
            shape[a] = len(r)
        return StridedView(tuple(shape), tuple(strides), offset)

    def expand(self, new_shape: Sequence[int]) -> Optional["StridedView"]:
        """numpy/ONNX broadcast to ``new_shape`` (stride 0 on broadcast axes)."""
        new_shape = tuple(int(d) for d in new_shape)
        lead = len(new_shape) - len(self.shape)
        if lead < 0:
            return None
        strides = [0] * lead
        for d, s, n in zip(self.shape, self.strides, new_shape[lead:]):
            if d == n:
                strides.append(s)
            elif d == 1:
                strides.append(0)
            else:
                return None
        return StridedView(new_shape, tuple(strides), self.offset)

    def reshape(self, new_shape: Sequence[int]) -> Optional["StridedView"]:
        """Reshape without copying, or ``None`` if no strided view has that shape.

        Same grouping rule as numpy's ``_attempt_nocopy_reshape``: split old and new axes into
        groups of equal product; a group of old axes can be re-split only if it is contiguous,
        i.e. ``stride_k == dim_{k+1} * stride_{k+1}`` inside the group.
        """
        new_shape = tuple(int(d) for d in new_shape)
        if _prod(new_shape) != _prod(self.shape) or _prod(new_shape) == 0:
            return None
        old = [(d, s) for d, s in zip(self.shape, self.strides) if d != 1]
        odims = [d for d, _ in old]
        ostr = [s for _, s in old]
        nstr = [0] * len(new_shape)
        oi, oj, ni, nj = 0, 1, 0, 1
        while ni < len(new_shape) and oi < len(odims):
            np_, op = new_shape[ni], odims[oi]
            while np_ != op:
                if np_ < op:
                    np_ *= new_shape[nj]
                    nj += 1
                else:
                    op *= odims[oj]
                    oj += 1
            for k in range(oi, oj - 1):
                if ostr[k] != odims[k + 1] * ostr[k + 1]:
                    return None
            nstr[nj - 1] = ostr[oj - 1]
            for k in range(nj - 1, ni, -1):
                nstr[k - 1] = nstr[k] * new_shape[k]
            ni, nj, oi, oj = nj, nj + 1, oj, oj + 1
        # Whatever is left in ``new_shape`` has size 1; its stride never matters.
        return StridedView(new_shape, tuple(nstr), self.offset)

    def indices(self) -> np.ndarray:
        """The flat source position of every output element, as an int64 array of ``shape``."""
        idx = np.full((), self.offset, dtype=np.int64)
        for a, (d, s) in enumerate(zip(self.shape, self.strides)):
            bshape = [1] * len(self.shape)
            bshape[a] = d
            idx = idx + (np.arange(d, dtype=np.int64) * s).reshape(bshape)
        return np.broadcast_to(idx, self.shape).copy()


@dataclasses.dataclass
class _Op:
    """A layout op with its parameters resolved to constants."""

    kind: str  # "identity" | "transpose" | "reshape" | "slice" | "expand"
    perm: Tuple[int, ...] = ()
    shape: Tuple[int, ...] = ()  # target shape for reshape / expand
    axes: Optional[Dict[int, Tuple[int, int, int]]] = (
        None  # slice: axis -> (start, end, step)
    )

    def on_view(self, v: StridedView) -> Optional[StridedView]:
        if self.kind == "identity":
            return v
        if self.kind == "transpose":
            return v.transpose(self.perm)
        if self.kind == "reshape":
            return v.reshape(self.shape)
        if self.kind == "expand":
            return v.expand(self.shape)
        assert self.axes is not None
        return v.slice_axes(
            {a: _onnx_slice_range(v.shape[a], *t) for a, t in self.axes.items()}
        )

    def on_array(self, x: np.ndarray) -> Optional[np.ndarray]:
        if self.kind == "identity":
            return x
        if self.kind == "transpose":
            return np.transpose(x, self.perm)
        if self.kind == "reshape":
            return x.reshape(self.shape)
        if self.kind == "expand":
            return np.broadcast_to(x, self.shape)
        assert self.axes is not None
        for a, t in self.axes.items():
            r = _onnx_slice_range(x.shape[a], *t)
            if len(r) == 0:
                return None
            x = np.take(x, np.arange(r.start, r.stop, r.step), axis=a)
        return x


def _const_values(graph: onnx.GraphProto) -> Dict[str, np.ndarray]:
    consts = {t.name: numpy_helper.to_array(t) for t in graph.initializer}
    for n in graph.node:
        if n.op_type == "Constant" and len(n.output) == 1:
            for a in n.attribute:
                if a.name == "value":
                    consts[n.output[0]] = numpy_helper.to_array(a.t)
    return consts


def _parse_op(
    node: onnx.NodeProto,
    out_shape: Tuple[int, ...],
    in_rank: int,
    consts: Dict[str, np.ndarray],
) -> Optional[_Op]:
    """Resolve ``node`` to an :class:`_Op`, or ``None`` if a parameter is not a constant."""
    t = node.op_type
    attrs = {a.name: a for a in node.attribute}
    if t == "Identity":
        return _Op("identity")
    if t == "Transpose":
        perm = (
            tuple(attrs["perm"].ints)
            if "perm" in attrs
            else tuple(reversed(range(in_rank)))
        )
        return _Op("transpose", perm=perm)
    if t in ("Reshape", "Squeeze", "Unsqueeze", "Flatten"):
        # Row-major flat order is preserved, so the statically inferred output shape is the
        # whole semantics; the shape/axes operand is only required to be a constant.
        if t in ("Reshape", "Squeeze", "Unsqueeze") and len(node.input) > 1:
            if node.input[1] not in consts:
                return None
        return _Op("reshape", shape=out_shape)
    if t == "Expand":
        if len(node.input) < 2 or node.input[1] not in consts:
            return None
        return _Op("expand", shape=out_shape)
    if t == "Slice":
        if len(node.input) == 1:  # opset < 10: attributes
            starts = list(attrs["starts"].ints)
            ends = list(attrs["ends"].ints)
            axes = (
                list(attrs["axes"].ints)
                if "axes" in attrs
                else list(range(len(starts)))
            )
            steps = [1] * len(starts)
        else:
            names = list(node.input) + [""] * (5 - len(node.input))
            if any(n and n not in consts for n in names[1:5]):
                return None
            starts = [int(v) for v in consts[names[1]].ravel()]
            ends = [int(v) for v in consts[names[2]].ravel()]
            axes = (
                [int(v) for v in consts[names[3]].ravel()]
                if names[3]
                else list(range(len(starts)))
            )
            steps = (
                [int(v) for v in consts[names[4]].ravel()]
                if names[4]
                else [1] * len(starts)
            )
        spec = {}
        for a, s, e, st in zip(axes, starts, ends, steps):
            if st == 0:
                return None
            spec[a % in_rank] = (s, e, st)
        return _Op("slice", axes=spec)
    return None


@dataclasses.dataclass
class ChainReport:
    nodes: List[str]  # node names, in order
    ops: List[str]  # op types, in order
    kind: str  # "identity" | "reshape" | "transpose" | "irreducible" | "skipped"
    replaced: bool
    note: str = ""  # C++ pass only: why a foldable chain was not rewritten


def _static_shapes(model: onnx.ModelProto) -> Dict[str, Tuple[int, ...]]:
    try:
        inferred = shape_inference.infer_shapes(model)
    except Exception:  # noqa: BLE001 - shape inference failure just means nothing folds
        inferred = model
    out: Dict[str, Tuple[int, ...]] = {}
    g = inferred.graph
    for vi in list(g.input) + list(g.value_info) + list(g.output):
        tt = vi.type.tensor_type
        if not tt.HasField("shape"):
            continue
        dims = [d.dim_value if d.HasField("dim_value") else -1 for d in tt.shape.dim]
        if all(d > 0 for d in dims):
            out[vi.name] = tuple(dims)
    for t in g.initializer:
        if all(d > 0 for d in t.dims):
            out[t.name] = tuple(t.dims)
    return out


def _use_counts(graph: onnx.GraphProto) -> Dict[str, int]:
    """References to each name by node inputs (including inside subgraphs) and graph outputs."""
    counts: Dict[str, int] = {}

    def bump(name: str) -> None:
        if name:
            counts[name] = counts.get(name, 0) + 1

    def walk(g: onnx.GraphProto) -> None:
        for n in g.node:
            for i in n.input:
                bump(i)
            for a in n.attribute:
                if a.type == onnx.AttributeProto.GRAPH:
                    walk(a.g)
                elif a.type == onnx.AttributeProto.GRAPHS:
                    for sub in a.graphs:
                        walk(sub)
        for o in g.output:
            bump(o.name)

    walk(graph)
    return counts


Layout = Union[StridedView, np.ndarray]


def _same(layout: Layout, cand: StridedView) -> bool:
    if isinstance(layout, StridedView):
        return layout.canonical() == cand.canonical()
    return layout.shape == cand.shape and bool(np.array_equal(layout, cand.indices()))


def _classify(
    layout: Layout, in_shape: Tuple[int, ...], out_shape: Tuple[int, ...]
) -> Tuple[str, Tuple[int, ...]]:
    """Name the single op the folded map equals, if any. Returns ``(kind, perm)``."""
    if _prod(in_shape) != _prod(out_shape):
        return "irreducible", ()
    if in_shape == out_shape and _same(layout, StridedView.contiguous(in_shape)):
        return "identity", ()
    if _same(layout, StridedView.contiguous(out_shape)):
        return "reshape", ()
    if len(in_shape) <= _MAX_PERM_RANK and len(in_shape) == len(out_shape):
        base = StridedView.contiguous(in_shape)
        for perm in itertools.permutations(range(len(in_shape))):
            if tuple(in_shape[p] for p in perm) == out_shape and _same(
                layout, base.transpose(perm)
            ):
                return "transpose", perm
    return "irreducible", ()


def _fold_chain(
    ops: List[_Op],
    in_shape: Tuple[int, ...],
    out_shape: Tuple[int, ...],
    max_elements: int,
) -> Tuple[str, Tuple[int, ...]]:
    layout: Optional[Layout] = StridedView.contiguous(in_shape)
    for op in ops:
        if isinstance(layout, StridedView):
            nxt = op.on_view(layout)
            if nxt is None and op.kind == "reshape":
                # A copying Reshape: write the map out as an array and carry on.
                if _prod(in_shape) > max_elements:
                    return "skipped", ()
                layout = op.on_array(layout.indices())
            else:
                layout = nxt
        else:
            layout = op.on_array(layout)
        if layout is None:
            return "skipped", ()
    if layout is None or layout.shape != out_shape:
        return "skipped", ()
    return _classify(layout, in_shape, out_shape)


def fold_view_chains(
    model: onnx.ModelProto, max_elements: int = 1 << 22
) -> Tuple[onnx.ModelProto, List[ChainReport]]:
    """Fold chains of layout ops whose composition is an identity, a Reshape or a Transpose.

    Runs the C++ ``fold_view_chains`` pass, with dynamic-shape support (see the module
    docstring). Same chain rules and return value as :func:`fold_view_chains_py`.
    """
    from onnxsim.passes import run_pass

    result = run_pass("fold_view_chains", model, max_elements=int(max_elements))
    reports = [
        ChainReport(
            nodes=list(c["nodes"]),
            ops=list(c["ops"]),
            kind=c["kind"],
            replaced=bool(c["replaced"]),
            note=c.get("note", ""),
        )
        for c in result.info["chains"]
    ]
    return result.model, reports


def fold_view_chains_py(
    model: onnx.ModelProto, max_elements: int = 1 << 22
) -> Tuple[onnx.ModelProto, List[ChainReport]]:
    """Pure-Python reference implementation (static shapes only) of :func:`fold_view_chains`.

    Fold chains of layout ops whose composition is an identity, a Reshape or a Transpose.

    A chain is a run of single-consumer layout ops, each consuming the previous one's output
    as its data input, whose intermediate values are not graph outputs. A chain is rewritten
    only when that strictly shortens it (or turns a no-op Transpose into an ``Identity``).
    ``max_elements`` bounds the arrays built for a copying Reshape. Returns a new model and a
    report of every chain examined.
    """
    out = onnx.ModelProto()
    out.CopyFrom(model)
    graph = out.graph
    shapes = _static_shapes(out)
    consts = _const_values(graph)
    counts = _use_counts(graph)

    nodes = list(graph.node)
    consumer_of: Dict[str, List[int]] = {}
    for i, n in enumerate(nodes):
        for name in n.input[:1] if n.op_type in _VIEW_OPS else []:
            consumer_of.setdefault(name, []).append(i)

    def parse(i: int) -> Optional[_Op]:
        n = nodes[i]
        if (
            n.op_type not in _VIEW_OPS
            or not n.input
            or not n.input[0]
            or len(n.output) != 1
        ):
            return None
        if n.input[0] not in shapes or n.output[0] not in shapes:
            return None
        return _parse_op(n, shapes[n.output[0]], len(shapes[n.input[0]]), consts)

    taken = set()
    chains: List[List[int]] = []
    for i in range(len(nodes)):
        if i in taken or parse(i) is None:
            continue
        chain = [i]
        while True:
            o = nodes[chain[-1]].output[0]
            nxt = consumer_of.get(o, [])
            if (
                counts.get(o, 0) != 1
                or len(nxt) != 1
                or nxt[0] in taken
                or parse(nxt[0]) is None
            ):
                break
            chain.append(nxt[0])
        taken.update(chain)
        chains.append(chain)

    reports: List[ChainReport] = []
    replace: Dict[int, List[onnx.NodeProto]] = {}  # position of last node -> new nodes
    drop = set()
    new_inits: List[onnx.TensorProto] = []
    for chain in chains:
        names = [nodes[i].name or f"{nodes[i].op_type}_{i}" for i in chain]
        types = [nodes[i].op_type for i in chain]
        ops: List[_Op] = []
        for i in chain:
            op = parse(i)
            assert op is not None  # chains only hold nodes that parsed
            ops.append(op)
        x, y = nodes[chain[0]].input[0], nodes[chain[-1]].output[0]
        kind, perm = _fold_chain(ops, shapes[x], shapes[y], max_elements)
        new: Optional[onnx.NodeProto] = None
        if kind == "identity" and not (len(chain) == 1 and types[0] == "Identity"):
            new = helper.make_node("Identity", [x], [y], name=f"{y}_view_identity")
        elif kind == "reshape" and len(chain) > 1:
            sname = f"{y}_view_shape"
            new_inits.append(
                numpy_helper.from_array(np.asarray(shapes[y], dtype=np.int64), sname)
            )
            new = helper.make_node("Reshape", [x, sname], [y], name=f"{y}_view_reshape")
        elif kind == "transpose" and len(chain) > 1:
            new = helper.make_node(
                "Transpose", [x], [y], perm=list(perm), name=f"{y}_view_transpose"
            )
        reports.append(ChainReport(names, types, kind, new is not None))
        if new is not None:
            replace[chain[-1]] = [new]
            drop.update(chain)
            for i in chain[:-1]:
                for o in nodes[i].output:
                    counts.pop(o, None)

    if not replace:
        return out, reports

    kept = []
    for i, n in enumerate(nodes):
        if i in replace:
            kept.extend(replace[i])
        elif i not in drop:
            kept.append(n)
    del graph.node[:]
    graph.node.extend(kept)
    graph.initializer.extend(new_inits)

    dead_values = {nodes[i].output[0] for i in drop} - {
        nodes[c[-1]].output[0] for c in chains if c[-1] in replace
    }
    kept_value_info = [vi for vi in graph.value_info if vi.name not in dead_values]
    del graph.value_info[:]
    graph.value_info.extend(kept_value_info)

    still_used = _use_counts(graph)
    removed_inputs = {n for i in drop for n in nodes[i].input[1:] if n}
    unused = [
        t
        for t in graph.initializer
        if t.name in removed_inputs and not still_used.get(t.name)
    ]
    for t in unused:
        graph.initializer.remove(t)
    return out, reports
